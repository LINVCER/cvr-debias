"""训练入口：一条实验 = 一行命令，所有差异都在配置里。

用法：
    python -m src.train exp=smoke data=synthetic model=uc_escm loss=vrdr train.seed=0
    python -m src.train data=aliccp model=uc_escm loss=vrdr exp=main \\
        model.n_propensity=2 model.n_conversion=2 model.n_shared=4 \\
        loss.alpha=0.005 train.seed=0

注意三个实现坑（对应总案 §2.6）：
1. 倾向得分 ẽ 必须 detach，否则模型会靠推高 pCTR 来转化器损失；
2. 温度 T 是后验拟合，不进主训练图；
3. log_var 参数化并初始化为 0，否则前几百步数值溢出。
"""

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

import src.models  # noqa: F401  触发模型注册
from src.calibration.temperature import fit_temperature, select_alpha, select_tau
from src.config_audit import audit_config
from src.data import dataset, synthetic
from src.evaluation.metrics import bias_and_mse, binary_metrics
from src.features.target_encoding import TargetEncoder
from src.losses.causal import (
    SelfNormalizer,
    bce_logits,
    ctcvr_loss,
    dr_loss,
    imp_mse_loss,
    ips_loss,
    naive_cvr_loss,
    propensity_score,
    snips_loss,
    vr_dr_loss,
)
from src.losses.regularizer import orthogonal_penalty
from src.losses.weighting import build_weighting
from src.models.base import build_model

ROOT = Path(__file__).resolve().parents[1]

# 早停 monitor 必须由配置显式声明，不提供默认值（13 号 §2.2 / 18 号 §3.2）。
# 中立性理由：五个有 CTR 通路的配置 CTR 损失逐项相同（纯 BCE、权重 1.0），用 val CTR AUC
# 选模型对各纠偏方案中立；点击空间 CVR logloss 正是论文要纠正的有偏目标，用它选模型会
# 系统性偏袒不纠偏方法。mlp_cvr 无 CTR 通路，用自身原生目标 val CVR logloss。
ES_MONITORS = {"val_ctr_auc": "max", "val_cvr_logloss": "min"}

# 候选集从第 1 轮开始：epoch 0 是零初始化、CVR 头常数输出（σ(0)=0.5）的接线对齐诊断点，
# 对一篇讲 CVR 的论文，选中它永远是错的。批次 4 有 7 个 run 因此被污染（PCOC≈103）。
ES_MIN_EPOCH = 1

# 插桩（只记录，不参与任何损失/梯度计算）：点击样本的权重分布与 ESS。
# 主口径是 MRDR 实际进入 imp 损失的权重 w=(1−ẽ)/ẽ²，同时保留 1/ẽ 作对照。
# ESS=(Σw)²/Σw² ∈ [1, n]；ESS 对截断 c 单调不增（c 越小权重越均匀），
# 因此可操作阈值取「仍满足 ESS ≥ 10% 点击数的最大 c」（等价于最小截断强度）。
PROP_W_CAPS = (1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5, 1e6, 1e7)


def ess_of(weights: torch.Tensor) -> float:
    """Kish 有效样本量 (Σw)²/Σw²；权重全相等时等于样本数。"""
    weights = weights.detach().double().reshape(-1)
    if weights.numel() == 0:
        return 0.0
    return float(weights.sum().pow(2) / weights.pow(2).sum().clamp_min(1e-30))


def e_floor_of(cap: float, kind: str) -> float:
    """把权重截断 c 换算成等价 ẽ 下界：1/ẽ 口径为 1/c；MRDR 解 (1−e)/e² = c。"""
    if cap <= 0:
        return 0.0
    if kind == "mrdr":
        return (math.sqrt(1.0 + 4.0 * cap) - 1.0) / (2.0 * cap)
    return 1.0 / cap


def rdr_weight(e: torch.Tensor) -> torch.Tensor:
    """MRDR 实际进入 imp 损失的点击权重 (1−ẽ)/ẽ²。"""
    e = e.detach().double().reshape(-1)
    return (1.0 - e) / e.pow(2)


def prop_weight_stats(weights: torch.Tensor, kind: str = "inv_e",
                      applied_cap: float | None = None) -> dict:
    """点击样本权重的分位、ESS(c) 全曲线，以及截断代价。

    c 候选集 = 固定网格 + p50/p90/p99/max 反解档；每档记 ESS、ESS/n、
    被截断样本占比 trunc_frac、损失的权重质量占比 mass_loss，并把 c
    换算成等价 ẽ 下界（论文里 c 与 ẽ 两种口径都能写）。
    applied_cap 给定时额外记 `applied`：训练里真正生效的截断口径读数。
    """
    weights = weights.detach().double().reshape(-1)
    n = int(weights.numel())
    if n == 0:
        return {"n_click": 0}
    with torch.no_grad():
        qs = torch.quantile(
            weights,
            torch.tensor([0.5, 0.9, 0.99, 1.0], device=weights.device, dtype=weights.dtype))
        caps = {f"{c:g}": float(c) for c in PROP_W_CAPS}
        caps.update({"p50": float(qs[0]), "p90": float(qs[1]),
                     "p99": float(qs[2]), "max": float(qs[3])})
        total = weights.sum()
        ess = ess_of(weights)
        grid = {}
        for name, cap in caps.items():
            capped = weights.clamp_max(cap)
            ess_c = ess_of(capped)
            grid[name] = {
                "c": cap,
                "e_floor": e_floor_of(cap, kind),
                "ess": ess_c,
                "ess_ratio": ess_c / n,
                "trunc_frac": float((weights > cap).double().mean()),
                "mass_loss": float((total - capped.sum()) / total.clamp_min(1e-30)),
            }
        feasible = sorted(g["c"] for g in grid.values() if g["ess_ratio"] >= 0.1)
    out = {
        "n_click": n,
        "p50": float(qs[0]),
        "p90": float(qs[1]),
        "p99": float(qs[2]),
        "max": float(qs[3]),
        "ess": ess,
        "ess_ratio": ess / n,
        "caps": grid,
        "cap_min_ess10": feasible[0] if feasible else None,
        "cap_max_ess10": feasible[-1] if feasible else None,
    }
    if applied_cap is not None and applied_cap > 0:
        capped = weights.clamp_max(float(applied_cap))
        ess_c = ess_of(capped)
        out["applied"] = {
            "c": float(applied_cap),
            "e_floor": e_floor_of(float(applied_cap), kind),
            "ess": ess_c,
            "ess_ratio": ess_c / n,
            "trunc_frac": float((weights > applied_cap).double().mean()),
            "mass_loss": float((total - capped.sum()) / total.clamp_min(1e-30)),
        }
    return out


def solve_cap_for_ess(weights: torch.Tensor, target_ratio: float = 0.1,
                      iters: int = 40) -> dict:
    """在经验分布上反解截断阈值：求满足 ESS(min(w,c))/n ≥ target 的最大 c。

    ESS(c) 对 c 单调不增，所以在 [min w, max w] 上二分即可收敛；c 跨数量级，
    用几何中点。capping 同时改变 Σw 与 Σw²，因此每步都用重算后的权重算 ESS，
    这就是不动点迭代——收敛判据是区间比 hi/lo 足够小（几何意义下几步见底）。
    """
    w = weights.detach().double().reshape(-1)
    n = int(w.numel())
    if n == 0:
        return {"target": target_ratio, "c": None}
    hi = float(w.max())
    lo = float(w.min())
    ratio_hi = ess_of(w.clamp_max(hi)) / n
    if ratio_hi >= target_ratio:
        return {"target": target_ratio, "c": hi, "ess_ratio": ratio_hi,
                "iters": 0, "note": "不截断即满足"}
    used = 0
    for i in range(iters):
        mid = math.sqrt(max(lo, 1e-12) * hi)
        if ess_of(w.clamp_max(mid)) / n >= target_ratio:
            lo = mid
        else:
            hi = mid
        used = i + 1
        if hi / max(lo, 1e-12) <= 1.002:
            break
    capped = w.clamp_max(lo)
    return {
        "target": target_ratio,
        "c": lo,
        "e_floor": e_floor_of(lo, "mrdr"),
        "ess_ratio": ess_of(capped) / n,
        "bracket_ratio": hi / max(lo, 1e-12),
        "iters": used,
        "trunc_frac": float((w > lo).double().mean()),
        "mass_loss": float((w.sum() - capped.sum()) / w.sum().clamp_min(1e-30)),
    }


def e_quantiles(values: torch.Tensor) -> dict:
    """点击样本 ẽ 的 p1/p50/p99/max，用于把权重截断 c 换算成 ẽ 下界。"""
    e = values.detach().double().reshape(-1)
    if e.numel() == 0:
        return {"n_click": 0}
    with torch.no_grad():
        qs = torch.quantile(
            e, torch.tensor([0.01, 0.5, 0.99], device=e.device, dtype=e.dtype))
    return {"n_click": int(e.numel()), "p1": float(qs[0]), "p50": float(qs[1]),
            "p99": float(qs[2]), "max": float(e.max())}


# ----------------------------------------------------------------------------- 配置


def deep_set(cfg: dict, dotted: str, value):
    keys = dotted.split(".")
    cur = cfg
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value


def load_group(cfg: dict, group: str, name: str) -> None:
    """按组名加载 configs/<group>/<name>.yaml；exp 组额外把 overrides 展开成覆盖项。"""
    sub_path = ROOT / "configs" / group / f"{name}.yaml"
    if not sub_path.exists():
        raise FileNotFoundError(f"配置不存在：{sub_path}")
    loaded = yaml.safe_load(sub_path.read_text(encoding="utf-8"))
    cfg[f"{group}_name"] = name
    if group == "exp":
        cfg["exp"] = loaded
        for k, v in (loaded.get("overrides") or {}).items():
            deep_set(cfg, k, v)
    else:
        cfg[group] = loaded


def load_config(path, overrides) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for group in ("data", "model", "loss", "exp"):
        name = cfg.get(group)
        if isinstance(name, str):
            load_group(cfg, group, name)

    for item in overrides:
        if "=" not in item:
            raise ValueError(f"覆盖项必须形如 key=value：{item}")
        k, v = item.split("=", 1)
        value = yaml.safe_load(v)
        if k in ("data", "model", "loss") and isinstance(value, str):
            load_group(cfg, k, value)
        elif k == "exp" and isinstance(value, str):
            load_group(cfg, "exp", value)
        else:
            deep_set(cfg, k, value)
    return cfg


# ----------------------------------------------------------------------------- 数据


def load_data(cfg: dict) -> dict:
    name = cfg.get("data_name", "synthetic")
    if name == "synthetic":
        return synthetic.generate(cfg["data"])
    if name in ("aliccp", "aliccp_10p", "aliccp_p10"):
        # 真实数据只返回分片目录，训练循环惰性产批；全量拼接会超出内存
        return dataset.aliccp_paths(cfg["data"])
    if name == "semisynth":
        # C5：标签来自 beta_<β>/<split>.parquet，特征按 row_id 回 L2 惰性读取；
        # train / val 按目录严格隔离，val 源只能当留出集用（见 SemisynthSource.as_eval）
        return dataset.semisynth_paths(cfg["data"])
    raise ValueError(f"未知数据集 {name}（aliexpress 尚未接入）")


def resolve_field_dims(cfg: dict) -> list:
    """field_dims 优先取配置；真实数据从 vocab.json 读取，避免两处手抄不一致。"""
    dims = cfg["data"].get("field_dims")
    if dims:
        return [int(d) for d in dims]
    vocab_path = cfg["data"].get("vocab")
    if vocab_path:
        meta = json.loads((ROOT / vocab_path).read_text(encoding="utf-8"))
        dims = meta.get("field_dims")
        if dims:
            return [int(d) for d in dims]
    raise KeyError("data.field_dims 缺失，且 vocab 中没有 field_dims")


def iter_batches(split: dict, batch_size: int, shuffle: bool = False, generator=None):
    n = len(split["click"])
    idx = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    for start in range(0, n, batch_size):
        sel = idx[start : start + batch_size]
        yield {k: v[sel] for k, v in split.items()}


def iter_split(split, batch_size: int, shuffle: bool = False, generator=None,
               num_workers: int = 0, epoch: int = 0):
    """split 既可以是内存张量字典（合成数据），也可以是分片目录 / SplitSource（惰性）。

    SplitSource 支持多目录 + uid 过滤（val 重切后 train 从旧 train + 旧 val 两源读，
    按 uid 谓词跳过划入新 val 的行）。num_workers > 0 时用 DataLoader 多进程并行读
    parquet，配合 pin_memory 让 GPU 不再等数据；epoch 用于每轮打乱文件顺序的种子偏移。
    """
    if isinstance(split, dict):
        yield from iter_batches(split, batch_size, shuffle=shuffle, generator=generator)
        return
    if isinstance(split, dataset.SemisynthSource):
        # C5：标签与特征按键拼装，行数远小于 L2 全量时的多进程收益有限，
        # 但保持与真实数据一致的 worker 语义，避免配置里的 num_workers 被静默忽略
        if num_workers and num_workers > 0:
            from src.data.dataset import SemisynthIterableDataset
            seed = int(generator.initial_seed() % (2**31)) + epoch if generator else epoch
            ds = SemisynthIterableDataset(
                split, batch_size=batch_size, seed=seed, shuffle=shuffle,
            )
            loader = torch.utils.data.DataLoader(
                ds, batch_size=None, num_workers=num_workers, pin_memory=True,
            )
            yield from loader
        else:
            yield from split.iter_batches(batch_size, shuffle=shuffle, generator=generator)
        return
    src = split if isinstance(split, dataset.SplitSource) else dataset.SplitSource([split])
    files = src.files()
    if shuffle and len(files) > 1:
        # 惰性模式无法全局打乱，退而求其次：每个 epoch 打乱分片顺序
        order = torch.randperm(len(files), generator=generator).tolist()
        files = [files[i] for i in order]

    if num_workers and num_workers > 0:
        from src.data.dataset import ParquetIterableDataset
        seed = int(generator.initial_seed() % (2**31)) + epoch if generator else epoch
        ds = ParquetIterableDataset(
            src.dirs[0], batch_size=batch_size, files=files,
            shuffle=False, seed=seed, uid_filter=src.uid_filter,
        )
        loader = torch.utils.data.DataLoader(
            ds, batch_size=None, num_workers=num_workers, pin_memory=True,
        )
        yield from loader
    else:
        yield from dataset.iter_batches(src.dirs[0], batch_size=batch_size, files=files,
                                       uid_filter=src.uid_filter)


# ----------------------------------------------------------------------------- 损失


def task_names_for(loss_name: str) -> list:
    if loss_name == "bce":
        return ["cvr"]
    if loss_name == "esmm":
        return ["ctr", "ctcvr"]
    if loss_name in ("ips", "snips"):
        return ["ctr", "ctcvr", "cvr"]
    if loss_name in ("dr", "vrdr"):
        return ["ctr", "ctcvr", "cvr", "imp"]
    raise ValueError(f"未知损失 {loss_name}")


PROPENSITY_SOURCES = ("estimated", "logged")


def compute_loss(out, batch, loss_cfg, calib, weighting, normalizer=None,
                 propensity_source: str = "estimated", collect_stats: bool = False):
    click, conv = batch["click"], batch["conv"]
    name = loss_cfg["name"]
    losses = {}
    # MRDR 权重上界：由诊断分布按 ESS ≥ 点击数 10% 反解，配置项为空则沿用不截断口径
    w_cap = loss_cfg.get("mrdr_cap")
    w_cap = None if w_cap in (None, "", 0) else float(w_cap)
    imp_stats = None

    e = None
    if out.get("ctr_logit") is not None:
        if propensity_source == "logged" and name in ("ips", "snips", "dr", "vrdr"):
            # B7-a：纠偏权重用生成器落盘的真实 π_β。缺列直接报错，
            # 不静默退回估计倾向，否则两臂会悄悄变成同一个实验
            if "propensity" not in batch:
                raise ValueError(
                    "data.propensity_source=logged，但 batch 里没有 propensity 列；"
                    "半合成标签必须由 build_semisynth 写出真实 π_β"
                )
            e = batch["propensity"].to(out["ctr_logit"].device).float().clamp_min(1e-6)
            # 受控实验：让真值臂与估计臂同口径（温度 + τ 截断），null 时保持原始 π_β
            _tp, _tt = loss_cfg.get("propensity_T"), loss_cfg.get("propensity_tau")
            if _tp and _tt:
                _p = e.clamp(1e-6, 1.0 - 1e-6)
                e = torch.clamp(
                    torch.sigmoid(torch.log(_p / (1.0 - _p)) / float(_tp)), min=float(_tt))
        else:
            ctr_for_e = out["ctr_logit"]
            # 受控 ẽ 实验：只在训练批上把固定噪声加到倾向用的 logit 上；
            # ctr 塔自身的 BCE 仍用干净 logit（见下方 losses["ctr"]）。
            if "e_noise" in batch:
                ctr_for_e = ctr_for_e + batch["e_noise"].to(ctr_for_e.device)
            e = propensity_score(ctr_for_e, calib["temperature"], calib["tau"])

    if name == "bce":
        losses["cvr"] = naive_cvr_loss(out["cvr_logit"], click, conv)
    else:
        if out.get("ctr_logit") is None:
            raise ValueError(f"{name} 需要 CTR 塔输出，当前模型不提供")
        losses["ctr"] = bce_logits(out["ctr_logit"], click)
        losses["ctcvr"] = ctcvr_loss(out["ctr_logit"], out["cvr_logit"], click, conv)
        if name == "esmm":
            pass                                  # pCVR 只作为中间量，不直接受监督
        elif name == "ips":
            losses["cvr"] = ips_loss(out["cvr_logit"], click, conv, e)
        elif name == "snips":
            losses["cvr"] = snips_loss(out["cvr_logit"], click, conv, e)
        elif name == "dr":
            if out.get("imp") is None:
                raise ValueError("dr 需要插补塔输出（imp），当前模型不提供；用 uc_escm")
            losses["cvr"] = dr_loss(
                out["cvr_logit"], out["imp"], click, conv, e,
                detach_imp=bool(loss_cfg.get("detach_imp", True)),
                self_normalized=bool(loss_cfg.get("self_normalized", False)),
                normalizer=normalizer,
            )
            losses["imp"] = imp_mse_loss(out["imp"], out["cvr_logit"], conv, click)
        elif name == "vrdr":
            if out.get("imp") is None:
                raise ValueError("vrdr 需要插补塔输出（imp），当前模型不提供；用 uc_escm")
            vr_out = vr_dr_loss(
                out["cvr_logit"],
                out["imp"],
                click,
                conv,
                e,
                gamma=float(loss_cfg.get("gamma", 1.0)),
                detach_imp=bool(loss_cfg.get("detach_imp", True)),
                self_normalized=bool(loss_cfg.get("self_normalized", False)),
                normalizer=normalizer,
                w_cap=w_cap,
                self_normalized_imp=bool(loss_cfg.get("self_normalized_imp", False)),
                return_stats=collect_stats,
            )
            if collect_stats:
                losses["cvr"], losses["imp"], imp_stats = vr_out
            else:
                losses["cvr"], losses["imp"] = vr_out
        else:
            raise ValueError(f"未知损失 {name}")

    total, detail = weighting(losses)
    orth_lambda = float(loss_cfg.get("orth_lambda", 0.0))
    if orth_lambda > 0 and "u_p" in out.get("extras", {}):
        reg = orthogonal_penalty(out["extras"]["u_p"], out["extras"]["u_c"])
        total = total + orth_lambda * reg
        detail["orth"] = reg.detach()
    if not collect_stats:
        return total, detail
    # 只读统计：四项损失标量 + 点击样本上的逆倾向权重，供逐轮落盘与阈值求解。
    # `detail` 目前只有 weighting 的 w_* 键，损失本身的量级必须在这里单独带出去。
    stats = {
        "losses": {k: float(v.detach()) for k, v in losses.items()},
        "propensity_source": propensity_source,
        "e_clicked": None,
        "w_clicked": None,
        "imp": imp_stats,
    }
    if e is not None:
        mask = click.reshape(-1) > 0
        if bool(mask.any()):
            e_clicked = e.reshape(-1)[mask].detach()
            # 原始 ẽ 与两种权重都带出去：MRDR 实际权重 (1−ẽ)/ẽ² 是主口径
            stats["e_clicked"] = e_clicked
            stats["w_clicked"] = 1.0 / e_clicked
    return total, detail, stats


# ----------------------------------------------------------------------------- 推理与评估


def _forward_with_wide(model, ids, wides: dict):
    """只把模型声明过的 wide 头传进去，旧模型（mlp_cvr/mmoe）的 forward 签名不受影响。"""
    kwargs = {}
    if "ctr" in wides:
        kwargs["wide"] = wides["ctr"]
    if "cvr" in wides:
        kwargs["wide_cvr"] = wides["cvr"]
    if "imp" in wides:
        kwargs["wide_imp"] = wides["imp"]
    return model(ids, **kwargs)


def _wide_inputs(model, encoders: dict, ids, user_ids, use_full: bool, device) -> dict:
    """按 model.wide_heads 查表；缺表时留给模型 forward 报明确错误，不静默回退 deep。"""
    out = {}
    for head in getattr(model, "wide_heads", ()):
        enc = (encoders or {}).get(head)
        if enc is not None:
            out[head] = enc.transform(ids, user_ids, use_full=use_full).to(
                device, non_blocking=True
            )
    return out


@torch.no_grad()
def predict(model, split, batch_size: int, device, max_rows: int = 0, num_workers: int = 0,
            drop_cols=(), te_encoders=None) -> dict:
    """max_rows>0 时只评估前若干行，用于真实数据的小步冒烟。"""
    if isinstance(split, dataset.SemisynthSource):
        # 严格切分：train 分片不能当评估集，否则 B5 的偏差会来自训练样本
        split.as_eval()
    model.eval()
    chunks = {"ctr": [], "cvr": [], "imp": [], "deep": [], "wide": []}
    labels = {"click": [], "conv": [], "user_ids": []}
    seen = 0
    for batch in iter_split(split, batch_size, shuffle=False, num_workers=num_workers):
        _zero_columns(batch, drop_cols)
        ids = batch["ids"].to(device, non_blocking=True)
        if te_encoders:
            wides = _wide_inputs(model, te_encoders, batch["ids"], batch["user_ids"],
                                 use_full=True, device=device)
            out = _forward_with_wide(model, ids, wides)
        else:
            out = model(ids)
        # deep/wide 是 wide 直连的诊断分量（模型放在 extras 里，无 wide 通路时为空）
        for src, dst in (("ctr_logit", "ctr"), ("cvr_logit", "cvr"), ("imp", "imp")):
            if out.get(src) is not None:
                chunks[dst].append(out[src].detach().cpu())
        for key, dst in (("deep_logit", "deep"), ("wide_logit", "wide")):
            if (out.get("extras") or {}).get(key) is not None:
                chunks[dst].append(out["extras"][key].detach().cpu())
        labels["click"].append(batch["click"].cpu())
        labels["conv"].append(batch["conv"].cpu())
        labels["user_ids"].append(batch["user_ids"].cpu())
        # 半合成 logged 臂才有 propensity：B8 的 AUC_e 与权重诊断都从这份数组重算
        if batch.get("propensity") is not None:
            labels.setdefault("propensity", []).append(batch["propensity"].cpu())
        seen += batch["click"].numel()
        if max_rows and seen >= max_rows:
            break
    res = {k: torch.cat(v) for k, v in labels.items()}
    for k, v in chunks.items():
        res[k] = torch.cat(v) if v else None
    if max_rows and len(res["click"]) > max_rows:
        for k in ("click", "conv", "user_ids", "ctr", "cvr", "imp", "deep", "wide", "propensity"):
            if res.get(k) is not None:
                res[k] = res[k][:max_rows]
    if isinstance(split, dict) and "p_star" in split:
        res["p_star"] = split["p_star"][: len(res["click"])]
    return res


QUANTILE_MAX = 1 << 24  # torch.quantile 的元素上限，超过即 "input tensor is too large"


def _quantiles(values: torch.Tensor, qs) -> list:
    """分位数（线性插值）；超过 torch.quantile 上限时改用排序实现。

    test 曝光空间 4,301 万行超过 2^24，torch.quantile 会直接报错。排序 + 线性插值
    与 torch 的口径相同（同一分位点、同一插值公式），val（211 万行）仍走原生实现，
    因此已复现的 val 读数逐位不变。用 numpy 排序是为了不额外生成 int64 索引。
    """
    if values.numel() <= QUANTILE_MAX:
        return [float(torch.quantile(values, q)) for q in qs]
    s = np.sort(values.detach().cpu().numpy())
    n = s.size
    out = []
    for q in qs:
        pos = float(q) * (n - 1)
        lo = int(math.floor(pos))
        hi = min(lo + 1, n - 1)
        frac = pos - lo
        a, b = float(s[lo]), float(s[hi])
        # 插值在 float64 里做、再回落原 dtype：与 torch 的结果一致到 float32 的 1–2 ULP
        out.append(float(np.asarray(a + (b - a) * frac, dtype=s.dtype)))
    return out


def _inv_e_stats(pred: dict, calib: dict) -> dict:
    """记录 1/e 的分布：图 5（校准前后 1/e 箱线图）的唯一直接证据，事后无法补。

    校准前后各记一遍：before 用 T=1、τ=0，after 用当前 calib。只在评估集上按样本统计，
    不放进训练循环——按 batch 求分位数每步要做多次 GPU→CPU 同步，且 batch 分位数
    不是图 5 需要的口径。
    """
    ctr = pred.get("ctr")
    if ctr is None:
        return {}
    out = {}
    for tag, t, tau in (
        ("before", 1.0, 0.0),
        ("after", float(calib.get("temperature", 1.0)), float(calib.get("tau", 0.0))),
    ):
        w = (1.0 / propensity_score(ctr, t, tau)).detach()
        out[tag] = {
            "inv_e_q": _quantiles(w, (0.5, 0.9, 0.99, 1.0)),
            "inv_e_mean": float(w.mean()),
            "n": int(w.numel()),
        }
    return out


def _wide_diagnostics(pred: dict) -> dict:
    """wide 直连的归因诊断：deep 究竟学到了残差，还是只在复述 wide。

    - corr_deep_wide 接近 1：deep 学到的与 wide 高度共线，加性先验基本没被动过；
    - |deep_logit| 分位数若始终是零附近的扰动（远小于 |wide|≈3.2），
      说明 ① 的结果只是「加性基线 + 噪声」，不能算 deep 有贡献。
    """
    deep, wide = pred.get("deep"), pred.get("wide")
    if deep is None or wide is None:
        return {}
    d = deep.double()
    w = wide.double()
    dc, wc = d - d.mean(), w - w.mean()
    denom = float(dc.norm() * wc.norm())
    ad = deep.abs()
    return {
        "corr_deep_wide": float((dc * wc).sum() / denom) if denom > 0 else 0.0,
        "deep_abs_q": _quantiles(ad, (0.5, 0.9, 0.99, 1.0)),
        "deep_abs_mean": float(ad.mean()),
        "deep_std": float(deep.std()),
        "wide_abs_mean": float(wide.abs().mean()),
        "wide_std": float(wide.std()),
    }


def _check_numeric_health(pred: dict, calib: dict = None) -> dict:
    """数值健康巡检：CVR 头坍缩与 imp 越界都不会抛异常，只能主动检查。

    回归背景：dr/vrdr 曾把 imp 当无界线性项，两万余步后漂到 −1e12、
    CVR 塔坍缩为常数（AUC 恒为 0.5），但训练全程无报错（12 号 E30）。
    这里只告警不中断，避免长跑被一个阈值误杀。
    """
    from src.models.uc_escm import IMP_MAX

    out = {}
    cvr = pred.get("cvr")
    if cvr is not None:
        std = float(cvr.std())
        out["cvr_logit_std"] = std
        if std < 1e-4:
            print(f"[warn] CVR 头输出接近常数（std={std:.2e}），可能已坍缩", flush=True)
    imp = pred.get("imp")
    if imp is not None:
        lo, hi = float(imp.min()), float(imp.max())
        out["imp_min"], out["imp_max"] = lo, hi
        if lo < 0.0 or hi > IMP_MAX + 1e-3:
            print(f"[warn] imp 越界 [{lo:.4g}, {hi:.4g}]，应在 [0, {IMP_MAX}]", flush=True)
    inv_e = _inv_e_stats(pred, calib or {})
    if inv_e:
        out["inv_e"] = inv_e
    out.update(_wide_diagnostics(pred))
    return out


def _corr_ctr_cvr(pred: dict) -> dict:
    """锚定量 corr(pCTR, pCVR)：把 C5 各 β 的偏差强度接回真实主表。

    logit 上的 Pearson 与 Spearman 各记一份：Pearson 对幅度敏感、Spearman 只看排序，
    两者一起看才能区分「两个塔学的是同一批信号」与「只是单调同向」。
    """
    if pred.get("ctr") is None or pred.get("cvr") is None:
        return {}
    c = pred["ctr"].detach().cpu().double().numpy()
    v = pred["cvr"].detach().cpu().double().numpy()
    if c.size < 2 or float(np.std(c)) == 0 or float(np.std(v)) == 0:
        return {}
    from scipy.stats import spearmanr

    return {
        "logit_pearson": float(np.corrcoef(c, v)[0, 1]),
        "logit_spearman": float(spearmanr(c, v).statistic),
        "prob_pearson": float(np.corrcoef(1.0 / (1.0 + np.exp(-c)), 1.0 / (1.0 + np.exp(-v)))[0, 1]),
        "n": int(c.size),
    }


def _resolve_eval_split(train_cfg: dict, data: dict, cfg: dict) -> str:
    """上报 split 的唯一定义处：val 只做早停与 T/τ，C5 的上报数字一律走 test。"""
    split = str(train_cfg.get("eval_split", "test")).lower()
    if split not in ("val", "test"):
        raise ValueError(f"train.eval_split 只能是 val / test，收到 {split}")
    if split not in data:
        raise ValueError(
            f"评估集 {split} 不在数据里（可用：{sorted(data)}）；"
            "C5 若要上报 test，需先用 --splits train val test 重造数据"
        )
    if str(cfg.get("data_name")) == "semisynth" and split == "val":
        raise ValueError(
            "semisynth 的 train.eval_split 必须是 test：val 已被早停与 T/τ 复用，"
            "在同一 val 上报偏差属于口径泄露"
        )
    return split


def _attach_p_star(pred: dict, cfg: dict, split: str) -> None:
    """半合成：把 d_full 的伪真值按行序挂到预测上，偏差直接对 p* 算。"""
    if str(cfg.get("data_name")) != "semisynth":
        return
    import pyarrow.parquet as pq

    p_star_path = Path(cfg["data"]["labels"]) / "d_full" / f"{split}.parquet"
    p_star = pq.read_table(p_star_path, columns=["p_star"]).column("p_star").to_numpy(
        zero_copy_only=False
    )
    n_pred = len(pred["click"])
    if len(p_star) < n_pred:
        raise ValueError(
            f"d_full/{split}.parquet 只有 {len(p_star)} 行，预测有 {n_pred} 行；"
            "标签与特征行序没对齐"
        )
    # 冒烟用 eval_max_rows 截断时预测只是前缀，按同一前缀截 p* 即可对齐
    p_star = p_star[:n_pred]
    pred["p_star"] = torch.from_numpy(p_star.astype(np.float32))


def _dump_pred(run_dir, split: str, pred: dict, half: bool = False) -> str:
    """落盘样本级预测，供后续 bootstrap 直接重采样，不重跑模型。

    默认 float32 的 logits 与 int8 标签；half=True 时 logits 存 float16（约省一半空间，
    代价是 logit 量化到 2^-11 相对精度，对 AUC 与分位诊断无实质影响）。
    p* 与 propensity 从造数产物按行序读，不重复存。
    """
    path = Path(run_dir) / "pred" / f"{split}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    dtype = np.float16 if half else np.float32
    for key in ("ctr", "cvr", "imp"):
        if pred.get(key) is not None:
            arrays[key] = pred[key].detach().cpu().numpy().astype(dtype)
    for key in ("click", "conv"):
        if pred.get(key) is not None:
            arrays[key] = pred[key].detach().cpu().numpy().astype(np.int8)
    if pred.get("propensity") is not None:
        arrays["propensity"] = pred["propensity"].detach().cpu().numpy().astype(np.float32)
    np.savez(path, **arrays)
    return str(path)


def evaluate(pred: dict, calib: dict, n_bins: int = 10) -> dict:
    click = pred["click"]
    conv = pred["conv"]
    users = pred["user_ids"]
    temperature = float(calib.get("temperature", 1.0))

    p_cvr = torch.sigmoid(pred["cvr"]).numpy() if pred["cvr"] is not None else None
    if pred["ctr"] is not None:
        p_ctr = torch.sigmoid(pred["ctr"] / temperature).numpy()
        p_ctcvr = p_ctr * p_cvr
        out = {"ctr_exposure": binary_metrics(click.numpy(), p_ctr, users.numpy(), n_bins)}
    else:
        p_ctcvr = p_cvr
        out = {}

    out["ctcvr_exposure"] = binary_metrics((click * conv).numpy(), p_ctcvr)
    clicked = (click > 0.5).numpy()
    if p_cvr is not None and clicked.any():
        out["cvr_click_space"] = binary_metrics(
            conv.numpy()[clicked], p_cvr[clicked], users.numpy()[clicked], n_bins
        )
    if p_cvr is not None and "p_star" in pred:
        # 半合成口径：全空间 pCVR 与伪真值的偏差。真实数据上拿不到这个数
        out["bias_vs_pstar"] = bias_and_mse(p_cvr, pred["p_star"].numpy())
    out["calibration"] = dict(calib)
    # 锚定量：corr(pCTR, pCVR)。真实数据与半合成各 β 都能算，用来把 C5 的偏差强度锚回主表
    corr = _corr_ctr_cvr(pred)
    if corr:
        out["corr_ctr_cvr"] = corr
    # 1/e 分布：图 5 的数据源，随 metrics.json 落盘
    inv_e = _inv_e_stats(pred, calib)
    if inv_e:
        out["inv_e"] = inv_e
    out.update(_wide_diagnostics(pred))
    return out


def _val_ctr_auc(pred: dict, calib: dict) -> float:
    """逐轮 val CTR AUC：早停与轨迹的唯一判据。

    只用 CTR AUC，不用 CVR AUC：按 uid 隔离后的新 val 仅约 40 个 CVR 正样本
    （8,244 点击 × 0.485%），SE 约 0.05，支撑不了任何模型选择。
    温度是单调变换，对 AUC 无影响，但这里仍按 evaluate 的口径统一计算。
    """
    temperature = float(calib.get("temperature", 1.0))
    p_ctr = torch.sigmoid(pred["ctr"] / temperature).numpy()
    return float(binary_metrics(pred["click"].numpy(), p_ctr)["auc"])


def _val_cvr_auc(pred: dict) -> float:
    """逐轮 val CVR AUC（点击空间）：只作记录，绝不参与早停。

    val 仅约 40 个转化正样本（SE≈0.05），用它选模型等于掷硬币；记录这条轨迹
    是为了被问「为什么用一个不优化的指标选模型」时，能出示早停点附近 CVR 没有发散。
    """
    cvr = pred.get("cvr")
    if cvr is None:
        return None
    clicked = pred["click"] > 0.5
    if not bool(clicked.any()):
        return None
    p_cvr = torch.sigmoid(cvr[clicked]).numpy()
    return float(binary_metrics(pred["conv"][clicked].numpy(), p_cvr)["auc"])


def _val_cvr_logloss(pred: dict) -> float:
    """逐轮 val CVR logloss（点击空间）：六个配置都记录，只作证据、不作判据。

    这是 mlp_cvr 的早停 monitor（它没有 CTR 通路，点击空间直接建 CVR）；对五个有
    CTR 通路的配置只逐轮留痕，用于回答「CTR 早停会不会把 CVR 砍早」——
    这条证据只有事前记了才有。
    """
    cvr = pred.get("cvr")
    if cvr is None:
        return None
    clicked = pred["click"] > 0.5
    if not bool(clicked.any()):
        return None
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        cvr[clicked].float(), pred["conv"][clicked].float()
    )
    return float(loss)


def _es_metric(pred: dict, calib: dict, monitor: str) -> float:
    """按显式声明的 monitor 取早停判据；缺通路时立即报错，不静默跳过。"""
    if monitor == "val_ctr_auc":
        if pred.get("ctr") is None:
            raise ValueError("early_stopping.monitor=val_ctr_auc 需要模型提供 CTR 头输出")
        return _val_ctr_auc(pred, calib)
    if monitor == "val_cvr_logloss":
        value = _val_cvr_logloss(pred)
        if value is None:
            raise ValueError(
                "early_stopping.monitor=val_cvr_logloss 需要 CVR 头输出且 val 有点击样本"
            )
        return value
    raise ValueError(f"未知 early_stopping.monitor {monitor}，可用：{sorted(ES_MONITORS)}")


def _es_better(value: float, best: float, mode: str) -> bool:
    """严格 argmax/argmin：只回答「选哪一轮」，不看 min_delta。"""
    if best is None:
        return True
    return value > best if mode == "max" else value < best


def _es_improved(value: float, best: float, mode: str, min_delta: float) -> bool:
    """只回答「还要不要继续跑」：增益必须超过 min_delta 才算改善 patience。"""
    if best is None:
        return True
    return value > best + min_delta if mode == "max" else value < best - min_delta


def _assert_selected_healthy(health: dict, epoch: int) -> None:
    """被选中的检查点必须训练过：deep_std > 0；无 wide 通路的模型退回看 CVR 头方差。

    epoch 0 的 deep 是零初始化、CVR 头是常数输出（σ(0)=0.5），选中它会让
    PCOC ≈ 0.5 / 0.00485 ≈ 103。这条断言把「选中未训练权重」从人眼检查变成硬失败。
    """
    deep_std = health.get("deep_std")
    if deep_std is not None:
        if not deep_std > 0:
            raise RuntimeError(
                f"早停选中 epoch {epoch} 的检查点 deep_std={deep_std}，权重未训练"
            )
        return
    cvr_std = health.get("cvr_logit_std")
    if cvr_std is not None and not cvr_std > 1e-6:
        raise RuntimeError(
            f"早停选中 epoch {epoch} 的检查点 cvr_logit_std={cvr_std}，CVR 头未训练或已坍缩"
        )


def select_ckpt_state(es_enabled: bool, best_state, model) -> dict:
    """ckpt 必须与 metrics.json 同源：早停开启时存被选中那一轮的权重。

    历史坑：ckpt 若在 `load_state_dict(best_state)` 之前落盘，存的就是末轮权重，
    而 metrics.json 报的是 best_epoch——两者不同源（批次 4 的 8 份 ckpt 即如此）。
    这里显式返回 best_state，不再依赖「保存点恰好排在恢复之后」这个隐含顺序。
    """
    if es_enabled:
        if best_state is None:
            raise RuntimeError("早停开启但没有可保存的 best_state，拒绝写出来源不明的 ckpt")
        return best_state
    return model.state_dict()


def resolve_early_stopping(es_cfg: dict) -> tuple:
    """解析早停配置；开启时 monitor 必须显式声明，不允许默认值兜底。"""
    enabled = bool(es_cfg.get("enabled", False))
    monitor = es_cfg.get("monitor")
    patience = int(es_cfg.get("patience", 2))
    min_delta = float(es_cfg.get("min_delta", 0.0))
    if enabled:
        if not monitor:
            raise ValueError(
                "early_stopping.enabled=true 时必须显式声明 early_stopping.monitor"
                f"（可选：{sorted(ES_MONITORS)}），不允许默认值兜底"
            )
        if monitor not in ES_MONITORS:
            raise ValueError(
                f"early_stopping.monitor 只支持 {sorted(ES_MONITORS)}，收到 {monitor}"
            )
    mode = ES_MONITORS.get(monitor) if enabled else None
    return enabled, monitor, mode, patience, min_delta


# ----------------------------------------------------------------------------- 主流程


def resolve_field_names(cfg: dict) -> list:
    """vocab.json 里的域顺序（与 ids 张量的第 1 维严格对应），用于 drop_fields 定位列。"""
    vocab_path = cfg["data"].get("vocab")
    if not vocab_path:
        return []
    meta = json.loads((ROOT / vocab_path).read_text(encoding="utf-8"))
    return list(meta.get("fields", []))


def resolve_drop_cols(cfg: dict) -> list:
    """把 `train.drop_fields`（field_id 列表）翻译成 ids 张量的列下标。

    消融用：把某域的 id 全置 0（PAD），等价于「该域整列缺失」，
    不改 field_dims 与 embedding 表结构，因此不会影响其它域的参数形状。
    """
    names = resolve_field_names(cfg)
    drop = [str(x) for x in (cfg["train"].get("drop_fields") or [])]
    if not drop:
        return []
    if not names:
        raise ValueError("train.drop_fields 需要 vocab.json 提供 fields，但当前数据配置没有 vocab")
    unknown = [f for f in drop if f not in names]
    if unknown:
        raise ValueError(f"drop_fields 含未知域 {unknown}，可用域：{names}")
    return [names.index(f) for f in drop]


def _zero_columns(batch: dict, cols) -> None:
    if not cols:
        return
    batch["ids"][:, list(cols), :] = 0


def resolve_te_tables(te_cfg: dict) -> dict:
    """te.tables 支持字符串（只接 CTR，批次 2/3 口径）或 {ctr/cvr/imp: 路径} 映射。"""
    tables = te_cfg.get("tables")
    if not tables:
        return {}
    if isinstance(tables, str):
        return {"ctr": tables}
    if not isinstance(tables, dict):
        raise ValueError("te.tables 只能是字符串或 {ctr/cvr/imp: 路径} 映射")
    unknown = set(tables) - set(("ctr", "cvr", "imp"))
    if unknown:
        raise ValueError(f"te.tables 含未知头 {sorted(unknown)}，可用：ctr / cvr / imp")
    return {str(k): str(v) for k, v in tables.items()}


def check_te_encoders(encoders: dict, model_name: str, backbone: str) -> None:
    """建表口径自检：三头必须同域同维；wide_only 必须把头都备齐。"""
    if not encoders:
        return
    base = encoders.get("ctr")
    if base is None:
        raise ValueError("te.tables 必须包含 ctr 头")
    for head, enc in encoders.items():
        if enc.fields != base.fields or enc.n_fields != base.n_fields:
            raise ValueError(
                f"te.tables[{head}] 的域 {enc.fields} 与 ctr 的 {base.fields} 不一致"
            )
    if backbone != "wide_only":
        return
    needed = {"uc_escm": ("ctr", "cvr", "imp"), "esmm": ("ctr", "cvr")}.get(model_name, ())
    missing = [h for h in needed if h not in encoders]
    if missing:
        raise ValueError(
            f"backbone=wide_only 的 {model_name} 需要 {list(missing)} 头的目标编码表，"
            f"当前只有 {sorted(encoders)}"
        )


@torch.no_grad()
def _log_wide_wiring(model, batch: dict, encoders: dict, device) -> dict:
    """接线证据：w 初值与 deep/wide 的幅度。

    零初始化一旦被后续代码覆盖（加载预训练、重置参数），epoch 0 的 AUC 会异常但不报错，
    所以训练前必须把这两个量打印出来写进 E 记录。
    wide_only 下 deep 不再有参考输出（无 wide 输入会直接报错），按契约记为 0。
    """
    ids = batch["ids"].to(device)
    wides = _wide_inputs(model, encoders, batch["ids"], batch["user_ids"],
                         use_full=False, device=device)
    was_training = model.training
    model.eval()
    total = _forward_with_wide(model, ids, wides)["ctr_logit"]
    backbone = getattr(model, "backbone", "deep_wide")
    if backbone == "wide_only":
        deep_abs_mean = deep_abs_max = 0.0
        wide_abs_mean = float(total.abs().mean())
    else:
        deep = model(ids)["ctr_logit"]
        deep_abs_mean = float(deep.abs().mean())
        deep_abs_max = float(deep.abs().max())
        wide_abs_mean = float((total - deep).abs().mean())
    model.train(was_training)
    w_by_head = {
        head: [float(v) for v in model.wide_weights(head).detach().cpu()]
        for head in getattr(model, "wide_heads", ())
        if model.wide_weights(head) is not None
    }
    info = {
        "backbone": backbone,
        "wide_mode": getattr(model, "wide_mode", None),
        "w_init": w_by_head,
        "deep_abs_mean": deep_abs_mean,
        "deep_abs_max": deep_abs_max,
        "wide_abs_mean": wide_abs_mean,
    }
    print(f"[wiring] backbone={backbone} mode={info['wide_mode']} w={w_by_head} | "
          f"|deep_logit| mean {deep_abs_mean:.3e} max {deep_abs_max:.3e} | "
          f"|wide| mean {wide_abs_mean:.3e}", flush=True)
    return info


def run(cfg: dict, predict_only: bool = False) -> dict:
    # P8 的通用解：启动第一秒校验「配置键 → 代码读取点」，孤儿键当场失败并回显生效值
    audit_config(cfg)
    train_cfg = cfg["train"]
    seed = int(train_cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device(train_cfg.get("device", "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        print("[warn] 未检测到 CUDA，回退到 CPU", flush=True)
        device = torch.device("cpu")
    # 实际生效的设备必须可见，避免"以为在 GPU 上、实际在 CPU"的静默偏差
    if device.type == "cuda":
        print(f"[device] cuda:{torch.cuda.current_device()} "
              f"{torch.cuda.get_device_name(device)}", flush=True)
    else:
        print(f"[device] {device}", flush=True)

    data = load_data(cfg)
    # B7 倾向来源：默认 estimated 保持既有行为；logged 用半合成落盘的真实 π_β
    propensity_source = str((cfg.get("data") or {}).get("propensity_source", "estimated")).lower()
    if propensity_source not in PROPENSITY_SOURCES:
        raise ValueError(
            f"data.propensity_source 只能是 {PROPENSITY_SOURCES}，收到 {propensity_source}"
        )
    print(f"[propensity] source={propensity_source}", flush=True)
    field_dims = resolve_field_dims(cfg)
    drop_cols = resolve_drop_cols(cfg)
    if drop_cols:
        print(f"[ablation] drop_fields={cfg['train']['drop_fields']} → 列下标 {drop_cols}",
              flush=True)
    te_cfg = cfg.get("te") or {}
    te_encoders = {}
    n_wide = 0
    backbone = str(cfg["model"].get("backbone", "deep_wide"))
    if te_cfg.get("enabled"):
        tables = resolve_te_tables(te_cfg)
        if "ctr" not in tables:
            raise ValueError("te.enabled=true 时 te.tables 必须包含 ctr 头")
        te_encoders = {head: TargetEncoder.load(ROOT / p) for head, p in tables.items()}
        check_te_encoders(te_encoders, cfg["model_name"], backbone)
        # 塔宽等配置不变，只多一路 wide 输入；写回 config 供 serve 重建模型
        n_wide = int(te_encoders["ctr"].n_fields)
        cfg["model"]["n_wide"] = n_wide
    elif backbone == "wide_only":
        raise ValueError("backbone=wide_only 需要 te.enabled=true 并提供目标编码表")
    model = build_model(cfg["model_name"], cfg["model"], field_dims, n_wide=n_wide).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] {cfg['model_name']} backbone={getattr(model, 'backbone', backbone)} "
          f"参数量 {n_params:,} | field_dims {field_dims}", flush=True)
    if te_encoders:
        for head, enc in te_encoders.items():
            print(f"[te:{head}] {enc.n_fields} 域 {enc.fields} alpha={enc.alpha} "
                  f"prior={enc.prior:.6g} label={enc.label_col} filter={enc.sample_filter} "
                  f"表={resolve_te_tables(te_cfg)[head]}", flush=True)

    loss_cfg = cfg["loss"]
    # MRDR 权重截断阈值（ESS 反解结果）；None 表示不截断
    mrdr_cap = loss_cfg.get("mrdr_cap")
    mrdr_cap = None if mrdr_cap in (None, "", 0) else float(mrdr_cap)
    # SNIPS 的归一化因子必须在整个训练过程中共享，逐 batch 重估会让 Z 抖到跨数量级
    normalizer = SelfNormalizer() if loss_cfg.get("self_normalized") else None
    weighting = build_weighting(
        loss_cfg.get("weighting", "uncertainty"),
        task_names_for(loss_cfg["name"]),
        loss_cfg.get("weights"),
    ).to(device)

    calib = {"temperature": 1.0, "tau": 0.0, "alpha": float(loss_cfg.get("alpha", 0.0))}
    cal_cfg = cfg.get("calibration", {})
    alphas = tuple(cal_cfg.get("alphas", [0.001, 0.005, 0.01, 0.05]))
    var_weight = float(cal_cfg.get("var_weight", 0.5))

    # 早停默认关闭，批次 4 的配置显式开启，避免改变既有一切 run 的复现口径。
    # monitor 必须显式声明：有 CTR 通路的五个配置用 val_ctr_auc，mlp_cvr 用 val_cvr_logloss。
    es_cfg = cfg.get("early_stopping") or {}
    es_enabled, es_monitor, es_mode, es_patience, es_min_delta = resolve_early_stopping(es_cfg)
    best_value, best_state, best_calib, best_epoch, best_stale = None, None, None, 0, 0
    # 被选中那一轮的 CVR 侧读数：monitor 是 CTR AUC 时也能在 metrics.json 里看到
    best_ctr_auc, best_cvr_logloss = None, None

    params = list(model.parameters()) + list(weighting.parameters())
    opt = torch.optim.Adam(params, lr=float(train_cfg["lr"]))
    batch_size = int(train_cfg["batch_size"])
    num_workers = int(train_cfg.get("num_workers", 0))
    generator = torch.Generator().manual_seed(seed)
    # 真实数据上全量一个 epoch 需数小时；max_steps > 0 时只跑固定步数做冒烟
    max_steps = int(train_cfg.get("max_steps", 0))
    eval_max_rows = int(train_cfg.get("eval_max_rows", 0))
    max_grad_norm = float(train_cfg.get("max_grad_norm", 5.0))

    # 运行目录提前建好：每轮落 state.json，便于外部随时查进度
    exp = cfg.get("exp") or {}
    # 目录名带 loss：同一模型有多种损失（如 uc_escm 的 ips/dr/vrdr）时不能共用 seed 目录
    run_dir = (
        Path(train_cfg["run_dir"]) / str(exp.get("name", "run"))
        / f"{cfg['model_name']}_{cfg['loss_name']}" / f"seed{seed}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    if predict_only:
        # 纯前向补 dump：主表已跑的种子不重训，只回放 ckpt 取样本级预测与锚定量
        split = _resolve_eval_split(train_cfg, data, cfg)
        ckpt_path = Path(train_cfg["ckpt_dir"]) / f"{cfg['model_name']}_{cfg['loss_name']}_seed{seed}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"predict-only 找不到 ckpt：{ckpt_path}")
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        pred = predict(model, data[split], batch_size, device, max_rows=eval_max_rows,
                       num_workers=num_workers, drop_cols=drop_cols, te_encoders=te_encoders)
        _attach_p_star(pred, cfg, split)
        pred_path = _dump_pred(run_dir, split, pred, half=bool(train_cfg.get("dump_fp16", False)))
        diag = {"eval_split": split, "pred_path": pred_path, "n": int(len(pred["click"]))}
        corr = _corr_ctr_cvr(pred)
        if corr:
            diag["corr_ctr_cvr"] = corr
        (Path(run_dir) / "pred").mkdir(parents=True, exist_ok=True)
        (Path(run_dir) / "pred" / f"{split}_diag.json").write_text(
            json.dumps(diag, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[predict-only] {ckpt_path.name} → {pred_path} | corr_ctr_cvr={corr}", flush=True)
        return diag

    def _write_state(payload: dict) -> None:
        text = json.dumps(payload, ensure_ascii=False, default=float)
        (run_dir / "state.json").write_text(text, encoding="utf-8")
        # 追加一份历史：覆盖写会把前几轮的诊断丢掉（12 号 E38 的教训）
        with (run_dir / "state_history.jsonl").open("a", encoding="utf-8") as f:
            f.write(text + "\n")

    if te_encoders:
        probe = next(iter(iter_split(data["train"], batch_size, shuffle=False)))
        _log_wide_wiring(model, probe, te_encoders, device)

    if es_enabled:
        # 候选集必须包含训练前的初始状态：全程都劣于基线时，早停要能选回 deep≡0 的加性主干，
        # 否则只会在若干劣化轮次里挑一个最好的，退不回 wide-only。
        init_pred = predict(model, data["val"], batch_size, device, max_rows=eval_max_rows,
                            num_workers=num_workers, drop_cols=drop_cols,
                            te_encoders=te_encoders)
        init_ctr_auc = _val_ctr_auc(init_pred, calib) if init_pred["ctr"] is not None else None
        init_cvr_auc = _val_cvr_auc(init_pred)
        init_value = _es_metric(init_pred, calib, es_monitor)
        init_cvr_logloss = _val_cvr_logloss(init_pred)
        # 校准与这组初始权重配套拟合：若 epoch 0 最终胜出，metrics 不能套用末轮的 T/α
        init_calib = dict(calib)
        if cal_cfg.get("enabled", True) and init_pred["ctr"] is not None:
            temperature = fit_temperature(init_pred["ctr"], init_pred["click"])
            chosen = select_alpha(init_pred["ctr"], init_pred["click"], alphas,
                                  temperature, var_weight)
            init_calib = {
                "temperature": temperature,
                "tau": chosen["tau"],
                "alpha": chosen["alpha"],
                "alpha_candidates": chosen.get("candidates", []),
            }
        # C1 修复：拟合出的 τ 必须回写给训练用的 calib。历史上这里没赋值，第 1 轮仍按
        # τ=0 训练，MRDR 权重因此从 (1−τ)/τ² 的上界里漏出去（实测 ẽ_min=4.9e-5、
        # w_max=4.17e8、ESS≈2），C1 宣称的「按分位数自适应截断」在该轮等于没生效。
        calib = init_calib
        # epoch 0 只作接线对齐诊断，不进候选集（ES_MIN_EPOCH=1，见文件头注释）
        best_value, best_epoch, patience_value = None, None, None
        best_ctr_auc, best_cvr_logloss = None, None
        _write_state({
            "epoch": 0,
            "epochs": int(train_cfg["epochs"]),
            "candidate": "diagnostic",
            "in_candidate_set": False,
            "monitor": es_monitor,
            "mode": es_mode,
            "best_value": init_value,
            "best_epoch": 0,
            "val_ctr_auc": init_ctr_auc,
            # CVR 只记录，不参与候选选择
            "val_cvr_auc": init_cvr_auc,
            "val_cvr_logloss": init_cvr_logloss,
            "calib": init_calib,
            "health": _check_numeric_health(init_pred, init_calib),
            "w": [float(v) for v in model.wide_weights().detach().cpu()]
            if hasattr(model, "wide_weights") and model.wide_weights() is not None else None,
            "w_heads": {
                head: [float(v) for v in model.wide_weights(head).detach().cpu()]
                for head in getattr(model, "wide_heads", ())
                if model.wide_weights(head) is not None
            } or None,
            "wide_mode": getattr(model, "wide_mode", None),
            "backbone": getattr(model, "backbone", None),
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        print(f"[early-stop] epoch 0（训练前）monitor={es_monitor} {init_value:.6f}"
              f" | val CTR AUC {init_ctr_auc} | val CVR AUC {init_cvr_auc}"
              f" | val CVR logloss {init_cvr_logloss}，仅作接线诊断，不进候选集",
              flush=True)

    train_diag = []
    for epoch in range(int(train_cfg["epochs"])):
        model.train()
        agg, steps, seen = {}, 0, 0
        loss_agg, e_chunks, imp_chunks = {}, [], []
        gnorm_max, gnorm_sum = 0.0, 0.0
        started = time.time()
        for batch in iter_split(data["train"], batch_size, shuffle=True, generator=generator,
                                num_workers=num_workers, epoch=epoch):
            wides = _wide_inputs(model, te_encoders, batch["ids"], batch["user_ids"],
                                 use_full=False, device=device) if te_encoders else {}
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            _zero_columns(batch, drop_cols)
            out = _forward_with_wide(model, batch["ids"], wides) if wides else model(batch["ids"])
            total, detail, stats = compute_loss(
                out, batch, loss_cfg, calib, weighting, normalizer,
                propensity_source=propensity_source, collect_stats=True,
            )
            opt.zero_grad()
            total.backward()
            # 兜底：imp/1e 加权项曾有数值漂移，裁剪防止单步爆炸
            # clip_grad_norm_ 返回裁剪前的总范数，正好用来记录梯度峰值（发散 vs 接线错误形状不同）
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, max_grad_norm))
            gnorm_max = max(gnorm_max, gnorm)
            gnorm_sum += gnorm
            opt.step()
            for k, v in detail.items():
                agg[k] = agg.get(k, 0.0) + float(v)
            for k, v in stats["losses"].items():
                loss_agg[k] = loss_agg.get(k, 0.0) + v
            if stats.get("e_clicked") is not None:
                e_chunks.append(stats["e_clicked"])
            if stats.get("imp"):
                imp_chunks.append(stats["imp"])
            steps += 1
            seen += batch["click"].numel()
            if max_steps and steps >= max_steps:
                break
        elapsed = max(time.time() - started, 1e-9)
        # 逐轮损失标量（batch 均值再按步平均；分母同形，仅作量级对照）与点击样本权重统计
        train_loss = {k: v / max(steps, 1) for k, v in loss_agg.items()}
        loss_total = sum(train_loss.values())
        imp_share = (train_loss["imp"] / loss_total
                     if "imp" in train_loss and loss_total > 0 else None)
        # 两种权重口径同时落盘：1/ẽ 作对照，MRDR 实际权重 (1−ẽ)/ẽ² 为阈值求解主口径
        prop_stats = mrdr_stats = e_stat = None
        if e_chunks:
            e_all = torch.cat(e_chunks)
            prop_stats = prop_weight_stats(1.0 / e_all, kind="inv_e", applied_cap=mrdr_cap)
            mrdr_stats = prop_weight_stats(rdr_weight(e_all), kind="mrdr", applied_cap=mrdr_cap)
            # 阈值是按经验分布反解的，不是拍的：每轮都重解一次，看 cap 随训练漂移多少
            mrdr_stats["solved"] = solve_cap_for_ess(rdr_weight(e_all))
            e_stat = e_quantiles(e_all)
        # 自归一化后 imp 项的尺度（gamma 的定标依据）：batch 均值再按步平均
        imp_norm = (sum(c["imp_norm"] for c in imp_chunks) / len(imp_chunks)
                    if imp_chunks else None)
        imp_raw = (sum(c["imp_raw"] for c in imp_chunks) / len(imp_chunks)
                   if imp_chunks else None)
        # cap 触发计数：必须是可验证事实（全 0 才能写「兜底未触发」），落进 state 与 metrics
        mrdr_cap_hits = sum(c["w_cap_hits"] for c in imp_chunks) if imp_chunks else 0
        mrdr_cap_frac = (mrdr_cap_hits / (e_stat["n_click"] if e_stat else 1)
                         if imp_chunks else None)
        train_diag.append({
            "epoch": epoch + 1,
            "steps": steps,
            "train_loss": train_loss,
            "loss_total": loss_total,
            "imp_share": imp_share,
            "imp_norm": imp_norm,
            "imp_raw": imp_raw,
            "mrdr_cap": mrdr_cap,
            "mrdr_cap_hits": mrdr_cap_hits,
            "mrdr_cap_frac": mrdr_cap_frac,
            "grad_norm": {"max": gnorm_max, "mean": gnorm_sum / max(steps, 1)},
            "prop_weight": prop_stats,
            "mrdr_weight": mrdr_stats,
            "e_clicked": e_stat,
            "propensity_source": propensity_source,
        })
        msg = " | ".join(f"{k} {v / max(steps, 1):.4f}" for k, v in agg.items())
        msg += f" | grad_norm max {gnorm_max:.3f} mean {gnorm_sum / max(steps, 1):.3f}"
        msg += " | loss " + " ".join(f"{k} {v:.4f}" for k, v in train_loss.items())
        msg += " | imp_share " + ("n/a" if imp_share is None else f"{imp_share:.4f}")
        if mrdr_stats and "p50" in mrdr_stats:
            msg += (f" | w_mrdr p50 {mrdr_stats['p50']:.3g} p99 {mrdr_stats['p99']:.3g}"
                    f" max {mrdr_stats['max']:.3g}")
        if imp_norm is not None:
            msg += f" | imp_norm {imp_norm:.4g} (raw {imp_raw:.4g}) cap_hits {mrdr_cap_hits}"

        # 校准参数每轮在验证集上后验拟合，不进训练图
        cal_sec = 0.0
        val_auc = None
        if cal_cfg.get("enabled", True) or es_enabled:
            t_cal = time.time()
            val_pred = predict(model, data["val"], batch_size, device, max_rows=eval_max_rows, num_workers=num_workers, drop_cols=drop_cols, te_encoders=te_encoders)
            if cal_cfg.get("enabled", True) and val_pred["ctr"] is not None:
                temperature = fit_temperature(val_pred["ctr"], val_pred["click"])
                chosen = select_alpha(val_pred["ctr"], val_pred["click"], alphas, temperature, var_weight)
                calib = {
                    "temperature": temperature,
                    "tau": chosen["tau"],
                    "alpha": chosen["alpha"],
                    # REC-2：每个候选 α 的 ECE / rel_var / score，图 8 的唯一数据源
                    "alpha_candidates": chosen.get("candidates", []),
                }
            if val_pred["ctr"] is not None:
                val_auc = _val_ctr_auc(val_pred, calib)
            val_cvr_auc = _val_cvr_auc(val_pred)
            val_cvr_logloss = _val_cvr_logloss(val_pred)
            cal_sec = time.time() - t_cal
            auc_msg = "n/a" if val_auc is None else f"{val_auc:.6f}"
            cvr_msg = "n/a" if val_cvr_auc is None else f"{val_cvr_auc:.6f}"
            cvr_loss_msg = "n/a" if val_cvr_logloss is None else f"{val_cvr_logloss:.6f}"
            print(f"[epoch {epoch + 1}] {msg} | steps {steps} rows {seen} "
                  f"{seen / elapsed:.0f} 行/秒 | 训练 {elapsed:.1f}s 校准 {cal_sec:.1f}s | "
                  f"T={calib['temperature']:.3f} tau={calib['tau']:.4f} | "
                  f"val CTR AUC {auc_msg} | val CVR AUC {cvr_msg} | "
                  f"val CVR logloss {cvr_loss_msg}", flush=True)
            # 数值健康巡检：CVR 头坍缩与 imp 越界都不会报错，只能主动盯
            health = _check_numeric_health(val_pred, calib)
            if normalizer is not None:
                health["snips_z"] = normalizer.value
            _write_state({
                "epoch": epoch + 1,
                "epochs": int(train_cfg["epochs"]),
                "steps": steps,
                "rows": seen,
                "rows_per_sec": seen / elapsed,
                "train_sec": elapsed,
                "calib_sec": cal_sec,
                "device": str(device),
                "grad_norm": {"max": gnorm_max, "mean": gnorm_sum / max(steps, 1)},
                # 插桩：四项损失标量、imp 占比、点击样本逆倾向权重与 ESS（未截断口径）
                "train_loss": train_loss,
                "imp_share": imp_share,
                "imp_norm": imp_norm,
                "imp_raw": imp_raw,
                "mrdr_cap": mrdr_cap,
                "mrdr_cap_hits": mrdr_cap_hits,
                "mrdr_cap_frac": mrdr_cap_frac,
                "prop_weight": prop_stats,
                "mrdr_weight": mrdr_stats,
                "e_clicked": e_stat,
                "calib": calib,
                "health": health,
                # 早停判据与逐轮轨迹；CVR 只记录，不参与选择（正样本太少）
                "val_ctr_auc": val_auc,
                "val_cvr_auc": val_cvr_auc,
                "val_cvr_logloss": val_cvr_logloss,
                # wide 直连的域权重轨迹（无 wide 通路时为 None；softmax 模式下为 softmax(θ)）
                # w 保留 CTR 单头口径（图 5 与历史 state 的读法不变），三头另记 w_heads
                "w": [float(v) for v in model.wide_weights().detach().cpu()]
                if hasattr(model, "wide_weights") and model.wide_weights() is not None else None,
                "w_heads": {
                    head: [float(v) for v in model.wide_weights(head).detach().cpu()]
                    for head in getattr(model, "wide_heads", ())
                    if model.wide_weights(head) is not None
                } or None,
                "wide_mode": getattr(model, "wide_mode", None),
                "backbone": getattr(model, "backbone", None),
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
            if es_enabled:
                current = _es_metric(val_pred, calib, es_monitor)
                # 选点与续跑分开：选点用严格 argmax/argmin（不看 min_delta），
                # min_delta 只决定 patience 何时累计。
                if epoch + 1 >= ES_MIN_EPOCH and _es_better(current, best_value, es_mode):
                    _assert_selected_healthy(health, epoch + 1)
                    best_value = current
                    best_ctr_auc, best_cvr_logloss = val_auc, val_cvr_logloss
                    best_state = copy.deepcopy(model.state_dict())
                    best_calib = copy.deepcopy(calib)
                    best_epoch = epoch + 1
                if _es_improved(current, patience_value, es_mode, es_min_delta):
                    patience_value = current
                    best_stale = 0
                else:
                    best_stale += 1
                print(f"[early-stop] monitor={es_monitor} ({es_mode}) "
                      f"current {current:.6f} | best {best_value:.6f} @ epoch {best_epoch} | "
                      f"连续未改善 {best_stale}/{es_patience}", flush=True)
                if best_stale >= es_patience:
                    print(f"[early-stop] 触发：连续 {best_stale} 轮未改善，"
                          f"恢复 epoch {best_epoch} 权重", flush=True)
                    break
        if max_steps and steps >= max_steps:
            print(f"[smoke] 达到 max_steps={max_steps}，提前结束训练", flush=True)
            break

    if es_enabled:
        if best_epoch is None or best_epoch < ES_MIN_EPOCH:
            raise RuntimeError(
                f"早停未选出任何训练后的检查点（best_epoch={best_epoch}），"
                f"ES_MIN_EPOCH={ES_MIN_EPOCH}；请检查 epochs 与 monitor 配置"
            )
        if best_state is not None:
            model.load_state_dict(best_state)
        if best_calib is not None:
            calib = best_calib
        print(f"[early-stop] 训练结束，恢复 epoch {best_epoch} 权重"
              f"（{es_monitor} {best_value:.6f}）", flush=True)

    eval_split = _resolve_eval_split(train_cfg, data, cfg)
    t_eval = time.time()
    eval_pred = predict(model, data[eval_split], batch_size, device, max_rows=eval_max_rows, num_workers=num_workers, drop_cols=drop_cols, te_encoders=te_encoders)
    _attach_p_star(eval_pred, cfg, eval_split)
    t_metrics = time.time()
    metrics = evaluate(eval_pred, calib)
    pred_path = _dump_pred(run_dir, eval_split, eval_pred, half=bool(train_cfg.get("dump_fp16", False)))
    print(f"[eval] {eval_split} 推理 {t_metrics - t_eval:.1f}s，指标计算 {time.time() - t_metrics:.1f}s，"
          f"预测落盘 {pred_path}", flush=True)

    # 逐轮训练诊断随 metrics 落盘：损失量级、imp 占比、点击样本 1/ẽ 分布与 ESS(c)
    payload = {"metrics": metrics, "config": cfg, "train_diag": train_diag,
               "eval_split": eval_split, "pred_path": pred_path}
    if es_enabled:
        # 审计用：最终 ckpt / 指标来自哪一轮，别让论文读者以为永远是末轮
        payload["early_stop"] = {
            "monitor": es_monitor,
            "mode": es_mode,
            "best_epoch": best_epoch,
            "best_value": best_value,
            # 被选中那一轮的 CVR 侧读数：monitor 是 CTR AUC 时也随 metrics 落盘
            "best_val_ctr_auc": best_ctr_auc,
            "best_val_cvr_logloss": best_cvr_logloss,
            "patience": es_patience,
            "min_delta": es_min_delta,
            "min_epoch": ES_MIN_EPOCH,
        }
    (run_dir / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    ckpt_dir = Path(train_cfg["ckpt_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{cfg['model_name']}_{cfg['loss_name']}_seed{seed}.pt"
    # 与 metrics.json 的 best_epoch 同源：早停开启时存最佳轮的权重，不是末轮权重
    torch.save(select_ckpt_state(es_enabled, best_state, model), ckpt_path)

    print(json.dumps(metrics, ensure_ascii=False, indent=2, default=float))
    print(f"结果已写入 {run_dir / 'metrics.json'}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="CVR 纠偏实验入口")
    parser.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    parser.add_argument("--predict-only", action="store_true",
                        help="只回放 ckpt 落盘样本级预测与 corr(pCTR,pCVR)，不训练")
    parser.add_argument("overrides", nargs="*", help="形如 data=aliccp train.seed=0 的覆盖项")
    args = parser.parse_args()
    run(load_config(args.config, args.overrides), predict_only=args.predict_only)


if __name__ == "__main__":
    main()
