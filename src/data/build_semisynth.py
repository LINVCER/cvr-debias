"""半合成偏差基准构造（C5，02 §4.2 / 14 号 C5）。

目标：造一个转化标签全部已知、但点击按可控策略选择性暴露的数据集，
从而能直接算出每个模型的真实偏差，而不是只看 AUC 排序。

四步（02 §4.2）：
1. 在 Ali-CCP 点击样本上训教师 CVR 模型 f*，对全部曝光输出 p*(x) 作为伪真值，
   采样得到全标签数据集 D_full。注意 p* 是**点击条件**转化率，所以 D_full 的 z 是
   「若这条曝光被点击，是否会转化」的潜在指示；观测转化只有 conversion = z·o，
   曝光空间转化率 = 点击率 × 点击空间 CVR（约 4% × 0.57% ≈ 0.023%）；
2. 日志策略 π_β(x) = Sigmoid(β·g(x) + b)，β = 0 为完全随机暴露（MCAR），
   β 越大 SSB 越强；b 二分求根，把整体点击率钉在 4%（官方近似，08 §4 实测 3.8871%）；
   g(x) = ρ·logit(p*(x)) + sqrt(1-ρ²)·ξ(x)，ρ=0.7，ξ 取真实 pCTR 模型的 logit（14 号 B1）；
3. 按 π_β 采样观测指示 o，仅 o = 1 时暴露 z，得到有偏训练集；
4. 评估时回到 D_full，直接算 Bias = E[ẑ - p*] 与 MSE。

硬校验（14 号 B3）：P90(p*)/P10(p*) ≥ 5，不满足直接抛 AssertionError，不降级成警告。

第 5 步（14 号 B5）不在造数流程内：等各方法在 β 标签上训练完成后，
用 `--stage selfcheck` 读 `runs_root/beta_<β>/<method>/seed<k>`，验证 β=0 时
纠偏方法与朴素 CVR 的偏差差在容差内（不过则 exit(1)），结果写 `b5_selfcheck.json`。

目录约定：
- 中间产物（逐 split 的 p* / ctr_logit / g 缓存）落 `work/semisynth/<run>/scores/`；
- 最终生成物（D_full + 每个 β 的标签）落 `outputs/semisynth/<run>/`。

特征复用主集：每个 split 的 `row_id` 是该 split 内按文件排序、行序号的 0-based 下标；
标签文件只写 `row_id, click, conversion, propensity`，训练时按 row_id 回 L2 取特征。

可复现：p* 来自确定性推理；z 与每个 β 的 o 都用固定种子的 numpy PCG64 一次生成，
不依赖 batch_size；同一配置两次运行的文件字节一致（自测断言）。

新增依赖：无（numpy / pyarrow / torch / pyyaml 均为现有依赖）。
"""

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch

from src.data.dataset import SplitSource, aliccp_paths, iter_batches
from src.evaluation.metrics import bias_and_mse
from src.models.base import build_model

# 14 号 B1：ρ 固定 0.7，不作为可调超参暴露
RHO = 0.7
# 14 号 B3：p* 分位比硬门槛
MIN_P_QUANTILE_RATIO = 5.0
# 02 §4.2 的 β 网格
DEFAULT_BETAS = (0.0, 0.5, 1.0, 2.0, 4.0)
# 14 号 B4：基准种子固定 0，训练种子留 0–2 给下游
BENCHMARK_SEED = 0
TRAINING_SEEDS = (0, 1, 2)
# 14 号：b 的二分次数从 60 降到 40
BISECTION_STEPS = 40
# b 的二分区间（logit 尺度）。β=4 时 β·g 约 -32，必须允许 b > 20 才能钉住 4%
BISECTION_BOUNDS = (-100.0, 100.0)

# 14 号 B5：β=0 时纠偏方法与朴素 CVR 的偏差差上限（CVR 绝对量纲）。
# 来历说明（引用前必读）：
# - 这是**启动容差**，不是实测结论。14 号 B5 只写「偏差应接近朴素 CVR」，
#   没有给数值阈值；1e-3 是我们按伪真值均值量级（约 0.5%）取的 20% 相对差，
#   属于先验设定，不能当作「已证明各方法在 β=0 无差异」的既有事实引用；
# - 首个真实批次跑完后，按 b5_selfcheck.json 里记录的实测 gap 收紧或放宽，
#   并把新阈值与依据写回 10 号 J2，再作为论文口径使用。
BETA0_BIAS_TOL = 1e-3
# B5 的参照系与必须参与比较的三个纠偏方法（与批次 4 的 run 目录名一致）
BASELINE_METHOD = "mlp_cvr_bce"
DEBIAS_METHODS = ("uc_escm_ips", "uc_escm_dr", "uc_escm_vrdr")
# wide 头 → forward 关键字（与 base.apply_wide 的上游接线一致）
WIDE_KWARGS = {"ctr": "wide", "cvr": "wide_cvr", "imp": "wide_imp"}
# B7 倾向来源两臂：真实 π_β（logged）vs 估计倾向（estimated，默认 = 现有行为）
PROPENSITY_SOURCES = ("estimated", "logged")
DEFAULT_PROPENSITY_SOURCE = "estimated"
# 采样流编号：真值 z 与观测 o 必须分流（见 _rng 的撞种子说明）
Z_STREAM = 0
O_STREAM = 1
# B8：g 上噪声实现的采样流（与 z / o 分流，避免同种子撞流改变已有 β 阶梯）
NOISE_STREAM = 2
# source → 臂名；臂名同时是 run 目录的一级（runs_root/beta_<β>/<arm>/<method>/seed<k>）
B7_ARMS = {"logged": "pi_true", "estimated": "pi_est"}

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "data" / "semisynth.yaml"


def logging_policy(score: torch.Tensor, beta: float, b: float) -> torch.Tensor:
    """π_β(x) = Sigmoid(β · g(x) + b)，score 为 g(x)。"""
    return torch.sigmoid(beta * score + b)


def solve_bias_for_target_ctr(score: torch.Tensor, beta: float, target: float = 0.04) -> float:
    """二分求 b，使整体点击率落在 target（默认 4%）。

    区间必须覆盖 β=4：g 的量级约 -8，β·g ≈ -32，钉 4% 需要 b ≈ 21–25。
    原 ±20 在 β=4 贴边（实测只能到 3.195%），故放宽到 ±100。
    """
    lo, hi = BISECTION_BOUNDS
    for _ in range(BISECTION_STEPS):
        mid = (lo + hi) / 2
        ctr = float(logging_policy(score, beta, mid).mean())
        if ctr > target:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def composite_score(cvr_logit, ctr_logit, rho: float = RHO):
    """B1 的 g(x)：p* 的 logit 与真实 pCTR logit 的线性混合。

    两者量纲都是 logit，按文档口径直接线性组合，不做额外标准化；
    实际相关系数写进 metadata，作为 rho 口径的解释性诊断。
    """
    return rho * cvr_logit + math.sqrt(1.0 - rho * rho) * ctr_logit


def p_star_quantile_stats(p_star: np.ndarray) -> dict:
    """P10 / P50 / P90 与 B3 的分位比；P10=0 时比值记为 inf。"""
    p10, p50, p90 = (float(v) for v in np.percentile(p_star, [10, 50, 90]))
    ratio = float("inf") if p10 <= 0 else p90 / p10
    return {"p10": p10, "p50": p50, "p90": p90, "ratio": ratio}


def assert_p_star_dispersion(stats: dict, min_ratio: float = MIN_P_QUANTILE_RATIO) -> None:
    """14 号 B3 硬校验：不满足直接失败，方便在造数阶段就发现教师塌缩。"""
    if not stats["ratio"] >= min_ratio:
        raise AssertionError(
            f"p* 分位比 P90/P10={stats['ratio']:.3f} < {min_ratio}："
            f"P10={stats['p10']:.6g} P50={stats['p50']:.6g} P90={stats['p90']:.6g}。"
            "教师输出过于集中，β 扫描无法构造有效 SSB；请先修教师模型。"
        )


def _load_defaults(path: Path) -> dict:
    """读 yaml 默认值；文件不存在时返回空字典，保持纯 CLI 可用。"""
    if not path.exists():
        return {}
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _state_n_wide(state: dict, model_cfg: dict) -> int:
    n_wide = int(model_cfg.get("n_wide", 0) or 0)
    if not n_wide:
        for key in ("w", "theta"):
            if key in state:
                n_wide = int(state[key].numel())
                break
    return n_wide


def _resolve_ckpt(run_dir: Path, cfg: dict) -> Path:
    """run 目录 → 权重文件，三级约定：

    1. `cfg.train.ckpt`：显式文件路径（最优先）；
    2. `cfg.train.ckpt_dir/<model>_<loss>_seed<k>.pt`：批次 4 的布局（权重在
       `artifacts/models/<批次>/<model>_<loss>/seed<k>/`，与 run 目录分离）；
    3. `run_dir/<model>_<loss>_seed<k>.pt`：权重与 metrics.json 放一起的早期布局。
    """
    name = f"{cfg['model_name']}_{cfg['loss_name']}_seed{int(cfg['train']['seed'])}.pt"
    train = cfg.get("train") or {}
    candidates = []
    if train.get("ckpt"):
        candidates.append(Path(train["ckpt"]))
    if train.get("ckpt_dir"):
        candidates.append(Path(train["ckpt_dir"]) / name)
    candidates.append(run_dir / name)
    for path in candidates:
        if path.exists():
            return path
    tried = "、".join(str(p) for p in candidates)
    raise FileNotFoundError(f"{run_dir} 找不到权重，按以下顺序都未命中：{tried}")


def _field_dims(cfg: dict) -> list:
    """特征维度：优先 data.field_dims；旧 metrics.json 没有时回 vocab.json 取。"""
    data = cfg.get("data") or {}
    if data.get("field_dims"):
        return [int(d) for d in data["field_dims"]]
    vocab = data.get("vocab")
    if not vocab:
        raise ValueError("metrics.json 既没有 data.field_dims 也没有 data.vocab，无法确定特征维度")
    path = Path(vocab)
    path = path if path.is_absolute() else ROOT / path
    return [int(d) for d in json.loads(path.read_text(encoding="utf-8"))["field_dims"]]


def load_scorer(spec: str, kind: str, device: str = "cpu") -> dict:
    """载入教师 / pCTR / 待评估模型。

    spec 支持三种形式：
    1. run 目录（含 metrics.json）：按 `_resolve_ckpt` 找权重，并带上该 run 的
       `te.tables`（评估时按 wide 头回查目标编码，不能静默退化成 deep-only）；
    2. 自描述 checkpoint：{"state_dict", "model_name", "model_cfg", "field_dims"}；
    3. 普通 state_dict + 同名 sidecar json（`<ckpt>.json` 或 `<stem>.json`）。

    kind: "cvr"（教师 / 待评估的 CVR 模型）或 "ctr"（B1 的 ξ 来源）。
    """
    import src.models  # noqa: F401  触发模型注册

    path = Path(spec)
    te_tables = {}
    if path.is_dir():
        meta_path = path / "metrics.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"{path} 下没有 metrics.json；请传 run 目录或自描述 ckpt")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cfg = meta["config"]
        field_dims = _field_dims(cfg)
        ckpt = _resolve_ckpt(path, cfg)
        raw = torch.load(ckpt, map_location="cpu")
        # run 目录里的权重通常是裸 state_dict（train.py 产物）；
        # 若是自描述包装（教师产物常用），以内嵌信息为准，仍以 run 配置兜底。
        if isinstance(raw, dict) and "state_dict" in raw:
            state = raw["state_dict"]
            model_name = raw.get("model_name", cfg["model_name"])
            model_cfg = dict(raw.get("model_cfg", cfg["model"]))
            field_dims = [int(d) for d in raw.get("field_dims", field_dims)]
        else:
            state = raw
            model_name = cfg["model_name"]
            model_cfg = dict(cfg["model"])
        tables = (cfg.get("te") or {}).get("tables") or {}
        if isinstance(tables, str):
            tables = {"ctr": tables}
        te_tables = {str(k): str(v) for k, v in tables.items() if v}
        ckpt_desc = str(ckpt)
    else:
        payload = torch.load(path, map_location="cpu")
        if isinstance(payload, dict) and "state_dict" in payload:
            state = payload["state_dict"]
            model_name = payload["model_name"]
            model_cfg = dict(payload.get("model_cfg", {}))
            field_dims = [int(d) for d in payload["field_dims"]]
        else:
            sidecar = path.with_suffix(path.suffix + ".json")
            if not sidecar.exists():
                sidecar = path.with_suffix(".json")
            if not sidecar.exists():
                raise ValueError(
                    f"{path} 是裸 state_dict，缺少架构信息；请给同名 sidecar json "
                    "（model_name / model_cfg / field_dims / n_wide）或直接传 run 目录"
                )
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
            state = payload
            model_name = meta["model_name"]
            model_cfg = dict(meta.get("model_cfg", {}))
            field_dims = [int(d) for d in meta["field_dims"]]
        ckpt_desc = str(path)

    n_wide = _state_n_wide(state, model_cfg)
    if "theta" in state:
        model_cfg["wide_mode"] = "softmax"
    model = build_model(model_name, model_cfg, field_dims, n_wide=n_wide)
    model.load_state_dict(state)
    model.eval().to(device)

    with torch.no_grad():
        probe = torch.zeros(1, len(field_dims), 32, dtype=torch.long, device=device)
        # 探针只验输出通路：wide 头用零张量喂，不依赖目标编码表是否就位
        heads = getattr(model, "wide_heads", ())
        kwargs = {
            WIDE_KWARGS[h]: torch.zeros(1, model.n_wide, device=device) for h in heads
        }
        out = model(probe, **kwargs)
    key = "cvr_logit" if kind == "cvr" else "ctr_logit"
    if out.get(key) is None:
        raise ValueError(f"{model_name} 没有 {key}，不能作为 {kind} 打分器")

    return {
        "model": model,
        "model_name": model_name,
        "model_cfg": model_cfg,
        "field_dims": field_dims,
        "ckpt": ckpt_desc,
        "kind": kind,
        "te_tables": te_tables,
    }


def _iter_source(src, batch_size: int):
    """SplitSource / 目录 → 逐批张量；SplitSource 保留 uid 过滤。"""
    if isinstance(src, SplitSource):
        for f in src.files():
            yield from iter_batches(
                Path(f).parent, batch_size=batch_size, files=[f], uid_filter=src.uid_filter
            )
    else:
        yield from iter_batches(Path(src), batch_size=batch_size)


def _logit(scorer: dict, ids: torch.Tensor, wide: dict = None) -> torch.Tensor:
    out = scorer["model"](ids, **(wide or {}))
    logit = out["cvr_logit"] if scorer["kind"] == "cvr" else out["ctr_logit"]
    if logit is None:
        raise ValueError(f"{scorer['model_name']} 缺少 {scorer['kind']}_logit")
    if not torch.isfinite(logit).all():
        raise ValueError(f"{scorer['model_name']} 输出含 NaN/Inf，停止造数")
    return logit.float()


def _wide_kwargs(scorer: dict, encoders: dict, ids, uids, device: str) -> dict:
    """按 wide 头查目标编码表；没有 wide 头时返回空（mlp 教师不受影响）。"""
    return {
        WIDE_KWARGS[h]: enc.transform(ids, uids, use_full=True).to(
            device, non_blocking=True
        )
        for h, enc in encoders.items()
    }


@torch.no_grad()
def score_sources(sources: dict, teacher: dict, ctr_model: dict, batch_size: int,
                  device: str, limit: int = 0) -> dict:
    """对每个 split 逐批推理，返回 p* / ctr_logit / g（均为 float32 numpy）。

    pCTR 头若带 wide 头（批次 5 的 ESMM），必须按 te.tables 回查目标编码并喂进去，
    否则打出来的 ctr_logit 是 deep-only 降级版，B1 的 ξ 会系统性失真。
    """
    teacher["model"].eval()
    ctr_model["model"].eval()
    teacher_enc = _load_wide_encoders(teacher)
    ctr_enc = _load_wide_encoders(ctr_model)
    out = {}
    total = 0
    for split, src in sources.items():
        if limit and total >= limit:
            break
        t_parts, c_parts = [], []
        for batch in _iter_source(src, batch_size):
            if limit and total >= limit:
                break
            ids = batch["ids"]
            n = ids.shape[0]
            if limit and total + n > limit:
                ids = ids[: limit - total]
                n = ids.shape[0]
            uids = batch["user_ids"][:n]
            t_parts.append(_logit(
                teacher, ids.to(device, non_blocking=True),
                _wide_kwargs(teacher, teacher_enc, ids, uids, device),
            ).cpu().numpy())
            c_parts.append(_logit(
                ctr_model, ids.to(device, non_blocking=True),
                _wide_kwargs(ctr_model, ctr_enc, ids, uids, device),
            ).cpu().numpy())
            total += n
        if not t_parts:
            raise ValueError(f"split={split} 没有读到任何行")
        cvr_logit = np.concatenate(t_parts).astype(np.float32)
        ctr_logit = np.concatenate(c_parts).astype(np.float32)
        p_star = _sigmoid_np(cvr_logit)
        # 直接按 logit 组合，避免 sigmoid → logit 的数值往返
        g = composite_score(cvr_logit, ctr_logit).astype(np.float32)
        out[split] = {"p_star": p_star, "ctr_logit": ctr_logit, "g": g}
    return out


def _write_parquet(path: Path, columns: dict) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table({k: pa.array(v) for k, v in columns.items()})
    pq.write_table(table, path, compression="snappy")


def _read_parquet(path: Path, columns=None) -> dict:
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=columns)
    return {name: table.column(name).to_numpy(zero_copy_only=False) for name in table.column_names}


def _beta_dir(beta: float) -> str:
    return "beta_" + f"{float(beta):g}".replace(".", "p")


def _rng(seed: int, stream: int, beta: float = 0.0) -> np.random.Generator:
    """真值流与每个 β 的观测流各自独立：熵为 (seed, stream, round(beta*1000))。

    早期实现用 `seed*1000003 + round(beta*1000)` 当种子，seed=0、β=0 时整串种子恰好
    等于 z 的 `default_rng(0)`，观测指示 o 与真值 z 共用同一串均匀数。后果是 β=0 的
    MCAR 里 98.4% 的转化都落在点击上（点击空间的转化率 13.9%，而 D_full 只有 0.57%），
    β=0 基线整条失真。改成 SeedSequence 显式分流后，两条流不可能再撞。
    """
    return np.random.default_rng(
        np.random.SeedSequence([int(seed), int(stream), int(round(float(beta) * 1000))])
    )


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out.astype(np.float32)


def _write_scores(scores: dict, root: Path) -> dict:
    meta = {"splits": {}}
    for split, rec in scores.items():
        n = int(len(rec["p_star"]))
        columns = {
            "row_id": np.arange(n, dtype=np.int64),
            "p_star": rec["p_star"].astype(np.float32),
            "ctr_logit": rec["ctr_logit"].astype(np.float32),
            "g": rec["g"].astype(np.float32),
        }
        _write_parquet(root / f"{split}.parquet", columns)
        meta["splits"][split] = {"n_rows": n}
    return meta


def _load_scores(root: Path, expected_splits) -> dict:
    scores = _load_scores_partial(root, expected_splits)
    missing = [s for s in expected_splits if s not in scores]
    if missing:
        raise FileNotFoundError(f"复用分数失败：缺少 {missing} 的缓存（{root}）")
    return scores


def _load_scores_partial(root: Path, expected_splits) -> dict:
    """只加载已存在的 split 缓存；缺的交给调用方补算（补 test 时不重算 train/val）。"""
    scores = {}
    for split in expected_splits:
        path = root / f"{split}.parquet"
        if not path.exists():
            continue
        cols = _read_parquet(path)
        scores[split] = {k: cols[k] for k in ("p_star", "ctr_logit", "g")}
    return scores


def _build_sources(parquet_root: Path, splits, data_overrides: dict) -> dict:
    data_cfg = {
        "train_shards": str(parquet_root / "train"),
        "val_shards": str(parquet_root / "val"),
        "test_shards": str(parquet_root / "test"),
    }
    data_cfg.update(data_overrides or {})
    all_sources = aliccp_paths(data_cfg)
    sources = {}
    for split in splits:
        if split not in all_sources:
            raise ValueError(f"未知 split={split}，可用：train / val / test")
        src = all_sources[split]
        sources[split] = src if isinstance(src, SplitSource) else SplitSource([src])
    return sources


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or float(np.std(a)) == 0 or float(np.std(b)) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


# ---------------------------------------------------------------- B7 倾向来源两臂
#
# 真实数据上 IPS/DR/VR-DR 的倾向模型 AUC 只有 0.571，1/ẽ 跨样本近似常数，
# 无法区分「方法本身无效」与「倾向估计太差」。半合成里真实 π_β 已知，正好拆开：
#   pi_true  (logged)   ：纠偏权重用生成器落盘的真实 π_β → 理想倾向下方法是否有效
#   pi_est   (estimated)：纠偏权重用估计倾向（默认行为） → 倾向误差吃掉多少收益
# 两臂只差 `data.propensity_source`，同 β 同种子训练，产物按臂分层落盘：
#   <runs_root>/beta_<β>/<arm>/<method>/seed<k>（metrics.json 里记录实际来源）


def b7_arm(propensity_source: str) -> str:
    """倾向来源 → 臂名；None 视为默认 estimated。"""
    src = str(propensity_source or DEFAULT_PROPENSITY_SOURCE).lower()
    if src not in B7_ARMS:
        raise ValueError(f"propensity_source 只能是 {PROPENSITY_SOURCES}，收到 {propensity_source}")
    return B7_ARMS[src]


def arm_propensity_source(arm: str) -> str:
    for src, name in B7_ARMS.items():
        if name == arm:
            return src
    raise ValueError(f"未知 B7 臂 {arm}，可用：{list(B7_ARMS.values())}")


def run_propensity_source(run_dir) -> str:
    """从 run 的 metrics.json 读训练实际使用的倾向来源；旧 run 没有该键时按 estimated。"""
    meta = json.loads((Path(run_dir) / "metrics.json").read_text(encoding="utf-8"))
    data_cfg = (meta.get("config") or {}).get("data") or {}
    return str(data_cfg.get("propensity_source", DEFAULT_PROPENSITY_SOURCE)).lower()


def load_propensity(labels: str, beta: float, split: str = "val") -> np.ndarray:
    """读生成器落盘的真实 π_β（逐行），并与 manifest 的聚合统计交叉核对。

    不提供「从 click 反推」或「退回估计值」的退路：读不到就报错，
    否则 B7-a 会静默变成 B7-b，两臂对照失去意义。
    """
    root = Path(labels)
    path = root / _beta_dir(beta) / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"真实 π_β 缺失：{path}；B7-a 需要 build_semisynth 落盘的倾向分文件"
        )
    cols = _read_parquet(path)
    if "propensity" not in cols:
        raise ValueError(
            f"{path} 没有 propensity 列：B7-a 必须用真实 π_β，"
            "不能用 click 反推，也不能静默退化成估计倾向"
        )
    e = np.asarray(cols["propensity"], dtype=np.float64)
    if e.size == 0 or not np.all(np.isfinite(e)) or e.min() <= 0 or e.max() > 1:
        raise ValueError(f"{path} 的 propensity 不在 (0, 1] 内，不能作为纠偏权重")

    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        detail = json.loads(manifest_path.read_text(encoding="utf-8")).get("beta_detail", {})
        recorded = (detail.get(f"{float(beta):g}") or {}).get("splits", {}).get(split, {}).get(
            "mean_propensity"
        )
        if recorded is not None and not np.isclose(float(recorded), float(e.mean()),
                                                   rtol=1e-4, atol=1e-7):
            raise ValueError(
                f"{path} 的 propensity 均值 {e.mean():.6g} 与 manifest 记录的 "
                f"{recorded:.6g} 不一致；可能拿错了 β 目录"
            )
    return e


def resolve_propensity(source: str, estimated=None, labels: str = "", beta: float = None,
                       split: str = "val") -> np.ndarray:
    """B7 的开关：默认 estimated 原样返回估计倾向；logged 才去读真实 π_β。"""
    src = str(source or DEFAULT_PROPENSITY_SOURCE).lower()
    if src not in PROPENSITY_SOURCES:
        raise ValueError(f"propensity_source 只能是 {PROPENSITY_SOURCES}，收到 {source}")
    if src == "estimated":
        if estimated is None:
            raise ValueError("estimated 臂需要调用方给出估计倾向")
        return np.asarray(estimated, dtype=np.float64)
    if not labels or beta is None:
        raise ValueError(
            "logged 臂需要 labels 与 beta，才能定位 beta_<β>/<split>.parquet 的真实 π_β"
        )
    e = load_propensity(labels, beta, split)
    if estimated is not None and e.shape != np.asarray(estimated).shape:
        raise ValueError(
            f"真实 π_β 有 {e.size} 行，估计倾向有 {np.asarray(estimated).size} 行；"
            "两臂必须用同一批样本"
        )
    return e


# ---------------------------------------------------------------- B5 基准自检
#
# 02 §4.2 / 14 号 B5：β=0 是 MCAR，IPS 权重恒为常数，DR/VR-DR 的纠偏项期望为 0，
# 所以三者与朴素 CVR 的偏差应当落在同一区间；β 增大后差距才应扩大。
# 这一步需要「在 β 标签上训练好」的模型，因此独立成 stage，不塞进造数流程。


def _parse_beta_dir(name: str):
    if not name.startswith("beta_"):
        return None
    try:
        return float(name[len("beta_"):].replace("p", "."))
    except ValueError:
        return None


def _method_runs(beta_dir: Path, seeds=TRAINING_SEEDS) -> dict:
    """`<method>/seed<k>` → {method: [run_dir]}；只收带 metrics.json 的完整 run。"""
    methods = {}
    for method_dir in sorted(beta_dir.iterdir()):
        if not method_dir.is_dir():
            continue
        runs = []
        for seed_dir in sorted(method_dir.glob("seed*")):
            if not seed_dir.is_dir() or not (seed_dir / "metrics.json").exists():
                continue
            suffix = seed_dir.name[4:]
            if not suffix.isdigit():
                continue
            if seeds is not None and int(suffix) not in {int(s) for s in seeds}:
                continue
            runs.append(seed_dir)
        if runs:
            methods[method_dir.name] = runs
    return methods


def discover_run_dirs(root, betas=None, seeds=TRAINING_SEEDS, arm=None) -> dict:
    """按 `runs_root/beta_<β>[/<arm>]/<method>/seed<k>` 收集待评估的 run 目录。

    method 目录名与批次 4 的约定一致（`mlp_cvr_bce`、`uc_escm_ips/dr/vrdr`），
    每个 seed 目录必须是含 metrics.json 的完整 run。返回 {β: {method: [run_dir]}}。

    arm=None 时是 B5 的既有布局（beta 下直接是 method），语义不变；
    B7 传入 `pi_true` / `pi_est` 时才多下钻一层。
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"runs_root 不存在：{root}")
    if arm is not None:
        arm_propensity_source(arm)  # 未知臂名当场报错
    picked = {}
    for beta_dir in sorted(root.iterdir()):
        if not beta_dir.is_dir():
            continue
        beta = _parse_beta_dir(beta_dir.name)
        if beta is None:
            continue
        if betas is not None and not any(abs(beta - float(b)) < 1e-9 for b in betas):
            continue
        base = beta_dir / arm if arm else beta_dir
        if not base.is_dir():
            continue
        methods = _method_runs(base, seeds)
        if methods:
            picked[beta] = methods
    if not picked:
        where = f"（arm={arm}）" if arm else ""
        raise FileNotFoundError(
            f"{root} 下没有 beta_<β>{'/<arm>' if arm else ''}/<method>/seed<k> 形态的运行目录{where}"
        )
    return picked


def discover_arm_runs(root, betas=None, seeds=TRAINING_SEEDS) -> dict:
    """B7：两臂分别收集，返回 {β: {arm: {method: [run_dir]}}}；缺臂保留空 dict 供报告。"""
    per_arm = {}
    for arm in B7_ARMS.values():
        try:
            per_arm[arm] = discover_run_dirs(root, betas, seeds, arm=arm)
        except FileNotFoundError as exc:
            per_arm[arm] = {}
            print(f"[C5 B7] 臂 {arm} 暂无完整 run：{exc}", flush=True)
    if not any(per_arm.values()):
        raise FileNotFoundError(
            f"{root} 下没有任何 B7 臂的运行目录（beta_<β>/<arm>/<method>/seed<k>）"
        )
    return per_arm


def _check_arm_consistency(per_arm: dict) -> None:
    """目录臂名必须与 run 里记录的 propensity_source 一致，否则逐对比较会失真。"""
    for arm, runs in per_arm.items():
        expected = arm_propensity_source(arm)
        for beta, methods in runs.items():
            for method, dirs in methods.items():
                for run in dirs:
                    got = run_propensity_source(run)
                    if got != expected:
                        raise ValueError(
                            f"{run} 记录 propensity_source={got}，却放在 {arm} 臂"
                            f"（应为 {expected}）；β={beta:g} method={method} 的对照会串臂"
                        )


def _load_wide_encoders(scorer: dict) -> dict:
    """按模型的 wide 头载入目标编码表；缺表直接报错，不静默退化成 deep-only。"""
    heads = getattr(scorer["model"], "wide_heads", ())
    if not heads:
        return {}
    tables = scorer.get("te_tables") or {}
    missing = [h for h in heads if not tables.get(h)]
    if missing:
        raise ValueError(
            f"{scorer['model_name']} 的 {missing} 头需要目标编码表，但 run 配置里没有 "
            f"te.tables（backbone=wide_only 时尤其不能省）"
        )
    from src.features.target_encoding import TargetEncoder

    return {h: TargetEncoder.load(ROOT / tables[h]) for h in heads}


@torch.no_grad()
def _predict_cvr(scorer: dict, src, batch_size: int, device: str,
                 limit: int = 0) -> np.ndarray:
    """在整个 split 上输出 pCVR（按分片排序的行序，与 d_full 的 row_id 对齐）。"""
    model = scorer["model"]
    model.eval()
    encoders = _load_wide_encoders(scorer)
    preds = []
    seen = 0
    for batch in _iter_source(src, batch_size):
        n = batch["ids"].shape[0]
        if limit and seen + n > limit:
            n = limit - seen
        ids = batch["ids"][:n]
        uids = batch["user_ids"][:n]
        kwargs = {
            WIDE_KWARGS[h]: enc.transform(ids, uids, use_full=True).to(device)
            for h, enc in encoders.items()
        }
        out = model(ids.to(device, non_blocking=True), **kwargs)
        logit = out.get("cvr_logit")
        if logit is None:
            raise ValueError(f"{scorer['model_name']} 没有 cvr_logit，无法评估 CVR 偏差")
        preds.append(torch.sigmoid(logit.float()).cpu().numpy())
        seen += n
        if limit and seen >= limit:
            break
    if not preds:
        raise ValueError("split 里没有读到任何行")
    return np.concatenate(preds).astype(np.float32)


def evaluate_runs(runs: dict, labels: str, parquet: str, split: str = "test",
                  batch_size: int = 8192, device: str = "cpu", limit: int = 0) -> dict:
    """对每个 β × method × seed 计算 Bias = E[ẑ − p*] 与 MSE，按种子聚合并与基线作差。"""
    p_star = _read_parquet(Path(labels) / "d_full" / f"{split}.parquet")["p_star"]
    p_star = p_star.astype(np.float64)
    if limit:
        p_star = p_star[:limit]
    if len(p_star) == 0:
        raise ValueError(f"d_full/{split}.parquet 没有行")
    src = SplitSource([Path(parquet) / split])
    mean_truth = float(p_star.mean())

    result = {
        "split": split,
        "n_rows": int(len(p_star)),
        "p_star_mean": mean_truth,
        "baseline": BASELINE_METHOD,
        "betas": {},
    }
    for beta in sorted(runs):
        record = {"methods": {}}
        for method, dirs in runs[beta].items():
            per_seed = []
            for run in dirs:
                scorer = load_scorer(str(run), "cvr", device)
                pred = _predict_cvr(scorer, src, batch_size, device, limit)
                if len(pred) != len(p_star):
                    raise ValueError(
                        f"{run} 打出 {len(pred)} 行，与 d_full/{split} 的 {len(p_star)} 行不一致；"
                        "评估必须用造数时的同一 split 与同一分片顺序"
                    )
                metrics = bias_and_mse(pred, p_star)
                metrics["rel_bias"] = metrics["bias"] / mean_truth if mean_truth else 0.0
                metrics["run"] = str(run)
                per_seed.append(metrics)
            biases = [m["bias"] for m in per_seed]
            record["methods"][method] = {
                "bias": float(np.mean(biases)),
                "bias_std": float(np.std(biases)),
                "rel_bias": float(np.mean([m["rel_bias"] for m in per_seed])),
                "mse": float(np.mean([m["mse"] for m in per_seed])),
                "seeds": per_seed,
            }
        base = record["methods"].get(BASELINE_METHOD)
        if base is not None:
            record["gap_vs_baseline"] = {
                m: float(rec["bias"] - base["bias"])
                for m, rec in record["methods"].items() if m != BASELINE_METHOD
            }
            record["max_abs_gap"] = max(
                (abs(g) for g in record["gap_vs_baseline"].values()), default=0.0
            )
        result["betas"][f"{float(beta):g}"] = record

    # 14 号 B5 的硬证据：β=0 时纠偏不该凭空制造差异
    result["gap_series"] = {
        m: [
            {"beta": float(b), "gap": result["betas"][f"{float(b):g}"].get(
                "gap_vs_baseline", {}).get(m)}
            for b in sorted(runs)
            if m in result["betas"][f"{float(b):g}"].get("gap_vs_baseline", {})
        ]
        for m in DEBIAS_METHODS
    }
    return result


def assert_beta0_gap(result: dict, tol: float = BETA0_BIAS_TOL) -> None:
    """β=0 自检不过直接抛 AssertionError（B5 要 exit(1)，不是打印警告）。"""
    beta0 = result["betas"].get("0")
    if beta0 is None:
        raise AssertionError("结果里没有 β=0，无法做 B5 自检")
    if BASELINE_METHOD not in beta0["methods"]:
        raise AssertionError(f"β=0 缺少朴素 CVR（{BASELINE_METHOD}）")
    gaps = beta0.get("gap_vs_baseline") or {}
    if not gaps:
        raise AssertionError("β=0 没有可比较的纠偏方法，自检没有意义")
    bad = [(m, g) for m, g in gaps.items() if abs(g) > tol]
    if bad:
        detail = "；".join(f"{m} {g:+.6f}" for m, g in bad)
        raise AssertionError(
            f"β=0 时纠偏方法与朴素 CVR 的偏差差超过 tol={tol:g}：{detail}。"
            "无选择偏差下纠偏不应制造差异，先查基准构造或训练接线。"
        )


def _resolve_parquet(labels, parquet: str = "") -> str:
    """评估用的 L2 根目录：显式值优先，其次回读 manifest；两者不一致直接报错。"""
    manifest_path = Path(labels) / "manifest.json"
    recorded = None
    if manifest_path.exists():
        recorded = json.loads(manifest_path.read_text(encoding="utf-8")).get("parquet")
    if not parquet:
        if not recorded:
            raise ValueError("未给 parquet，且 labels 下没有 manifest.json 可回读造数用的 L2 根目录")
        return recorded
    if recorded and Path(recorded).resolve() != Path(parquet).resolve():
        raise ValueError(
            f"parquet={parquet} 与 manifest 记录的 {recorded} 不一致；"
            "row_id 是按造数时的分片顺序编号的，换目录会对不齐"
        )
    return parquet


def run_selfcheck(labels: str, runs_root: str, parquet: str = "", split: str = "test",
                  betas=None, seeds=TRAINING_SEEDS, batch_size: int = 8192,
                  device: str = "cpu", limit: int = 0,
                  tolerance: float = BETA0_BIAS_TOL,
                  propensity_source: str = "") -> dict:
    """B5：跑完评估 → 落 `b5_selfcheck.json` → 不通过抛 AssertionError。

    propensity_source 留空 = 既有布局（beta_<β>/<method>）；
    指定 estimated / logged 时按臂布局（beta_<β>/<arm>/<method>）只评该臂。
    """
    parquet = _resolve_parquet(labels, parquet)

    arm = b7_arm(propensity_source) if propensity_source else None
    runs = discover_run_dirs(runs_root, betas, seeds, arm=arm)
    result = evaluate_runs(runs, labels, parquet, split, batch_size, device, limit)
    result.update({
        "runs_root": str(runs_root),
        "labels": str(labels),
        "parquet": str(parquet),
        "tolerance": float(tolerance),
        "tolerance_note": (
            "tolerance 是启动容差，不是实测结论：14 号 B5 只要求 β=0 时纠偏方法的偏差"
            "接近朴素 CVR，未给数值阈值；当前值按伪真值均值量级取 20% 相对差，"
            "首个真实批次后须按本文件记录的实测 gap 重新校准，引用前先看实测值"
        ),
        "missing_methods": sorted(
            {m for v in result["betas"].values() for m in DEBIAS_METHODS
             if m not in v["methods"]}
        ),
    })
    if arm:
        result["arm"] = arm
        result["propensity_source"] = arm_propensity_source(arm)
    try:
        assert_beta0_gap(result, tolerance)
        result["beta0_pass"] = True
    except AssertionError as exc:
        result["beta0_pass"] = False
        result["beta0_error"] = str(exc)

    path = Path(labels) / "b5_selfcheck.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    beta0 = result["betas"].get("0", {})
    print(f"[C5 B5] {path} | n_rows={result['n_rows']:,} "
          f"β=0 max|gap|={beta0.get('max_abs_gap', float('nan')):.6f} "
          f"tol={tolerance:g} {'PASS' if result['beta0_pass'] else 'FAIL'}", flush=True)
    if not result["beta0_pass"]:
        raise AssertionError(result["beta0_error"])
    return result



def evaluate_b7(labels: str, runs_root: str, parquet: str = "", split: str = "test",
                betas=None, seeds=TRAINING_SEEDS, batch_size: int = 8192,
                device: str = "cpu", limit: int = 0) -> dict:
    """B7：同一批 β × 种子下，按臂评估并逐对比较，产物落 `b7_compare.json`。

    - pi_true（logged）：纠偏权重要用真实 π_β 训练，回答「理想倾向下方法是否有效」；
    - pi_est（estimated）：用估计倾向训练（默认行为），回答「倾向误差吃掉多少收益」。
    评估指标仍是 Bias = E[ẑ − p*] 与 MSE；两臂只用 run 目录分层区分。
    """
    parquet = _resolve_parquet(labels, parquet)
    per_arm = discover_arm_runs(runs_root, betas, seeds)
    _check_arm_consistency(per_arm)

    arms = {}
    for arm, runs in per_arm.items():
        arms[arm] = (
            evaluate_runs(runs, labels, parquet, split, batch_size, device, limit)
            if runs else None
        )

    paired, missing = {}, []
    beta_keys = sorted(
        {k for res in arms.values() if res for k in res["betas"]}, key=float
    )
    for key in beta_keys:
        rec_t = (arms.get("pi_true") or {}).get("betas", {}).get(key)
        rec_e = (arms.get("pi_est") or {}).get("betas", {}).get(key)
        if rec_t is None or rec_e is None:
            missing.append({
                "beta": float(key),
                "missing": [a for a, rec in (("pi_true", rec_t), ("pi_est", rec_e))
                            if rec is None],
            })
            continue
        methods = {}
        for method in sorted(set(rec_t["methods"]) & set(rec_e["methods"])):
            mt, me = rec_t["methods"][method], rec_e["methods"][method]
            methods[method] = {
                "bias_pi_true": mt["bias"],
                "bias_pi_est": me["bias"],
                # >0 表示真实 π 臂更偏；<0 表示理想倾向反而更偏（说明方法本身有问题）
                "delta_bias": mt["bias"] - me["bias"],
                "abs_bias_pi_true": abs(mt["bias"]),
                "abs_bias_pi_est": abs(me["bias"]),
                "mse_pi_true": mt["mse"],
                "mse_pi_est": me["mse"],
                "delta_mse": mt["mse"] - me["mse"],
            }
        paired[key] = {"methods": methods}

    result = {
        "benchmark": "C5_semisynth_b7",
        "split": split,
        "labels": str(labels),
        "runs_root": str(runs_root),
        "parquet": str(parquet),
        "arm_sources": {a: arm_propensity_source(a) for a in B7_ARMS.values()},
        "run_layout": "<runs_root>/beta_<β>/<arm>/<method>/seed<k>",
        "n_rows": next((r["n_rows"] for r in arms.values() if r), 0),
        "p_star_mean": next((r["p_star_mean"] for r in arms.values() if r), 0.0),
        "arms": arms,
        "paired": paired,
        "paired_series": {
            m: [
                {"beta": float(k), "delta_bias": paired[k]["methods"][m]["delta_bias"]}
                for k in paired if m in paired[k]["methods"]
            ]
            for m in DEBIAS_METHODS
        },
        "missing": missing,
    }
    path = Path(labels) / "b7_compare.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[C5 B7] {path} | 两臂 beta 数={len(paired)} 缺失={len(missing)}", flush=True)
    return result


def build(parquet: str, teacher: str, ctr_model: str, work: str, out: str,
          splits=("train", "val"), betas=DEFAULT_BETAS, seed: int = BENCHMARK_SEED,
          target_ctr: float = 0.04, batch_size: int = 8192, device: str = "cpu",
          limit: int = 0, run_name: str = "", force: bool = False,
          reuse_scores: bool = False, data_overrides: dict = None,
          noise_sigma: float = 0.0) -> dict:
    """跑完 C5 四步，返回 metadata（自测可直接断言）。"""
    if not 0.0 <= target_ctr <= 1.0:
        raise ValueError(f"target_ctr 必须在 [0,1]，收到 {target_ctr}")
    run_name = run_name or f"seed{seed}"
    work_run = Path(work) / run_name
    out_run = Path(out) / run_name
    scores_dir = work_run / "scores"

    if out_run.exists():
        if not force:
            raise FileExistsError(f"{out_run} 已存在；确认要覆盖请加 --force")
        shutil.rmtree(out_run)

    print(f"[C5] run={run_name} work={work_run} out={out_run}", flush=True)

    # 步骤 1：p* 与 g
    if reuse_scores:
        cached = _load_scores_partial(scores_dir, splits)
        cache_meta_path = work_run / "scores_meta.json"
        cache_meta = json.loads(cache_meta_path.read_text(encoding="utf-8")) if cache_meta_path.exists() else {}
        missing = [s for s in splits if s not in cached]
        print(f"[C5 1/4] 复用 {scores_dir}：命中 {sorted(cached)}，缺 {missing}", flush=True)
        if missing:
            # 首跑的 teacher / ctr_model 已记录在 scores_meta.json，补 split 时直接沿用
            teacher = teacher or cache_meta.get("teacher")
            ctr_model = ctr_model or cache_meta.get("ctr_model")
            if not teacher or not ctr_model:
                raise ValueError(f"补算 {missing} 需要 --teacher 与 --ctr-model（缓存里没有这两个路径）")
            sources = _build_sources(Path(parquet), missing, data_overrides)
            teacher_info = load_scorer(teacher, "cvr", device)
            ctr_info = load_scorer(ctr_model, "ctr", device)
            print(f"[C5 1/4] 补算 {missing}：teacher={teacher_info['model_name']} "
                  f"ckpt={teacher_info['ckpt']} | pCTR={ctr_info['model_name']} "
                  f"ckpt={ctr_info['ckpt']}", flush=True)
            new_scores = score_sources(sources, teacher_info, ctr_info, batch_size, device, limit)
            meta_new = _write_scores(new_scores, scores_dir)
            cached.update(new_scores)
            cache_meta.setdefault("splits", {}).update(meta_new["splits"])
            cache_meta.update({
                "parquet": str(parquet), "teacher": teacher, "ctr_model": ctr_model,
                "limit": int(limit),
                "splits_requested": list(dict.fromkeys(
                    list(cache_meta.get("splits_requested") or []) + [str(s) for s in missing]
                )),
            })
            cache_meta_path.write_text(
                json.dumps(cache_meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        scores = {s: cached[s] for s in splits}
        teacher_desc = cache_meta.get("teacher", teacher)
        ctr_desc = cache_meta.get("ctr_model", ctr_model)
    else:
        if not teacher or not ctr_model:
            raise ValueError("首跑需要 --teacher 与 --ctr-model（教师 CVR / 真实 pCTR）")
        sources = _build_sources(Path(parquet), splits, data_overrides)
        teacher_info = load_scorer(teacher, "cvr", device)
        ctr_info = load_scorer(ctr_model, "ctr", device)
        print(f"[C5 1/4] 打分：teacher={teacher_info['model_name']} ckpt={teacher_info['ckpt']} | "
              f"pCTR={ctr_info['model_name']} ckpt={ctr_info['ckpt']}", flush=True)
        scores = score_sources(sources, teacher_info, ctr_info, batch_size, device, limit)
        scores_meta = _write_scores(scores, scores_dir)
        scores_meta.update({
            "parquet": str(parquet),
            "splits_requested": list(splits),
            "limit": int(limit),
            "teacher": teacher,
            "ctr_model": ctr_model,
        })
        (work_run / "scores_meta.json").write_text(
            json.dumps(scores_meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        teacher_desc, ctr_desc = teacher, ctr_model

    p_all = np.concatenate([scores[s]["p_star"] for s in splits])
    g_all = np.concatenate([scores[s]["g"] for s in splits]).astype(np.float64)
    ctr_all = np.concatenate([scores[s]["ctr_logit"] for s in splits])
    n_total = int(len(p_all))
    if n_total == 0:
        raise ValueError("没有任何被选中的曝光行")

    # B8 倾向质量扫描：g 加固定实现的噪声，削弱「日志策略可由特征恢复」的部分。
    # 每个臂一个 σ，噪声实现由 (seed, NOISE_STREAM, σ) 钉住，同一臂内所有方法/种子共用，
    # 因此 x=AUC(ẽ, π_true) 在臂内不随训练种子漂移，误差棒只含训练波动。
    if noise_sigma > 0:
        eps_rng = _rng(seed, NOISE_STREAM, float(noise_sigma))
        eps = np.concatenate([eps_rng.standard_normal(int(len(scores[s]["p_star"])))
                              for s in splits])
        g_all = g_all + math.sqrt(1.0 - RHO * RHO) * float(noise_sigma) * eps
        print(f"[C5 B8] g 注入噪声 σ={noise_sigma}（实现钉在 seed={seed}, stream={NOISE_STREAM}）",
              flush=True)
    g_all = g_all.astype(np.float32)

    # b 的求解与 B3 分位比都只在 train 上做：train 是唯一被 IPS 加权的人群。
    # 把 val/test 并进二分池会让 E[π]=4% 落在错误人群上（test 的 p* 均值约为 train 的 2 倍，
    # 4.30M 行会主导 8.53M 行的均值，把 train 的 π̄ 压到 2.2% 一档，点击量腰斩）。
    n_bisect = int(len(scores["train"]["p_star"])) if "train" in scores else n_total
    qstats = p_star_quantile_stats(p_all[:n_bisect])
    print(f"[C5] p*(train, n={n_bisect:,}) P10={qstats['p10']:.6g} P50={qstats['p50']:.6g} "
          f"P90={qstats['p90']:.6g} | P90/P10={qstats['ratio']:.3f}", flush=True)
    assert_p_star_dispersion(qstats)

    # D_full 的合成全标签：一次采样，所有 β 共用同一份 z
    z_rng = _rng(seed, Z_STREAM)
    z_all = (z_rng.random(n_total) < p_all).astype(np.int8)

    # 步骤 2：每个 β 求 b（只在 train 上钉 E[π]=target_ctr）；步骤 3：采样 o 并落盘
    g_t = torch.from_numpy(g_all[:n_bisect])
    beta_records = {}
    offsets = {}
    start = 0
    for split in splits:
        n = int(len(scores[split]["p_star"]))
        offsets[split] = (start, start + n)
        start += n

    out_run.mkdir(parents=True, exist_ok=True)
    d_full_dir = out_run / "d_full"
    for split in splits:
        a, b = offsets[split]
        n = b - a
        _write_parquet(d_full_dir / f"{split}.parquet", {
            "row_id": np.arange(n, dtype=np.int64),
            "p_star": p_all[a:b].astype(np.float32),
            "z": z_all[a:b],
            "ctr_logit": ctr_all[a:b].astype(np.float32),
            "g": g_all[a:b].astype(np.float32),
        })

    for beta in betas:
        b = solve_bias_for_target_ctr(g_t, float(beta), target_ctr)
        e_all = _sigmoid_np(float(beta) * g_all + b)
        o_rng = _rng(seed, O_STREAM, float(beta))
        o_all = (o_rng.random(n_total) < e_all).astype(np.int8)
        conv_all = (z_all * o_all).astype(np.int8)

        beta_dir = out_run / _beta_dir(beta)
        n_clicks = int(o_all.sum())
        n_conv = int(conv_all.sum())
        record = {
            "beta": float(beta),
            "b": float(b),
            "clicks": n_clicks,
            "click_rate": n_clicks / n_total,
            "conversions": n_conv,
            "conversion_rate_on_clicks": n_conv / n_clicks if n_clicks else 0.0,
            # 曝光空间转化率 = 转化数 / 总行数 = 点击率 × 点击空间 CVR
            "exposure_conversion_rate": n_conv / n_total,
            # Σz / mean(z)：z 是「若被点击则转化」的潜在指示，对全部曝光采样，
            # 因此这是潜在转化率，不是观测转化率（观测转化只有 conversion = z·o）
            "latent_conversions": int(z_all.sum()),
            "latent_conversion_rate": float(z_all.mean()),
            "mean_propensity": float(e_all.mean()),
            "propensity_min": float(e_all.min()),
            "propensity_max": float(e_all.max()),
            "splits": {},
        }
        for split in splits:
            a, c = offsets[split]
            n = c - a
            _write_parquet(beta_dir / f"{split}.parquet", {
                "row_id": np.arange(n, dtype=np.int64),
                "click": o_all[a:c],
                "conversion": conv_all[a:c],
                "propensity": e_all[a:c].astype(np.float32),
            })
            record["splits"][split] = {
                "n_rows": n,
                "clicks": int(o_all[a:c].sum()),
                "conversions": int(conv_all[a:c].sum()),
                # B7-a 回读真实 π_β 时用它对账，防止拿错 β / split
                "mean_propensity": float(e_all[a:c].mean()),
            }
        beta_records[f"{float(beta):g}"] = record

        # β=0 必须是严格 MCAR：倾向分与 g 无关，整体点击率精确等于目标
        if float(beta) == 0.0:
            if float(np.ptp(e_all)) > 1e-6 or abs(float(e_all.mean()) - target_ctr) > 1e-6:
                raise AssertionError("β=0 未得到常数倾向分，日志策略实现有误")
        print(f"[C5 2-3/4] beta={beta:g} b={b:.6f} clicks={n_clicks:,} "
              f"({record['click_rate']:.4%}) conversions={n_conv:,} "
              f"({record['conversion_rate_on_clicks']:.4%} of clicks, "
              f"{record['exposure_conversion_rate']:.5%} of exposures)", flush=True)

    # 步骤 4：metadata（所有路径用相对路径，保证两次运行 JSON 一致）
    # 尺度诊断：g = ρ·L_c + √(1-ρ²)·L_t 只有在两分量已被标准化时才对应名义 ρ，
    # 这里按实测 σ 与相关反推实际相关，供论文说明 R7 防线的实际强度（不改生成式）。
    logit_p = np.log(np.clip(p_all, 1e-12, 1) / np.clip(1 - p_all, 1e-12, 1))
    sigma_cvr, sigma_ctr = float(np.std(logit_p)), float(np.std(ctr_all))
    corr_cvr_ctr = _corr(logit_p, ctr_all)
    w_c, w_t = RHO, math.sqrt(1.0 - RHO * RHO)
    var_g = (w_c**2 * sigma_cvr**2 + w_t**2 * sigma_ctr**2
             + 2 * w_c * w_t * corr_cvr_ctr * sigma_cvr * sigma_ctr)
    corr_actual = ((w_c * sigma_cvr + w_t * corr_cvr_ctr * sigma_ctr) / math.sqrt(var_g)
                   if var_g > 0 else 0.0)
    var_g_indep = w_c**2 * sigma_cvr**2 + w_t**2 * sigma_ctr**2
    corr_if_indep = (w_c * sigma_cvr / math.sqrt(var_g_indep)) if var_g_indep > 0 else 0.0
    meta = {
        "benchmark": "C5_semisynth",
        "version": 1,
        "run_name": run_name,
        "benchmark_seed": int(seed),
        "training_seeds": list(TRAINING_SEEDS),
        "n_rows": n_total,
        "splits": list(splits),
        # B5 自检按这个路径回读特征；row_id 依赖分片顺序，换目录必须报错
        "parquet": str(parquet),
        "target_ctr": float(target_ctr),
        "bisect_on": "train",
        "n_bisect": int(n_bisect),
        "reporting_split": "test",
        "noise_sigma": float(noise_sigma),
        "rho": float(RHO),
        "betas": [float(v) for v in betas],
        "bisection_steps": BISECTION_STEPS,
        "p_star": {
            **qstats,
            "mean": float(p_all.mean()),
            "min": float(p_all.min()),
            "max": float(p_all.max()),
            "quantile_ratio_threshold": MIN_P_QUANTILE_RATIO,
        },
        # 基准规模与来源：论文里"基准在 10% 分层子集上扫描"直接引这里
        "dataset": {
            "parquet": str(parquet),
            "n_rows": n_total,
            "splits": {s: {"n_rows": int(len(scores[s]["p_star"]))} for s in splits},
            "note": "parquet 指向哪份数据就是哪份基准；10% 分层子集为 data/aliccp/30_sample",
        },
        "corr_g_teacher_logit": _corr(g_all, logit_p),
        "corr_g_ctr_logit": _corr(g_all, ctr_all),
        "score_diagnostics": {
            "sigma_cvr_logit": sigma_cvr,
            "sigma_ctr_logit": sigma_ctr,
            "corr_cvr_ctr": corr_cvr_ctr,
            "nominal_rho": RHO,
            "corr_g_cvr_logit_from_sigma": corr_actual,
            "corr_g_cvr_logit_if_independent": corr_if_indep,
        },
        "score": {"teacher": teacher_desc, "ctr_model": ctr_desc},
        "d_full": {
            "dir": "d_full",
            "row_id_definition": "split 内按文件排序、行序号的 0-based 下标；特征回 L2 按 row_id 取",
            "splits": {s: {"n_rows": int(len(scores[s]["p_star"]))} for s in splits},
        },
        "beta_detail": beta_records,
        # 标签口径：旧字段 conversions_full / conversion_rate_full 实际是 Σz / mean(z)，
        # 在报告里被当成了曝光空间转化率，与点击空间 CVR 只差 25 倍。这里写死语义，禁止再混。
        "label_semantics": {
            "z": "d_full/{split}.parquet:z —— 若该曝光被点击是否会转化的潜在指示，z ~ Bernoulli(p*)，"
                 "p* 是教师 CVR（点击条件转化率），对全部曝光都采样",
            "o": "beta_<β>/{split}.parquet:click —— 日志策略观测指示，o ~ Bernoulli(π_β(x))，1 表示被点击",
            "conversion": "beta_<β>/{split}.parquet:conversion = z·o，转化必然是点击的子集",
            "exposure": "曝光空间：分母 n_rows；click_rate = clicks/n_rows，exposure_conversion_rate = conversions/n_rows",
            "click_space": "点击空间：分母 clicks；conversion_rate_on_clicks = conversions/clicks（与真实数据同口径）",
            "relation": "exposure_conversion_rate = click_rate × conversion_rate_on_clicks",
            "latent": "latent_conversions / latent_conversion_rate = Σz / mean(z)，是潜在转化，不是观测转化",
        },
        # B7 两臂：跑 run 时的目录命名与逐对评估口径，B5 的 evaluate 据此按臂聚合
        "b7": {
            "arms": {arm: src for src, arm in B7_ARMS.items()},
            "default_arm": b7_arm(DEFAULT_PROPENSITY_SOURCE),
            "run_layout": "<runs_root>/beta_<β>/<arm>/<method>/seed<k>",
            "propensity_column": "beta_<β>/<split>.parquet:propensity",
            "compare_artifact": "b7_compare.json",
            "pairing": "同一 β、同一 method、同一 seed 逐对比较 pi_true 与 pi_est",
            "note": (
                "pi_true 的纠偏权重来自本文件落盘的真实 π_β（data.propensity_source=logged），"
                "pi_est 用估计倾向（默认）；缺 propensity 列时必须报错，不能退化成估计值"
            ),
        },
        "reproducibility": {
            "z_seed": int(seed),
            "streams": {
                "z": "SeedSequence([seed, 0, 0])",
                "o": "SeedSequence([seed, 1, round(beta*1000)])",
            },
            "o_seed_rule": "SeedSequence([seed, O_STREAM, round(beta*1000)])；与 z 流独立，禁止共用",
            "sampler": "numpy.random.PCG64 (default_rng)",
            "note": "同一配置两次运行产出逐位一致；设备固定时分数也一致",
        },
        "limitation": "伪真值来自教师模型，带教师自身偏差；只用于方法间相对比较，绝对值不作结论。",
    }
    (out_run / "manifest.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[C5 4/4] 写出 {out_run}/manifest.json（{n_total:,} 行，{len(betas)} 个 β）", flush=True)
    return meta


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=str(DEFAULT_CONFIG))
    known, _ = pre.parse_known_args()
    defaults = _load_defaults(Path(known.config))

    parser = argparse.ArgumentParser(description="C5 半合成偏差基准构造")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG),
                        help="与下列 CLI 同名键的 yaml 默认值；CLI 显式传入时覆盖 yaml")
    parser.add_argument("--parquet", default=None,
                        help="L2 成品层；selfcheck 省略时按 labels/manifest.json 回读")
    parser.add_argument("--teacher", default=defaults.get("teacher"),
                        help="教师 CVR：run 目录或自描述 ckpt（首跑必填）")
    parser.add_argument("--ctr-model", default=defaults.get("ctr_model"),
                        help="真实 pCTR 模型：run 目录或自描述 ckpt（B1 的 ξ）")
    parser.add_argument("--splits", nargs="+", default=defaults.get("splits", ["train", "val"]),
                        help="参与 D_full 的 split；test 默认不动（D9b）")
    parser.add_argument("--betas", nargs="+", type=float,
                        default=defaults.get("betas", list(DEFAULT_BETAS)))
    parser.add_argument("--work", default=defaults.get("work", "work/semisynth"),
                        help="中间产物根目录")
    parser.add_argument("--out", default=defaults.get("out", "outputs/semisynth"),
                        help="最终生成物根目录")
    parser.add_argument("--run-name", default=defaults.get("run_name", ""),
                        help="子目录名；默认 seed<seed>")
    parser.add_argument("--seed", type=int, default=int(defaults.get("seed", BENCHMARK_SEED)))
    parser.add_argument("--target-ctr", type=float, default=float(defaults.get("target_ctr", 0.04)))
    parser.add_argument("--batch-size", type=int, default=int(defaults.get("batch_size", 8192)))
    parser.add_argument("--device", default=defaults.get("device", "cpu"))
    parser.add_argument("--limit", type=int, default=0, help="只取前 N 行（自测用）")
    parser.add_argument("--reuse-scores", action="store_true", help="复用 work 下的分数缓存")
    parser.add_argument("--noise-sigma", type=float, default=float(defaults.get("noise_sigma", 0.0)),
                        help="B8：g 上的高斯噪声标准差，0 表示不注入")
    parser.add_argument("--force", action="store_true", help="覆盖已存在的输出目录")
    parser.add_argument("--stage", choices=("build", "selfcheck", "b7"), default="build",
                        help="build=四步造数；selfcheck=B5；b7=真实 π_β 与估计倾向两臂对照")
    parser.add_argument("--labels", default="", help="selfcheck / b7：C5 生成物目录（含 d_full/）")
    parser.add_argument("--runs-root", default="",
                        help="selfcheck：beta_<β>/<method>/seed<k>；b7：beta_<β>/<arm>/<method>/seed<k>")
    parser.add_argument("--split", default="test",
                        help="selfcheck / b7：上报 split（默认 test；val 只做早停与 T/τ 拟合）")
    parser.add_argument("--tolerance", type=float, default=BETA0_BIAS_TOL,
                        help="selfcheck：β=0 时与基线偏差差的绝对上限")
    parser.add_argument("--selfcheck-seeds", nargs="+", type=int, default=list(TRAINING_SEEDS),
                        help="selfcheck / b7：参与聚合的训练种子")
    parser.add_argument("--propensity-source", choices=PROPENSITY_SOURCES, default=None,
                        help="selfcheck：按臂布局评估指定来源（省略=既有 layout）。"
                             "训练侧开关用 data.propensity_source=estimated|logged")
    args = parser.parse_args()

    if args.stage == "b7":
        if not args.labels or not args.runs_root:
            parser.error("b7 需要 --labels 与 --runs-root")
        result = evaluate_b7(
            labels=args.labels, runs_root=args.runs_root, parquet=args.parquet,
            split=args.split, betas=args.betas, seeds=args.selfcheck_seeds,
            batch_size=args.batch_size, device=args.device, limit=args.limit,
        )
        print(json.dumps({
            "paired_betas": sorted(result["paired"], key=float),
            "missing": result["missing"],
        }, ensure_ascii=False), flush=True)
        return

    if args.stage == "selfcheck":
        if not args.labels or not args.runs_root:
            parser.error("selfcheck 需要 --labels 与 --runs-root")
        try:
            result = run_selfcheck(
                labels=args.labels, runs_root=args.runs_root, parquet=args.parquet,
                split=args.split, betas=args.betas, seeds=args.selfcheck_seeds,
                batch_size=args.batch_size, device=args.device, limit=args.limit,
                tolerance=args.tolerance, propensity_source=args.propensity_source or "",
            )
        except AssertionError as exc:
            print(f"[C5 B5] 自检失败：{exc}", flush=True)
            raise SystemExit(1)
        print(json.dumps({
            "beta0_pass": result["beta0_pass"],
            "max_abs_gap": result["betas"].get("0", {}).get("max_abs_gap"),
            "missing_methods": result["missing_methods"],
        }, ensure_ascii=False), flush=True)
        return

    if args.parquet is None:
        args.parquet = defaults.get("parquet", "data/aliccp/20_processed")
    if not args.reuse_scores and (not args.teacher or not args.ctr_model):
        parser.error("首跑需要 --teacher 与 --ctr-model（或写进 semisynth.yaml）")

    build(
        parquet=args.parquet, teacher=args.teacher or "", ctr_model=args.ctr_model or "",
        work=args.work, out=args.out, splits=args.splits, betas=args.betas,
        seed=args.seed, target_ctr=args.target_ctr, batch_size=args.batch_size,
        device=args.device, limit=args.limit, run_name=args.run_name,
        force=args.force, reuse_scores=args.reuse_scores,
        noise_sigma=args.noise_sigma,
    )


if __name__ == "__main__":
    main()
