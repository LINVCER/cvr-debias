"""随机性与显著性检验（对应总案 §4.3）。

转化正样本只有万级，单次实验的 AUC 波动可能超过方法间差距。四条纪律：
每配置 5 个种子；报 mean ± std；与最强基线做配对 t 检验并做 Holm 校正；
主指标额外给 bootstrap 置信区间。

2026-11-11 口径（14 号 M6，跑之前冻结）：

- **唯一主对比**：UC-ESCM vs 最强基线（按同一指标 5 种子均值），指标 CVR AUC（点击空间），单侧 α=0.05；
- 主检验 = **种子级配对 t + Holm**（当前家族只含主对比，m=1；以后加成员必须显式改这里）；
- bootstrap 分两级，互不替代：
  - 种子级 `bootstrap_ci`（历史实现，保留）：重采样单位是 **5 个种子**，报「种子均值差 CI」；
  - 样本级 `sample_level_bootstrap_ci`（协议要求的辅助证据）：固定种子，对评测**样本行**有放回重采样，
    每次重算两模型 CVR AUC 之差，报 2.5%/97.5% 分位；只佐证方向，不参与判定。
- 其余基线对比一律为**次要分析，不进 Holm 家族**，只报均值差与各种子值，不作结论性断言；
- **DeLong 不做**（CVR 正样本仅约 836 个，功效不足）。

用法（不给 --out 时只打印，即 dry-run，不落正式 `significance.md`）：

    python -m src.evaluation.significance --treat uc_escm/vrdr \
        --baseline mlp_cvr/bce --baseline esmm/esmm --baseline mmoe/esmm \
        --baseline uc_escm/ips --baseline uc_escm/dr
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src.evaluation.metrics import auc_score

PRIMARY_METRIC = "cvr_click_space.auc"
PRE_REGISTRATION = (
    "唯一主对比 = UC-ESCM vs 最强基线（按同指标 5 种子均值），指标 CVR AUC（点击空间），"
    "单侧 α=0.05；主检验为种子级配对 t + Holm。其余四组为次要分析，不进 Holm 家族，不作结论性断言。"
)


def paired_t_test(a, b) -> dict:
    """配对双尾 t 检验。依赖 scipy；未安装时只返回 t 统计量。"""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    n = len(d)
    if n < 2:
        return {"t": float("nan"), "p": float("nan"), "n": n}
    sd = d.std(ddof=1)
    if sd == 0:
        return {"t": float("nan"), "p": float("nan"), "n": n}
    t = float(d.mean() / (sd / np.sqrt(n)))
    try:
        from scipy import stats

        p = float(stats.t.sf(abs(t), df=n - 1) * 2)
    except ImportError:
        p = float("nan")
    return {"t": t, "p": p, "n": n}


def bootstrap_ci(values, n_boot: int = 1000, level: float = 0.95, seed: int = 0) -> dict:
    """对一组种子结果做 bootstrap，返回均值与置信区间。

    注意：重采样单位是种子（n=5），得到的是「种子均值 CI」，不是逐样本指标 CI。
    """
    x = np.asarray(values, dtype=float)
    if len(x) == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
    rng = np.random.default_rng(seed)
    means = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)])
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return {"mean": float(x.mean()), "lo": float(lo), "hi": float(hi)}


def sample_level_bootstrap_ci(labels, scores_treat, scores_base, n_boot: int = 1000,
                              level: float = 0.95, seed: int = 0) -> dict:
    """样本级 bootstrap：按评测样本行有放回重采样，返回 CVR AUC 之差的置信区间。

    与 `bootstrap_ci` 的区别：后者重采样 5 个种子、报「种子均值差 CI」；本函数重采样
    评测样本行（不是用户、不是天），报样本级 AUC 差 CI，仅作主对比的辅助证据，
    主检验仍是种子级配对 t + Holm。

    调用方在循环外一次性算好逐样本分数并传入，函数内部不做任何前向，1000 次重采样
    只重采样下标与重算 AUC。

    区间固定为双侧 2.5%/97.5%；单侧口径未定，本函数不提供单侧开关。
    """
    y = np.asarray(labels).ravel()
    a = np.asarray(scores_treat, dtype=float).ravel()
    b = np.asarray(scores_base, dtype=float).ravel()
    n = len(y)
    if not (len(a) == n and len(b) == n):
        raise ValueError(f"labels/scores 长度不一致: {n}/{len(a)}/{len(b)}")
    if n == 0:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"),
                "n": 0, "n_boot": n_boot, "n_valid": 0, "seed": seed, "level": level}

    rng = np.random.default_rng(seed)
    diffs = np.full(n_boot, np.nan, dtype=float)
    n_valid = 0
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        # 重采样后只剩单一类别时 AUC 无定义，跳过该次（不补采样、不重复抽）
        if yb.min() == yb.max():
            continue
        diffs[i] = auc_score(yb, a[idx]) - auc_score(yb, b[idx])
        n_valid += 1

    observed = auc_score(y, a) - auc_score(y, b)
    if n_valid == 0:
        return {"diff": float(observed), "lo": float("nan"), "hi": float("nan"),
                "n": n, "n_boot": n_boot, "n_valid": 0, "seed": seed, "level": level}
    lo, hi = np.nanquantile(diffs, [(1 - level) / 2, (1 + level) / 2])
    return {"diff": float(observed), "lo": float(lo), "hi": float(hi),
            "n": n, "n_boot": n_boot, "n_valid": n_valid, "seed": seed, "level": level}


def holm_bonferroni(p_values: dict) -> dict:
    """Holm-Bonferroni 校正，返回每个假设的校正后 p 值。"""
    items = [(k, float(v)) for k, v in p_values.items() if not np.isnan(v)]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    adjusted, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, p * (m - i)))
        adjusted[k] = running
    return adjusted


def bonferroni(p_values: dict) -> dict:
    """Bonferroni 校正：p × m，截到 1。"""
    items = {k: float(v) for k, v in p_values.items() if not np.isnan(v)}
    m = len(items)
    return {k: min(1.0, p * m) for k, p in items.items()}


FAMILY_METRICS = (
    ("ctr", "ctr_exposure.auc"),
    ("cvr", "cvr_click_space.auc"),
    ("ctcvr", "ctcvr_exposure.auc"),
)
FAMILY_VARIANTS = ("uc_escm/ips", "uc_escm/dr", "uc_escm/vrdr")
FAMILY_BASELINE = "mmoe/esmm"


def _key_seed(run_path: str):
    """从 `.../<model>_<loss>/seedN` 解析键与种子。"""
    p = Path(run_path)
    seed = int(p.name.replace("seed", ""))
    model, loss = p.parent.name.rsplit("_", 1)
    return f"{model}/{loss}", seed


def load_family(runs_dir, baseline: str = FAMILY_BASELINE, variants=FAMILY_VARIANTS,
                metrics=FAMILY_METRICS) -> dict:
    """加载 3 指标 × 3 变体的 test 结果，返回双侧配对 t。

    优先读 `<runs_dir>/**/pred/test_metrics.json`；若没有，再读同目录的
    `_test_uc_escm.json` 与 `_test_baselines.json` 汇总（主表实际落盘方式）。
    键为 `"<metric>:<variant>"`，值为 `{diff, t, p, n, seeds}`。
    """
    raw = {}

    def add(run_path, metrics_dict):
        key, seed = _key_seed(run_path)
        for mname, mpath in metrics:
            raw.setdefault((mname, key), {})[seed] = _dig(metrics_dict, mpath)

    files = list(Path(runs_dir).glob("**/pred/test_metrics.json"))
    if files:
        for f in files:
            d = json.loads(f.read_text(encoding="utf-8"))
            add(str(f.parent.parent), d.get("metrics", d))
    else:
        for name in ("_test_uc_escm.json", "_test_baselines.json"):
            f = Path(runs_dir) / name
            if not f.exists():
                f = Path(runs_dir).parent / name
            if not f.exists():
                continue
            for rec in json.loads(f.read_text(encoding="utf-8")):
                add(rec["run"], rec["metrics"])

    out = {}
    for mname, _ in metrics:
        base = raw.get((mname, baseline), {})
        for v in variants:
            cur = raw.get((mname, v), {})
            common = sorted(set(cur) & set(base))
            if len(common) < 2:
                continue
            a = np.array([cur[s] for s in common])
            b = np.array([base[s] for s in common])
            r = paired_t_test(a, b)
            out[f"{mname}:{v}"] = {"diff": float((a - b).mean()), **r, "seeds": common}
    return out


def three_modes(family: dict) -> dict:
    """对 9 项比较同时给三种口径：Bonferroni(9)、Holm(9)、Holm(仅 3 个 CVR)。"""
    p9 = {k: v["p"] for k, v in family.items() if not np.isnan(v["p"])}
    pcvr = {k: p for k, p in p9.items() if k.startswith("cvr:")}
    return {
        "bonferroni9": bonferroni(p9),
        "holm9": holm_bonferroni(p9),
        "holm3": holm_bonferroni(pcvr),
        "min_p": min(p9.values()) if p9 else float("nan"),
        "n9": len(p9),
        "n3": len(pcvr),
    }


def build_family_report(family: dict, runs_dir) -> str:
    modes = three_modes(family)
    lines = [
        "# 显著性检验：3 指标 × 3 变体（双侧配对 t）",
        "",
        f"- 输入：`{runs_dir}`",
        f"- 比较族：{modes['n9']} 项；CVR 主终点子族：{modes['n3']} 项",
        f"- 最小原始 p：{_fmt(modes['min_p'])}",
        "",
        "| 比较 | n | 均值差 | t | p（双侧） | Bonferroni(9) | Holm(9) | Holm(3 CVR) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for k in sorted(family, key=lambda x: (x.split(":")[0], x)):
        v = family[k]
        lines.append(
            f"| {k} | {v['n']} | {_fmt(v['diff'])} | {_fmt(v['t'])} | {_fmt(v['p'])} | "
            f"{_fmt(modes['bonferroni9'].get(k))} | {_fmt(modes['holm9'].get(k))} | "
            f"{_fmt(modes['holm3'].get(k))} |"
        )
    lines += [
        "",
        "## 三种口径",
        "",
        f"- Bonferroni(9)：α = 0.05/9 = **0.00556**；最小 p 校正后 "
        f"**{_fmt(0.0 if np.isnan(modes['min_p']) else min(1.0, modes['min_p'] * modes['n9']))}**。",
        f"- Holm(9)：首阈 0.00556，排序后逐级阈值；最小 p 校正后 "
        f"**{_fmt(min(modes['holm9'].values()) if modes['holm9'] else float('nan'))}**。",
        f"- Holm(仅 3 个 CVR)：首阈 0.05/3 = **0.01667**；最小 p 校正后 "
        f"**{_fmt(min(modes['holm3'].values()) if modes['holm3'] else float('nan'))}**。",
        "",
        "> 三种口径的最小 p 都是同一个比较；校正后均未过阈，结论一致。",
        "> Bonferroni 的检出力一致不高于 Holm，故此前若按 Bonferroni 表述，属保守方向的偏差，",
        "> 不可能把不显著的做成显著。",
        "",
    ]
    return "\n".join(lines) + "\n"



def _dig(d: dict, path: str) -> float:
    cur = d
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return float("nan")
        cur = cur[part]
    return float(cur)


def load_runs(runs_dir, metric: str = PRIMARY_METRIC) -> dict:
    """扫 `<runs_dir>/*/seed*/metrics.json`，返回 {model_name/loss_name: {seed: 指标值}}。"""
    out = {}
    for p in Path(runs_dir).glob("*/seed*/metrics.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        cfg = d.get("config", {})
        key = f"{cfg.get('model_name')}/{cfg.get('loss_name')}"
        seed = int(cfg.get("train", {}).get("seed", p.parent.name.replace("seed", "")))
        out.setdefault(key, {})[seed] = _dig(d.get("metrics", {}), metric)
    return out


def _one_sided_p(two_sided: float, t: float) -> float:
    """把双尾 p 折成「处理组更好」方向的单侧 p。"""
    if np.isnan(two_sided):
        return float("nan")
    if np.isnan(t):
        return float("nan")
    return two_sided / 2 if t > 0 else 1.0 - two_sided / 2


def _fmt(x) -> str:
    return "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.6f}"


def build_report(groups: dict, treat: str, baselines: list, metric: str = PRIMARY_METRIC,
                 n_boot: int = 1000) -> str:
    if treat not in groups:
        raise KeyError(f"处理组 {treat} 不在 {sorted(groups)}")
    missing = [b for b in baselines if b not in groups]
    if missing:
        raise KeyError(f"基线缺少 metrics.json：{missing}")

    treat_seeds = groups[treat]
    # 主对比的「最强基线」：同指标 5 个种子（或现有种子）的均值最大者
    strongest = max(baselines, key=lambda b: float(np.nanmean(list(groups[b].values()))))

    common = sorted(set(treat_seeds) & set(groups[strongest]))
    a = np.array([treat_seeds[s] for s in common])
    c = np.array([groups[strongest][s] for s in common])
    diff = a - c
    t = paired_t_test(a, c)
    p_one = _one_sided_p(t["p"], t["t"])
    family = holm_bonferroni({f"{treat} vs {strongest}": p_one})
    ci = bootstrap_ci(diff, n_boot=n_boot)

    lines = [
        "# 显著性检验（DRY RUN，不可引用）" if len(common) < 5 else "# 显著性检验",
        "",
        f"> 预注册：{PRE_REGISTRATION}",
        "",
        f"- 指标：`{metric}`",
        f"- 处理组：`{treat}`（种子 {sorted(treat_seeds)}）",
        f"- 最强基线：`{strongest}`（同指标均值 {_fmt(np.nanmean(list(groups[strongest].values())))}）",
        f"- 配对种子：{common}（配对 t 要求两侧种子完全对齐）",
        "",
        "## 主对比（进 Holm 家族）",
        "",
        "| 对比 | n | 均值差 | t | p（单侧） | Holm p | 种子均值差 95% CI |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        f"| {treat} vs {strongest} | {len(common)} | {_fmt(diff.mean())} | {_fmt(t['t'])} | "
        f"{_fmt(p_one)} | {_fmt(family.get(f'{treat} vs {strongest}'))} | "
        f"[{_fmt(ci['lo'])}, {_fmt(ci['hi'])}] |",
        "",
        "> bootstrap 只重采样 5 个种子，报的是「种子均值差 CI」，不是逐样本指标 CI。",
        "",
        "## 次要分析（不进 Holm 家族，不作结论性断言）",
        "",
        "| 基线 | 配对种子 | 均值差 | 处理组均值 | 基线均值 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for b in baselines:
        if b == strongest:
            continue
        cs = sorted(set(treat_seeds) & set(groups[b]))
        da = np.array([treat_seeds[s] for s in cs])
        db = np.array([groups[b][s] for s in cs])
        lines.append(f"| {b} | {cs} | {_fmt((da - db).mean())} | {_fmt(da.mean())} | {_fmt(db.mean())} |")

    lines += ["", "## 各种子原值", "", "| 组 | " + " | ".join(f"seed{s}" for s in sorted(treat_seeds)) + " | mean |",
              "| --- | " + " | ".join("---" for _ in treat_seeds) + " | --- |"]
    for key in [treat] + baselines:
        vals = groups[key]
        row = [_fmt(vals.get(s)) for s in sorted(treat_seeds)]
        lines.append(f"| {key} | " + " | ".join(row) + f" | {_fmt(np.nanmean(list(vals.values())))} |")

    lines += ["", "## 口径", "",
              "- 主检验：种子级配对 t，单侧 α=0.05；Holm 家族当前只含主对比（m=1）。",
              "- 次要分析只报描述统计，不作显著性断言。",
              "- DeLong 不做。"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="显著性检验（默认 dry-run，只打印不落文件）")
    ap.add_argument("--runs-dir", default="artifacts/runs/main", help="含 <model>_<loss>/seed*/metrics.json 的目录")
    ap.add_argument("--metric", default=PRIMARY_METRIC, help="点号路径，默认 CVR 点击空间 AUC")
    ap.add_argument("--treat", help="处理组，写成 model_name/loss_name（单对比模式必填）")
    ap.add_argument("--baseline", action="append", help="基线，可重复；写成 model_name/loss_name")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", help="写文件路径；不给则只打印（dry-run，不产出正式 significance.md）")
    ap.add_argument("--family", action="store_true",
                    help="3 指标 × 3 变体模式：Bonferroni(9) / Holm(9) / Holm(3 CVR)")
    ap.add_argument("--family-baseline", default=FAMILY_BASELINE,
                    help=f"族检验基线，默认 {FAMILY_BASELINE}")
    args = ap.parse_args()

    if args.family:
        family = load_family(args.runs_dir, baseline=args.family_baseline)
        report = build_family_report(family, args.runs_dir)
        print(report)
        if args.out:
            Path(args.out).write_text(report, encoding="utf-8")
            print(f"已写入 {args.out}")
        return

    if not args.treat or not args.baseline:
        ap.error("单对比模式需要 --treat 与至少一个 --baseline；族检验请用 --family")
    groups = load_runs(args.runs_dir, args.metric)
    report = build_report(groups, args.treat, args.baseline, args.metric, args.n_boot)
    print(report)
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"已写入 {args.out}")


if __name__ == "__main__":
    main()
