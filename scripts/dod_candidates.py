"""必做 2：反推 12 号 E77 预测里「DoD」用的是哪个公式。

E77 写于 10% 档 test 前向之前，预测 CTR DoD ≈ −0.010、CVR DoD ≈ 0（与 sd 同量级），
但没写 DoD 的定义。本脚本**不替作者挑公式**：把几种常见写法在 val / test、n=5 / n=3
下全部算出来，标出哪些能复现 −0.010。用途是**找回当时实际用的那个**——
预测写在 test 之前，所以优先看 val 口径下能复现的写法；找到后把公式写进 12 号。

候选公式（gap = 变体 − 基线，按种子配对后取均值；DoD = gap(10%) − gap(100%)）：
  F1 三变体平均 gap，基线 mmoe     F2 同 F1，基线 esmm
  F3 单变体 gap，基线 mmoe         F4 单变体 gap，基线 esmm
  F5 相对 gap（gap / 基线均值），基线 mmoe
符号：DoD<0 表示 10% 档上变体比基线落后得更多（「差值随规模缩小而扩大」）。

n=3 口径：所有配置统一只用 seed 0/3/4（A1 §6：10% 档只有 MMoE seed1/2 触发坍缩判据；
不能只给 MMoE 去种子，否则配对不再是同一批种子）。

用法（路径按实际盘符改；同一配置在一个 tier 里只能出现一次）：
    python scripts/dod_candidates.py \
        --p10-val E:/BISHE/artifacts/runs/b_a1_p10 C:/BISHE_artifacts/runs/b_a1_p10 \
        --p10-test-summary C:/BISHE_artifacts/runs/b_a1_p10/_test_10pct.json \
        --full-val artifacts/runs/b5_te artifacts/runs/b5_full/esmm_esmm artifacts/runs/b5_full/mmoe_esmm \
        --full-test artifacts/runs/b5_te artifacts/runs/b5_full/esmm_esmm artifacts/runs/b5_full/mmoe_esmm \
        --out doc/202610-选题/实验归档/DoD反推.md
"""

import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_io  # noqa: E402
from exp_io import N3_SEEDS, VARIANTS, fmt  # noqa: E402

TARGET = {"ctr": -0.010, "cvr": 0.0}
CTR_TOL = 0.0015   # 「≈ −0.010」的容差：取预测有效位的一半
PATHS = {"ctr": "ctr_exposure.auc", "cvr": "cvr_click_space.auc"}
BASES = {"mmoe": "mmoe/esmm", "esmm": "esmm/esmm"}


def gaps(store: exp_io.Store, variant_keys, base_key: str, path: str, seeds, relative=False) -> dict:
    """逐种子 gap：变体（多个则先在同种子上取平均）− 基线。"""
    base = store.values(base_key, path, seeds)
    per_var = [store.values(k, path, seeds) for k in variant_keys]
    common = set(base)
    for v in per_var:
        common &= set(v)
    out = {}
    base_mean = float(np.mean([base[s] for s in common])) if common else float("nan")
    for s in sorted(common):
        g = float(np.mean([v[s] for v in per_var])) - base[s]
        out[s] = g / base_mean if relative else g
    return out


def formulas():
    yield "F1", "三变体平均，基线 mmoe", list(VARIANTS), "mmoe", False
    yield "F2", "三变体平均，基线 esmm", list(VARIANTS), "esmm", False
    for v in VARIANTS:
        short = v.split("/")[1]
        yield f"F3-{short}", f"{short}，基线 mmoe", [v], "mmoe", False
    for v in VARIANTS:
        short = v.split("/")[1]
        yield f"F4-{short}", f"{short}，基线 esmm", [v], "esmm", False
    yield "F5", "三变体平均相对差，基线 mmoe", list(VARIANTS), "mmoe", True


def main() -> int:
    ap = argparse.ArgumentParser(description="反推 E77 的 DoD 公式（只列候选，不挑）")
    ap.add_argument("--p10-val", nargs="+", required=True)
    ap.add_argument("--p10-test-summary", nargs="*", default=[])
    ap.add_argument("--p10-test-roots", nargs="*", default=[])
    ap.add_argument("--full-val", nargs="+", required=True)
    ap.add_argument("--full-test", nargs="*", default=[])
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    tiers = {
        "val": (exp_io.load_val(args.p10_val), exp_io.load_val(args.full_val)),
    }
    if args.p10_test_summary or args.p10_test_roots:
        if not args.full_test:
            ap.error("给了 10% test 就必须给 --full-test")
        tiers["test"] = (exp_io.load_test(args.p10_test_roots, args.p10_test_summary),
                         exp_io.load_test(args.full_test))

    lines = ["# DoD 公式反推（必做 2）", "",
             f"- 生成时间：{dt.datetime.now():%Y-%m-%d %H:%M}",
             "- 目标：E77 预测 CTR DoD ≈ −0.010；CVR DoD ≈ 0（|DoD| 不超过逐种子 sd）",
             f"- n=3 口径：所有配置统一 seed {list(N3_SEEDS)}",
             "- **只列候选，不挑**：E77 写在 test 之前，应优先在 val 行里找能复现的写法，"
             "再找当时的计算记录确认；找到后把公式原文写进 12 号。", ""]

    # 各档种子覆盖，先确认数据齐
    lines += ["## 种子覆盖", "", "| 口径 | 档 | 配置 | 种子 |", "| --- | --- | --- | --- |"]
    for split, (s10, s100) in tiers.items():
        for tier, st in (("10%", s10), ("100%", s100)):
            for key in list(VARIANTS) + list(BASES.values()):
                lines.append(f"| {split} | {tier} | {key} | {st.seeds(key)} |")
    lines.append("")

    hits = []
    for metric, path in PATHS.items():
        lines += [f"## {metric.upper()}", "",
                  "| 口径 | n | 公式 | 说明 | gap(10%) | gap(100%) | DoD | 逐种子 sd | 符合预测 |",
                  "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |"]
        for split, (s10, s100) in tiers.items():
            for nlab, seeds in (("5", None), ("3", N3_SEEDS)):
                for code, desc, vkeys, bname, rel in formulas():
                    g10 = gaps(s10, vkeys, BASES[bname], path, seeds, rel)
                    g100 = gaps(s100, vkeys, BASES[bname], path, seeds, rel)
                    if not g10 or not g100:
                        continue
                    m10, m100 = float(np.mean(list(g10.values()))), float(np.mean(list(g100.values())))
                    dod = m10 - m100
                    # 逐种子 DoD 的离散度：只在两档共有的种子上算（种子号相同不代表真配对，仅作量级）
                    both = sorted(set(g10) & set(g100))
                    per = [g10[s] - g100[s] for s in both]
                    sd = float(np.std(per, ddof=1)) if len(per) > 1 else float("nan")
                    if metric == "ctr":
                        ok = abs(dod - TARGET["ctr"]) <= CTR_TOL
                        flip = abs(dod + TARGET["ctr"]) <= CTR_TOL
                        verdict = "✓ ≈−0.010" if ok else ("符号相反" if flip else "")
                    else:
                        ok = not np.isnan(sd) and abs(dod) <= sd
                        verdict = "✓ |DoD|≤sd" if ok else ""
                    if ok:
                        hits.append((metric, split, nlab, code))
                    lines.append(f"| {split} | {nlab} | {code} | {desc} | {fmt(m10, 5)} | {fmt(m100, 5)} | "
                                 f"**{fmt(dod, 5)}** | {fmt(sd, 5)} | {verdict} |")
        lines.append("")

    lines += ["## 能同时复现两条预测的写法", ""]
    both_ok = sorted({(sp, n, c) for m, sp, n, c in hits if m == "ctr"}
                     & {(sp, n, c) for m, sp, n, c in hits if m == "cvr"})
    if both_ok:
        for sp, n, c in both_ok:
            lines.append(f"- {sp} / n={n} / {c}")
    else:
        lines.append("- 无。若作者当时的公式不在 F1–F5 里，按原记录补一个候选再跑。")
    lines += ["", "> 若只有 test 行能复现、val 行不能，说明这个写法与「预测写在 test 前」的时间线矛盾，"
              "不能当作当时的定义。", ""]

    report = "\n".join(lines)
    print(report)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"已写入 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
