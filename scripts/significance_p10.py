"""必做 3：10% 档（A1，`b_a1_p10`）test 的配对显著性，n=5 与 n=3 双报。

口径与全量主表（12 号 E74）完全一致：3 指标 × 3 变体 vs 基线，种子配对双侧 t，
同时给 Bonferroni(9) / Holm(9) / Holm(3 CVR) 三种校正，并给 MDD80。
基线默认 mmoe/esmm（事前锚点，E62）；另附 esmm/esmm 作次要参照（不进校正族）。

报告口径（2026-12-10 写定）：
- **主结论只看「基线 mmoe/esmm、n=5」**：mmoe 是事前锚点，n=5 不按结果剔种子；
- n=3（剔除坍缩种子）与 esmm 基线只作**敏感性分析**，照列但不改主结论；
- 三种口径结论不一致时，论文写「10% 档结论随口径变化，不作为方法优劣的证据」。

n=3 = 所有配置统一 seed 0/3/4（E77 报告规则；A1 §6 只有 MMoE seed1/2 坍缩）。
提醒：n=3 时 t 分布自由度只有 2，检验力很弱，「不显著」不能当「无差别」的证据，
报告里一律同时给 MDD80。

自检（先跑，过了再出 10% 的数）：
    python scripts/significance_p10.py --selfcheck \
        --test-roots artifacts/runs/b5_te artifacts/runs/b5_full/esmm_esmm \
                     artifacts/runs/b5_full/mmoe_esmm artifacts/runs/b5_full_mlp
  用同一套代码复算全量主表，p 必须与 E74 逐位一致（4 位），否则 exit 1、不往下做。
  主表来源以必做 1 的核对结果为准，上面的目录只是示例。

正式：
    python scripts/significance_p10.py \
        --test-summary C:/BISHE_artifacts/runs/b_a1_p10/_test_10pct.json \
        --out doc/202610-选题/实验归档/A1-显著性.md
"""

import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import exp_io  # noqa: E402
from audit_main_source import E74_P, P_TOL  # noqa: E402
from exp_io import METRICS, N3_SEEDS, VARIANTS, fmt  # noqa: E402
from src.evaluation.significance import bonferroni, holm_bonferroni  # noqa: E402


def family(store: exp_io.Store, baseline: str, seeds=None) -> dict:
    """{"cvr:uc_escm/ips": paired 结果}，共 9 项。"""
    out = {}
    for mname, mpath in METRICS:
        base = store.values(baseline, mpath, seeds)
        for v in VARIANTS:
            r = exp_io.paired(store.values(v, mpath, seeds), base, seeds)
            if r["n"] >= 2:
                out[f"{mname}:{v}"] = r
    return out


def corrections(fam: dict) -> dict:
    p9 = {k: r["p"] for k, r in fam.items() if not np.isnan(r["p"])}
    p3 = {k: p for k, p in p9.items() if k.startswith("cvr:")}
    return {"bonf9": bonferroni(p9), "holm9": holm_bonferroni(p9), "holm3": holm_bonferroni(p3)}


def table(fam: dict, title: str) -> list:
    corr = corrections(fam)
    lines = [f"### {title}", "",
             "| 比较 | 种子 | 均值差 | 差的 sd | t | p（双侧） | Bonf(9) | Holm(9) | Holm(3 CVR) | MDD80 | |差|<MDD80 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    order = [f"{m}:{v}" for m, _ in METRICS for v in VARIANTS]
    for k in order:
        if k not in fam:
            continue
        r = fam[k]
        under = "是" if not np.isnan(r["mdd80"]) and abs(r["diff"]) < r["mdd80"] else "否"
        lines.append(f"| {k} | {r['seeds']} | {fmt(r['diff'], 5)} | {fmt(r['sd'], 5)} | {fmt(r['t'], 3)} | "
                     f"{fmt(r['p'])} | {fmt(corr['bonf9'].get(k))} | {fmt(corr['holm9'].get(k))} | "
                     f"{fmt(corr['holm3'].get(k))} | {fmt(r['mdd80'], 5)} | {under} |")
    sig = [k for k, p in corr["holm9"].items() if p < 0.05]
    lines += ["", f"Holm(9) 校正后 p<0.05 的比较：{', '.join(sig) if sig else '无'}。", ""]
    return lines


def selfcheck(store: exp_io.Store) -> int:
    fam = family(store, exp_io.BASELINE)
    bad = 0
    print("== 自检：复算全量主表配对 p，对照 12 号 E74 ==")
    for mname, _ in METRICS:
        for i, v in enumerate(VARIANTS):
            r = fam.get(f"{mname}:{v}")
            ref = E74_P[mname][i]
            got = float("nan") if r is None else r["p"]
            ok = r is not None and abs(round(got, 4) - ref) < P_TOL
            bad += not ok
            print(f"  {mname:5s} {v:13s} p={fmt(got)}  E74={ref:.4f}  {'OK' if ok else 'FAIL'}")
    print("自检通过" if bad == 0 else f"自检失败 {bad} 项：先用必做 1 确认主表来源，再重跑自检")
    return 0 if bad == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="10% 档 test 配对显著性（n=5 / n=3 双报）")
    ap.add_argument("--test-summary", nargs="*", default=[], help="eval_split 的 test 汇总 JSON")
    ap.add_argument("--test-roots", nargs="*", default=[], help="含 pred/test_metrics.json 的目录")
    ap.add_argument("--selfcheck", action="store_true", help="用全量主表复现 E74 的 p")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if not args.test_summary and not args.test_roots:
        ap.error("至少给 --test-summary 或 --test-roots 之一")

    store = exp_io.load_test(args.test_roots, args.test_summary)
    if args.selfcheck:
        return selfcheck(store)

    lines = ["# 10% 档 test 配对显著性（必做 3）", "",
             f"- 生成时间：{dt.datetime.now():%Y-%m-%d %H:%M}",
             f"- 输入：{', '.join(args.test_summary + args.test_roots)}",
             "- 口径：与 12 号 E74 相同（种子配对双侧 t；Bonferroni(9) / Holm(9) / Holm(3 CVR)；MDD80）",
             f"- n=3：所有配置统一 seed {list(N3_SEEDS)}（E77 报告规则）",
             "- **n=3 只有 2 个自由度，检验力很弱；不显著 ≠ 无差别，以 MDD80 列判断能检出多大的差。**", "",
             "## 各配置种子", "", "| 配置 | 种子 |", "| --- | --- |"]
    for key in store.keys():
        lines.append(f"| {key} | {store.seeds(key)} |")
    lines.append("")

    lines += ["## 主结论：基线 mmoe/esmm（事前锚点）、n=5", ""]
    lines += table(family(store, "mmoe/esmm"), "主结论 n=5")
    lines += ["## 敏感性 1：基线 mmoe/esmm、n=3（剔除坍缩种子，不作主结论）", "",
              "> 坍缩判据：CVR AUC ≤ 0.569（A1 §6）。种子是看过结果后才剔的，只作敏感性。", ""]
    lines += table(family(store, "mmoe/esmm", N3_SEEDS), "敏感性 n=3（seed 0/3/4）")
    lines += ["## 敏感性 2：基线 esmm/esmm（不进校正族，只作对照）", "",
              "> 10% 档 MMoE seed1/2 坍缩，n=5 下 mmoe 基线被拉低；esmm 无坍缩，可看变体相对一个稳定基线的差。", ""]
    lines += table(family(store, "esmm/esmm"), "敏感性 n=5")
    lines += table(family(store, "esmm/esmm", N3_SEEDS), "敏感性 n=3（seed 0/3/4）")
    lines += ["## 判读规则（2026-12-10 写定）", "",
              "- 主结论只取「mmoe 基线、n=5」那一张表；敏感性表不能把主结论从「未检出」改成「显著」；",
              "- 主结论与敏感性不一致 → 写「10% 档结论随口径变化，不作为方法优劣的证据」，三张表都列；",
              "- 两档（10% 与 100%）都无差别 → 「纠偏代价与数据量无关」；",
              "- 仅 10% 档有差别 → 「数据越少纠偏越亏」，并标明 n=5 还是 n=3 成立（E77：只在一处成立的属弱一档结论）；",
              "- 不择优：不得事后改用 n=3 或 esmm 基线作主口径。", ""]

    report = "\n".join(lines)
    print(report)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"已写入 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
