"""必做 5：A2 SNIPS（`b_snips`，5 个 run）补 test 前向，并与 IPS / MMoE 配对比较。GPU 约 1.7 小时。

三步，前一步不过不进下一步：
1. verify：用 eval_split 在 val 上纯前向复现每个 run 自己的 metrics.json（AUC 4 位、其余 6 位），
   对不上即停——保证「验过的路径」就是「出数的路径」；
2. test：同一路径在官方 test 上纯前向，沿用 val 上拟合的 T/τ/α，不在 test 上重拟任何参数；
   预测按压缩口径落盘（--dump）；
3. compare：SNIPS vs IPS（同数据、同模型、只换分母）与 SNIPS vs MMoE（主表锚点），
   种子配对双侧 t + MDD80。**这两项是事后新增的次要分析，不并入主表的 9 项校正族**。

判读（事前写定）：
- 与 IPS 差值在 MDD80 以内 → 与整体结论一致（加权方式不改变结论）；
- 显著优于 MMoE → 全文第一个正面结果，必须先复核（重跑 verify、查 ckpt 来源）再写；
- 显著劣于 IPS → 自归一化在本数据上不划算，如实记录。

用法：
    python scripts/run_snips_test.py --dry-run
    python scripts/run_snips_test.py \
        --snips-root C:/BISHE_artifacts/runs/b_snips \
        --ips-roots artifacts/runs/b5_te/b5_full/uc_escm_ips \
        --mmoe-roots artifacts/runs/b5_full/mmoe_esmm
    # 已跑完前两步、只想重出比较表：加 --compare-only
"""

import argparse
import datetime as dt
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import exp_io  # noqa: E402
from exp_io import METRICS, fmt  # noqa: E402

PY = os.environ.get("PYTHON", sys.executable)
ONLY = "uc_escm_snips"


def run(cmd: list, dry: bool) -> int:
    print("$ " + " ".join(str(c) for c in cmd), flush=True)
    if dry:
        return 0
    return subprocess.run(cmd, cwd=ROOT).returncode


def compare(snips_summary: Path, ips_roots, mmoe_roots, out: Path) -> None:
    snips = exp_io.load_test(summaries=[snips_summary])
    ips = exp_io.load_test(ips_roots)
    mmoe = exp_io.load_test(mmoe_roots)
    s_key, i_key, m_key = "uc_escm/snips", "uc_escm/ips", "mmoe/esmm"
    lines = ["# A2 SNIPS test 结果（必做 5）", "",
             f"- 生成时间：{dt.datetime.now():%Y-%m-%d %H:%M}",
             f"- SNIPS：{snips_summary}",
             f"- IPS：{', '.join(map(str, ips_roots))}；MMoE：{', '.join(map(str, mmoe_roots))}",
             "- 次要分析：不并入主表 9 项校正族；只报原始 p 与 MDD80。", "",
             "## test 均值（5 种子）", "", "| 配置 | 种子 | CTR AUC | CVR AUC | CTCVR AUC | PCOC(CVR) |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for st, key in ((snips, s_key), (ips, i_key), (mmoe, m_key)):
        cells = []
        for path in ("ctr_exposure.auc", "cvr_click_space.auc", "ctcvr_exposure.auc", "cvr_click_space.pcoc"):
            m, sd = exp_io.mean_sd(st.values(key, path).values())
            cells.append(f"{fmt(m)}±{fmt(sd)}")
        lines.append(f"| {key} | {st.seeds(key)} | " + " | ".join(cells) + " |")
    lines += ["", "## 配对比较", "", "| 比较 | 指标 | 种子 | 均值差 | t | p（双侧） | MDD80 | |差|<MDD80 |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |"]
    for ref_st, ref_key, lab in ((ips, i_key, "SNIPS − IPS"), (mmoe, m_key, "SNIPS − MMoE")):
        for mname, mpath in METRICS:
            r = exp_io.paired(snips.values(s_key, mpath), ref_st.values(ref_key, mpath))
            under = "是" if r["n"] >= 2 and abs(r["diff"]) < r["mdd80"] else "否"
            lines.append(f"| {lab} | {mname} | {r['seeds']} | {fmt(r['diff'], 5)} | {fmt(r['t'], 3)} | "
                         f"{fmt(r['p'])} | {fmt(r['mdd80'], 5)} | {under} |")
    lines += ["", "判读规则见脚本文件头（事前写定）。", ""]
    report = "\n".join(lines)
    print(report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(f"已写入 {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description="SNIPS：val 复现 → test 前向 → 配对比较")
    ap.add_argument("--snips-root", default="C:/BISHE_artifacts/runs/b_snips")
    ap.add_argument("--ips-roots", nargs="+", default=["artifacts/runs/b5_te/b5_full/uc_escm_ips"])
    ap.add_argument("--mmoe-roots", nargs="+", default=["artifacts/runs/b5_full/mmoe_esmm"])
    ap.add_argument("--report", default="doc/202610-选题/实验归档/A2-SNIPS-test.md")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--compare-only", action="store_true")
    args = ap.parse_args()

    root = Path(args.snips_root)
    verify_out = root / "_verify_val_snips.json"
    test_out = root / "_test_snips.json"
    split_py = str(HERE / "eval_split.py")

    if not args.compare_only:
        rc = run([PY, "-u", split_py, "--mode", "verify", "--roots", str(root), "--only", ONLY,
                  "--out", str(verify_out)], args.dry_run)
        if rc != 0:
            print(f"[停止] val 复现未通过（rc={rc}），见 {verify_out}；先查 ckpt / TE 表 / calib 来源，不要跑 test")
            return 1
        rc = run([PY, "-u", split_py, "--mode", "test", "--roots", str(root), "--only", ONLY,
                  "--dump", "--out", str(test_out)], args.dry_run)
        if rc != 0:
            print(f"[停止] test 前向失败（rc={rc}）")
            return 1
    if args.dry_run:
        print("[dry-run] 跳过比较")
        return 0
    compare(test_out, args.ips_roots, args.mmoe_roots, (ROOT / args.report).resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
