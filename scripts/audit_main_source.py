"""必做 1：确认 test 主表（论文表 4 / 12 号 E74）的三个纠偏变体取自哪一批训练。

做法：把表 4 的 5 种子均值和 E74 的配对 p 值写死为参照，对每个候选批次
（变体来源 + 基线来源）重新算一遍，逐项比对：均值按 4 位小数、p 按 4 位小数。
能逐位对上的批次就是主表来源；对不上的批次如实列出差多少。

同时打印每个匹配 run 的出处证据，用来回答「修复之前还是之后」：
- metrics.json 的修改时间、ckpt 路径（test_metrics.json 里记录的）；
- state_history 第 1 轮的 calib.tau：C1 修复（τ 回写训练 calib）之前第 1 轮按 τ=0 训练，
  若读到 0 或缺失，标「疑似修复前」。这是启发式，最终以 12 号 C1 的修复日期为准。

用法（在项目根执行；路径按实际盘符改）：
    python scripts/audit_main_source.py \
        --baseline-roots artifacts/runs/b5_full artifacts/runs/b5_full_mlp \
        --candidate b5_full=artifacts/runs/b5_full \
        --candidate fix15=artifacts/runs/b5_fix15,artifacts/runs/b5_fix15b \
        --candidate b5_te=artifacts/runs/b5_te \
        --out doc/202610-选题/实验归档/主表来源核对.md

候选里同一变体同一种子出现两次会直接报错（例如 fix15 与 fix15b 都有 vrdr seed0），
此时用 --exclude 去掉重复项，例如 --exclude b5_fix15b/b5_full/uc_escm_vrdr/seed0。
"""

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_io  # noqa: E402
from exp_io import BASELINE, METRICS, VARIANTS, fmt  # noqa: E402

# 论文表 4 / 12 号 E74 的 test 5 种子均值（mlp 无 CTR 头）
TABLE4 = {
    "mlp_cvr/bce": {"ctr": None, "cvr": 0.6476, "ctcvr": 0.6321},
    "esmm/esmm": {"ctr": 0.6199, "cvr": 0.6631, "ctcvr": 0.6354},
    "mmoe/esmm": {"ctr": 0.6198, "cvr": 0.6686, "ctcvr": 0.6313},
    "uc_escm/ips": {"ctr": 0.6166, "cvr": 0.6514, "ctcvr": 0.6280},
    "uc_escm/dr": {"ctr": 0.6127, "cvr": 0.6542, "ctcvr": 0.6288},
    "uc_escm/vrdr": {"ctr": 0.6163, "cvr": 0.6540, "ctcvr": 0.6271},
}
# 12 号 E74 的变体 vs mmoe 配对 p（双侧），顺序 ips / dr / vrdr
E74_P = {
    "ctr": (0.1157, 0.0676, 0.0885),
    "cvr": (0.0609, 0.0645, 0.0354),
    "ctcvr": (0.5623, 0.5966, 0.3340),
}
E74_MDD80_CTCVR = (0.0195, 0.0167, 0.0144)
MEAN_TOL = 5e-5   # 4 位小数四舍五入的半格
P_TOL = 5e-4


def provenance(store: exp_io.Store, key: str, seed: int) -> dict:
    """单个 run 的出处证据。"""
    src = Path(store.source(key, seed).split("#")[0])
    run_dir = src.parent.parent if src.parent.name == "pred" else src.parent
    info = {"run_dir": str(run_dir)}
    m = run_dir / "metrics.json"
    if m.exists():
        info["metrics_mtime"] = dt.datetime.fromtimestamp(m.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        payload = json.loads(m.read_text(encoding="utf-8"))
        cfg = payload.get("config", {})
        info["te_table"] = (cfg.get("te") or {}).get("tables")
        info["exp"] = (cfg.get("exp") or {}).get("name")
        cal = payload.get("metrics", {}).get("calibration", {})
        info["alpha"], info["tau"] = cal.get("alpha"), cal.get("tau")
    tm = run_dir / "pred" / "test_metrics.json"
    if tm.exists():
        info["ckpt"] = json.loads(tm.read_text(encoding="utf-8")).get("ckpt")
    hist = exp_io.read_history(run_dir)
    ep1 = next((r for r in hist if int(r.get("epoch", -1)) == 1), None)
    if ep1 is not None:
        tau1 = (ep1.get("calib") or {}).get("tau")
        info["epoch1_tau"] = tau1
        info["c1_flag"] = "疑似修复前" if not tau1 else "修复后"
    else:
        info["c1_flag"] = "无 history"
    return info


def check(store: exp_io.Store, base_store: exp_io.Store) -> tuple:
    """返回 (均值比对行, p 比对行, 命中数, 总数)。"""
    rows, prow, hit, total = [], [], 0, 0
    for key in VARIANTS:
        for mname, mpath in METRICS:
            vals = store.values(key, mpath)
            mean, _ = exp_io.mean_sd(vals.values())
            ref = TABLE4[key][mname]
            ok = ref is not None and abs(round(mean, 4) - ref) < MEAN_TOL
            hit += ok
            total += 1
            rows.append((key, mname, len(vals), mean, ref, mean - ref if ref is not None else None, ok))
    for mname, mpath in METRICS:
        base = base_store.values(BASELINE, mpath)
        for i, key in enumerate(VARIANTS):
            r = exp_io.paired(store.values(key, mpath), base)
            ref = E74_P[mname][i]
            ok = abs(round(r["p"], 4) - ref) < P_TOL if r["n"] >= 2 else False
            hit += ok
            total += 1
            prow.append((key, mname, r, ref, ok))
    return rows, prow, hit, total


def main() -> int:
    ap = argparse.ArgumentParser(description="确认 test 主表变体来自哪一批")
    ap.add_argument("--baseline-roots", nargs="+", required=True, help="基线（mmoe/esmm/mlp）test 来源")
    ap.add_argument("--candidate", action="append", required=True,
                    help="名字=目录1,目录2；每个候选是一组变体 test 来源")
    ap.add_argument("--exclude", action="append", default=[], help="路径片段，含该片段的 run 不读")
    ap.add_argument("--out", default="", help="Markdown 报告落点；不给则只打印")
    args = ap.parse_args()

    def keep(store: exp_io.Store) -> exp_io.Store:
        if not args.exclude:
            return store
        clean = exp_io.Store()
        for key in store.keys():
            for s in store.seeds(key):
                src = store.source(key, s).replace("\\", "/")
                if not any(x in src for x in args.exclude):
                    clean.add(key, s, store.data[key][s][0], src)
        return clean

    base_store = exp_io.load_test(args.baseline_roots)
    lines = ["# 主表来源核对（必做 1）", "",
             f"- 生成时间：{dt.datetime.now():%Y-%m-%d %H:%M}",
             f"- 基线来源：{', '.join(args.baseline_roots)}",
             f"- 参照：论文表 4 均值（4 位）+ 12 号 E74 配对 p（4 位）", ""]

    # 先核基线自己：基线三行也必须对上表 4，否则整张表的来源都要重查
    lines += ["## 基线三行", "", "| 配置 | 指标 | n | 复算均值 | 表 4 | 一致 |", "| --- | --- | ---: | ---: | ---: | --- |"]
    for key in ("mlp_cvr/bce", "esmm/esmm", "mmoe/esmm"):
        for mname, mpath in METRICS:
            ref = TABLE4[key][mname]
            if ref is None:
                continue
            vals = base_store.values(key, mpath)
            mean, _ = exp_io.mean_sd(vals.values())
            ok = abs(round(mean, 4) - ref) < MEAN_TOL
            lines.append(f"| {key} | {mname} | {len(vals)} | {fmt(mean, 6)} | {ref:.4f} | {'✓' if ok else '✗'} |")
    lines.append("")

    summary = []
    for spec in args.candidate:
        name, _, paths = spec.partition("=")
        roots = [p for p in paths.split(",") if p]
        try:
            store = keep(exp_io.load_test(roots))
        except (RuntimeError, FileNotFoundError) as exc:
            lines += [f"## 候选 `{name}`", "", f"读取失败：{exc}", ""]
            summary.append((name, 0, 0, "读取失败"))
            continue
        rows, prow, hit, total = check(store, base_store)
        lines += [f"## 候选 `{name}`（{', '.join(roots)}）", "",
                  "| 变体 | 指标 | n | 复算均值 | 表 4 | 差 | 一致 |", "| --- | --- | ---: | ---: | ---: | ---: | --- |"]
        for key, mname, n, mean, ref, diff, ok in rows:
            lines.append(f"| {key} | {mname} | {n} | {fmt(mean, 6)} | {fmt(ref)} | {fmt(diff, 6)} | {'✓' if ok else '✗'} |")
        lines += ["", "| 变体 | 指标 | 配对种子 | 复算 p | E74 p | MDD80 | 一致 |", "| --- | --- | --- | ---: | ---: | ---: | --- |"]
        for key, mname, r, ref, ok in prow:
            lines.append(f"| {key} | {mname} | {r['seeds']} | {fmt(r['p'])} | {ref:.4f} | {fmt(r['mdd80'])} | {'✓' if ok else '✗'} |")
        lines += ["", "出处证据（每个变体每个种子）：", "",
                  "| 变体 | seed | metrics 时间 | α | τ | 第 1 轮 τ | C1 判读 | TE 表 | ckpt |",
                  "| --- | ---: | --- | ---: | ---: | ---: | --- | --- | --- |"]
        flags = set()
        for key in VARIANTS:
            for s in store.seeds(key):
                pv = provenance(store, key, s)
                flags.add(pv["c1_flag"])
                lines.append(f"| {key} | {s} | {pv.get('metrics_mtime', '—')} | {fmt(pv.get('alpha'))} | "
                             f"{fmt(pv.get('tau'))} | {fmt(pv.get('epoch1_tau'))} | {pv['c1_flag']} | "
                             f"{pv.get('te_table', '—')} | {pv.get('ckpt', '—')} |")
        lines.append("")
        summary.append((name, hit, total, "/".join(sorted(flags))))

    lines += ["## 结论", "", "| 候选 | 命中/总数 | C1 判读 |", "| --- | ---: | --- |"]
    for name, hit, total, flag in summary:
        lines.append(f"| {name} | {hit}/{total} | {flag} |")
    full = [n for n, h, t, _ in summary if t and h == t]
    lines += ["", ("**主表来源 = " + "、".join(full) + "**（均值与 p 全部逐位一致）。") if len(full) == 1 else
              ("**没有任何候选全部对上**：表 4 可能是跨批拼接，或参照值有误，需逐行看上表的 ✗。"
               if not full else f"**多个候选全部对上（{'、'.join(full)}）**：需要更细的出处证据区分。"),
              "", f"> E74 记录的 CTCVR MDD80 参照：{E74_MDD80_CTCVR}（ips/dr/vrdr），可与上表 MDD80 列对照。", ""]

    report = "\n".join(lines)
    print(report)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"已写入 {args.out}")
    return 0 if len(full) == 1 else 2


if __name__ == "__main__":
    sys.exit(main())
