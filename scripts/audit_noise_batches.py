"""必做 6：确认 B8 σ 扫描（b8_s05/s10/s15）与受控 ẽ（e_noise_x075/x068）是两个独立实验。

两个启动器（仓库内）给出的事前口径：
  - scripts/run_b8.py：换**整套生成数据**——data.labels=outputs/semisynth/b8_s{05,10,15}，
    噪声 σ 注入生成器的 g；4 方法（ips/dr/vrdr + mlp_cvr）× 3 种子；批次目录 c5_b8_serial；
  - scripts/run_e_noise.py：数据不动（data.labels=outputs/semisynth/seed0_10p），
    只把 data.e_noise 指向逐行噪声，加在倾向用的 ctr logit 上；3 方法 × 3 种子；批次目录 e_noise_batch。

本脚本拿**盘上每个 run 的 metrics.json 实际生效配置**去对这两套口径（声明 ≠ 产物是本项目的
第三类错误），并读两个批次的 batch.log / status.jsonl 首末时间，输出一张证据表。

用法：
    python scripts/audit_noise_batches.py --c5-root artifacts/runs/c5/beta_2 \
        --out doc/202610-选题/实验归档/噪声实验归属核对.md
"""

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

GROUPS = {
    "B8 σ 扫描": {"arms": ("b8_s05", "b8_s10", "b8_s15"), "batch": "../../c5_b8_serial",
                 "launcher": "scripts/run_b8.py"},
    "受控 ẽ": {"arms": ("e_noise_x075", "e_noise_x068"), "batch": "e_noise_batch",
              "launcher": "scripts/run_e_noise.py"},
}
EXPECT = {
    "b8_s05": {"labels": "outputs/semisynth/b8_s05", "e_noise": None},
    "b8_s10": {"labels": "outputs/semisynth/b8_s10", "e_noise": None},
    "b8_s15": {"labels": "outputs/semisynth/b8_s15", "e_noise": None},
    "e_noise_x075": {"labels": "outputs/semisynth/seed0_10p",
                     "e_noise": "outputs/semisynth/seed0_10p/e_noise/e_noise_x075/train.npy"},
    "e_noise_x068": {"labels": "outputs/semisynth/seed0_10p",
                     "e_noise": "outputs/semisynth/seed0_10p/e_noise/e_noise_x068/train.npy"},
}


def scan_arm(arm_dir: Path) -> list:
    rows = []
    for m in sorted(arm_dir.rglob("metrics.json")):
        if "_stale" in m.parts or "pred" in m.parts:
            continue
        p = json.loads(m.read_text(encoding="utf-8"))
        cfg = p.get("config", {})
        data = cfg.get("data") or {}
        rows.append({
            "run": m.parent.relative_to(arm_dir).as_posix(),
            "model": cfg.get("model_name"), "loss": cfg.get("loss_name"),
            "seed": (cfg.get("train") or {}).get("seed"),
            "exp": (cfg.get("exp") or {}).get("name"),
            "data_name": cfg.get("data_name"),
            "labels": data.get("labels"), "e_noise": data.get("e_noise"),
            "beta_dir": data.get("beta_dir"),
            "eval_split": (cfg.get("train") or {}).get("eval_split"),
            "mtime": dt.datetime.fromtimestamp(m.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
        })
    return rows


def batch_span(batch_dir: Path) -> dict:
    info = {"dir": str(batch_dir), "exists": batch_dir.exists()}
    log = batch_dir / "batch.log"
    if log.exists():
        lines = [ln for ln in log.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        info["first"] = lines[0][:160] if lines else ""
        info["last"] = lines[-1][:160] if lines else ""
        info["n_start"] = sum(" START " in ln for ln in lines)
        info["n_ok"] = sum(" OK " in ln for ln in lines)
    st = batch_dir / "status.jsonl"
    if st.exists():
        recs = [json.loads(ln) for ln in st.read_text(encoding="utf-8").splitlines() if ln.strip()]
        info["status_n"] = len(recs)
        info["status_ok"] = sum(bool(r.get("ok")) for r in recs)
    return info


def norm(x):
    return None if x in (None, "", "null") else str(x).replace("\\", "/")


def main() -> int:
    ap = argparse.ArgumentParser(description="核对两组噪声实验是否独立")
    ap.add_argument("--c5-root", default="artifacts/runs/c5/beta_2")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    c5 = Path(args.c5_root)

    lines = ["# 噪声实验归属核对（必做 6）", "", f"- 生成时间：{dt.datetime.now():%Y-%m-%d %H:%M}",
             f"- 扫描根：`{c5}`", "- 依据：每个 run 的 metrics.json 实际生效配置 vs 两个启动器的事前口径", ""]
    mismatch, summary = 0, []
    for gname, g in GROUPS.items():
        lines += [f"## {gname}（启动器 `{g['launcher']}`）", "",
                  "| 臂 | run | model/loss | seed | exp | labels | e_noise | eval_split | 时间 | 与启动器一致 |",
                  "| --- | --- | --- | ---: | --- | --- | --- | --- | --- | --- |"]
        methods, n_runs, labels_set, noise_set = set(), 0, set(), set()
        for arm in g["arms"]:
            arm_dir = c5 / arm
            if not arm_dir.exists():
                lines.append(f"| {arm} | （目录不存在） | | | | | | | | ✗ |")
                mismatch += 1
                continue
            for r in scan_arm(arm_dir):
                exp = EXPECT[arm]
                ok = norm(r["labels"]) == exp["labels"] and norm(r["e_noise"]) == exp["e_noise"]
                mismatch += not ok
                n_runs += 1
                methods.add(f"{r['model']}/{r['loss']}")
                labels_set.add(norm(r["labels"]))
                noise_set.add(norm(r["e_noise"]))
                lines.append(f"| {arm} | {r['run']} | {r['model']}/{r['loss']} | {r['seed']} | {r['exp']} | "
                             f"{r['labels']} | {r['e_noise'] or '—'} | {r['eval_split']} | {r['mtime']} | "
                             f"{'✓' if ok else '✗'} |")
        span = batch_span((c5 / g["batch"]).resolve())
        lines += ["", f"批次目录 `{span['dir']}`：存在={span['exists']}，"
                      f"batch.log START {span.get('n_start', '—')} / OK {span.get('n_ok', '—')}，"
                      f"status {span.get('status_ok', '—')}/{span.get('status_n', '—')}", "",
                  f"- 首行：`{span.get('first', '—')}`", f"- 末行：`{span.get('last', '—')}`", ""]
        summary.append((gname, n_runs, sorted(methods), sorted(x for x in labels_set if x),
                        sorted(x for x in noise_set if x)))

    lines += ["## 对照", "", "| 组 | run 数 | 方法 | labels（数据） | e_noise（倾向噪声） |", "| --- | ---: | --- | --- | --- |"]
    for gname, n, meth, lab, noi in summary:
        lines.append(f"| {gname} | {n} | {', '.join(meth)} | {'<br>'.join(lab) or '—'} | {'<br>'.join(noi) or '—'} |")
    shared_labels = set(summary[0][3]) & set(summary[1][3]) if len(summary) == 2 else set()
    lines += ["", "## 结论", ""]
    if mismatch == 0 and not shared_labels:
        lines.append("**两组是独立实验**：B8 换整套生成数据（噪声在生成器的 g 上），受控 ẽ 数据不动、"
                     "只在倾向 logit 上加逐行噪声；数据目录无交集，方法集合与批次目录也不同。"
                     "可按两个实验分别写进 12 号，不合并、不互称补充轮次。")
    else:
        lines.append(f"**未能确认**：与启动器不一致的 run {mismatch} 个；共享数据目录 {sorted(shared_labels) or '无'}。"
                     "逐行看上表的 ✗ 再判断，不要先下结论。")
    lines.append("")

    report = "\n".join(lines)
    print(report)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"已写入 {args.out}")
    return 0 if mismatch == 0 and not shared_labels else 2


if __name__ == "__main__":
    sys.exit(main())
