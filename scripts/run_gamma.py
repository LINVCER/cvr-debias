"""可选 10：VR-DR 第二个超参数 gamma 的敏感性（任务书要 1–2 个，α 已做；此项不是必须）。

设计（事前写定）：
- 数据 / 协议与 A1 10% 档完全一致（run_batch_a.py：data=aliccp_p10、exp=b5_full、bs=1024、
  epochs=8、早停 patience=2 / min_delta=1e-4、TE 表 aliccp_p10_f6.npz），只改 loss.gamma；
- gamma ∈ {0.05, 0.1, 0.4, 0.8}，种子 0/1/2，共 12 run（10% 档单 run 约 15 分钟，合计约 3 小时）；
- gamma=0.20（当前取值，由四项损失标量定标得出）**不重跑**，直接读 A1 已有的 uc_escm_vrdr seed0–2；
- 指标看 val（超参数敏感性属于调参，不动 test）：CVR/CTR/CTCVR AUC、PCOC、末轮 imp_share。
判读：各 gamma 的 CVR AUC 均值差都在种子 sd 以内 → 「对 gamma 不敏感，0.20 不是挑出来的」。

产物：<artifacts-root，默认 C:/BISHE_artifacts>/runs/b_gamma/g<值>/b5_full/uc_escm_vrdr/seed<k>/
用法：
    python scripts/run_gamma.py --dry-run
    python scripts/run_gamma.py                     # 训练（严格串行，已有 metrics.json 的跳过）
    python scripts/run_gamma.py --report \
        --ref-roots C:/BISHE_artifacts/runs/b_a1_p10/b5_full/uc_escm_vrdr
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import exp_io  # noqa: E402

PY = os.environ.get("PYTHON", sys.executable)
GAMMAS = (0.05, 0.1, 0.4, 0.8)
REF_GAMMA = 0.20
SEEDS = (0, 1, 2)
BS, EPOCHS, PATIENCE, MIN_DELTA = 1024, 8, 2, 1e-4
DATA, EXP, TE = "aliccp_p10", "b5_full", "artifacts/te/aliccp_p10_f6.npz"
# 产物根目录：默认 C:/BISHE_artifacts，可用 --artifacts-root 或环境变量 BISHE_ARTIFACTS 改
ARTIFACTS = os.environ.get("BISHE_ARTIFACTS", "C:/BISHE_artifacts")
RUN_BASE = f"{ARTIFACTS}/runs/b_gamma"
CKPT_BASE = f"{ARTIFACTS}/models/b_gamma"
VAL_PATHS = (("CVR AUC", "cvr_click_space.auc"), ("CTR AUC", "ctr_exposure.auc"),
             ("CTCVR AUC", "ctcvr_exposure.auc"), ("PCOC", "cvr_click_space.pcoc"))


def tag(g: float) -> str:
    return f"g{g:g}".replace(".", "p")


def run_root(g: float) -> Path:
    return Path(RUN_BASE) / tag(g)


def run_dir(g: float, seed: int) -> Path:
    return run_root(g) / EXP / "uc_escm_vrdr" / f"seed{seed}"


def build_cmd(g: float, seed: int) -> list:
    return [
        PY, "-u", "-m", "src.train",
        f"data={DATA}", "model=uc_escm", "loss=vrdr", f"exp={EXP}",
        f"loss.gamma={g}",
        f"train.seed={seed}", f"train.batch_size={BS}", f"train.epochs={EPOCHS}",
        "train.num_workers=0", "train.device=cuda",
        f"early_stopping.patience={PATIENCE}", f"early_stopping.min_delta={MIN_DELTA}",
        f"te.tables={TE}",
        f"train.run_dir={run_root(g).as_posix()}",
        f"train.ckpt_dir={(Path(CKPT_BASE) / tag(g) / 'uc_escm_vrdr' / f'seed{seed}').as_posix()}",
    ]


def declared_gamma(metrics_path: Path):
    cfg = json.loads(metrics_path.read_text(encoding="utf-8")).get("config", {})
    return (cfg.get("loss") or {}).get("gamma")


def train(args) -> int:
    base = Path(RUN_BASE)
    base.mkdir(parents=True, exist_ok=True)
    log_path, status_path = base / "batch.log", base / "status.jsonl"

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    todo = [(g, s) for g in args.gammas for s in args.seeds]
    log(f"=== gamma 敏感性启动：{len(todo)} run，dry_run={args.dry_run} ===")
    ok = skip = fail = 0
    for i, (g, s) in enumerate(todo, 1):
        m = run_dir(g, s) / "metrics.json"
        if m.exists():
            skip += 1
            log(f"[{i:02d}/{len(todo)}] SKIP gamma={g} seed{s}（已有 metrics.json）")
            continue
        cmd = build_cmd(g, s)
        if args.dry_run:
            log(f"[{i:02d}/{len(todo)}] DRY  " + " ".join(cmd[3:]))
            continue
        per_log = base / "logs" / f"{tag(g)}_seed{s}.log"
        per_log.parent.mkdir(parents=True, exist_ok=True)
        log(f"[{i:02d}/{len(todo)}] START gamma={g} seed{s}")
        t0 = time.time()
        with per_log.open("w", encoding="utf-8") as pf:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=pf, stderr=subprocess.STDOUT)
        good = proc.returncode == 0 and m.exists()
        rec = {"gamma": g, "seed": s, "rc": proc.returncode, "ok": good,
               "minutes": round((time.time() - t0) / 60, 2), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        with status_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        ok += good
        fail += not good
        log(f"[{i:02d}/{len(todo)}] {'OK  ' if good else 'FAIL'} gamma={g} seed{s} {rec['minutes']} min")
    log(f"=== 结束：ok={ok} skip={skip} fail={fail} ===")
    return 0 if fail == 0 else 1


def report(args) -> int:
    rows = {}
    # gamma=0.20 取 A1 已有 run；其余取本批
    ref = exp_io.load_val(args.ref_roots)
    rows[REF_GAMMA] = {s: (ref.data["uc_escm/vrdr"][s][0], Path(ref.source("uc_escm/vrdr", s)))
                       for s in args.seeds if s in ref.data.get("uc_escm/vrdr", {})}
    for g in args.gammas:
        rows[g] = {}
        for s in args.seeds:
            m = run_dir(g, s) / "metrics.json"
            if m.exists():
                rows[g][s] = (json.loads(m.read_text(encoding="utf-8"))["metrics"], m)

    lines = ["# VR-DR gamma 敏感性（可选 10，val 口径）", "",
             f"- gamma={REF_GAMMA} 取自 A1：{', '.join(args.ref_roots)}；其余取自 `{RUN_BASE}`",
             f"- 种子：{list(args.seeds)}；数据 10% 档（aliccp_p10）", "",
             "| gamma | 种子 | 配置里的 gamma | " + " | ".join(n for n, _ in VAL_PATHS) + " | 末轮 imp_share |",
             "| ---: | --- | --- | " + " | ".join("---:" for _ in VAL_PATHS) + " | ---: |"]
    bad = 0
    curve = {}
    for g in sorted(rows):
        seeds = sorted(rows[g])
        decl = sorted({str(declared_gamma(p)) for _, p in rows[g].values()})
        if any(abs(float(d) - g) > 1e-9 for d in decl if d not in ("None",)):
            bad += 1
        cells = []
        for name, path in VAL_PATHS:
            vals = [exp_io.dig(rows[g][s][0], path) for s in seeds]
            m, sd = exp_io.mean_sd(vals)
            cells.append(f"{exp_io.fmt(m)}±{exp_io.fmt(sd)}")
            if name == "CVR AUC":
                curve[g] = (m, sd)
        shares = []
        for s in seeds:
            hist = exp_io.read_history(rows[g][s][1].parent)
            last = [r.get("imp_share") for r in hist if r.get("imp_share") is not None]
            if last:
                shares.append(float(last[-1]))
        share = exp_io.fmt(float(np.mean(shares)), 3) if shares else "—"
        lines.append(f"| {g:g} | {seeds} | {', '.join(decl)} | " + " | ".join(cells) + f" | {share} |")
    lines.append("")
    unknown = [g for g in rows if any(declared_gamma(p) is None for _, p in rows[g].values())]
    if unknown:
        lines.append(f"> 注意：gamma={', '.join(f'{g:g}' for g in unknown)} 的落盘配置没有 loss.gamma 字段，"
                     "只能按目录名认定，无法对盘。")
        lines.append("")
    if bad:
        lines.append(f"**[停止]** {bad} 个 gamma 档的落盘配置与目录名不符，先查启动命令，结果不能用。")
    elif curve:
        ms = [m for m, _ in curve.values()]
        sds = [sd for _, sd in curve.values() if not np.isnan(sd)]
        spread = max(ms) - min(ms)
        lines.append(f"CVR AUC 各档均值极差 {spread:.4f}；种子 sd 中位 {np.median(sds):.4f}。"
                     + ("极差小于种子 sd → 对 gamma 不敏感。" if sds and spread < np.median(sds)
                        else "极差超过种子 sd → 对 gamma 敏感，需在 5.6 节讨论取值。"))
    lines.append("")
    text = "\n".join(lines)
    print(text)
    if args.out:
        out = ROOT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"已写入 {out}")
    return 1 if bad else 0


def main() -> int:
    global ARTIFACTS, RUN_BASE, CKPT_BASE
    ap = argparse.ArgumentParser(description="VR-DR gamma 敏感性：训练 / 报告")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--gammas", default=",".join(f"{g:g}" for g in GAMMAS))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--ref-roots", nargs="+",
                    default=None, help="gamma=0.2 参照目录，默认 <artifacts-root>/runs/b_a1_p10/b5_full/uc_escm_vrdr")
    ap.add_argument("--artifacts-root", default=ARTIFACTS, help="产物根目录（替代写死的 C:/BISHE_artifacts）")
    ap.add_argument("--out", default="doc/202610-选题/实验归档/gamma敏感性.md")
    args = ap.parse_args()
    ARTIFACTS = args.artifacts_root.rstrip("/\\")
    RUN_BASE, CKPT_BASE = f"{ARTIFACTS}/runs/b_gamma", f"{ARTIFACTS}/models/b_gamma"
    if args.ref_roots is None:
        args.ref_roots = [f"{ARTIFACTS}/runs/b_a1_p10/b5_full/uc_escm_vrdr"]
    args.gammas = [float(x) for x in args.gammas.split(",") if x.strip()]
    args.seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    return report(args) if args.report else train(args)


if __name__ == "__main__":
    sys.exit(main())
