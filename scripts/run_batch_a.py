"""批次 A 上机：A1 训练数据 10% 抽样档（30 run）+ A2 自归一化 IPS（5 run）。

A1 与 100% 档的差别只有两处，其余（bs=1024、epochs=8、早停 patience=2 / min_delta=1e-4、
weights 全 1.0、wide_mode=frozen、monitor=val_ctr_auc）完全沿用 b5_full：
    data=aliccp_p10（uid 谓词：uid%100>=5 且 splitmix64(uid)%100<10）
    te.tables=artifacts/te/aliccp_p10_f6.npz（在 10% 抽样后的 train 上重建）

A2 在全量数据上跑 uc_escm+snips（分母 n → Σ(o/ẽ)），5 个种子。

产物（E 盘点位已满，剩余批次输出到 C 盘；2026-12-01 起生效）：
    C:/BISHE_artifacts/runs/b_a1_p10/b5_full/<model>_<loss>/seed<k>/
    C:/BISHE_artifacts/runs/b_a1_p10/b5_full_mlp/mlp_cvr_bce/seed<k>/（mlp_cvr 专用 exp）
    C:/BISHE_artifacts/runs/b_snips/b5_full/uc_escm_snips/seed<k>/
    C:/BISHE_artifacts/models/b_a1_p10|b_snips/...
E 盘已有的 9 个 run 与旧产物保持原样，不回迁、不改写。

用法：python scripts/run_batch_a.py [--dry-run] [--limit N] [--seeds 0,1] [--stage a1|a2|all]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PY = os.environ.get("PYTHON", sys.executable)
_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent if _HERE.name == "scripts" else _HERE

EXP = "b5_full"
# mlp_cvr 无 WideMixin，接不了 b5_full 的 model.wide_mode=frozen，
# 与 100% 档（b5_full_mlp）保持一致：te/calibration 关闭、早停 monitor=val_cvr_logloss。
MLP_EXP = "b5_full_mlp"
BS, EPOCHS, PATIENCE, MIN_DELTA = 1024, 8, 2, 1e-4
SEEDS = list(range(5))

A1_ROOT = "C:/BISHE_artifacts/runs/b_a1_p10"
A1_CKPT = "C:/BISHE_artifacts/models/b_a1_p10"
A1_TE = "artifacts/te/aliccp_p10_f6.npz"
A1_DATA = "aliccp_p10"

A2_ROOT = "C:/BISHE_artifacts/runs/b_snips"
A2_CKPT = "C:/BISHE_artifacts/models/b_snips"
A2_TE = "artifacts/te/aliccp_full_f6.npz"
A2_DATA = "aliccp"

# (stage, run_root, ckpt_root, data, model, loss, te_table)
A1_JOBS = [
    ("a1", A1_ROOT, A1_CKPT, A1_DATA, "uc_escm", "ips", A1_TE),
    ("a1", A1_ROOT, A1_CKPT, A1_DATA, "uc_escm", "dr", A1_TE),
    ("a1", A1_ROOT, A1_CKPT, A1_DATA, "uc_escm", "vrdr", A1_TE),
    ("a1", A1_ROOT, A1_CKPT, A1_DATA, "mmoe", "esmm", A1_TE),
    ("a1", A1_ROOT, A1_CKPT, A1_DATA, "esmm", "esmm", A1_TE),
    ("a1", A1_ROOT, A1_CKPT, A1_DATA, "mlp_cvr", "bce", A1_TE),
]
A2_JOBS = [
    ("a2", A2_ROOT, A2_CKPT, A2_DATA, "uc_escm", "snips", A2_TE),
]


def jobs_for(stage: str) -> list:
    groups = A1_JOBS if stage == "a1" else A2_JOBS if stage == "a2" else A1_JOBS + A2_JOBS
    return [(j, seed) for j in groups for seed in SEEDS]


def exp_for(model: str) -> str:
    return MLP_EXP if model == "mlp_cvr" else EXP


def run_dir(job, seed: int) -> Path:
    _, root, _, _, model, loss, _ = job
    return ROOT / root / exp_for(model) / f"{model}_{loss}" / f"seed{seed}"


def legacy_run_dir(job, seed: int) -> Path:
    """E 盘旧产物位置：仅用于识别已完成的 run，避免重训/覆盖。"""
    _, root, _, _, model, loss, _ = job
    rel = Path(root)
    try:
        rel = rel.relative_to("C:/BISHE_artifacts")
    except ValueError:
        return None
    return ROOT / "artifacts" / rel / exp_for(model) / f"{model}_{loss}" / f"seed{seed}"


def build_cmd(job, seed: int) -> list:
    _, root, ckpt_root, data, model, loss, te = job
    cmd = [
        PY, "-u", "-m", "src.train",
        f"data={data}", f"model={model}", f"loss={loss}", f"exp={exp_for(model)}",
        f"train.seed={seed}", f"train.batch_size={BS}", f"train.epochs={EPOCHS}",
        "train.num_workers=0", "train.device=cuda",
        f"early_stopping.patience={PATIENCE}",
        f"early_stopping.min_delta={MIN_DELTA}",
        f"te.tables={te}",
        f"train.run_dir={root}",
        f"train.ckpt_dir={(Path(ckpt_root) / f'{model}_{loss}' / f'seed{seed}').as_posix()}",
    ]
    if model == "mlp_cvr":
        # mlp_cvr 没有 wide 头：与 100% 档一致，TE 不启用（表路径仅留痕）
        cmd.append("te.enabled=false")
    return cmd


def failure_reason(per_log: Path) -> str:
    try:
        lines = per_log.read_text(encoding="utf-8", errors="replace").splitlines()
        tail = [ln.strip() for ln in lines[-40:] if ln.strip()]
    except Exception as exc:
        return f"日志不可读：{exc}"
    if not tail:
        return "日志为空"
    keys = ("traceback", "error", "exception", "assert", "cuda", "out of memory", "killed")
    hits = [ln for ln in tail if any(k in ln.lower() for k in keys)]
    picked = hits[-1] if hits else tail[-1]
    return (picked[:400] + "…") if len(picked) > 400 else picked


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 个 job（冒烟/计时用）")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--stage", default="all", choices=("a1", "a2", "all"))
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] or SEEDS
    todo = [(j, s) for j, s in jobs_for(args.stage) if s in seeds]
    if args.limit:
        todo = todo[: args.limit]

    base = ROOT / (A1_ROOT if args.stage != "a2" else A2_ROOT)
    base.mkdir(parents=True, exist_ok=True)
    log_path = base / "batch.log"
    status_path = base / "status.jsonl"

    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    log(f"=== 批次 A 启动：{len(todo)} run，stage={args.stage}，dry_run={args.dry_run} ===")

    ok = skip = fail = 0
    for i, (job, seed) in enumerate(todo, 1):
        stage, _, _, data, model, loss, te = job
        tag = f"{stage}:{model}+{loss} seed{seed} data={data}"
        rd = run_dir(job, seed)
        mpath = rd / "metrics.json"
        lrd = legacy_run_dir(job, seed)
        if mpath.exists() or (lrd is not None and (lrd / "metrics.json").exists()):
            skip += 1
            log(f"[{i:02d}/{len(todo)}] SKIP   {tag}（已有 metrics.json）")
            continue
        cmd = build_cmd(job, seed)
        if args.dry_run:
            try:
                shown = rd.relative_to(ROOT).as_posix()
            except ValueError:
                shown = rd.as_posix()
            log(f"[{i:02d}/{len(todo)}] DRY    {tag} te={te} -> {shown}")
            continue

        per_log = base / "logs" / f"{model}_{loss}_seed{seed}.log"
        per_log.parent.mkdir(parents=True, exist_ok=True)
        log(f"[{i:02d}/{len(todo)}] START  {tag}")
        t0 = time.time()
        with per_log.open("w", encoding="utf-8") as pf:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=pf, stderr=subprocess.STDOUT)
        dt = (time.time() - t0) / 60
        good = proc.returncode == 0 and mpath.exists()
        reason = "" if good else failure_reason(per_log)
        rec = {"stage": stage, "model": model, "loss": loss, "seed": seed,
               "rc": proc.returncode, "ok": good, "minutes": round(dt, 2),
               "time": time.strftime("%Y-%m-%d %H:%M:%S"), "reason": reason}
        with status_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if good:
            ok += 1
            log(f"[{i:02d}/{len(todo)}] OK     {tag} {dt:.1f} min")
        else:
            fail += 1
            log(f"[{i:02d}/{len(todo)}] FAIL   {tag} rc={proc.returncode} {dt:.1f} min 原因：{reason}")

    log(f"=== 批次 A 结束：ok={ok} skip={skip} fail={fail} ===")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
