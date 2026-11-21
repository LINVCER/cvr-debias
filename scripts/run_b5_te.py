"""补跑 15 个主表 run：全量 TE 表 + C1 修复 + fix15 的 vrdr 口径。

与 fix15 的差别只有 TE 表（10p_uid → full）。方法/种子/超参/早停口径完全一致：
    uc_escm × {ips, dr, vrdr} × seed 0-4
其余继承 configs/exp/b5_full.yaml（eval_split=val、monitor=val_ctr_auc、patience=2、
min_delta=1e-4、bs=1024、epochs=8、weights 全 1.0、wide_mode=frozen）。

产物落在新目录，不触碰任何已有 run：
    artifacts/runs/b5_te/b5_full/<model>_<loss>/seed<k>/
    artifacts/models/b5_te/<model>_<loss>/seed<k>/

用法：python scripts/run_b5_te.py [--dry-run] [--seeds 0,1] [--only ips,dr]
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
RUN_ROOT = "artifacts/runs/b5_te"
CKPT_ROOT = "artifacts/models/b5_te"
TE_TABLE = "artifacts/te/aliccp_full_f6.npz"
DATA = "aliccp"
BS, EPOCHS, PATIENCE, MIN_DELTA = 1024, 8, 2, 1e-4
SEEDS = list(range(5))
METHODS = ("ips", "dr", "vrdr")

BATCH_DIR = ROOT / RUN_ROOT
LOG = BATCH_DIR / "batch.log"
STATUS = BATCH_DIR / "status.jsonl"


def run_dir(loss: str, seed: int) -> Path:
    return ROOT / RUN_ROOT / EXP / f"uc_escm_{loss}" / f"seed{seed}"


def ckpt_dir(loss: str, seed: int) -> Path:
    return ROOT / CKPT_ROOT / f"uc_escm_{loss}" / f"seed{seed}"


def log(msg: str) -> None:
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def record(rec: dict) -> None:
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_cmd(loss: str, seed: int) -> list:
    return [
        PY, "-u", "-m", "src.train",
        f"data={DATA}", "model=uc_escm", f"loss={loss}", f"exp={EXP}",
        f"train.seed={seed}", f"train.batch_size={BS}", f"train.epochs={EPOCHS}",
        "train.num_workers=0", "train.device=cuda",
        f"early_stopping.patience={PATIENCE}",
        f"early_stopping.min_delta={MIN_DELTA}",
        f"te.tables={TE_TABLE}",
        f"train.run_dir={RUN_ROOT}",
        f"train.ckpt_dir={ckpt_dir(loss, seed).relative_to(ROOT).as_posix()}",
    ]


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
    ap.add_argument("--seeds", default="")
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] or SEEDS
    wanted = {s.strip() for s in args.only.split(",") if s.strip()}
    todo = [(loss, seed) for loss in METHODS if not wanted or loss in wanted for seed in seeds]

    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    log(f"=== b5_te 启动：{len(todo)} run，TE={TE_TABLE}，dry_run={args.dry_run} ===")

    ok = skip = fail = 0
    for i, (loss, seed) in enumerate(todo, 1):
        tag = f"uc_escm+{loss} seed{seed}"
        rd = run_dir(loss, seed)
        mpath = rd / "metrics.json"
        if mpath.exists():
            skip += 1
            log(f"[{i:02d}/{len(todo)}] SKIP   {tag}（已有 metrics.json）")
            continue
        cmd = build_cmd(loss, seed)
        if args.dry_run:
            log(f"[{i:02d}/{len(todo)}] DRY    {tag} -> {rd.relative_to(ROOT).as_posix()}")
            continue

        per_log = BATCH_DIR / "logs" / f"{loss}_seed{seed}.log"
        per_log.parent.mkdir(parents=True, exist_ok=True)
        log(f"[{i:02d}/{len(todo)}] START  {tag}")
        t0 = time.time()
        with per_log.open("w", encoding="utf-8") as pf:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=pf, stderr=subprocess.STDOUT)
        dt = (time.time() - t0) / 60
        good = proc.returncode == 0 and mpath.exists()
        reason = "" if good else failure_reason(per_log)
        record({"method": f"uc_escm_{loss}", "seed": seed, "rc": proc.returncode,
                "ok": good, "minutes": round(dt, 2),
                "time": time.strftime("%Y-%m-%d %H:%M:%S"), "reason": reason})
        if good:
            ok += 1
            log(f"[{i:02d}/{len(todo)}] OK     {tag} {dt:.1f} min")
        else:
            fail += 1
            log(f"[{i:02d}/{len(todo)}] FAIL   {tag} rc={proc.returncode} {dt:.1f} min 原因：{reason}")

    log(f"=== b5_te 结束：ok={ok} skip={skip} fail={fail} ===")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
