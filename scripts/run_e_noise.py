"""受控 ẽ 实验：2 臂 × 3 方法 × 3 种子 = 18 run，严格串行。

数据 / 切分 / 标签 / 噪声实现全部不动，只把 `data.e_noise` 指向预先生成并标定好的
逐行噪声（`outputs/semisynth/seed0_10p/e_noise/<arm>/train.npy`），训练时加在
倾向得分用的 ctr logit 上（见 train.compute_loss）。

用法：
    python scripts/run_e_noise.py --dry-run
    python scripts/run_e_noise.py
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PY = os.environ.get("PYTHON", sys.executable)
ROOT = Path(__file__).resolve().parents[1]

BETA = "beta_2"
EXP = "c5_b5"
ARMS = ["e_noise_x075", "e_noise_x068"]
METHODS = ["ips", "dr", "vrdr"]
SEEDS = [0, 1, 2]
BS, EPOCHS, PATIENCE, MIN_DELTA = 1024, 8, 2, 1e-4
LABELS = "outputs/semisynth/seed0_10p"

BATCH = ROOT / "artifacts" / "runs" / "c5" / BETA / "e_noise_batch"
LOG = BATCH / "batch.log"
STATUS = BATCH / "status.jsonl"


def run_dir(arm: str, loss: str, seed: int) -> Path:
    return ROOT / "artifacts" / "runs" / "c5" / BETA / arm / EXP / f"uc_escm_{loss}" / f"seed{seed}"


def ckpt_dir(arm: str, loss: str, seed: int) -> Path:
    return ROOT / "artifacts" / "models" / "c5" / BETA / arm / f"uc_escm_{loss}" / f"seed{seed}"


def noise_path(arm: str) -> str:
    return f"{LABELS}/e_noise/{arm}/train.npy"


def build_cmd(arm: str, loss: str, seed: int) -> list:
    return [
        PY, "-u", "-m", "src.train",
        "data=semisynth", "model=uc_escm", f"loss={loss}", f"exp={EXP}",
        f"data.labels={LABELS}", f"data.beta_dir={BETA}",
        f"data.e_noise={noise_path(arm)}",
        f"train.seed={seed}", f"train.batch_size={BS}", f"train.epochs={EPOCHS}",
        "train.num_workers=0", "train.device=cuda", "train.eval_split=test",
        f"early_stopping.patience={PATIENCE}", f"early_stopping.min_delta={MIN_DELTA}",
        f"train.run_dir={(ROOT / 'artifacts' / 'runs' / 'c5' / BETA / arm).as_posix()}",
        f"train.ckpt_dir={ckpt_dir(arm, loss, seed).as_posix()}",
    ]


def ok_run(mpath: Path, arm: str, loss: str, seed: int) -> bool:
    try:
        p = json.loads(mpath.read_text(encoding="utf-8"))
        cfg = p["config"]
        return (
            cfg.get("model_name") == "uc_escm" and cfg.get("loss_name") == loss
            and int(cfg["train"]["seed"]) == seed
            and int(cfg["train"]["batch_size"]) == BS
            and bool(cfg["early_stopping"]["enabled"])
            and cfg["early_stopping"].get("monitor") == "val_ctr_auc"
            and cfg.get("train", {}).get("eval_split") == "test"
            and (cfg.get("data") or {}).get("e_noise") == noise_path(arm)
        )
    except Exception:
        return False


def log(msg: str) -> None:
    BATCH.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    wanted = {s.strip() for s in args.only.split(",") if s.strip()}

    todo = [(a, m, s) for a in ARMS for m in METHODS for s in SEEDS
            if not wanted or f"{a}/{m}" in wanted]
    BATCH.mkdir(parents=True, exist_ok=True)
    log(f"=== 受控 ẽ 启动（严格串行）：{len(todo)} run，dry={args.dry_run} ===")

    done = skipped = failed = 0
    for i, (arm, loss, seed) in enumerate(todo, 1):
        tag = f"{arm} uc_escm+{loss} seed{seed}"
        rd = run_dir(arm, loss, seed)
        mpath = rd / "metrics.json"
        if mpath.exists() and ok_run(mpath, arm, loss, seed):
            skipped += 1
            log(f"[{i:02d}/{len(todo)}] SKIP  {tag}")
            continue
        if rd.exists() and any(rd.iterdir()) and not args.dry_run:
            stale = BATCH / "_stale"
            stale.mkdir(parents=True, exist_ok=True)
            shutil.move(str(rd), str(stale / f"{arm}_{loss}_seed{seed}_{time.strftime('%H%M%S')}"))
            log(f"[{i:02d}/{len(todo)}] STALE {tag} 旧产物移入 _stale")
        if args.dry_run:
            log(f"[{i:02d}/{len(todo)}] DRY   {tag} → {rd.relative_to(ROOT).as_posix()}")
            continue
        per = BATCH / "logs" / f"{arm}_{loss}_seed{seed}.log"
        per.parent.mkdir(parents=True, exist_ok=True)
        log(f"[{i:02d}/{len(todo)}] START {tag}")
        t0 = time.time()
        with per.open("w", encoding="utf-8") as pf:
            rc = subprocess.run(build_cmd(arm, loss, seed), cwd=ROOT, stdout=pf,
                                stderr=subprocess.STDOUT).returncode
        dt = (time.time() - t0) / 60
        ok = rc == 0 and ok_run(mpath, arm, loss, seed)
        with STATUS.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"arm": arm, "loss": loss, "seed": seed, "rc": rc,
                                "ok": ok, "minutes": round(dt, 2)}, ensure_ascii=False) + "\n")
        if ok:
            done += 1
            log(f"[{i:02d}/{len(todo)}] OK    {tag} {dt:.1f} min")
        else:
            failed += 1
            log(f"[{i:02d}/{len(todo)}] FAIL  {tag} rc={rc} {dt:.1f} min，见 {per.name}")

    log(f"=== 结束：ok={done} skip={skipped} fail={failed} ===")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
