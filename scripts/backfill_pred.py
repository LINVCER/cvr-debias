"""主表预测回填：对已完成的 b5 run 做纯前向 dump，不重训。

产物与 eval 路径一致：`<run>/pred/val.npz`（ctr/cvr/imp/click/conv[/propensity]）
与 `pred/val_diag.json`。用于后续样本级 bootstrap。

用法：
    python scripts/backfill_pred.py --dry-run
    python scripts/backfill_pred.py
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PY = os.environ.get("PYTHON", sys.executable)
ROOT = Path(__file__).resolve().parents[1]

BS = 1024
TE_TABLE = "artifacts/te/aliccp_full_f6.npz"
# (exp, model, loss, te 是否开启)，与 run_batch5.py 的 CONFIGS 一致
CONFIGS = [
    ("b5_full", "uc_escm", "ips", True),
    ("b5_full", "uc_escm", "dr", True),
    ("b5_full", "uc_escm", "vrdr", True),
    ("b5_full", "mmoe", "esmm", True),
    ("b5_full", "esmm", "esmm", True),
    ("b5_full_mlp", "mlp_cvr", "bce", False),
]
SEEDS = list(range(5))

OUT = ROOT / "artifacts" / "runs" / "b5_backfill"
LOG = OUT / "backfill.log"
STATUS = OUT / "status.jsonl"


def run_dir(exp, model, loss, seed):
    return ROOT / "artifacts" / "runs" / exp / f"{model}_{loss}" / f"seed{seed}"


def ckpt_path(exp, model, loss, seed):
    root = "b5_full"   # mlp 的 ckpt 也落在 b5_full 根下
    return (ROOT / "artifacts" / "models" / "b4" / root
            / f"{model}_{loss}" / f"seed{seed}" / f"{model}_{loss}_seed{seed}.pt")


def log(msg):
    OUT.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    todo = []
    for exp, model, loss, te in CONFIGS:
        for seed in SEEDS:
            rd = run_dir(exp, model, loss, seed)
            if not (rd / "metrics.json").exists():
                log(f"SKIP(no metrics) {exp}/{model}_{loss}/seed{seed}")
                continue
            if (rd / "pred" / "val.npz").exists():
                continue
            todo.append((exp, model, loss, seed, te))

    log(f"=== 待回填 {len(todo)} 个 run，dry_run={args.dry_run} ===")
    ok = fail = 0
    for i, (exp, model, loss, seed, te) in enumerate(todo, 1):
        tag = f"{exp}/{model}_{loss}/seed{seed}"
        ck = ckpt_path(exp, model, loss, seed)
        if not ck.exists():
            log(f"[{i:02d}/{len(todo)}] NO_CKPT {tag} -> {ck}")
            fail += 1
            continue
        cmd = [
            PY, "-u", "-m", "src.train",
            "data=aliccp", f"model={model}", f"loss={loss}", f"exp={exp}",
            f"train.seed={seed}", f"train.batch_size={BS}",
            "train.num_workers=0", "train.device=cuda",
            f"train.ckpt_dir={ck.parent.as_posix()}",
            "--predict-only",
        ]
        if te:
            cmd.insert(-1, f"te.tables={TE_TABLE}")
        if args.dry_run:
            log(f"[{i:02d}/{len(todo)}] DRY {tag}")
            continue

        per = OUT / "logs" / f"{model}_{loss}_seed{seed}.log"
        per.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with per.open("w", encoding="utf-8") as pf:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=pf, stderr=subprocess.STDOUT).returncode
        dt = (time.time() - t0) / 60
        good = rc == 0 and (run_dir(exp, model, loss, seed) / "pred" / "val.npz").exists()
        with STATUS.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"tag": tag, "rc": rc, "ok": good,
                                "minutes": round(dt, 2)}, ensure_ascii=False) + "\n")
        if good:
            ok += 1
            log(f"[{i:02d}/{len(todo)}] OK   {tag} {dt:.1f} min")
        else:
            fail += 1
            tail = per.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-3:]
            log(f"[{i:02d}/{len(todo)}] FAIL {tag} rc={rc} | {' / '.join(tail)[:300]}")
    log(f"=== 回填结束 ok={ok} fail={fail} ===")


if __name__ == "__main__":
    sys.exit(main())
