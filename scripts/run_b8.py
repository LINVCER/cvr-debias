"""B8 倾向质量扫描启动器：3 个噪声臂 × 4 方法 × 3 种子 = 36 run，严格串行。

口径（2026-11-21 定稿）：
1. 臂 = 生成器在 g 上注入的高斯噪声 σ（0.5 / 1.0 / 1.5），噪声实现由
   (seed=0, stream=2, σ) 钉死，臂内所有方法与训练种子共用同一实现；
   因此横轴 x = AUC(ẽ, π_true) 在臂内不随训练种子漂移，误差棒只含训练波动。
2. 数据：outputs/semisynth/b8_s05|s10|s15（β=2，train/val/test 三分，train π̄=4%）。
3. 上报 split = test；val 只做早停与 T/τ；TE 关闭；纠偏权重用估计倾向（= x 轴要量的对象）。
4. B7 两臂是这条曲线的两个端点：pi_true（x=1.00）与 pi_est（实测 ≈0.849）。
5. 严格串行、SKIP 校验、半截目录移入 _stale。

用法：
    python scripts/run_b8.py --dry-run
    python scripts/run_b8.py --arms s05            # 先跑一个臂观察 x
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
_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent if _HERE.name == "scripts" else _HERE

DATA = "semisynth"
BETA = "beta_2"
BS = 1024
EPOCHS = 8
PATIENCE = 2
MIN_DELTA = 1e-4
SEEDS = [0, 1, 2]

ARMS = {
    "s05": ("outputs/semisynth/b8_s05", 0.5),
    "s10": ("outputs/semisynth/b8_s10", 1.0),
    "s15": ("outputs/semisynth/b8_s15", 1.5),
}
CONFIGS = [
    ("uc_escm", "ips", "c5_b5", "val_ctr_auc"),
    ("uc_escm", "dr", "c5_b5", "val_ctr_auc"),
    ("uc_escm", "vrdr", "c5_b5", "val_ctr_auc"),
    ("mlp_cvr", "bce", "c5_b5_mlp", "val_cvr_logloss"),
]

BATCH_DIR = ROOT / "artifacts" / "runs" / "c5_b8_serial"
LOG = BATCH_DIR / "batch.log"
STATUS = BATCH_DIR / "status.jsonl"


def run_root(arm: str) -> Path:
    return ROOT / "artifacts" / "runs" / "c5" / BETA / f"b8_{arm}"


def run_dir(arm, model, loss, exp, seed) -> Path:
    return run_root(arm) / exp / f"{model}_{loss}" / f"seed{seed}"


def ckpt_dir(arm, model, loss, seed) -> Path:
    return (ROOT / "artifacts" / "models" / "c5" / BETA / f"b8_{arm}"
            / f"{model}_{loss}" / f"seed{seed}")


def metrics_ok(path: Path, arm, model, loss, seed, monitor, exp) -> bool:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        cfg = payload["config"]
        es = payload.get("early_stop") or {}
        te = cfg.get("te") or {}
        data = cfg.get("data") or {}
        return (
            cfg.get("model_name") == model
            and cfg.get("loss_name") == loss
            and cfg.get("exp", {}).get("name") == exp
            and int(cfg["train"]["seed"]) == seed
            and int(cfg["train"]["batch_size"]) == BS
            and int(cfg["train"]["epochs"]) == EPOCHS
            and bool(cfg["early_stopping"]["enabled"])
            and cfg["early_stopping"].get("monitor") == monitor
            and es.get("monitor") == monitor
            and int(es.get("patience", -1)) == PATIENCE
            and abs(float(es.get("min_delta", -1)) - MIN_DELTA) < 1e-12
            and int(es.get("min_epoch", 0)) == 1
            and cfg.get("data_name") == DATA
            and data.get("labels") == ARMS[arm][0]
            and data.get("beta_dir") == BETA
            and cfg["train"].get("eval_split") == "test"
            and payload.get("eval_split") == "test"
            and not bool(te.get("enabled"))
            and str(data.get("propensity_source", "estimated")) == "estimated"
        )
    except Exception:
        return False


def log(msg: str) -> None:
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def build_cmd(arm, model, loss, exp, seed) -> list:
    return [
        PY, "-u", "-m", "src.train",
        f"data={DATA}", f"model={model}", f"loss={loss}", f"exp={exp}",
        f"data.labels={ARMS[arm][0]}", f"data.beta_dir={BETA}",
        f"train.seed={seed}", f"train.batch_size={BS}", f"train.epochs={EPOCHS}",
        "train.num_workers=0", "train.device=cuda", "train.eval_split=test",
        f"early_stopping.patience={PATIENCE}",
        f"early_stopping.min_delta={MIN_DELTA}",
        f"train.run_dir={run_root(arm).as_posix()}",
        f"train.ckpt_dir={ckpt_dir(arm, model, loss, seed).as_posix()}",
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description="B8 倾向质量扫描：3 臂 × 4 方法 × 3 种子")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--arms", default="", help="逗号分隔，s05/s10/s15")
    ap.add_argument("--seeds", default="")
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()] or list(ARMS)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] or SEEDS
    todo = [(a, m, l, e, mo, s) for a in arms for m, l, e, mo in CONFIGS for s in seeds]

    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    log(f"=== B8 启动（严格串行）：{len(todo)} run，arms={arms}，dry_run={args.dry_run} ===")
    done = skipped = failed = 0
    for idx, (arm, model, loss, exp, monitor, seed) in enumerate(todo, 1):
        tag = f"b8_{arm} {model}+{loss} seed{seed}"
        rd = run_dir(arm, model, loss, exp, seed)
        mpath = rd / "metrics.json"
        if mpath.exists() and metrics_ok(mpath, arm, model, loss, seed, monitor, exp):
            skipped += 1
            log(f"[{idx:02d}/{len(todo)}] SKIP   {tag}")
            continue
        if rd.exists() and any(rd.iterdir()) and not args.dry_run:
            stale = run_root(arm) / "_stale"
            stale.mkdir(parents=True, exist_ok=True)
            dst = stale / f"{model}_{loss}_seed{seed}_{time.strftime('%Y%m%d-%H%M%S')}"
            shutil.move(str(rd), str(dst))
            log(f"[{idx:02d}/{len(todo)}] STALE  {tag} → {dst.name}")
        if not (ROOT / ARMS[arm][0] / "manifest.json").exists():
            log(f"[{idx:02d}/{len(todo)}] MISSING_DATA {tag}：{ARMS[arm][0]} 未生成，跳过")
            failed += 1
            continue
        cmd = build_cmd(arm, model, loss, exp, seed)
        if args.dry_run:
            log(f"[{idx:02d}/{len(todo)}] DRY    {tag} -> {rd.relative_to(ROOT).as_posix()}")
            continue

        per = BATCH_DIR / "logs" / f"b8_{arm}_{model}_{loss}_seed{seed}.log"
        per.parent.mkdir(parents=True, exist_ok=True)
        log(f"[{idx:02d}/{len(todo)}] START  {tag}")
        t0 = time.time()
        with per.open("w", encoding="utf-8") as pf:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=pf, stderr=subprocess.STDOUT).returncode
        dt = (time.time() - t0) / 60
        ok = rc == 0 and metrics_ok(mpath, arm, model, loss, seed, monitor, exp)
        with STATUS.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"arm": arm, "model": model, "loss": loss, "seed": seed,
                                "rc": rc, "ok": ok, "minutes": round(dt, 2),
                                "time": time.strftime("%Y-%m-%d %H:%M:%S")},
                               ensure_ascii=False) + "\n")
        if ok:
            done += 1
            log(f"[{idx:02d}/{len(todo)}] OK     {tag} 用时 {dt:.1f} min")
        else:
            failed += 1
            tail = per.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-3:]
            log(f"[{idx:02d}/{len(todo)}] FAIL   {tag} rc={rc} 用时 {dt:.1f} min | "
                + " / ".join(tail)[:400])

    log(f"=== B8 结束：ok={done} skip={skipped} fail={failed} ===")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
