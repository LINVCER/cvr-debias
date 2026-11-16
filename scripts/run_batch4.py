"""批次 4 可续跑启动器：6 配置 × 5 种子 = 30 run。

设计要点（18 号 §3.2 / 14 号 D14）：
1. 已完成且配置匹配的 run 直接 SKIP；半截目录移入 `_stale`，避免 state_history 串台；
2. 每个 run 独立 run 目录与 ckpt 目录，互不覆盖；
3. 任一 run 失败只记录并继续，不中断整批；
4. 六配置的 patience=2 / min_delta=1e-4 / 早停 monitor 逐 run 显式传入并回读校验；
5. `--dry-run` 只打印命令与跳过判断，不启动训练。

用法：
    python scripts/run_batch4.py --dry-run
    python scripts/run_batch4.py            # 正式发车，可随时 Ctrl+C 后续跑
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

EXP = "b4_frozen_es"
BS = 1024
EPOCHS = 8
PATIENCE = 2
MIN_DELTA = 1e-4
SEEDS = list(range(5))
DATA = "aliccp_10p"   # 全量批次用 --data aliccp
TE_TABLE = ""         # 非空时显式覆盖 te.tables（全量批次必须指向全量表）

# (model, loss, exp 配置名, 早停 monitor)
CONFIGS = [
    ("mlp_cvr", "bce", "b4_frozen_es_mlp", "val_cvr_logloss"),
    ("esmm", "esmm", "b4_frozen_es", "val_ctr_auc"),
    ("mmoe", "esmm", "b4_frozen_es", "val_ctr_auc"),
    ("uc_escm", "ips", "b4_frozen_es", "val_ctr_auc"),
    ("uc_escm", "dr", "b4_frozen_es", "val_ctr_auc"),
    ("uc_escm", "vrdr", "b4_frozen_es", "val_ctr_auc"),
]

BATCH_DIR = ROOT / "artifacts" / "runs" / "b4_batch"
LOG = BATCH_DIR / "batch.log"
STATUS = BATCH_DIR / "status.jsonl"
STALE = ROOT / "artifacts" / "runs" / EXP / "_stale"


def run_dir(model: str, loss: str, seed: int) -> Path:
    return ROOT / "artifacts" / "runs" / EXP / f"{model}_{loss}" / f"seed{seed}"


def ckpt_dir(model: str, loss: str, seed: int) -> Path:
    return ROOT / "artifacts" / "models" / "b4" / EXP / f"{model}_{loss}" / f"seed{seed}"


def metrics_ok(path: Path, model: str, loss: str, seed: int, monitor: str) -> bool:
    """已完成且配置与本批次完全一致才算 SKIP，避免把旧口径产物当结果。"""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        cfg = payload["config"]
        es = payload.get("early_stop") or {}
        return (
            cfg.get("model_name") == model
            and cfg.get("loss_name") == loss
            and cfg.get("exp", {}).get("name") == EXP
            and int(cfg["train"]["seed"]) == seed
            and int(cfg["train"]["batch_size"]) == BS
            and int(cfg["train"]["epochs"]) == EPOCHS
            and bool(cfg["early_stopping"]["enabled"])
            and cfg["early_stopping"].get("monitor") == monitor
            and es.get("monitor") == monitor
            and int(es.get("patience", -1)) == PATIENCE
            and abs(float(es.get("min_delta", -1)) - MIN_DELTA) < 1e-12
            # 早停规则版本：候选集从 epoch 1 开始，选点用 argmax
            and int(es.get("min_epoch", 0)) == 1
            # 数据集与 TE 表口径：全量批次不能把 10% 产物当 SKIP
            and cfg.get("data_name") == DATA
            and (not TE_TABLE or cfg.get("te", {}).get("tables") == TE_TABLE)
        )
    except Exception:
        return False


def log(message: str) -> None:
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def record(status: dict) -> None:
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(status, ensure_ascii=False) + "\n")


def build_cmd(model: str, loss: str, exp: str, seed: int) -> list:
    cmd = [
        PY, "-u", "-m", "src.train",
        f"data={DATA}", f"model={model}", f"loss={loss}", f"exp={exp}",
        f"train.seed={seed}", f"train.batch_size={BS}", f"train.epochs={EPOCHS}",
        "train.num_workers=0", "train.device=cuda",
        f"early_stopping.patience={PATIENCE}",
        f"early_stopping.min_delta={MIN_DELTA}",
        f"train.ckpt_dir={ckpt_dir(model, loss, seed).as_posix()}",
    ]
    if TE_TABLE:
        cmd.append(f"te.tables={TE_TABLE}")
    return cmd


def failure_reason(per_log: Path, rc: int, mpath: Path) -> str:
    """从单 run 日志尾部提取失败原因，写进 status.jsonl。

    只取最后 40 行，优先挑异常行（Traceback / Error / CUDA / 断言），
    否则退回最后一条非空行；长度截到 400 字符，避免把整段栈塞进行。
    """
    tail = []
    try:
        lines = per_log.read_text(encoding="utf-8", errors="replace").splitlines()
        tail = [ln.strip() for ln in lines[-40:] if ln.strip()]
    except Exception as exc:  # 日志都没写出来时，至少记录这条
        return f"日志不可读：{exc}"
    if not tail:
        return f"日志为空，rc={rc}，无 metrics.json" if not mpath.exists() else f"日志为空，rc={rc}"
    keys = ("traceback", "error", "exception", "assert", "cuda", "out of memory", "killed")
    hits = [ln for ln in tail if any(k in ln.lower() for k in keys)]
    picked = hits[-1] if hits else tail[-1]
    return (picked[:400] + "…") if len(picked) > 400 else picked


def group_summary(model: str, loss: str, monitor: str) -> None:
    """一个配置组跑完后打印汇总，供人工里程碑复查。"""
    rows = []
    for seed in SEEDS:
        path = run_dir(model, loss, seed) / "metrics.json"
        if not path.exists():
            rows.append(f"seed{seed}: MISSING")
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        es = payload.get("early_stop") or {}
        cvr = payload.get("metrics", {}).get("cvr_click_space", {}).get("auc")
        ctcvr = payload.get("metrics", {}).get("ctcvr_exposure", {}).get("auc")
        rows.append(
            f"seed{seed}: cvr_auc={cvr} ctcvr_auc={ctcvr} "
            f"best_epoch={es.get('best_epoch')} best_{monitor}={es.get('best_value')}"
        )
    log(f"GROUP  {model}+{loss} (monitor={monitor})  " + " | ".join(rows))


def main() -> int:
    parser = argparse.ArgumentParser(description="批次 4：6 配置 × 5 种子，可续跑")
    parser.add_argument("--dry-run", action="store_true", help="只打印命令与跳过判断")
    parser.add_argument("--only", default="", help="只跑指定 model/loss，逗号分隔")
    parser.add_argument("--seeds", default="", help="覆盖种子列表，逗号分隔")
    parser.add_argument("--exp", default="", help="覆盖 exp 配置名与输出目录名（不覆盖旧批次时用）")
    parser.add_argument("--batch", default="", help="覆盖批次目录名（日志与 status.jsonl 落点）")
    parser.add_argument("--data", default="", help="覆盖数据集配置名，如 aliccp（全量）")
    parser.add_argument("--te-table", default="", help="覆盖 te.tables 路径（全量批次必须指向全量表）")
    args = parser.parse_args()

    global EXP, BATCH_DIR, LOG, STATUS, STALE, DATA, TE_TABLE
    if args.data:
        DATA = args.data
    if args.te_table:
        TE_TABLE = args.te_table
    if args.exp:
        EXP = args.exp
    if args.batch:
        BATCH_DIR = ROOT / "artifacts" / "runs" / args.batch
        LOG = BATCH_DIR / "batch.log"
        STATUS = BATCH_DIR / "status.jsonl"
    STALE = ROOT / "artifacts" / "runs" / EXP / "_stale"

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] or SEEDS
    wanted = {s.strip() for s in args.only.split(",") if s.strip()}

    todo = []
    for model, loss, exp, monitor in CONFIGS:
        if wanted and f"{model}/{loss}" not in wanted:
            continue
        for seed in seeds:
            todo.append((model, loss, args.exp or exp, monitor, seed))

    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    log(f"=== 批次 4 启动：{len(todo)} run，dry_run={args.dry_run} ===")

    done = skipped = failed = 0
    for model, loss, exp, monitor, seed in todo:
        tag = f"{model}+{loss} seed{seed}"
        rd = run_dir(model, loss, seed)
        mpath = rd / "metrics.json"
        if mpath.exists() and metrics_ok(mpath, model, loss, seed, monitor):
            skipped += 1
            log(f"SKIP   {tag}")
            continue
        if mpath.exists() or (rd.exists() and any(rd.iterdir())):
            if args.dry_run:
                log(f"STALE? {tag} 目录存在但配置不符/不完整，正式运行会移入 _stale")
            else:
                STALE.mkdir(parents=True, exist_ok=True)
                dst = STALE / f"{model}_{loss}_seed{seed}_{time.strftime('%Y%m%d-%H%M%S')}"
                shutil.move(str(rd), str(dst))
                log(f"STALE  {tag} 旧产物移入 {dst.name}")

        cmd = build_cmd(model, loss, exp, seed)
        if args.dry_run:
            log(f"DRY    {tag} :: " + " ".join(cmd))
            continue

        per_log = BATCH_DIR / "logs" / f"{model}_{loss}_seed{seed}.log"
        per_log.parent.mkdir(parents=True, exist_ok=True)
        log(f"START  {tag}")
        t0 = time.time()
        with per_log.open("w", encoding="utf-8") as pf:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=pf, stderr=subprocess.STDOUT)
        dt = (time.time() - t0) / 60
        ok = proc.returncode == 0 and metrics_ok(mpath, model, loss, seed, monitor)
        reason = "" if ok else failure_reason(per_log, proc.returncode, mpath)
        record({
            "model": model, "loss": loss, "seed": seed, "monitor": monitor,
            "returncode": proc.returncode, "ok": ok,
            "minutes": round(dt, 2),
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "reason": reason,
        })
        if ok:
            done += 1
            log(f"OK     {tag} 用时 {dt:.1f} min")
        else:
            failed += 1
            log(f"FAIL   {tag} rc={proc.returncode} 用时 {dt:.1f} min，原因：{reason}，已记录并继续")
        if ok and seed == seeds[-1]:
            group_summary(model, loss, monitor)

    log(f"=== 批次 4 结束：ok={done} skip={skipped} fail={failed} ===")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
