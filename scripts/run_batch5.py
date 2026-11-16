"""批次 5 全量主表启动器：6 配置 × 5 种子 = 30 run，严格串行。

定稿口径（2026-11-15，见 12 号 E52）：
1. **严格串行**：一个 run 结束才起下一个，同一时刻只有一个训练进程；
   不分片、无守护、无显存轮询拉起（三路并行会把单 run 压到 1,500 行/秒）。
2. **顺序按主对比优先级**：uc_escm 三臂（ips → dr → vrdr）→ mmoe → esmm → mlp_cvr。
3. 已完成且口径完全一致的 run 直接 SKIP（EXP / data / TE / bs / epochs / patience /
   min_delta / min_epoch 逐项回读校验，避免把旧口径产物当结果）。
4. 半截目录或口径不符的旧目录移入 `<run 根>/_stale`（移动不删除），然后重跑。
5. 每 run 独立 run/ckpt 目录；失败写 status.jsonl 后继续；每组结束打印 5 种子汇总。

用法：
    python scripts/run_batch5.py --dry-run     # 只打印顺序、目录、跳过判断
    python scripts/run_batch5.py               # 正式发车，Ctrl+C 后可直接续跑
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

EXP = "b5_full"                 # 五个带 CTR 通路的配置
EXP_MLP = "b5_full_mlp"         # mlp_cvr 无 WideMixin，te 关闭、monitor 用 CVR logloss
CKPT_ROOT = "b5_full"           # ckpt 落在 artifacts/models/b4/b5_full/<model>_<loss>/seedN
DATA = "aliccp"
TE_TABLE = "artifacts/te/aliccp_full_f6.npz"
BS = 1024
EPOCHS = 8
PATIENCE = 2
MIN_DELTA = 1e-4
SEEDS = list(range(5))

# (model, loss, exp 配置名, 早停 monitor, te 是否开启) —— 顺序即发车顺序
CONFIGS = [
    ("uc_escm", "ips", EXP, "val_ctr_auc", True),
    ("uc_escm", "dr", EXP, "val_ctr_auc", True),
    ("uc_escm", "vrdr", EXP, "val_ctr_auc", True),
    ("mmoe", "esmm", EXP, "val_ctr_auc", True),
    ("esmm", "esmm", EXP, "val_ctr_auc", True),
    ("mlp_cvr", "bce", EXP_MLP, "val_cvr_logloss", False),
]

BATCH_DIR = ROOT / "artifacts" / "runs" / "b5_serial"
LOG = BATCH_DIR / "batch.log"
STATUS = BATCH_DIR / "status.jsonl"


def run_dir(model: str, loss: str, seed: int, exp: str) -> Path:
    return ROOT / "artifacts" / "runs" / exp / f"{model}_{loss}" / f"seed{seed}"


def ckpt_dir(model: str, loss: str, seed: int) -> Path:
    return ROOT / "artifacts" / "models" / "b4" / CKPT_ROOT / f"{model}_{loss}" / f"seed{seed}"


def metrics_ok(path: Path, model: str, loss: str, seed: int, monitor: str,
               exp: str, te_enabled: bool) -> bool:
    """已完成且口径与本批次完全一致才算 SKIP。"""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        cfg = payload["config"]
        es = payload.get("early_stop") or {}
        te = cfg.get("te") or {}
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
            # 早停规则版本：候选集从 epoch 1 开始、argmax 选点
            and int(es.get("min_epoch", 0)) == 1
            # 数据与 TE 口径：全量批次不能把 10% 产物当 SKIP
            and cfg.get("data_name") == DATA
            and bool(te.get("enabled")) == te_enabled
            and (not te_enabled or te.get("tables") == TE_TABLE)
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


def build_cmd(model: str, loss: str, exp: str, seed: int, te_enabled: bool) -> list:
    cmd = [
        PY, "-u", "-m", "src.train",
        f"data={DATA}", f"model={model}", f"loss={loss}", f"exp={exp}",
        f"train.seed={seed}", f"train.batch_size={BS}", f"train.epochs={EPOCHS}",
        "train.num_workers=0", "train.device=cuda",
        f"early_stopping.patience={PATIENCE}",
        f"early_stopping.min_delta={MIN_DELTA}",
        f"train.ckpt_dir={ckpt_dir(model, loss, seed).as_posix()}",
    ]
    if te_enabled:
        cmd.append(f"te.tables={TE_TABLE}")
    return cmd


def failure_reason(per_log: Path, rc: int, mpath: Path) -> str:
    """从单 run 日志尾部提取失败原因（异常行优先），截到 400 字符。"""
    try:
        lines = per_log.read_text(encoding="utf-8", errors="replace").splitlines()
        tail = [ln.strip() for ln in lines[-40:] if ln.strip()]
    except Exception as exc:
        return f"日志不可读：{exc}"
    if not tail:
        return f"日志为空，rc={rc}，无 metrics.json" if not mpath.exists() else f"日志为空，rc={rc}"
    keys = ("traceback", "error", "exception", "assert", "cuda", "out of memory", "killed")
    hits = [ln for ln in tail if any(k in ln.lower() for k in keys)]
    picked = hits[-1] if hits else tail[-1]
    return (picked[:400] + "…") if len(picked) > 400 else picked


def move_stale(model: str, loss: str, seed: int, exp: str, rd: Path) -> Path:
    """旧目录/半截目录移入 `<run 根>/_stale`，移动不删除。"""
    stale = ROOT / "artifacts" / "runs" / exp / "_stale"
    stale.mkdir(parents=True, exist_ok=True)
    dst = stale / f"{model}_{loss}_seed{seed}_{time.strftime('%Y%m%d-%H%M%S')}"
    shutil.move(str(rd), str(dst))
    return dst


def group_summary(model: str, loss: str, exp: str, monitor: str) -> None:
    """一个配置组跑完后打印 5 种子汇总，供人工里程碑复查。"""
    rows = []
    for seed in SEEDS:
        path = run_dir(model, loss, seed, exp) / "metrics.json"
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
    parser = argparse.ArgumentParser(description="批次 5 全量：6 配置 × 5 种子，严格串行")
    parser.add_argument("--dry-run", action="store_true", help="只打印顺序、目录与跳过判断")
    parser.add_argument("--only", default="", help="只跑指定 model/loss，逗号分隔")
    parser.add_argument("--seeds", default="", help="覆盖种子列表，逗号分隔")
    parser.add_argument("--batch", default="", help="覆盖批次目录名（日志与 status.jsonl 落点）")
    args = parser.parse_args()

    global BATCH_DIR, LOG, STATUS
    if args.batch:
        BATCH_DIR = ROOT / "artifacts" / "runs" / args.batch
        LOG = BATCH_DIR / "batch.log"
        STATUS = BATCH_DIR / "status.jsonl"

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] or SEEDS
    wanted = {s.strip() for s in args.only.split(",") if s.strip()}

    todo = []
    for model, loss, exp, monitor, te_enabled in CONFIGS:
        if wanted and f"{model}/{loss}" not in wanted:
            continue
        for seed in seeds:
            todo.append((model, loss, exp, monitor, te_enabled, seed))

    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    log(f"=== 批次 5 启动（严格串行）：{len(todo)} run，dry_run={args.dry_run} ===")

    done = skipped = failed = 0
    for idx, (model, loss, exp, monitor, te_enabled, seed) in enumerate(todo, 1):
        tag = f"{model}+{loss} seed{seed}"
        rd = run_dir(model, loss, seed, exp)
        mpath = rd / "metrics.json"
        if mpath.exists() and metrics_ok(mpath, model, loss, seed, monitor, exp, te_enabled):
            skipped += 1
            log(f"[{idx:02d}/{len(todo)}] SKIP   {tag} ({rd.relative_to(ROOT).as_posix()})")
            continue
        if mpath.exists() or (rd.exists() and any(rd.iterdir())):
            if args.dry_run:
                log(f"[{idx:02d}/{len(todo)}] STALE? {tag} 目录存在但不完整/口径不符，"
                    f"正式运行会移入 {exp}/_stale")
            else:
                dst = move_stale(model, loss, seed, exp, rd)
                log(f"[{idx:02d}/{len(todo)}] STALE  {tag} 旧产物移入 {dst.name}")

        cmd = build_cmd(model, loss, exp, seed, te_enabled)
        if args.dry_run:
            log(f"[{idx:02d}/{len(todo)}] DRY    {tag} -> {rd.relative_to(ROOT).as_posix()}"
                f" | ckpt {ckpt_dir(model, loss, seed).relative_to(ROOT).as_posix()}")
            continue

        per_log = BATCH_DIR / "logs" / f"{model}_{loss}_seed{seed}.log"
        per_log.parent.mkdir(parents=True, exist_ok=True)
        log(f"[{idx:02d}/{len(todo)}] START  {tag}")
        t0 = time.time()
        with per_log.open("w", encoding="utf-8") as pf:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=pf, stderr=subprocess.STDOUT)
        dt = (time.time() - t0) / 60
        ok = proc.returncode == 0 and metrics_ok(mpath, model, loss, seed, monitor, exp, te_enabled)
        reason = "" if ok else failure_reason(per_log, proc.returncode, mpath)
        record({
            "model": model, "loss": loss, "seed": seed, "monitor": monitor,
            "exp": exp, "returncode": proc.returncode, "ok": ok,
            "minutes": round(dt, 2),
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "reason": reason,
        })
        if ok:
            done += 1
            log(f"[{idx:02d}/{len(todo)}] OK     {tag} 用时 {dt:.1f} min")
        else:
            failed += 1
            log(f"[{idx:02d}/{len(todo)}] FAIL   {tag} rc={proc.returncode} 用时 {dt:.1f} min，"
                f"原因：{reason}，已记录并继续")

        # 组尾：本配置的最后一个种子跑完就打印 5 种子汇总（失败也打，便于对账）
        last_of_group = (
            idx == len(todo)
            or (todo[idx][0], todo[idx][1], todo[idx][2]) != (model, loss, exp)
        )
        if last_of_group:
            group_summary(model, loss, exp, monitor)

    log(f"=== 批次 5 结束：ok={done} skip={skipped} fail={failed} ===")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
