"""C5 半合成主实验启动器：2 个 β × 4 方法 × 3 种子，严格串行。

口径（2026-11-20 定稿）：
1. 条件：beta_0（MCAR 自检）与 beta_2（主对比条件）。
2. 方法：mlp_cvr/bce、uc_escm/ips、uc_escm/dr、uc_escm/vrdr。
3. 上报 split = test；val 只做早停与温度 T / 截断 τ 的拟合（train.py 对 semisynth 强制）。
4. 严格串行：一个 run 结束才起下一个；已完成的同口径 run 直接 SKIP；
   半截目录或口径不符的旧目录移入 `<beta>/_stale`（移动不删除）。
5. 每 run 独立 run/ckpt 目录：run_dir = artifacts/runs/c5/<beta>/<exp>/<model>_<loss>/seedN，
   ckpt = artifacts/models/c5/<beta>/<model>_<loss>/seedN。

用法：
    python scripts/run_c5.py --dry-run
    python scripts/run_c5.py                      # 正式发车，Ctrl+C 后可续跑
    python scripts/run_c5.py --betas beta_0       # 只跑一个条件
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
LABELS = "outputs/semisynth/seed0_10p"
BS = 1024
EPOCHS = 8
PATIENCE = 2
MIN_DELTA = 1e-4
SEEDS = [0, 1, 2]

# (beta 目录名, model, loss, exp 配置名, 早停 monitor)
# 顺序：主 β=2 先行（详细对比表的头条条件），β=0（MCAR 自检）随后；
# 12 个 run 的既定清单是单个条件，两个条件共 24 个。
BETAS = [("beta_2", "beta_2"), ("beta_0", "beta_0")]
CONFIGS = [
    ("uc_escm", "ips", "c5_b5", "val_ctr_auc"),
    ("uc_escm", "dr", "c5_b5", "val_ctr_auc"),
    ("uc_escm", "vrdr", "c5_b5", "val_ctr_auc"),
    ("mlp_cvr", "bce", "c5_b5_mlp", "val_cvr_logloss"),
]

# 消融 suite：DR 的 detach_imp=false，只在 β=2 上跑 3 种子（主表 ips/dr 差异的归因）
SUITES = {
    "main": CONFIGS,
    "nodetach": [("uc_escm", "dr", "c5_dr_nodetach", "val_ctr_auc")],
    # B7-a：纠偏权重换成生成器落盘的真实 π_β；B7-b（estimated 臂）复用 c5_b5 的 β=2 三个种子
    "b7_logged": [
        ("uc_escm", "ips", "c5_b7", "val_ctr_auc"),
        ("uc_escm", "dr", "c5_b7", "val_ctr_auc"),
        ("uc_escm", "vrdr", "c5_b7", "val_ctr_auc"),
    ],
    # B1 自检：β=0 固定 1 轮（= β>0 的 best_epoch 中位数），关闭早停消除选点噪声
    "b0_fixed": [
        ("uc_escm", "ips", "c5_b0_fixed", "val_ctr_auc"),
        ("uc_escm", "dr", "c5_b0_fixed", "val_ctr_auc"),
        ("uc_escm", "vrdr", "c5_b0_fixed", "val_ctr_auc"),
        ("mlp_cvr", "bce", "c5_b0_fixed_mlp", "val_cvr_logloss"),
    ],
}
SUITE_BETAS = {
    "main": [b for b, _ in BETAS],
    "nodetach": ["beta_2"],
    "b7_logged": ["beta_2"],
    "b0_fixed": ["beta_0"],
}
SUITE_DETACH = {"main": True, "nodetach": False, "b7_logged": True, "b0_fixed": True}
# 纠偏权重用的倾向来源；main/nodetach 走估计倾向，b7_logged 走真实 π_β
SUITE_PROPENSITY = {"main": "estimated", "nodetach": "estimated",
                    "b7_logged": "logged", "b0_fixed": "estimated"}
# 固定轮次 suite 的轮数；None 表示按早停选点
SUITE_FIXED_EPOCHS = {"main": None, "nodetach": None, "b7_logged": None, "b0_fixed": 1}

BATCH_DIR = ROOT / "artifacts" / "runs" / "c5_serial"
LOG = BATCH_DIR / "batch.log"
STATUS = BATCH_DIR / "status.jsonl"


def run_dir(beta: str, model: str, loss: str, exp: str, seed: int) -> Path:
    return ROOT / "artifacts" / "runs" / "c5" / beta / exp / f"{model}_{loss}" / f"seed{seed}"


def ckpt_dir(beta: str, model: str, loss: str, seed: int, exp: str = "") -> Path:
    # 带上 exp：同一 β 下 c5_b5 与 c5_b7 的 ckpt 不能互相覆盖（predict-only 会读这个路径）
    root = ROOT / "artifacts" / "models" / "c5" / beta
    if exp:
        root = root / exp
    return root / f"{model}_{loss}" / f"seed{seed}"


def metrics_ok(path: Path, beta: str, model: str, loss: str, seed: int,
               monitor: str, exp: str, detach: bool = True,
               propensity: str = "estimated", fixed_epochs: int | None = None) -> bool:
    """已完成且口径与本批次完全一致才算 SKIP。"""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        cfg = payload["config"]
        es = payload.get("early_stop") or {}
        te = cfg.get("te") or {}
        # 固定轮次的 suite 关闭早停，只校验 epochs；其余 suite 校验整套早停口径
        if fixed_epochs is None:
            es_block = (
                bool(cfg["early_stopping"]["enabled"])
                and cfg["early_stopping"].get("monitor") == monitor
                and es.get("monitor") == monitor
                and int(es.get("patience", -1)) == PATIENCE
                and abs(float(es.get("min_delta", -1)) - MIN_DELTA) < 1e-12
                and int(es.get("min_epoch", 0)) == 1
            )
        else:
            es_block = (
                not bool(cfg["early_stopping"]["enabled"])
                and int(cfg["train"]["epochs"]) == fixed_epochs
            )
        return (
            cfg.get("model_name") == model
            and cfg.get("loss_name") == loss
            and cfg.get("exp", {}).get("name") == exp
            and int(cfg["train"]["seed"]) == seed
            and int(cfg["train"]["batch_size"]) == BS
            and (fixed_epochs is not None or int(cfg["train"]["epochs"]) == EPOCHS)
            and es_block
            and cfg.get("data_name") == DATA
            and (cfg.get("data") or {}).get("beta_dir") == beta
            and cfg["train"].get("eval_split") == "test"
            and payload.get("eval_split") == "test"
            and not bool(te.get("enabled"))
            # detach 开关必须与本 suite 一致，否则会把主表 run 当消融 run 跳过
            and bool((cfg.get("loss") or {}).get("detach_imp", True)) == detach
            # 倾向来源同理：估计倾向与真实 π_β 的 run 不能互相顶替
            and str((cfg.get("data") or {}).get("propensity_source", "estimated")) == propensity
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


def build_cmd(beta: str, model: str, loss: str, exp: str, seed: int,
              propensity: str = "estimated", epochs: int = EPOCHS) -> list:
    cmd = [
        PY, "-u", "-m", "src.train",
        f"data={DATA}", f"model={model}", f"loss={loss}", f"exp={exp}",
        f"data.labels={LABELS}", f"data.beta_dir={beta}",
        f"train.seed={seed}", f"train.batch_size={BS}", f"train.epochs={epochs}",
        "train.num_workers=0", "train.device=cuda", "train.eval_split=test",
        f"early_stopping.patience={PATIENCE}",
        f"early_stopping.min_delta={MIN_DELTA}",
        f"train.run_dir={(ROOT / 'artifacts' / 'runs' / 'c5' / beta).as_posix()}",
        f"train.ckpt_dir={ckpt_dir(beta, model, loss, seed, exp).as_posix()}",
    ]
    if propensity != "estimated":
        # B7-a：纠偏权重改用 beta_<β>/<split>.parquet 里生成器落盘的真实 π_β
        cmd.append(f"data.propensity_source={propensity}")
    return cmd


def failure_reason(per_log: Path, rc: int, mpath: Path) -> str:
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


def move_stale(beta: str, model: str, loss: str, seed: int, exp: str, rd: Path) -> Path:
    stale = ROOT / "artifacts" / "runs" / "c5" / beta / "_stale"
    stale.mkdir(parents=True, exist_ok=True)
    dst = stale / f"{model}_{loss}_seed{seed}_{time.strftime('%Y%m%d-%H%M%S')}"
    shutil.move(str(rd), str(dst))
    return dst


def group_summary(beta: str, model: str, loss: str, exp: str, monitor: str) -> None:
    rows = []
    for seed in SEEDS:
        path = run_dir(beta, model, loss, exp, seed) / "metrics.json"
        if not path.exists():
            rows.append(f"seed{seed}: MISSING")
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        m = payload.get("metrics") or {}
        es = payload.get("early_stop") or {}
        cvr = (m.get("cvr_click_space") or {}).get("auc")
        bias = (m.get("bias_vs_pstar") or {}).get("bias")
        mse = (m.get("bias_vs_pstar") or {}).get("mse")
        corr = (m.get("corr_ctr_cvr") or {}).get("logit_pearson")
        rows.append(
            f"seed{seed}: cvr_auc={cvr} bias={bias} mse={mse} corr={corr} "
            f"ep={es.get('best_epoch')}"
        )
    log(f"GROUP  {beta} {model}+{loss} (monitor={monitor})  " + " | ".join(rows))


def main() -> int:
    parser = argparse.ArgumentParser(description="C5 半合成主实验：2 β × 4 方法 × 3 种子")
    parser.add_argument("--dry-run", action="store_true", help="只打印顺序、目录与跳过判断")
    parser.add_argument("--only", default="", help="只跑指定 model/loss，逗号分隔")
    parser.add_argument("--seeds", default="", help="覆盖种子列表，逗号分隔")
    parser.add_argument("--betas", default="", help="只跑指定 β 目录名，逗号分隔")
    parser.add_argument("--suite", default="main", choices=sorted(SUITES),
                        help="main = 4 方法 × 3 种子；nodetach = DR 消融；b7_logged = B7 真实 π 臂")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] or SEEDS
    wanted = {s.strip() for s in args.only.split(",") if s.strip()}
    betas = [b.strip() for b in args.betas.split(",") if b.strip()] or SUITE_BETAS[args.suite]
    configs = SUITES[args.suite]
    detach = SUITE_DETACH[args.suite]
    propensity = SUITE_PROPENSITY[args.suite]
    fixed_epochs = SUITE_FIXED_EPOCHS[args.suite]

    todo = []
    for beta in betas:
        for model, loss, exp, monitor in configs:
            if wanted and f"{model}/{loss}" not in wanted:
                continue
            for seed in seeds:
                todo.append((beta, model, loss, exp, monitor, seed))

    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    log(f"=== C5 启动（严格串行）：{len(todo)} run，dry_run={args.dry_run} ===")

    done = skipped = failed = 0
    for idx, (beta, model, loss, exp, monitor, seed) in enumerate(todo, 1):
        tag = f"{beta} {model}+{loss} seed{seed}"
        rd = run_dir(beta, model, loss, exp, seed)
        mpath = rd / "metrics.json"
        if mpath.exists() and metrics_ok(mpath, beta, model, loss, seed, monitor, exp,
                                         detach, propensity, fixed_epochs):
            skipped += 1
            log(f"[{idx:02d}/{len(todo)}] SKIP   {tag} ({rd.relative_to(ROOT).as_posix()})")
            continue
        if mpath.exists() or (rd.exists() and any(rd.iterdir())):
            if args.dry_run:
                log(f"[{idx:02d}/{len(todo)}] STALE? {tag} 目录存在但不完整/口径不符，"
                    f"正式运行会移入 c5/{beta}/_stale")
            else:
                dst = move_stale(beta, model, loss, seed, exp, rd)
                log(f"[{idx:02d}/{len(todo)}] STALE  {tag} 旧产物移入 {dst.name}")

        cmd = build_cmd(beta, model, loss, exp, seed, propensity,
                        fixed_epochs if fixed_epochs is not None else EPOCHS)
        if args.dry_run:
            log(f"[{idx:02d}/{len(todo)}] DRY    {tag} -> {rd.relative_to(ROOT).as_posix()}")
            continue

        per_log = BATCH_DIR / "logs" / f"{beta}_{model}_{loss}_seed{seed}.log"
        per_log.parent.mkdir(parents=True, exist_ok=True)
        log(f"[{idx:02d}/{len(todo)}] START  {tag}")
        t0 = time.time()
        with per_log.open("w", encoding="utf-8") as pf:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=pf, stderr=subprocess.STDOUT)
        dt = (time.time() - t0) / 60
        ok = proc.returncode == 0 and metrics_ok(mpath, beta, model, loss, seed, monitor,
                                                 exp, detach, propensity, fixed_epochs)
        reason = "" if ok else failure_reason(per_log, proc.returncode, mpath)
        record({
            "beta": beta, "model": model, "loss": loss, "seed": seed, "monitor": monitor,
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

        last_of_group = (
            idx == len(todo)
            or (todo[idx][0], todo[idx][1], todo[idx][2], todo[idx][3])
            != (beta, model, loss, exp)
        )
        if last_of_group:
            group_summary(beta, model, loss, exp, monitor)

    log(f"=== C5 结束：ok={done} skip={skipped} fail={failed} ===")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
