"""重 dump 15 个被污染的 val.npz，并重算 e 列（B8 结束后跑，占 GPU 约 15 分钟）。

背景：早先的 backfill 把 ckpt 根写死在 artifacts/models/b4/b5_full，导致 uc_escm 三变体
的 15 个 run 用修复前的老 ckpt 做了前向；旧 ctr 头算出的 e 列同样不可用。

口径：
- ckpt：uc_escm_{ips,dr} × seed0–4 与 vrdr seed0 在 `artifacts/models/b5_fix15/`；
  vrdr seed1–4 在 `artifacts/models/b5_fix15b/`（文件名 <model>_<loss>_seed<k>.pt）；
- T / τ：取修复后 run 自己的 `artifacts/runs/{fix15,fix15b}/b5_full/<model>_<loss>/seed<k>/metrics.json
  → metrics.calibration`，不用 b5_full 下旧 metrics（旧 run 的 T/τ 与被重 dump 的权重不对应）；
- 写回：仍写 `artifacts/runs/b5_full/<model>_<loss>/seed<k>/pred/`，并在 val_diag.json 里
  显式记录 `redump` 块（ckpt 路径、calibration 来源、校验读数），避免产物与目录名错配。

校验：用新 npz 重算 CTR / CTCVR / CVR 三个 AUC，与 fix15 的 metrics 比对（AUC 对单调变换
不变，故可直接比数值）。

用法：
    python scripts/redump_fix15.py --dry-run
    python scripts/redump_fix15.py
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PY = os.environ.get("PYTHON", sys.executable)
ROOT = Path(__file__).resolve().parents[1]

BS = 1024
TE_TABLE = "artifacts/te/aliccp_full_f6.npz"

# (model, loss, seed, ckpt 根, metrics 根)
CASES = ([("uc_escm", "ips", s, "b5_fix15", "b5_fix15") for s in range(5)]
         + [("uc_escm", "dr", s, "b5_fix15", "b5_fix15") for s in range(5)]
         + [("uc_escm", "vrdr", 0, "b5_fix15", "b5_fix15")]
         + [("uc_escm", "vrdr", s, "b5_fix15b", "b5_fix15b") for s in range(1, 5)])


def auc(y, s):
    y = np.asarray(y, dtype=np.int64); s = np.asarray(s, dtype=np.float64)
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    u, inv, c = np.unique(s, return_inverse=True, return_counts=True)
    if len(u) < len(s):
        sm = np.zeros(len(u)); np.add.at(sm, inv, ranks); ranks = (sm / c)[inv]
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = []
    for model, loss, seed, ck_root, met_root in CASES:
        tag = f"{model}_{loss}/seed{seed}"
        ck_dir = ROOT / "artifacts" / "models" / ck_root
        ck = ck_dir / f"{model}_{loss}_seed{seed}.pt"
        met_p = ROOT / "artifacts" / "runs" / met_root / "b5_full" / f"{model}_{loss}" / f"seed{seed}" / "metrics.json"
        out = ROOT / "artifacts" / "runs" / "b5_full" / f"{model}_{loss}" / f"seed{seed}"
        if not ck.exists() or not met_p.exists():
            print(f"MISSING {tag} ckpt={ck.exists()} metrics={met_p.exists()}")
            rows.append((tag, "MISSING", 0, 0, 0, 0))
            continue
        if args.dry_run:
            print(f"DRY {tag} <- {ck_root}")
            continue

        payload0 = json.loads(met_p.read_text(encoding="utf-8"))
        te_cfg = payload0["config"].get("te") or {}
        cmd = [PY, "-u", "-m", "src.train", "data=aliccp", f"model={model}", f"loss={loss}",
               "exp=b5_full", f"train.seed={seed}", f"train.batch_size={BS}",
               "train.num_workers=0", "train.device=cuda", "train.eval_split=val",
               f"train.ckpt_dir={ck_dir.as_posix()}", "--predict-only"]
        # TE 表必须取该 run 自己训练时用的那张：CTR 塔吃 TE 特征，换表会让 CTR 分数变、
        # 而 CVR 塔不吃 TE（表现为 CVR AUC 逐位相同、CTR 差 3e-3）。
        if te_cfg.get("enabled"):
            cmd.insert(-1, f"te.tables={te_cfg['tables']}")
        t0 = time.time()
        rc = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT).returncode
        if rc != 0:
            print(f"FAIL {tag} rc={rc}")
            rows.append((tag, "FAIL", 0, 0, 0, 0))
            continue

        payload = json.loads(met_p.read_text(encoding="utf-8"))
        cal = payload["metrics"]["calibration"]
        T, tau = float(cal["temperature"]), float(cal["tau"])
        z = np.load(out / "pred" / "val.npz")
        ctr = z["ctr"].astype(np.float64)
        e = np.maximum(1.0 / (1.0 + np.exp(-ctr / T)), tau).astype(np.float32)
        arrays = {k: z[k] for k in z.files}
        arrays["e"] = e
        np.savez(out / "pred" / "val.npz", **arrays)

        click = z["click"] > 0
        conv = z["conv"] > 0
        a_ctr = auc(click, ctr)
        a_cvr = auc(conv[click], z["cvr"][click])
        a_ctcvr = auc(conv, (1 / (1 + np.exp(-ctr / T))) * z["cvr"])
        met = payload["metrics"]
        m_ctr = met["ctr_exposure"]["auc"]; m_cvr = met["cvr_click_space"]["auc"]
        m_ctcvr = met["ctcvr_exposure"]["auc"]

        diag_p = out / "pred" / "val_diag.json"
        diag = json.loads(diag_p.read_text(encoding="utf-8")) if diag_p.exists() else {}
        diag["redump"] = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "ckpt": ck.relative_to(ROOT).as_posix(),
            "calibration_source": met_p.relative_to(ROOT).as_posix() + " → metrics.calibration",
            "temperature": T, "tau": tau,
            "auc": {"ctr": a_ctr, "cvr": a_cvr, "ctcvr": a_ctcvr,
                    "metric_ctr": m_ctr, "metric_cvr": m_cvr, "metric_ctcvr": m_ctcvr},
        }
        diag_p.write_text(json.dumps(diag, ensure_ascii=False, indent=2), encoding="utf-8")
        dt = time.time() - t0
        rows.append((tag, "OK", a_ctr, m_ctr, a_cvr, m_cvr))
        print(f"OK {tag} ({dt:.0f}s) CTR {a_ctr:.4f}/{m_ctr:.4f} CVR {a_cvr:.4f}/{m_cvr:.4f} "
              f"CTCVR {a_ctcvr:.4f}/{m_ctcvr:.4f}")

    bad = [r for r in rows if r[1] != "OK"]
    print(f"\n=== 完成 {len(rows) - len(bad)}/{len(rows)}，异常 {len(bad)} ===")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
