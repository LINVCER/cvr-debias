"""给主表 25 个带 CTR 头的 run 补 ẽ 列（纯 numpy，不占 GPU）。

口径（2026-11-21 核对）：
- `pred/val.npz` 的 `ctr` 存的是 **logit**（实测 −8.24 … −0.94），未量化、未预截断，
  因此 ẽ = clamp(sigmoid(ctr / T), min=τ) 可精确反解，不需要重跑前向；
- T 与 τ 取 `metrics.json → metrics.calibration`。已逐 run 与 `state_history.jsonl`
  的 epoch=best_epoch 记录比对：25 个可判别的 run 全部一致，而末轮 τ 只有
  best 轮的三分之一（0.002–0.006 vs 0.011–0.016），取错会系统性放大 1/ẽ。
- 与 `src/losses/causal.py: propensity_score` 完全同式（sigmoid(ctr/T) → clamp_min(τ)）。

产物：原地重写 `pred/val.npz`，新增 `e:float32`；`pred/val_diag.json` 追加
`calibration` 与 `e_stats`（全样本/点击数上的分位、ESS、τ 截断比例）。
"""

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(r"e:\BISHE")
RUNS = [("b5_full", m) for m in ("uc_escm_ips", "uc_escm_dr", "uc_escm_vrdr",
                                  "mmoe_esmm", "esmm_esmm")]


def ess(w):
    w = np.asarray(w, dtype=np.float64)
    return float(w.sum() ** 2 / max((w ** 2).sum(), 1e-30))


for exp, mdl in RUNS:
    for s in range(5):
        d = ROOT / "artifacts" / "runs" / exp / mdl / f"seed{s}"
        npz = d / "pred" / "val.npz"
        diag_p = d / "pred" / "val_diag.json"
        payload = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        calib = payload["metrics"]["calibration"]
        T, tau = float(calib["temperature"]), float(calib["tau"])

        z = np.load(npz)
        arrays = {k: z[k] for k in z.files}
        ctr = arrays["ctr"].astype(np.float64)
        e = 1.0 / (1.0 + np.exp(-ctr / T))
        e = np.maximum(e, tau).astype(np.float32)
        arrays["e"] = e

        click = arrays["click"].astype(bool)
        q = np.percentile(e, [50, 90, 99])
        w = (1.0 / e)[click]
        est = {
            "temperature": T,
            "tau": tau,
            "alpha": float(calib.get("alpha", 0.0)),
            "e_p50": float(q[0]),
            "e_p90": float(q[1]),
            "e_p99": float(q[2]),
            "e_max": float(e.max()),
            "e_min": float(e.min()),
            "tau_hit_frac": float((e <= tau + 1e-12).mean()),
            "e_mean_click": float(e[click].mean()),
            "e_true_click_rate": float(click.mean()),
            "inv_e_p99": float(np.percentile(w, 99)),
            "inv_e_max": float(w.max()),
            "inv_e_mean": float(w.mean()),
            "ess_inv_e": ess(w),
            "n": int(len(e)),
            "n_click": int(click.sum()),
        }
        np.savez(npz, **arrays)

        diag = json.loads(diag_p.read_text(encoding="utf-8")) if diag_p.exists() else {}
        diag["calibration"] = {"source": "metrics.json→metrics.calibration",
                               "temperature": T, "tau": tau}
        diag["e_stats"] = est
        diag_p.write_text(json.dumps(diag, ensure_ascii=False, indent=2), encoding="utf-8")
        print("%-12s s%d n=%d T=%.4f tau=%.5f e[p50=%.4f p99=%.4f max=%.4f] "
              "tau_hit=%.3f 1/e[p99=%.1f max=%.1f] ESS=%.1f/%d"
              % (mdl, s, est["n"], T, tau, est["e_p50"], est["e_p99"], est["e_max"],
                 est["tau_hit_frac"], est["inv_e_p99"], est["inv_e_max"],
                 est["ess_inv_e"], est["n_click"]))
