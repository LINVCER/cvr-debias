"""生成论文图 4：六个配置的逐种子 PCOC 散点。

数据来源（唯一）：各配置 seed0–4 的 metrics.json（验证集，点击空间）
  - esmm / mmoe：artifacts/runs/b5_full/<cfg>/seed*/
  - ips / dr    ：artifacts/runs/b5_fix15/b5_full/uc_escm_<loss>/seed*/
  - vrdr        ：seed0 取 b5_fix15，seed1–4 取 b5_fix15b
  - mlp_cvr     ：artifacts/runs/b5_full_mlp/mlp_cvr_bce/seed*/
口径与 24 号 §5.4 图 4 注一致：纵轴是选定的 metrics.cvr_click_space.pcoc，
不画均值柱与误差棒；同一横坐标内为防遮挡做 ±0.15 的水平错位。

用法：
  python scripts/make_fig4_pcoc.py
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import fig_style

RUNS = Path("artifacts/runs")
CONFIGS = [
    ("ESMM", "esmm", ["b5_full/esmm_esmm/seed{s}"] * 5, "o", "white", fig_style.INK),
    ("MMoE", "mmoe", ["b5_full/mmoe_esmm/seed{s}"] * 5, "s", "white", fig_style.MID),
    ("IPS", "ips", ["b5_fix15/b5_full/uc_escm_ips/seed{s}"] * 5, "^", fig_style.PALE, fig_style.INK),
    ("DR", "dr", ["b5_fix15/b5_full/uc_escm_dr/seed{s}"] * 5, "D", fig_style.INK, fig_style.INK),
    ("VR-DR", "vrdr", ["b5_fix15/b5_full/uc_escm_vrdr/seed0"]
     + [f"b5_fix15b/b5_full/uc_escm_vrdr/seed{s}" for s in range(1, 5)],
     "v", fig_style.MID, fig_style.MID),
    ("MLP-CVR", "mlp_cvr", ["b5_full_mlp/mlp_cvr_bce/seed{s}"] * 5, "x", fig_style.DARK, fig_style.DARK),
]


def load_pcoc(rel: str) -> float:
    path = RUNS / rel / "metrics.json"
    if not path.exists():
        raise SystemExit(f"[错误] 缺 {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return float(payload["metrics"]["cvr_click_space"]["pcoc"])


def main() -> None:
    parser = argparse.ArgumentParser(description="生成图 4：逐种子 PCOC 散点")
    parser.add_argument("--out-dir", default="doc/202610-选题/figures")
    args = parser.parse_args()

    fig_style.apply()
    out_dir = (fig_style.PROJECT_ROOT / args.out_dir).resolve()

    seeds = np.arange(5)
    offsets = np.linspace(-0.15, 0.15, len(CONFIGS))

    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    ax.axhline(1.0, color=fig_style.LIGHT, linestyle=(0, (5, 3)), linewidth=0.9, zorder=1)
    ax.text(4.42, 1.02, "无偏", fontsize=7.5, color=fig_style.MID, va="bottom")

    for (label, _, rels, marker, face, edge), dx in zip(CONFIGS, offsets):
        vals = np.array([load_pcoc(r.format(s=s) if "{s}" in r else r) for s, r in zip(seeds, rels)])
        ax.plot(seeds + dx, vals, linestyle="none", marker=marker, markersize=5.2,
                markerfacecolor=face, markeredgecolor=edge, markeredgewidth=0.9,
                label=label, zorder=3, clip_on=False)
        print(f"{label:8s} " + " ".join(f"{v:.4f}" for v in vals) + f"  mean={vals.mean():.4f}")

    ax.set_xticks(seeds)
    ax.set_xticklabels([str(s) for s in seeds])
    ax.set_xlim(-0.45, 4.45)
    ax.set_xlabel("随机种子")
    ax.set_ylabel(r"PCOC（$\Sigma\hat{y}/\Sigma y$，验证集点击空间）")
    ax.grid(axis="y")
    fig_style.tidy(ax)
    ax.legend(loc="upper left", ncol=2, frameon=False, handletextpad=0.4,
              columnspacing=1.2, borderaxespad=0.2)

    for path in fig_style.save(fig, out_dir, "fig4-pcoc-seeds"):
        print(f"[out] {path}")


if __name__ == "__main__":
    main()
