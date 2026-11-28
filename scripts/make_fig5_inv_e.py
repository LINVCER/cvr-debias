"""生成论文图 5：1/e 权重分布箱线图（校准前 vs 校准后）。

数据来源（唯一，可逐 run 校验）：
  - 落盘预测：artifacts/runs/<run>/pred/val.npz 的 `ctr` logit；
  - 冻结校准参数：同一 run 的 metrics.json -> metrics.calibration 的 (T, τ)；
  - 校验：用 ctr logit + (T, τ) 重算 1/ẽ 的 P50/P90/P99/Max 与均值，
    必须与 metrics.inv_e 的 after 逐 run 对上（before 另用 T=1、τ=0）。
  mlp_cvr 没有 CTR 塔（npz 无 ctr 列），不在本图内。

箱线口径：箱体 P25–P75，须线 P1–P99，另标 Max；不画离群点
（2.1M 个样本的离群点会盖住箱体，且 C1 的证据在 P99/Max 的上尾）。
面板：(a) uc_escm/dr 五个种子；(b) 五种方法（seed0）横向对比。

用法：
  python scripts/make_fig5_inv_e.py
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import fig_style

RUNS = Path("artifacts/runs")
METHODS = [
    ("ESMM", [(f"b5_full/esmm_esmm/seed{s}", f"b5_full/esmm_esmm/seed{s}") for s in range(5)]),
    ("MMoE", [(f"b5_full/mmoe_esmm/seed{s}", f"b5_full/mmoe_esmm/seed{s}") for s in range(5)]),
    ("IPS", [(f"b5_fix15/b5_full/uc_escm_ips/seed{s}", f"b5_full/uc_escm_ips/seed{s}") for s in range(5)]),
    ("DR", [(f"b5_fix15/b5_full/uc_escm_dr/seed{s}", f"b5_full/uc_escm_dr/seed{s}") for s in range(5)]),
    ("VR-DR", [("b5_fix15/b5_full/uc_escm_vrdr/seed0", "b5_full/uc_escm_vrdr/seed0")]
     + [(f"b5_fix15b/b5_full/uc_escm_vrdr/seed{s}", f"b5_full/uc_escm_vrdr/seed{s}") for s in range(1, 5)]),
]
QS = [0.01, 0.25, 0.50, 0.75, 0.90, 0.99, 1.0]


def inv_e_quantiles(logit: np.ndarray, temperature: float, tau: float) -> np.ndarray:
    e = 1.0 / (1.0 + np.exp(-logit.astype(np.float64) / temperature))
    if tau > 0:
        e = np.maximum(e, tau)
    return np.quantile(1.0 / np.maximum(e, np.finfo(np.float64).tiny), QS)


def load_run(metrics_rel: str, pred_rel: str) -> dict:
    pred_path = RUNS / pred_rel / "pred" / "val.npz"
    metrics_path = RUNS / metrics_rel / "metrics.json"
    if not pred_path.exists() or not metrics_path.exists():
        raise SystemExit(f"[错误] 缺预测或指标：{pred_path} / {metrics_path}")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))["metrics"]
    if "inv_e" not in metrics:
        raise SystemExit(f"[错误] {metrics_path} 无 metrics.inv_e（mlp_cvr 不参与）")
    z = np.load(pred_path)
    logit = z["ctr"]
    calib = metrics["calibration"]
    before = inv_e_quantiles(logit, 1.0, 0.0)
    after = inv_e_quantiles(logit, float(calib["temperature"]), float(calib["tau"]))
    for tag, q in (("before", before), ("after", after)):
        ref = np.array(metrics["inv_e"][tag]["inv_e_q"], dtype=float)
        if not np.allclose(q[[2, 4, 5, 6]], ref, rtol=1e-5, atol=1e-2):
            raise SystemExit(f"[错误] {metrics_rel} {tag} 重算分位与 metrics.inv_e 不一致：{q[[2,4,5,6]]} vs {ref}")
    return {"before": before, "after": after}


def stats(q: np.ndarray) -> dict:
    return {"q1": q[1], "med": q[2], "q3": q[3], "whislo": q[0], "whishi": q[5],
            "fliers": [q[6]], "label": ""}


def draw(ax, groups, labels, positions, width):
    before_stats = [stats(g["before"]) for g in groups]
    after_stats = [stats(g["after"]) for g in groups]

    ax.bxp(before_stats, positions=positions - 0.18, widths=width,
           showfliers=False, patch_artist=True,
           boxprops=dict(facecolor="white", edgecolor=fig_style.MID, linewidth=0.9),
           medianprops=dict(color=fig_style.DARK, linewidth=1.1),
           whiskerprops=dict(color=fig_style.MID, linewidth=0.8, linestyle=(0, (3, 2))),
           capprops=dict(color=fig_style.MID, linewidth=0.8),
           flierprops=dict(marker="o", markersize=3.0, markerfacecolor="white",
                           markeredgecolor=fig_style.MID, markeredgewidth=0.7))
    ax.bxp(after_stats, positions=positions + 0.18, widths=width,
           showfliers=False, patch_artist=True,
           boxprops=dict(facecolor=fig_style.PALE, edgecolor=fig_style.INK, linewidth=0.9),
           medianprops=dict(color=fig_style.INK, linewidth=1.2),
           whiskerprops=dict(color=fig_style.DARK, linewidth=0.9),
           capprops=dict(color=fig_style.DARK, linewidth=0.9),
           flierprops=dict(marker="x", markersize=3.6, markeredgecolor=fig_style.INK,
                           markeredgewidth=0.8))

    for pos, g in zip(positions, groups):
        ax.plot(pos - 0.18, g["before"][6], marker="o", markersize=3.4, linestyle="none",
                markerfacecolor="white", markeredgecolor=fig_style.MID, markeredgewidth=0.7, zorder=5)
        ax.plot(pos + 0.18, g["after"][6], marker="x", markersize=4.0, linestyle="none",
                markeredgecolor=fig_style.INK, markeredgewidth=0.9, zorder=5)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels)


def main() -> None:
    parser = argparse.ArgumentParser(description="生成图 5：1/e 权重箱线图")
    parser.add_argument("--out-dir", default="doc/202610-选题/figures")
    args = parser.parse_args()

    fig_style.apply()
    out_dir = (fig_style.PROJECT_ROOT / args.out_dir).resolve()

    dr_runs = [load_run(f"b5_fix15/b5_full/uc_escm_dr/seed{s}",
                        f"b5_full/uc_escm_dr/seed{s}") for s in range(5)]
    method_runs = [(label, load_run(*pairs[0])) for label, pairs in METHODS]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4),
                             gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.26})
    ax = axes[0]
    draw(ax, dr_runs, [str(s) for s in range(5)], np.arange(5), 0.30)
    ax.text(0.02, 0.95, "(a) DR：五个种子", transform=ax.transAxes,
            fontsize=8.5, color=fig_style.DARK, va="top")
    ax.set_xlabel("随机种子")

    ax = axes[1]
    draw(ax, [g for _, g in method_runs], [m for m, _ in METHODS], np.arange(len(METHODS)), 0.42)
    ax.text(0.02, 0.95, "(b) 五种方法（seed0）", transform=ax.transAxes,
            fontsize=8.5, color=fig_style.DARK, va="top")
    ax.set_xlabel("方法")

    for ax in axes:
        ax.set_yscale("log")
        ax.set_ylim(12, 3e5)
        ax.set_ylabel(r"$1/\tilde{e}$（对数刻度）")
        ax.grid(axis="y")
        fig_style.tidy(ax)

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=fig_style.MID, linewidth=0.9),
        plt.Rectangle((0, 0), 1, 1, facecolor=fig_style.PALE, edgecolor=fig_style.INK, linewidth=0.9),
        plt.Line2D([], [], color=fig_style.MID, marker="o", linestyle="none",
                   markerfacecolor="white", markeredgecolor=fig_style.MID, markersize=3.4),
        plt.Line2D([], [], color=fig_style.INK, marker="x", linestyle="none",
                   markeredgewidth=0.9, markersize=4.0),
    ]
    fig.subplots_adjust(bottom=0.24)
    fig.legend(handles, ["校准前", "校准后", "Max（校准前）", "Max（校准后）"],
               loc="lower center", ncol=4, frameon=False, handletextpad=0.5,
               columnspacing=1.4, bbox_to_anchor=(0.5, 0.0))

    for label, group in method_runs:
        print(f"{label:6s} before P25/P50/P75/P99/Max="
              f"{group['before'][1]:.1f}/{group['before'][2]:.1f}/{group['before'][3]:.1f}/"
              f"{group['before'][5]:.1f}/{group['before'][6]:.1f}  after="
              f"{group['after'][1]:.1f}/{group['after'][2]:.1f}/{group['after'][3]:.1f}/"
              f"{group['after'][5]:.1f}/{group['after'][6]:.1f}")

    for path in fig_style.save(fig, out_dir, "fig5-inv-e-box"):
        print(f"[out] {path}")


if __name__ == "__main__":
    main()
