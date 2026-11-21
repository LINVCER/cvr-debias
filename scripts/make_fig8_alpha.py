"""生成论文图 8：α 敏感性曲线（5 种子平均，不画单种子 argmin）。

输入：
  artifacts/runs/<批次>/…/uc_escm_<loss>/seed*/metrics.json
  其中 metrics.calibration.alpha_candidates 逐 α 记录 {alpha, tau, ece, var_term, score}

输出：
  doc/figures/fig8-alpha-sensitivity-<loss>.png / .pdf
  doc/tables/fig8-alpha-curve-<loss>.csv

判读口径（2026-11-19 定）：
  1. 主图是 5 个种子逐点平均的 score–α 曲线，各种子以细线叠加；
  2. 单种子 argmin 只作记录，不作结论；
  3. 谷深 < 3% 或落在种子间波动内时，结论写「未观察到显著单峰」，并报告 τ–α 弹性。

用法：
  python scripts/make_fig8_alpha.py --run-dir artifacts/runs/b5_fix15 --loss ips
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_seed_curves(run_dir: Path, loss: str):
    """返回 {seed: {alpha: {score, ece, var_term, tau}}}，网格不一致时报错。"""
    pattern = f"uc_escm_{loss}/seed*/metrics.json"
    paths = sorted(run_dir.rglob(pattern))
    if not paths:
        raise SystemExit(f"[错误] 未找到 {run_dir}/{pattern}")

    curves = {}
    grid = None
    for path in paths:
        seed = path.parent.name.replace("seed", "")
        payload = json.loads(path.read_text(encoding="utf-8"))
        cands = payload.get("metrics", {}).get("calibration", {}).get("alpha_candidates")
        if not cands:
            raise SystemExit(f"[错误] {path} 缺 metrics.calibration.alpha_candidates")
        rows = {float(c["alpha"]): c for c in cands}
        alphas = tuple(sorted(rows))
        if grid is None:
            grid = alphas
        elif alphas != grid:
            raise SystemExit(f"[错误] {path} 的 α 网格 {alphas} 与 {grid} 不一致")
        curves[seed] = rows
    return curves, list(grid)


def main() -> None:
    parser = argparse.ArgumentParser(description="生成图 8：α 敏感性平均曲线")
    parser.add_argument("--run-dir", default="artifacts/runs/b5_fix15")
    parser.add_argument("--loss", default="ips", choices=["ips", "dr", "vrdr"])
    parser.add_argument("--out-dir", default="doc/figures")
    parser.add_argument("--csv-dir", default="doc/tables")
    args = parser.parse_args()

    run_dir = (PROJECT_ROOT / args.run_dir).resolve()
    out_dir = (PROJECT_ROOT / args.out_dir).resolve()
    csv_dir = (PROJECT_ROOT / args.csv_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)

    curves, alphas = load_seed_curves(run_dir, args.loss)
    seeds = sorted(curves, key=int)
    a = np.array(alphas, dtype=float)

    score = np.array([[float(curves[s][x]["score"]) for x in a] for s in seeds])
    ece = np.array([[float(curves[s][x]["ece"]) for x in a] for s in seeds])
    var = np.array([[float(curves[s][x]["var_term"]) for x in a] for s in seeds])
    tau = np.array([[float(curves[s][x]["tau"]) for x in a] for s in seeds])

    score_mean, score_std = score.mean(0), score.std(0, ddof=1)
    ece_mean, var_mean, tau_mean = ece.mean(0), var.mean(0), tau.mean(0)

    # 同种子配对的双对数斜率：tau ∝ alpha^slope
    slopes = np.log(tau[:, -1] / tau[:, 0]) / np.log(a[-1] / a[0])
    slope_mean, slope_min, slope_max = slopes.mean(), slopes.min(), slopes.max()

    argmins = [float(a[int(np.argmin(score[i]))]) for i in range(len(seeds))]
    best = int(np.argmin(score_mean))
    peak_depth = (score_mean[0] - score_mean[best]) / score_mean[best] * 100.0

    # ---------------- 图
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3), dpi=200)

    ax = axes[0]
    for i, s in enumerate(seeds):
        ax.plot(a, score[i], "o-", color="#9e9e9e", alpha=0.45, linewidth=1.0,
                markersize=3.5, label="各种子" if i == 0 else None)
    ax.plot(a, score_mean, "o-", color="#E45756", linewidth=2.2, markersize=6,
            label="5 种子平均")
    ax.scatter([a[best]], [score_mean[best]], s=90, facecolors="none",
               edgecolors="#E45756", linewidths=1.8, zorder=4)
    ax.annotate(f"最低 {score_mean[best]:.4f} @ α={a[best]:g}\n"
                f"较 α={a[0]:g} 低 {peak_depth:.1f}%",
                (a[best], score_mean[best]), textcoords="offset points",
                xytext=(-22, 20), fontsize=8, color="#B22222")
    argmin_text = "单种子 α*：" + "，".join(
        f"s{s}={argmins[i]:g}" for i, s in enumerate(seeds))
    ax.text(0.02, 0.03, argmin_text + "\n注：网格不含 α=0，左端点非「不截断」",
            transform=ax.transAxes, fontsize=7, color="#555555", va="bottom")
    ax.set_xscale("log")
    ax.set_xticks(a)
    ax.set_xticklabels([f"{x:g}" for x in a])
    ax.set_xlabel("α（截断分位数，对数刻度）")
    ax.set_ylabel("准则 score（ECE 相对量 + 方差相对量）")
    ax.set_title("(a) score–α：细线为各种子，粗线为 5 种子平均")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False, loc="upper right")

    ax = axes[1]
    ax.plot(a, ece_mean / ece_mean[0], "o-", color="#4C78A8", linewidth=1.8,
            label="ECE 分量 / 其在 α_min 处")
    ax.plot(a, var_mean / var_mean[0], "s-", color="#F58518", linewidth=1.8,
            label="方差分量 / 其在 α_min 处")
    ax.axhline(1.0, color="#9e9e9e", linestyle="--", linewidth=1.0)
    ax.set_xscale("log")
    ax.set_xticks(a)
    ax.set_xticklabels([f"{x:g}" for x in a])
    ax.set_xlabel("α（对数刻度）")
    ax.set_ylabel("相对 α 最小点的比值")
    ax.set_title("(b) 两个分量的归一化曲线（以 α 最小点为 1）")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False)

    ax = axes[2]
    for i, s in enumerate(seeds):
        ax.plot(a, tau[i], "o-", color="#9e9e9e", alpha=0.45, linewidth=1.0, markersize=3.5)
    ax.plot(a, tau_mean, "o-", color="#54A24B", linewidth=2.2, markersize=6,
            label=f"5 种子均值（斜率 {slope_mean:.2f}）")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(a)
    ax.set_xticklabels([f"{x:g}" for x in a])
    ax.set_xlabel("α（对数刻度）")
    ax.set_ylabel("τ（对数刻度）")
    ax.set_title("(c) τ–α 双对数：斜率即弹性")
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8, frameon=False, loc="upper left")

    fig.suptitle(f"图 8  α 敏感性：5 种子平均（uc_escm / {args.loss}，{run_dir.name}，"
                 f"n={len(seeds)} 种子）", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    stem = f"fig8-alpha-sensitivity-{args.loss}"
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)

    # ---------------- 曲线数据表
    csv_path = csv_dir / f"fig8-alpha-curve-{args.loss}.csv"
    with csv_path.open("w", encoding="utf-8") as f:
        cols = ["alpha", "score_mean", "score_std", "score_min", "score_max",
                "ece_mean", "var_mean", "tau_mean", "n_seeds"]
        f.write(",".join(cols) + "\n")
        for j, x in enumerate(a):
            f.write(f"{x:g},{score_mean[j]:.8f},{score_std[j]:.8f},"
                    f"{score[:, j].min():.8f},{score[:, j].max():.8f},"
                    f"{ece_mean[j]:.8e},{var_mean[j]:.8e},{tau_mean[j]:.8e},"
                    f"{len(seeds)}\n")

    summary = {
        "run_dir": str(run_dir),
        "loss": args.loss,
        "seeds": seeds,
        "alphas": [float(x) for x in a],
        "score_mean": [round(float(x), 6) for x in score_mean],
        "score_std": [round(float(x), 6) for x in score_std],
        "argmin_per_seed": dict(zip(seeds, argmins)),
        "mean_curve_argmin": float(a[best]),
        "peak_depth_pct_vs_left": round(float(peak_depth), 3),
        "tau_slope_per_seed": {s: round(float(v), 4) for s, v in zip(seeds, slopes)},
        "tau_slope_mean": round(float(slope_mean), 4),
        "tau_slope_range": [round(float(slope_min), 4), round(float(slope_max), 4)],
        "tau_ratio_across_grid": round(float(tau_mean[-1] / tau_mean[0]), 3),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[out] {out_dir / (stem + '.png')}")
    print(f"[out] {out_dir / (stem + '.pdf')}")
    print(f"[out] {csv_path}")


if __name__ == "__main__":
    main()
