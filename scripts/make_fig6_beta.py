"""生成论文图 6：半合成基准的 β 扫描（三格）。

数据来源（唯一）：C5 的 12 + 12 + 12 个 run 的 metrics.json
  β=0：c5_b0_fixed（ips/dr/vrdr）+ c5_b0_fixed_mlp（mlp）
  β=1：c5_b5（ips/dr/vrdr）+ c5_b5_mlp（mlp）
  β=2：c5_b5（ips/dr/vrdr）+ c5_b5_mlp（mlp）
每个配置每个 β 三个种子；指标取 metrics.bias_vs_pstar 的 mse/bias/var。

口径：
  - 上排两格为绝对量：三种子均值，误差棒为 ±1 SD（ddof=1）；
  - 下排为相对量：var/var(MLP)，逐种子配对后取均值，不画误差棒（n=3，逐种子比值离散度过大）；
  - var 由 metrics.bias_vs_pstar.var 直接读取（该字段即 MSE − bias²，ddof=0）；
  - 图内不放题注，题注与三条脚注只在正文。

用法：
  python scripts/make_fig6_beta.py
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import fig_style

PROJECT = fig_style.PROJECT_ROOT
RUNS = PROJECT / "artifacts/runs/c5"
BETAS = ("beta_0", "beta_1", "beta_2")
X = np.array([0.0, 1.0, 2.0])

CONFIGS = (
    ("MLP", "mlp_cvr", "bce", {
        "beta_0": "c5_b0_fixed_mlp", "beta_1": "c5_b5_mlp", "beta_2": "c5_b5_mlp",
    }, "x", fig_style.DARK, fig_style.DARK),
    ("IPS", "uc_escm", "ips", {
        "beta_0": "c5_b0_fixed", "beta_1": "c5_b5", "beta_2": "c5_b5",
    }, "^", fig_style.PALE, fig_style.INK),
    ("DR", "uc_escm", "dr", {
        "beta_0": "c5_b0_fixed", "beta_1": "c5_b5", "beta_2": "c5_b5",
    }, "D", fig_style.INK, fig_style.INK),
    ("VR-DR", "uc_escm", "vrdr", {
        "beta_0": "c5_b0_fixed", "beta_1": "c5_b5", "beta_2": "c5_b5",
    }, "v", fig_style.MID, fig_style.MID),
)


def load(beta: str, exp: str, model: str, loss: str) -> dict:
    rows = []
    for seed in range(3):
        path = RUNS / beta / exp / f"{model}_{loss}" / f"seed{seed}" / "metrics.json"
        if not path.exists():
            raise SystemExit(f"[错误] 缺 {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        b = payload["metrics"]["bias_vs_pstar"]
        rows.append((float(b["mse"]), float(b["bias"]), float(b["var"])))
    return {
        "mse": np.array([r[0] for r in rows]),
        "bias": np.array([r[1] for r in rows]),
        "var": np.array([r[2] for r in rows]),
    }


def mean_sd(a: np.ndarray) -> tuple[float, float]:
    return float(a.mean()), float(a.std(ddof=1))


def main() -> None:
    global BETAS, X
    parser = argparse.ArgumentParser(description="生成图 6：β 扫描三格")
    parser.add_argument("--out-dir", default="doc/202610-选题/figures")
    parser.add_argument("--betas", default=",".join(BETAS),
                        help="β 目录名，逗号分隔；加密后用 beta_0,beta_0p5,beta_1,beta_2,beta_4")
    parser.add_argument("--stem", default="fig6-beta-bias")
    args = parser.parse_args()
    BETAS = tuple(b.strip() for b in args.betas.split(",") if b.strip())
    X = np.array([float(b[len("beta_"):].replace("p", ".")) for b in BETAS])
    ticks = [f"{x:g}" for x in X]
    xlim = (X.min() - 0.12 * (X.max() - X.min()), X.max() + 0.12 * (X.max() - X.min()))

    fig_style.apply()
    out_dir = (PROJECT / args.out_dir).resolve()

    data = {}
    for label, model, loss, exps, *_ in CONFIGS:
        # 加密的 β（0.5 / 4）沿用 β>0 的 c5_b5 口径
        default_exp = "c5_b5_mlp" if model == "mlp_cvr" else "c5_b5"
        data[label] = {beta: load(beta, exps.get(beta, default_exp), model, loss) for beta in BETAS}

    print("== 图 6 数据（MSE/|bias| 为三种子均值；var 比为逐种子 var/var(MLP) 均值） ==")
    for label, *_ in CONFIGS:
        for beta in BETAS:
            d = data[label][beta]
            print(f"{label:6s} {beta}: MSE={d['mse'].mean():.8e} |bias|={np.abs(d['bias']).mean():.8e} "
                  f"var={d['var'].mean():.8e}")
    for beta in BETAS:
        for label in ("IPS", "DR", "VR-DR"):
            ratios = data[label][beta]["var"] / data["MLP"][beta]["var"]
            print(f"ratio {beta} {label:5s}: mean={ratios.mean():.4f} sd={ratios.std(ddof=1):.4f} "
                  f"seeds={np.round(ratios, 4).tolist()}")

    fig = plt.figure(figsize=(6.9, 5.2))
    gs = fig.add_gridspec(2, 2, height_ratios=(1.0, 1.05), hspace=0.45, wspace=0.28)
    ax_mse = fig.add_subplot(gs[0, 0])
    ax_bias = fig.add_subplot(gs[0, 1])
    ax_ratio = fig.add_subplot(gs[1, :])

    for label, _, _, _, marker, face, edge in CONFIGS:
        mse_mean = np.array([data[label][b]["mse"].mean() * 1e4 for b in BETAS])
        mse_sd = np.array([data[label][b]["mse"].std(ddof=1) * 1e4 for b in BETAS])
        bias_mean = np.array([np.abs(data[label][b]["bias"]).mean() for b in BETAS])
        bias_sd = np.array([np.abs(data[label][b]["bias"]).std(ddof=1) for b in BETAS])
        ax_mse.errorbar(X, mse_mean, yerr=mse_sd, color=edge, marker=marker, markersize=4.2,
                        markerfacecolor=face, markeredgewidth=0.9, linewidth=1.0,
                        capsize=2.2, elinewidth=0.7, label=label, zorder=3)
        ax_bias.errorbar(X, bias_mean, yerr=bias_sd, color=edge, marker=marker, markersize=4.2,
                         markerfacecolor=face, markeredgewidth=0.9, linewidth=1.0,
                         capsize=2.2, elinewidth=0.7, label=label, zorder=3)

    for ax, ylabel, tag in (
        (ax_mse, r"MSE（$\times 10^{-4}$）", "(a)"),
        (ax_bias, r"$|\mathrm{bias}|$", "(b)"),
    ):
        ax.set_xticks(X)
        ax.set_xticklabels(ticks)
        ax.set_xlim(*xlim)
        ax.set_xlabel(r"偏差强度 $\beta$")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y")
        ax.text(0.02, 0.04, tag, transform=ax.transAxes, fontsize=8.5,
                color=fig_style.MID, va="bottom", ha="left")
        fig_style.tidy(ax)
    ax_mse.legend(loc="upper right", frameon=False, handletextpad=0.4, borderaxespad=0.2)

    ax_ratio.axhline(1.0, color=fig_style.LIGHT, linestyle=(0, (5, 3)), linewidth=0.9, zorder=1)
    ax_ratio.text(X.max() * 0.78, 1.012, "无方差代价", fontsize=7.5, color=fig_style.MID, va="bottom")
    for label, _, _, _, marker, face, edge in CONFIGS[1:]:
        ratios = np.array([data[label][b]["var"] / data["MLP"][b]["var"] for b in BETAS])
        ratio_mean = ratios.mean(axis=1)
        ax_ratio.plot(X, ratio_mean, color=edge, marker=marker, markersize=4.4,
                      markerfacecolor=face, markeredgewidth=0.9, linewidth=1.0,
                      label=label, zorder=3)
    ax_ratio.set_xticks(X)
    ax_ratio.set_xticklabels(ticks)
    ax_ratio.set_xlim(*xlim)
    lo, hi = ax_ratio.get_ylim()
    ax_ratio.set_ylim(min(0.48, lo), max(1.13, hi))  # 默认三点时与原图一致；β=4 若更低则放开
    ax_ratio.set_xlabel(r"偏差强度 $\beta$")
    ax_ratio.set_ylabel(r"$\mathrm{var}\,/\,\mathrm{var}(\mathrm{MLP})$")
    ax_ratio.grid(axis="y")
    ax_ratio.text(0.02, 0.04, "(c)", transform=ax_ratio.transAxes, fontsize=8.5,
                  color=fig_style.MID, va="bottom", ha="left")
    ax_ratio.legend(loc="upper right", ncol=3, frameon=False, handletextpad=0.4,
                    columnspacing=1.0, borderaxespad=0.2)
    fig_style.tidy(ax_ratio)

    for path in fig_style.save(fig, out_dir, args.stem):
        print(f"[out] {path}")


if __name__ == "__main__":
    main()
