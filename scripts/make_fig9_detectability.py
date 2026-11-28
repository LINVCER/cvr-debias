"""生成论文图 9：可检出性 vs 转化稀疏度。

分层键：第 6 域 f_124（低基数用户画像域，非零取值 2/3，另有 0 号桶），
        只能按 val parquet 的 shard 顺序 + 行序接回预测，因此先做全局校准校验。

数据来源：
  - 预测：artifacts/runs/ 下 30 个 run 的 pred/val.npz（主表批次，6 配置 × 5 种子；
    uc_escm 的 pred 为 fix15 ckpt 的 redump）
  - 指标：对应的 metrics.json（校验用）
  - 分层键：data/aliccp/20_processed/val/*.parquet 的 f_124（按 row order join）

口径：
  - 层 = 点击样本中 f_124 的取值；n_pos = 该层转化数；
  - 半宽 = 层内 CVR AUC 的行级 bootstrap 95% 区间半宽 (q97.5-q2.5)/2，B=200；
  - 不画方法间比较，只画“功效由正例数决定”。

用法：
  python scripts/make_fig9_detectability.py
"""

import argparse
import glob
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from matplotlib.ticker import NullFormatter

import fig_style

PROJECT = fig_style.PROJECT_ROOT
sys.path.insert(0, str(PROJECT))
from src.evaluation.metrics import auc_score  # noqa: E402
RUNS = PROJECT / "artifacts/runs"
VAL_DIR = PROJECT / "data/aliccp/20_processed/val"

RUN_SPECS = (
    [("ESMM", f"b5_full/esmm_esmm/seed{s}", f"b5_full/esmm_esmm/seed{s}") for s in range(5)]
    + [("MMoE", f"b5_full/mmoe_esmm/seed{s}", f"b5_full/mmoe_esmm/seed{s}") for s in range(5)]
    + [("IPS", f"b5_full/uc_escm_ips/seed{s}", f"b5_fix15/b5_full/uc_escm_ips/seed{s}") for s in range(5)]
    + [("DR", f"b5_full/uc_escm_dr/seed{s}", f"b5_fix15/b5_full/uc_escm_dr/seed{s}") for s in range(5)]
    + [("VR-DR", "b5_full/uc_escm_vrdr/seed0", "b5_fix15/b5_full/uc_escm_vrdr/seed0")]
    + [("VR-DR", f"b5_full/uc_escm_vrdr/seed{s}", f"b5_fix15b/b5_full/uc_escm_vrdr/seed{s}")
       for s in range(1, 5)]
    + [("MLP-CVR", f"b5_full_mlp/mlp_cvr_bce/seed{s}", f"b5_full_mlp/mlp_cvr_bce/seed{s}")
       for s in range(5)]
)


def load_val_layer() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    files = sorted(glob.glob(str(VAL_DIR / "*.parquet")))
    if not files:
        raise SystemExit(f"[错误] 找不到 val shard：{VAL_DIR}")
    cat_parts, click_parts, conv_parts = [], [], []
    for path in files:
        table = pq.read_table(path, columns=["f_124", "click", "conversion"])
        flat = table.column("f_124").combine_chunks().flatten().to_numpy()
        cat_parts.append(flat.reshape(-1, 32)[:, 0])
        click_parts.append(table.column("click").to_numpy())
        conv_parts.append(table.column("conversion").to_numpy())
    return (np.concatenate(cat_parts).astype(np.int32),
            np.concatenate(click_parts).astype(bool),
            np.concatenate(conv_parts).astype(bool))


def check_run(pred_path: Path, metrics_path: Path, click_all: np.ndarray, conv_all: np.ndarray) -> dict:
    if not pred_path.exists():
        raise SystemExit(f"[错误] 缺预测：{pred_path}")
    z = np.load(pred_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))["metrics"]["cvr_click_space"]
    click = z["click"].astype(bool)
    conv = z["conv"].astype(bool)
    p = 1.0 / (1.0 + np.exp(-z["cvr"].astype(np.float64)))
    if len(click) != len(click_all) or not np.array_equal(click, click_all):
        raise SystemExit(f"[错误] 预测行序与 val 不一致：{pred_path}")
    if not np.array_equal(conv, conv_all):
        raise SystemExit(f"[错误] 转化列与 val 不一致：{pred_path}")
    auc = auc_score(conv[click], p[click])
    pcoc = float(p[click].sum() / conv[click].sum())
    ok_auc = abs(auc - float(metrics["auc"])) < 5e-5
    ok_pcoc = abs(pcoc - float(metrics["pcoc"])) < 5e-6
    print(f"  校验 {metrics_path.parent.name}: auc={auc:.6f} (json {metrics['auc']:.6f}) "
          f"pcoc={pcoc:.6f} (json {metrics['pcoc']:.6f}) "
          f"n={int(click.sum())} (json {metrics['n']}) -> {'OK' if ok_auc and ok_pcoc else 'FAIL'}")
    if not (ok_auc and ok_pcoc):
        raise SystemExit("[错误] join 后全局指标与 metrics.json 不一致，停止出图")
    return {"click": click, "conv": conv, "p": p}


def layer_halfwidth(y: np.ndarray, score: np.ndarray, boot: int, rng) -> float:
    aucs = np.empty(boot)
    n = len(y)
    for b in range(boot):
        take = rng.integers(0, n, n)
        yb, sb = y[take], score[take]
        aucs[b] = auc_score(yb, sb)
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return float((hi - lo) / 2.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="生成图 9：可检出性 vs 稀疏度")
    parser.add_argument("--out-dir", default="doc/202610-选题/figures")
    parser.add_argument("--boot", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261122)
    args = parser.parse_args()

    fig_style.apply()
    out_dir = (PROJECT / args.out_dir).resolve()

    cat, click_all, conv_all = load_val_layer()
    clicked_cat = cat[click_all]
    layer_ids, layer_inv = np.unique(clicked_cat, return_inverse=True)
    n_pos = np.bincount(layer_inv, weights=conv_all[click_all]).astype(int)
    n_clk = np.bincount(layer_inv)
    n_exp = np.bincount(np.unique(cat, return_inverse=True)[1])
    print("层（f_124 取值 / 曝光 / 点击 / n_pos）：")
    for i, lid in enumerate(layer_ids):
        print(f"  {lid}: {n_exp[i]:,} / {n_clk[i]:,} / {n_pos[i]}")

    points = []
    for idx, (label, pred_rel, met_rel) in enumerate(RUN_SPECS):
        pred_path = RUNS / pred_rel / "pred" / "val.npz"
        metrics_path = RUNS / met_rel / "metrics.json"
        print(f"[{label} {pred_rel.split('/')[-1]}]")
        run = check_run(pred_path, metrics_path, click_all, conv_all)
        rng = np.random.default_rng(args.seed + idx)
        for li, lid in enumerate(layer_ids):
            mask = layer_inv == li
            hw = layer_halfwidth(run["conv"][click_all][mask].astype(np.float64),
                                 run["p"][click_all][mask], args.boot, rng)
            points.append((label, int(lid), int(n_pos[li]), hw))
            print(f"  layer={lid} n_pos={n_pos[li]} halfwidth={hw:.4f}")

    arr = np.array([(n, hw) for _, _, n, hw in points], dtype=float)
    slope, intercept = np.polyfit(np.log(arr[:, 0]), np.log(arr[:, 1]), 1)
    corr = float(np.corrcoef(np.log(arr[:, 0]), np.log(arr[:, 1]))[0, 1])
    print(f"log-log 斜率={slope:.3f} Pearson={corr:.3f} 点数={len(arr)} "
          f"半宽范围=[{arr[:, 1].min():.4f},{arr[:, 1].max():.4f}]")

    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    ax.scatter(arr[:, 0], arr[:, 1], s=14, facecolor=fig_style.PALE,
               edgecolor=fig_style.MID, linewidth=0.5, alpha=0.85, zorder=2,
               label="单个 run")
    med_x = np.array(sorted(set(arr[:, 0])), dtype=float)
    med_y = np.array([np.median(arr[arr[:, 0] == x, 1]) for x in med_x])
    ax.plot(med_x, med_y, linestyle="none", marker="o", markersize=6.5,
            markerfacecolor=fig_style.INK, markeredgecolor=fig_style.INK, zorder=4,
            label="层中位数")
    for x, y in zip(med_x, med_y):
        ax.annotate(f"{y:.3f}", (x, y), xytext=(0, -12), textcoords="offset points",
                    ha="center", fontsize=7.5, color=fig_style.DARK)

    xs = np.linspace(med_x.min() * 0.85, med_x.max() * 1.15, 100)
    ax.plot(xs, np.exp(intercept) * xs ** slope, color=fig_style.INK, linewidth=1.2,
            zorder=3)
    ref = med_y[-1] * (med_x[-1] / xs) ** 0.5
    ax.plot(xs, ref, color=fig_style.MID, linewidth=1.0, linestyle=(0, (4, 2)),
            zorder=3, label=r"$\propto n_{pos}^{-1/2}$")

    ax.axhline(0.01403, color=fig_style.LIGHT, linewidth=0.9, linestyle=(0, (1, 2)), zorder=1)
    ax.text(med_x.min() * 0.9, 0.0148, "5.4 最大观测差 0.01403", fontsize=7.5,
            color=fig_style.MID, va="bottom")
    ax.text(med_x[-1] * 0.62, med_y[-1] * 3.0, f"拟合斜率 {slope:.2f}", fontsize=8,
            color=fig_style.INK, ha="right")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(med_x.min() * 0.8, med_x.max() * 1.35)
    ax.set_ylim(0.012, 0.15)
    ax.set_xticks(med_x)
    ax.set_xticklabels([str(int(x)) for x in med_x])
    ax.set_yticks([0.015, 0.02, 0.03, 0.05, 0.1])
    ax.set_yticklabels(["0.015", "0.02", "0.03", "0.05", "0.10"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"该层正例数 $n_{pos}$（对数刻度）")
    ax.set_ylabel("CVR AUC 的 bootstrap 半宽")
    ax.grid(axis="y", which="major")
    fig_style.tidy(ax)
    ax.legend(loc="upper right", frameon=False, handletextpad=0.3)

    for path in fig_style.save(fig, out_dir, "fig9-detectability-sparsity"):
        print(f"[out] {path}")


if __name__ == "__main__":
    main()
