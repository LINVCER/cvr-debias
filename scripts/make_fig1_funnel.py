"""生成论文图 1：曝光–点击–转化三级漏斗。

数据来源（唯一）：
  data/aliccp/90_reports/03_dataset/stats.json
  取 train 段与 val 段相加，即论文采用的 train + val 清洗后口径；
  脚本会校验 count 与 stats.json 的 expected_check["train(+val)"] 一致。

用法：
  python scripts/make_fig1_funnel.py
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np

import fig_style

STAGES = [("曝光", "exposure"), ("点击", "click"), ("转化", "conversion")]


def load_counts(path):
    stats = json.loads(path.read_text(encoding="utf-8"))
    splits = stats["splits"]
    counts = {key: splits["train"][key] + splits["val"][key] for _, key in STAGES}
    check = stats.get("expected_check", {}).get("checks", {}).get("train(+val)", {})
    for _, key in STAGES:
        if key in check and int(check[key]["actual"]) != counts[key]:
            raise SystemExit(f"[错误] {key} 求和 {counts[key]} 与 stats.json 记录 {check[key]['actual']} 不一致")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="生成图 1：三级漏斗")
    parser.add_argument("--stats", default="data/aliccp/90_reports/03_dataset/stats.json")
    parser.add_argument("--out-dir", default="doc/202610-选题/figures")
    args = parser.parse_args()

    fig_style.apply()
    stats_path = (fig_style.PROJECT_ROOT / args.stats).resolve()
    out_dir = (fig_style.PROJECT_ROOT / args.out_dir).resolve()
    counts = load_counts(stats_path)

    labels = [s for s, _ in STAGES]
    vals = np.array([counts[k] for _, k in STAGES], dtype=float)
    rates = ["", "点击率 3.887%", "点击后转化率 0.535%"]

    fig, ax = plt.subplots(figsize=(6.8, 3.1))
    y = np.arange(len(vals))[::-1]
    shades = [fig_style.MID, fig_style.LIGHT, fig_style.FILL]
    ax.barh(y, vals, left=5e2, height=0.52, color=shades,
            edgecolor=fig_style.INK, linewidth=0.9, zorder=2)

    for yi, v, text in zip(y, vals, rates):
        label = f"{int(v):,}" + (f"\n{text}" if text else "")
        ax.annotate(label, (v, yi), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8.5,
                    color=fig_style.INK if not text else fig_style.DARK)

    for yi, ratio in ((1.5, "曝光→点击 ÷25.7"), (0.5, "点击→转化 ÷187")):
        ax.text(7e2, yi, ratio, fontsize=8, color=fig_style.MID, va="center")
    ax.text(7e2, -0.45, "曝光→转化 0.0208%（约 ÷4,800）", fontsize=8,
            color=fig_style.MID, va="center")

    ax.set_xscale("log")
    ax.set_xlim(5e2, 2.5e8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.6, len(vals) - 0.4)
    ax.set_xlabel("样本数（对数刻度）")
    ax.grid(axis="x", which="major", zorder=0)
    fig_style.tidy(ax)

    for path in fig_style.save(fig, out_dir, "fig1-funnel"):
        print(f"[out] {path}")
    print(f"[data] {stats_path} train+val: {counts}")


if __name__ == "__main__":
    main()
