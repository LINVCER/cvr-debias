"""论文图统一样式：黑白灰、字号层级与已交付的 fig3-framework 一致。

约定：
  - 图内不放题注（题注只在正文），最多保留 (a)/(b) 面板号；
  - 主文字 #111、次文字 #555、辅助线 #999、浅填充 #f2f2f2；
  - 线宽 0.8–1.4 pt，去掉上/右边框，网格用浅灰细线；
  - 同时输出矢量 pdf 与 300 dpi png 预览。
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INK = "#111111"
DARK = "#333333"
MID = "#666666"
LIGHT = "#999999"
PALE = "#d9d9d9"
FILL = "#f2f2f2"


def apply() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 8.5,
        "axes.labelsize": 9.5,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK,
        "xtick.color": DARK,
        "ytick.color": DARK,
        "text.color": INK,
        "grid.color": PALE,
        "grid.linewidth": 0.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def tidy(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(direction="out", length=3, width=0.8)


def save(fig, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        path = out_dir / f"{stem}.{ext}"
        fig.savefig(path, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths
