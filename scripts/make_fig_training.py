"""必做 4：训练曲线（任务书要求，证明模型正常收敛）。不用 GPU，数据已在盘上。

数据来源：主表 run 目录下的 state_history.jsonl（训练进程逐轮追加写）。
  - epoch 0 是训练前诊断行（无 train_loss），只画在 AUC 两格作起点；
  - 重跑会在文件末尾再接一段，只取最后一个 epoch=0 之后的一段（exp_io.read_history）。

三格（黑白灰，与 fig_style 一致，图内不放题注）：
  (a) 训练损失总和 / 第 1 轮的值：各配置损失量纲不同（IPS 加权、BCE 等），只比形状；
  (b) val CTR AUC：早停判据（monitor=val_ctr_auc），mlp_cvr 无 CTR 头不画；
  (c) val CVR AUC：只记录、不参与选择（val 正例约 40 个，SE≈0.05，波动大属正常）。
每条线是该配置各种子的均值，浅色细线是单个种子。

同时输出：
  - 每配置早停选中轮次的分布（state.json / 最后一行的 best_epoch）；
  - CSV：逐 run 逐轮的 train_loss、val_ctr_auc、val_cvr_auc，供附录表。

用法（目录以必做 1 确认的主表来源为准）：
    python scripts/make_fig_training.py \
        --roots artifacts/runs/b5_te artifacts/runs/b5_full/esmm_esmm \
                artifacts/runs/b5_full/mmoe_esmm artifacts/runs/b5_full_mlp
"""

import argparse
import csv
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp_io  # noqa: E402
import fig_style  # noqa: E402

PROJECT = fig_style.PROJECT_ROOT
# (配置键, 图例名, marker, 线色)
STYLE = (
    ("mlp_cvr/bce", "MLP-CVR", "x", fig_style.DARK),
    ("esmm/esmm", "ESMM", "o", fig_style.LIGHT),
    ("mmoe/esmm", "MMoE", "s", fig_style.MID),
    ("uc_escm/ips", "IPS", "^", fig_style.INK),
    ("uc_escm/dr", "DR", "D", fig_style.INK),
    ("uc_escm/vrdr", "VR-DR", "v", fig_style.MID),
)


def collect(roots) -> dict:
    """{配置键: [(seed, history 行列表, run_dir)]}；同键同种子重复即报错。"""
    out, seen = {}, {}
    for root in roots:
        root = Path(root)
        if not root.exists():
            raise SystemExit(f"[错误] 找不到目录：{root}")
        for h in sorted(root.rglob("state_history.jsonl")):
            if "_stale" in h.parts:
                continue
            try:
                key, seed = exp_io.key_seed(h.parent)
            except ValueError:
                continue
            if (key, seed) in seen:
                raise SystemExit(f"[重复] {key} seed{seed}：\n  {seen[(key, seed)]}\n  {h.parent}")
            seen[(key, seed)] = h.parent
            out.setdefault(key, []).append((seed, exp_io.read_history(h.parent), h.parent))
    return out


def loss_total(row: dict) -> float:
    tl = row.get("train_loss")
    if isinstance(tl, dict) and tl:
        return float(sum(float(v) for v in tl.values()))
    if isinstance(tl, (int, float)):
        return float(tl)
    return float("nan")


def series(hist: list, field: str) -> dict:
    out = {}
    for r in hist:
        e = int(r.get("epoch", -1))
        if field == "loss":
            if e >= 1:
                out[e] = loss_total(r)
        else:
            v = r.get(field)
            out[e] = float(v) if v is not None else float("nan")
    return out


def best_epoch(hist: list, run_dir: Path):
    """早停选中的轮次：train.py 写在 metrics.json 的 early_stop.best_epoch；
    旧产物回退到 state.json 或 state_history 末行。都没有返回 None。"""
    import json
    mj = run_dir / "metrics.json"
    if mj.exists():
        v = (json.loads(mj.read_text(encoding="utf-8")).get("early_stop") or {}).get("best_epoch")
        if v is not None:
            return int(v)
    st = run_dir / "state.json"
    if st.exists():
        v = json.loads(st.read_text(encoding="utf-8")).get("best_epoch")
        if v is not None:
            return int(v)
    return int(hist[-1]["best_epoch"]) if hist and hist[-1].get("best_epoch") is not None else None


def main() -> int:
    ap = argparse.ArgumentParser(description="训练曲线（state_history.jsonl）")
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--out-dir", default="doc/202610-选题/figures")
    ap.add_argument("--stem", default="figA-training-curves")
    ap.add_argument("--csv", default="doc/202610-选题/实验归档/训练曲线数据.csv")
    args = ap.parse_args()

    runs = collect(args.roots)
    if not runs:
        print("[错误] 没找到任何 state_history.jsonl")
        return 1

    # 1) 早停选中轮次 + 缺 history 的 run
    print("== 早停选中轮次（best_epoch）==")
    for key, *_ in STYLE:
        items = runs.get(key, [])
        bes = [best_epoch(h, d) for _, h, d in items]
        n_ep = [max((int(r["epoch"]) for r in h), default=0) for _, h, _ in items]
        print(f"{key:13s} n={len(items)} best_epoch={bes} 训练到第几轮={n_ep}")

    # 2) CSV
    csv_path = (PROJECT / args.csv).resolve()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["config", "seed", "epoch", "train_loss_total", "val_ctr_auc", "val_cvr_auc",
                    "val_cvr_logloss", "best_epoch_so_far", "train_sec"])
        for key in sorted(runs):
            for seed, hist, _ in sorted(runs[key], key=lambda x: x[0]):
                for r in hist:
                    w.writerow([key, seed, r.get("epoch"), loss_total(r) if int(r.get("epoch", 0)) >= 1 else "",
                                r.get("val_ctr_auc"), r.get("val_cvr_auc"), r.get("val_cvr_logloss"),
                                r.get("best_epoch"), r.get("train_sec")])
    print(f"[out] {csv_path}")

    # 3) 图
    fig_style.apply()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    panels = (("loss", r"训练损失 / 第 1 轮", "(a)"),
              ("val_ctr_auc", "val CTR AUC", "(b)"),
              ("val_cvr_auc", "val CVR AUC", "(c)"))
    for ax, (field, ylabel, tag) in zip(axes, panels):
        for key, label, marker, color in STYLE:
            items = runs.get(key, [])
            if not items:
                continue
            per_seed = []
            for _, hist, _ in items:
                s = series(hist, field)
                if field == "loss" and 1 in s and s[1] and not np.isnan(s[1]):
                    s = {e: v / s[1] for e, v in s.items()}
                per_seed.append(s)
            epochs = sorted({e for s in per_seed for e in s})
            mat = np.array([[s.get(e, np.nan) for e in epochs] for s in per_seed], dtype=float)
            if np.all(np.isnan(mat)):
                continue  # 例如 mlp_cvr 没有 CTR
            for row in mat:
                ax.plot(epochs, row, color=fig_style.PALE, linewidth=0.5, zorder=1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # 某轮全种子缺值时 nanmean 告警
                mean = np.nanmean(mat, axis=0)
            ax.plot(epochs, mean, color=color, marker=marker, markersize=3.4, markerfacecolor="white",
                    markeredgewidth=0.8, linewidth=1.0, label=label, zorder=3)
        ax.set_xlabel("轮次（0 = 训练前）" if field != "loss" else "轮次")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y")
        ax.text(0.02, 0.04, tag, transform=ax.transAxes, fontsize=8.5, color=fig_style.MID)
        fig_style.tidy(ax)
    axes[0].legend(loc="upper right", frameon=False, fontsize=7, handletextpad=0.3)
    fig.tight_layout(w_pad=1.2)
    for p in fig_style.save(fig, (PROJECT / args.out_dir).resolve(), args.stem):
        print(f"[out] {p}")
    print("判读：(a) 单调下降 + (b) 在早停选中轮附近见顶后持平/回落 → 正常收敛；"
          "(c) 波动大是 val 正例少所致，不作收敛判据。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
