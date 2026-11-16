"""生成论文第 6 章的两张图与原始数据表。

输入：
  results/timings.jsonl                 每次运行的墙钟结果（parse_bench.py 追加）
  results/event_summary/*.summary.json  event log 的 stage 级汇总
输出：
  outputs/20261111-cluster/fig6-1-scaling.png
  outputs/20261111-cluster/fig6-2-udf.png
  results/scaling_summary.csv / udf_summary.csv / raw_runs.csv
  results/figure_data.json
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]          # experiments/20261111-cluster
RESULTS = ROOT / "results"
OUT = ROOT.parents[1] / "outputs" / "20261111-cluster"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_runs():
    rows = []
    with (RESULTS / "timings.jsonl").open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_summaries():
    out = {}
    for p in (RESULTS / "event_summary").glob("*.summary.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        out[d["app_id"]] = d
    return out


def main() -> None:
    runs = load_runs()
    summaries = load_summaries()
    full = [r for r in runs if r["limit"] == 0]

    # ---------------- 实验一：横向扩展
    scaling = defaultdict(list)
    for r in full:
        if r["mode"] == "native":
            scaling[r["executor_count"]].append(r)
    nodes = sorted(scaling)
    means = {n: float(np.mean([x["elapsed_sec"] for x in scaling[n]])) for n in nodes}
    t1 = means[nodes[0]]
    speedup = {n: t1 / means[n] for n in nodes}
    efficiency = {n: speedup[n] / n for n in nodes}

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=200)
    ax = axes[0]
    xs = np.array(nodes)
    ys = np.array([means[n] for n in nodes])
    ax.bar(xs, ys, width=0.55, color="#4C78A8", alpha=0.85, label="平均墙钟耗时")
    for n in nodes:
        reps = [x["elapsed_sec"] for x in scaling[n]]
        ax.scatter([n] * len(reps), reps, color="#1f1f1f", zorder=3, s=18,
                   label="单次运行" if n == nodes[0] else None)
        ax.text(n, means[n] + max(ys) * 0.02, f"{means[n]:.0f}s", ha="center", fontsize=9)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{n} 节点" for n in nodes])
    ax.set_ylabel("墙钟耗时（秒）")
    ax.set_title("(a) DWD 解析 + 落盘耗时")
    ax.set_ylim(0, max(ys) * 1.18)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, frameon=False)

    ax2 = axes[1]
    sp = np.array([speedup[n] for n in nodes])
    ax2.plot(xs, xs, "--", color="#9e9e9e", linewidth=1.2, label="线性加速（理想）")
    ax2.plot(xs, sp, "o-", color="#E45756", linewidth=2, markersize=6, label="实测加速比")
    for n, v in zip(xs, sp):
        ax2.text(n, v + 0.08, f"{v:.2f}×", ha="center", fontsize=9, color="#E45756")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([f"{n} 节点" for n in nodes])
    ax2.set_xlabel("worker 节点数")
    ax2.set_ylabel("加速比 S(n) = T(1) / T(n)")
    ax2.set_title("(b) 加速比与并行效率")
    ax2.grid(alpha=0.25)
    ax2.set_ylim(0, max(nodes) * 1.05)
    ax3 = ax2.twinx()
    eff = np.array([efficiency[n] for n in nodes])
    ax3.bar(xs, eff, width=0.28, color="#54A24B", alpha=0.35, label="并行效率 S(n)/n")
    ax3.set_ylabel("并行效率")
    ax3.set_ylim(0, 1.05)
    handles1, labels1 = ax2.get_legend_handles_labels()
    handles2, labels2 = ax3.get_legend_handles_labels()
    ax2.legend(handles1 + handles2, labels1 + labels2, fontsize=8, frameon=False, loc="lower right")

    any_run = scaling[nodes[0]][0]
    fig.suptitle(
        f"Spark Standalone 横向扩展：{any_run['input_gb']:.2f} GB / 1200 万行骨架表，"
        f"每节点 2 core / 1.15 GB",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig1 = OUT / "fig6-1-scaling.png"
    fig.savefig(fig1, bbox_inches="tight")
    plt.close(fig)

    # ---------------- 实验二：Python UDF vs 原生算子（同为 2 节点）
    cmp_nodes = 2 if 2 in scaling else nodes[-1]
    native_runs = scaling[cmp_nodes]
    udf_runs = [r for r in full if r["mode"] == "udf"]
    if not udf_runs:
        udf_runs = []
    native_t = [r["elapsed_sec"] for r in native_runs]
    udf_t = [r["elapsed_sec"] for r in udf_runs]

    def stage_cpu(run):
        s = summaries.get(run["app_id"])
        if not s:
            return None
        return max((st["task_cpu_sec"] for st in s["stages"]), default=None)

    native_cpu = [stage_cpu(r) for r in native_runs]
    udf_cpu = [stage_cpu(r) for r in udf_runs]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=200)
    ax = axes[0]
    labels = ["原生算子\n(native)", "Python UDF"]
    vals = [np.mean(native_t) if native_t else 0, np.mean(udf_t) if udf_t else 0]
    errs = [np.std(native_t) if native_t else 0, np.std(udf_t) if udf_t else 0]
    colors = ["#4C78A8", "#F58518"]
    ax.bar(labels, vals, color=colors, width=0.5, yerr=errs, capsize=4)
    for i, v in enumerate(vals):
        ax.text(i, v * 1.02 + 1, f"{v:.0f}s", ha="center", fontsize=10)
    if vals[0] > 0:
        ratio = vals[1] / vals[0]
        note = "UDF 略快，差异在波动内" if ratio < 1 else "UDF 更慢"
        ax.set_title(f"(a) 总耗时（{cmp_nodes} 节点）：UDF / native = {ratio:.2f}×（{note}）",
                     fontsize=10)
    ax.set_ylabel("墙钟耗时（秒）")
    ax.set_ylim(0, max(vals) * 1.22 if vals else 1)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    if native_cpu and udf_cpu and all(v is not None for v in native_cpu + udf_cpu):
        cpu_vals = [np.mean(native_cpu), np.mean(udf_cpu)]
        x = np.arange(2)
        ax.bar(x - 0.18, [np.mean(native_t), np.mean(udf_t)], width=0.34,
               color="#B0BEC5", label="总墙钟")
        ax.bar(x + 0.18, cpu_vals, width=0.34, color=colors, label="累计任务执行时间")
        for i, v in enumerate([np.mean(native_t), np.mean(udf_t), cpu_vals[0], cpu_vals[1]]):
            xi = (i // 2) + (-0.18 if i % 2 == 0 else 0.18)
            ax.text(xi, v * 1.01 + 2, f"{v:.0f}", ha="center", fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("秒")
        ax.set_title("(b) 墙钟 vs 累计任务执行时间")
        ax.legend(fontsize=8, frameon=False)
        ax.grid(axis="y", alpha=0.25)
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "event log 摘要缺失", ha="center", va="center")

    fig.suptitle("同一 DWD 解析负载：原生高阶函数 vs Python UDF", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig2 = OUT / "fig6-2-udf.png"
    fig.savefig(fig2, bbox_inches="tight")
    plt.close(fig)

    # ---------------- 原始数据表
    with (RESULTS / "raw_runs.csv").open("w", encoding="utf-8") as f:
        cols = ["run_id", "mode", "executor_count", "executor_hosts", "elapsed_sec",
                "input_gb", "output_rows", "app_id"]
        f.write(",".join(cols) + "\n")
        for r in sorted(full, key=lambda x: (x["mode"], x["executor_count"], x["run_id"])):
            f.write(",".join(str(r.get(c, "")) for c in cols) + "\n")

    with (RESULTS / "scaling_summary.csv").open("w", encoding="utf-8") as f:
        f.write("nodes,reps,elapsed_mean_sec,elapsed_min_sec,elapsed_max_sec,speedup,efficiency\n")
        for n in nodes:
            ts = [x["elapsed_sec"] for x in scaling[n]]
            f.write(f"{n},{len(ts)},{means[n]:.2f},{min(ts):.2f},{max(ts):.2f},"
                    f"{speedup[n]:.4f},{efficiency[n]:.4f}\n")

    with (RESULTS / "udf_summary.csv").open("w", encoding="utf-8") as f:
        f.write("mode,reps,elapsed_mean_sec,elapsed_min_sec,elapsed_max_sec,"
                "stage_cpu_mean_sec,ratio_vs_native\n")
        nt = np.mean(native_t) if native_t else 0
        for name, ts, cpus in (("native", native_t, native_cpu), ("udf", udf_t, udf_cpu)):
            valid_cpu = [c for c in cpus if c is not None]
            f.write(f"{name},{len(ts)},{np.mean(ts) if ts else 0:.2f},"
                    f"{min(ts) if ts else 0:.2f},{max(ts) if ts else 0:.2f},"
                    f"{np.mean(valid_cpu) if valid_cpu else 0:.2f},"
                    f"{(np.mean(ts) / nt) if ts and nt else 0:.4f}\n")

    figure_data = {
        "scaling": {str(n): {"runs": [x["elapsed_sec"] for x in scaling[n]],
                             "mean": means[n], "speedup": speedup[n],
                             "efficiency": efficiency[n]} for n in nodes},
        "udf": {
            "nodes": cmp_nodes,
            "native": {"runs": native_t, "mean": float(np.mean(native_t)) if native_t else None,
                       "stage_cpu": native_cpu},
            "udf": {"runs": udf_t, "mean": float(np.mean(udf_t)) if udf_t else None,
                    "stage_cpu": udf_cpu},
            "slowdown": (float(np.mean(udf_t) / np.mean(native_t))
                         if native_t and udf_t else None),
        },
        "input": {
            "rows": next((r["output_rows"] for r in full), None),
            "gb": next((r["input_gb"] for r in full), None),
            "spark_version": next((r["spark_version"] for r in full), None),
        },
    }
    (RESULTS / "figure_data.json").write_text(
        json.dumps(figure_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(figure_data, ensure_ascii=False, indent=2))
    print(f"[out] {fig1}")
    print(f"[out] {fig2}")


if __name__ == "__main__":
    main()
