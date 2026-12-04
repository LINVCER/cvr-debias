"""把 artifacts/runs 下的 metrics.json 聚成论文用的 Markdown 表。

手工搬数字进论文是错误与返工的主要来源，主表、消融表都由本脚本生成。
分组键取自每个 run 自己的 metrics.json 里的 config（exp_name / model_name /
loss_name / seed），不按目录名猜配置：同一批次的产物可能分散在多个根目录
（如 E 盘旧 run 与 C 盘新 run），mlp_cvr 也可能落在 b5_full_mlp 而非
b5_full 子目录，按目录硬匹配会漏行。
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

COLUMNS = [
    ("CVR AUC", ("cvr_click_space", "auc")),
    ("CVR PR-AUC", ("cvr_click_space", "pr_auc")),
    ("CTCVR AUC", ("ctcvr_exposure", "auc")),
    ("CTR AUC", ("ctr_exposure", "auc")),
    ("ECE(CVR)", ("cvr_click_space", "ece")),
    ("PCOC(CVR)", ("cvr_click_space", "pcoc")),
    ("Bias vs p*", ("bias_vs_pstar", "bias")),
]


def _get(metrics: dict, path) -> float:
    cur = metrics
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return float("nan")
        cur = cur[key]
    try:
        return float(cur)
    except (TypeError, ValueError):
        return float("nan")


def run_identity(path: Path, payload: dict) -> tuple:
    """从 run 自己的 config 取分组键；旧 run 缺字段时回退到目录名。"""
    cfg = payload.get("config") or {}
    exp = cfg.get("exp_name") or path.parent.parent.parent.name
    model_name, loss_name = cfg.get("model_name"), cfg.get("loss_name")
    model = f"{model_name}_{loss_name}" if model_name and loss_name else path.parent.parent.name
    seed = (cfg.get("train") or {}).get("seed")
    if seed is None:
        seed = path.parent.name
    return exp, model, seed


def collect(runs_dirs: list) -> dict:
    groups = defaultdict(lambda: defaultdict(list))
    seen = set()
    for runs_dir in runs_dirs:
        for path in sorted(Path(runs_dir).rglob("metrics.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            exp, model, seed = run_identity(path, payload)
            if (exp, model, seed) in seen:
                print(f"[warn] 重复 run 已跳过：{path}（exp={exp} model={model} seed={seed}）",
                      file=sys.stderr)
                continue
            seen.add((exp, model, seed))
            for title, key in COLUMNS:
                groups[(exp, model)][title].append(_get(payload.get("metrics", {}), key))
    return groups


def fmt(values) -> str:
    arr = np.asarray([v for v in values if not np.isnan(v)])
    if arr.size == 0:
        return "—"
    if arr.size == 1:
        return f"{arr[0]:.4f}"
    return f"{arr.mean():.4f} ± {arr.std(ddof=1):.4f}"


def main():
    parser = argparse.ArgumentParser(description="聚表")
    parser.add_argument("--runs", nargs="+", default=["artifacts/runs"],
                        help="一个或多个 run 根目录（可同时给 E 盘旧路径与 C 盘新路径）")
    parser.add_argument("--out", default="doc/tables")
    args = parser.parse_args()

    groups = collect(args.runs)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    header = "| 方法 | " + " | ".join(t for t, _ in COLUMNS) + " |"
    sep = "| --- | " + " | ".join("---" for _ in COLUMNS) + " |"
    lines = [header, sep]
    for (exp, model), values in sorted(groups.items()):
        cells = [fmt(values.get(t, [])) for t, _ in COLUMNS]
        lines.append(f"| {model} ({exp}) | " + " | ".join(cells) + " |")

    text = "\n".join(lines) + "\n\n每格为 mean ± std（多种子）；与最强基线差异显著者需另行打标记。\n"
    (out_dir / "main_table.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
