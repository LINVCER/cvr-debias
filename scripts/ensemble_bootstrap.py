"""新增分析 A：种子集成 + 样本级配对检验（不用 GPU，读现有 test 预测）。

动机：种子级配对 t 只有 5 个点，MDD80≈0.015–0.019，大于文献效应（+0.007～0.009）。
这里把每个配置 5 个种子的预测取平均（集成），压掉训练随机性，再在约 167 万个点击样本、
约 9 千个转化上做样本级配对比较。

口径（事前写定，见 30 号预注册草稿）：
- 集成：同一配置 5 个种子的**概率**取算术平均；CTR 先按各 run 自己的温度 T 换成概率；
  CTCVR = 各 run 的 pCTR·pCVR 再平均；
- 主检验：CVR AUC（点击空间），三个纠偏变体集成 vs mmoe/esmm 集成，**配对 DeLong**，
  Holm(3) 校正；辅证：样本级配对 bootstrap 95% CI（复用 significance.sample_level_bootstrap_ci）；
- 次要：CTR、CTCVR 只做 DeLong；基线换成 esmm/esmm 的结果只作对照，不进校正族；
- 行序：所有 run 的 click / conv 必须逐位一致，否则停止（防止跨批预测行序不同）。

解释边界（必须写进论文）：样本级检验的推断对象是「这两个训练好的集成模型在这份 test 上的差」，
不覆盖训练随机性；它回答「差异是不是来自测试样本的抽样波动」，不回答「换一批种子是否还成立」。
两种检验一起报，结论不一致时如实写明。

用法（目录以必做 1 确认的主表来源为准）：
    python scripts/ensemble_bootstrap.py \
        --roots artifacts/runs/b5_te artifacts/runs/b5_full/esmm_esmm artifacts/runs/b5_full/mmoe_esmm \
        --out doc/202610-选题/实验归档/集成检验.md
"""

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import exp_io  # noqa: E402
from exp_io import VARIANTS, fmt  # noqa: E402
from src.evaluation.metrics import auc_score  # noqa: E402
from src.evaluation.significance import holm_bonferroni, sample_level_bootstrap_ci  # noqa: E402

BASES = ("mmoe/esmm", "esmm/esmm")


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def find_runs(roots) -> dict:
    """{配置键: [(seed, run_dir)]}，要求每个 run 有 pred/test.npz；同键同种子重复即报错。"""
    out, seen = {}, {}
    for root in roots:
        for npz in sorted(Path(root).rglob("pred/test.npz")):
            if "_stale" in npz.parts:
                continue
            rd = npz.parent.parent
            key, seed = exp_io.key_seed(rd)
            if (key, seed) in seen:
                raise SystemExit(f"[重复] {key} seed{seed}：\n  {seen[(key, seed)]}\n  {rd}")
            seen[(key, seed)] = rd
            out.setdefault(key, []).append((seed, rd))
    return {k: sorted(v) for k, v in out.items()}


def temperature(rd: Path) -> float:
    """test 前向用的温度：优先 pred/test_metrics.json，其次 metrics.json；都没有则报错。"""
    for name in ("pred/test_metrics.json", "metrics.json"):
        p = rd / name
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            cal = d.get("calibration") or d.get("metrics", {}).get("calibration") or {}
            if "temperature" in cal:
                return float(cal["temperature"])
    raise SystemExit(f"[停止] 找不到温度 T：{rd}（CTR 集成需要各 run 自己的 T）")


class Ensemble:
    """逐 run 累加概率，最后除以 run 数；同时核对行序。"""

    def __init__(self):
        self.click = self.conv = None
        self.sum = {}
        self.per_run_cvr_auc = []
        self.n = 0

    def add(self, rd: Path):
        z = np.load(rd / "pred" / "test.npz")
        click, conv = z["click"].astype(np.int8), z["conv"].astype(np.int8)
        if self.click is None:
            self.click, self.conv = click, conv
        elif not (np.array_equal(click, self.click) and np.array_equal(conv, self.conv)):
            raise SystemExit(f"[停止] 行序或标签与前面的 run 不一致：{rd}")
        p_cvr = _sigmoid(z["cvr"].astype(np.float64))
        parts = {"cvr": p_cvr}
        if "ctr" in z.files:
            p_ctr = _sigmoid(z["ctr"].astype(np.float64) / temperature(rd))
            parts["ctr"] = p_ctr
            parts["ctcvr"] = p_ctr * p_cvr
        else:
            parts["ctcvr"] = p_cvr  # mlp_cvr 无 CTR 头：与 train.evaluate 的口径一致
        for k, v in parts.items():
            self.sum[k] = self.sum.get(k, 0.0) + v
        clicked = click > 0
        self.per_run_cvr_auc.append(auc_score(conv[clicked], p_cvr[clicked]))
        self.n += 1

    def prob(self, k):
        return self.sum[k] / self.n if k in self.sum else None


def delong_paired(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict:
    """配对 DeLong（Sun & Xu 2014 快速算法）：返回两 AUC、差、z、双侧 p。"""
    y = y.astype(bool)
    m, n = int(y.sum()), int((~y).sum())
    scores = np.vstack([a, b])
    pos, neg = scores[:, y], scores[:, ~y]
    tx = np.vstack([stats.rankdata(r) for r in pos])
    ty = np.vstack([stats.rankdata(r) for r in neg])
    tz = np.vstack([stats.rankdata(r) for r in np.hstack([pos, neg])])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    s = np.cov(v01) / m + np.cov(v10) / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    diff = float(aucs[0] - aucs[1])
    z = diff / np.sqrt(var) if var > 0 else float("nan")
    p = float(2 * stats.norm.sf(abs(z))) if var > 0 else float("nan")
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "diff": diff,
            "se": float(np.sqrt(var)) if var > 0 else float("nan"), "z": float(z), "p": p,
            "n_pos": m, "n_neg": n}


def main() -> int:
    ap = argparse.ArgumentParser(description="种子集成 + 样本级配对检验")
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--boot-seed", type=int, default=20261205)
    ap.add_argument("--skip-exposure", action="store_true", help="跳过 CTR/CTCVR（曝光空间行数大，较慢）")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    runs = find_runs(args.roots)
    need = list(VARIANTS) + list(BASES)
    missing = [k for k in need if k not in runs]
    if missing:
        print(f"[停止] 缺少配置的 test.npz：{missing}；已找到 {sorted(runs)}")
        return 1
    seeds = {k: [s for s, _ in runs[k]] for k in need}
    if len({tuple(v) for v in seeds.values()}) != 1:
        print(f"[停止] 各配置种子不一致：{seeds}")
        return 1

    t0 = time.time()
    ens = {}
    for k in need:
        e = Ensemble()
        for _, rd in runs[k]:
            e.add(rd)
        ens[k] = e
        print(f"[集成] {k}: {e.n} run，单 run CVR AUC 均值 {np.mean(e.per_run_cvr_auc):.4f}", flush=True)
    ref = ens[need[0]]
    for k in need[1:]:
        if not (np.array_equal(ens[k].click, ref.click) and np.array_equal(ens[k].conv, ref.conv)):
            print(f"[停止] {k} 与 {need[0]} 的 test 行序不一致")
            return 1
    clicked = ref.click > 0
    y_cvr = ref.conv[clicked]
    y_ctr = ref.click
    y_ctcvr = (ref.click * ref.conv).astype(np.int8)

    lines = ["# 种子集成 + 样本级配对检验（新增分析 A）", "",
             f"- 生成时间：{dt.datetime.now():%Y-%m-%d %H:%M}",
             f"- 输入：{', '.join(args.roots)}；种子 {seeds[need[0]]}",
             f"- test 行数 {ref.click.size:,}，点击 {int(clicked.sum()):,}，转化 {int(y_cvr.sum()):,}",
             "- 口径：概率平均集成；主检验 CVR 配对 DeLong + Holm(3)；bootstrap 只作辅证",
             "- **推断对象是这两个集成模型在这份 test 上的差，不覆盖训练随机性**", "",
             "## 集成前后的 CVR AUC", "", "| 配置 | 单 run 均值 | 集成 |", "| --- | ---: | ---: |"]
    for k in need:
        lines.append(f"| {k} | {fmt(float(np.mean(ens[k].per_run_cvr_auc)))} | "
                     f"{fmt(auc_score(y_cvr, ens[k].prob('cvr')[clicked]))} |")
    lines.append("")

    for base in BASES:
        primary = base == "mmoe/esmm"
        title = "主检验：基线 mmoe/esmm（事前锚点）" if primary else "对照：基线 esmm/esmm（不进校正族）"
        lines += [f"## {title}", "",
                  "| 指标 | 变体 | 变体 AUC | 基线 AUC | 差 | SE | z | p（DeLong） | Holm(3) | bootstrap 95% CI |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
        metric_specs = [("cvr", y_cvr, clicked)]
        if not args.skip_exposure:
            metric_specs += [("ctr", y_ctr, None), ("ctcvr", y_ctcvr, None)]
        for mname, y, mask in metric_specs:
            res = {}
            for v in VARIANTS:
                a, b = ens[v].prob(mname), ens[base].prob(mname)
                if a is None or b is None:
                    continue
                if mask is not None:
                    a, b = a[mask], b[mask]
                r = delong_paired(y, a, b)
                if mname == "cvr" and args.n_boot > 0:
                    r["boot"] = sample_level_bootstrap_ci(y, a, b, n_boot=args.n_boot, seed=args.boot_seed)
                res[v] = r
                print(f"[{base} {mname}] {v} diff={r['diff']:+.5f} p={r['p']:.4g} "
                      f"({time.time() - t0:.0f}s)", flush=True)
            holm = holm_bonferroni({v: r["p"] for v, r in res.items()}) if mname == "cvr" and primary else {}
            for v, r in res.items():
                ci = r.get("boot")
                ci_txt = f"[{fmt(ci['lo'], 5)}, {fmt(ci['hi'], 5)}]" if ci else "—"
                lines.append(f"| {mname} | {v} | {fmt(r['auc_a'])} | {fmt(r['auc_b'])} | {fmt(r['diff'], 5)} | "
                             f"{fmt(r['se'], 5)} | {fmt(r['z'], 2)} | {fmt(r['p'])} | "
                             f"{fmt(holm.get(v)) if holm else '—'} | {ci_txt} |")
        lines.append("")

    lines += ["## 判读规则（事前写定）", "",
              "- Holm(3) 后 p<0.05 且 bootstrap CI 不跨 0 → 「该集成在 test 上显著不同」，方向照实写；",
              "- 与种子级结论（E74：未检出）不一致时，两个都报，并说明推断对象不同；",
              "- 不论方向，都不把它写成「方法优于/劣于」，只写「在本数据、本次训练的集成上」。", "",
              f"总耗时 {time.time() - t0:.0f}s", ""]
    report = "\n".join(lines)
    print(report)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"已写入 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
