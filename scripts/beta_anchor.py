"""新增分析 B + C：β 加密的跑前检查、分界点 β* 估计、真实数据 β 锚定。不用 GPU。

B. β 加密（训练用现成的 run_c5.py，不写新启动器、不重新造数）：
   β ∈ {0, 0.5, 1, 2, 4} 是开题报告事先写定的网格；0.5 与 4 的标签已在
   outputs/semisynth/seed0_10p/ 落盘但未训练。**不要用 build_semisynth --force 重造**：
   它会删整个 seed0_10p 目录（含 e_noise 臂的噪声文件）。
     python scripts/beta_anchor.py precheck          # 确认数据齐、点击率钉在 4%
     python scripts/run_c5.py --betas beta_0p5,beta_4 --dry-run
     python scripts/run_c5.py --betas beta_0p5,beta_4            # 24 run，约 5 小时

C. 分析（训练完成后）：
     python scripts/beta_anchor.py analyze \
         --real-roots <必做 1 确认的变体目录> \
         --out doc/202610-选题/实验归档/β锚定.md
   1) 分界点 β*：var/var(MLP) 的三种子均值随 β 的折线，与 1 的交点（线性插值）；
   2) 锚定：半合成各 β 下纠偏模型的 corr(pCTR, pCVR)（logit Pearson，evaluate 已落盘），
      与真实主表 test 上同一量对照，反插值得到真实数据的「等效 β」。

口径与边界（事前写定）：
- β=0 用 c5_b0_fixed（固定 1 轮、无早停），β>0 用 c5_b5（早停），与图 6 一致；
- 锚定只在「corr 随 β 单调」时成立；不单调或真实值落在网格外，如实报告「无法锚定」，不外推；
- 半合成来自 10% 样本 + 教师模型，真实主表是全量；等效 β 只是**量级参照**，不是同一数据上的测量；
- β=4 含教师外推误差（24 号 §5.8），只作上界参照。
"""

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import exp_io  # noqa: E402
from exp_io import fmt  # noqa: E402

LABELS = ROOT / "outputs/semisynth/seed0_10p"
RUNS = ROOT / "artifacts/runs/c5"
BETAS = ("beta_0", "beta_0p5", "beta_1", "beta_2", "beta_4")
NEW_BETAS = ("beta_0p5", "beta_4")
METHODS = ("ips", "dr", "vrdr")
SEEDS = (0, 1, 2)
TARGET_CTR, CTR_TOL = 0.04, 1e-3


def beta_value(name: str) -> float:
    return float(name[len("beta_"):].replace("p", "."))


def exps(beta: str) -> tuple:
    return ("c5_b0_fixed", "c5_b0_fixed_mlp") if beta == "beta_0" else ("c5_b5", "c5_b5_mlp")


# ------------------------------------------------------------------ precheck


def precheck(_args) -> int:
    bad = 0
    manifest = LABELS / "manifest.json"
    detail = {}
    if manifest.exists():
        detail = json.loads(manifest.read_text(encoding="utf-8")).get("beta_detail", {})
    else:
        print(f"[缺] {manifest}")
        bad += 1
    for b in NEW_BETAS:
        for split in ("train", "val", "test"):
            p = LABELS / b / f"{split}.parquet"
            ok = p.exists()
            bad += not ok
            print(f"{'[有]' if ok else '[缺]'} {p.relative_to(ROOT)}")
        rec = detail.get(f"{beta_value(b):g}") or {}
        tr = (rec.get("splits") or {}).get("train") or {}
        rate = tr.get("mean_propensity")
        if rate is None:
            clicks, rows = tr.get("clicks"), tr.get("n_rows")
            if clicks is not None and rows:
                rate = float(clicks) / float(rows)
        if rate is None:
            print(f"[缺] manifest 里没有 β={beta_value(b):g} 的 splits.train.mean_propensity"
                  "（且无 train clicks/n_rows）")
            bad += 1
        else:
            ok = abs(float(rate) - TARGET_CTR) < CTR_TOL
            bad += not ok
            print(f"{'[OK]' if ok else '[偏]'} β={beta_value(b):g} train click_rate={float(rate):.4%}（目标 4%）")
        existing = sorted(p.parent.parent.name for p in (RUNS / b).glob("c5_b5*/*/seed*/metrics.json")) \
            if (RUNS / b).exists() else []
        print(f"     已有训练产物 {len(existing)} 个")
    if bad:
        print(f"[停止] {bad} 项不满足；**不要用 --force 重造 seed0_10p**，先查 manifest 与目录")
        return 1
    print("数据齐全。下一步：python scripts/run_c5.py --betas beta_0p5,beta_4 --dry-run")
    return 0


# ------------------------------------------------------------------ analyze


def load_c5(beta: str, exp: str, key: str, seed: int):
    model, loss = key.split("/")
    p = RUNS / beta / exp / f"{model}_{loss}" / f"seed{seed}" / "metrics.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8")).get("metrics", {})


def crossings(xs, ys) -> list:
    """折线与 y=1 的交点（线性插值）；返回 [(β*, 方向)]。"""
    out = []
    for i in range(len(xs) - 1):
        a, b = ys[i] - 1.0, ys[i + 1] - 1.0
        if np.isnan(a) or np.isnan(b):
            continue
        if a == 0:
            out.append((xs[i], "触线"))
        elif a * b < 0:
            x = xs[i] + (xs[i + 1] - xs[i]) * a / (a - b)
            out.append((float(x), "亏→赚" if a > 0 else "赚→亏"))
    return out


def inverse_interp(xs, ys, target):
    """ys 随 xs 单调时，求 ys=target 对应的 x；不单调或越界返回 (None, 原因)。"""
    ys = np.asarray(ys, float)
    d = np.diff(ys)
    if not (np.all(d > 0) or np.all(d < 0)):
        return None, "corr 随 β 不单调，无法锚定"
    lo, hi = min(ys), max(ys)
    if not lo <= target <= hi:
        return None, f"真实值 {target:.4f} 落在网格范围 [{lo:.4f}, {hi:.4f}] 之外，不外推"
    order = np.argsort(ys)
    return float(np.interp(target, ys[order], np.asarray(xs, float)[order])), ""


def analyze(args) -> int:
    betas = [b for b in BETAS if (RUNS / b).exists()]
    xs = [beta_value(b) for b in betas]
    lines = ["# β 分界点与真实数据锚定（新增分析 B + C）", "",
             f"- 生成时间：{dt.datetime.now():%Y-%m-%d %H:%M}",
             f"- β 网格：{xs}（β=0 为 c5_b0_fixed，其余 c5_b5）；种子 {list(SEEDS)}", ""]

    # 1) var 比与分界点
    lines += ["## 1. var / var(MLP)（逐种子配对后取均值）", "",
              "| 方法 | " + " | ".join(f"β={x:g}" for x in xs) + " | 分界点 β* |",
              "| --- | " + " | ".join("---:" for _ in xs) + " | --- |"]
    incomplete = []
    for m in METHODS:
        means = []
        for b in betas:
            e, e_mlp = exps(b)
            r = []
            for s in SEEDS:
                mv, mm = load_c5(b, e, f"uc_escm/{m}", s), load_c5(b, e_mlp, "mlp_cvr/bce", s)
                if mv is None or mm is None:
                    incomplete.append(f"{b} {m} seed{s}")
                    continue
                r.append(exp_io.dig(mv, "bias_vs_pstar.var") / exp_io.dig(mm, "bias_vs_pstar.var"))
            means.append(float(np.mean(r)) if r else float("nan"))
        cx = crossings(xs, means)
        cx_txt = "；".join(f"{x:.2f}（{d}）" for x, d in cx) or "无交点"
        lines.append(f"| {m} | " + " | ".join(fmt(v, 3) for v in means) + f" | {cx_txt} |")
    if incomplete:
        lines += ["", f"> 缺产物 {len(incomplete)} 个：{', '.join(incomplete[:8])}{' …' if len(incomplete) > 8 else ''}"]
    lines += ["", "> 线性插值只给量级；相邻网格点之间的形状未测，不写成精确值。", ""]

    # 2) 锚定
    lines += ["## 2. corr(pCTR, pCVR)（logit Pearson）随 β", "",
              "| 方法 | " + " | ".join(f"β={x:g}" for x in xs) + " | 真实 test | 等效 β |",
              "| --- | " + " | ".join("---:" for _ in xs) + " | ---: | --- |"]
    real = exp_io.load_test(args.real_roots) if args.real_roots else None
    for m in METHODS:
        corr = []
        for b in betas:
            e, _ = exps(b)
            vals = [exp_io.dig(load_c5(b, e, f"uc_escm/{m}", s) or {}, "corr_ctr_cvr.logit_pearson") for s in SEEDS]
            corr.append(exp_io.mean_sd(vals)[0])
        real_v = float("nan")
        if real is not None:
            real_v = exp_io.mean_sd(real.values(f"uc_escm/{m}", "corr_ctr_cvr.logit_pearson").values())[0]
        if np.isnan(real_v):
            anchor = "（未给 --real-roots 或真实产物无 corr）"
        else:
            x, why = inverse_interp(xs, corr, real_v)
            anchor = f"{x:.2f}" if x is not None else why
        lines.append(f"| {m} | " + " | ".join(fmt(v, 4) for v in corr) + f" | {fmt(real_v, 4)} | {anchor} |")
    lines += ["", "## 判读（事前写定）", "",
              "- 等效 β 小于分界点 β* → 真实数据处在「纠偏亏」的区间，与主表未检出差异一致（同一个故事）；",
              "- 等效 β 大于 β* → 真实数据本应「纠偏赚」，与主表结果冲突，必须在 5.10 正面讨论"
              "（候选解释：点击空间评估测不到曝光空间收益、半合成与真实数据的偏差机制不同）；",
              "- 无法锚定 → 如实写，不用其他量替代。", ""]
    report = "\n".join(lines)
    print(report)
    if args.out:
        out = ROOT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report, encoding="utf-8")
        print(f"已写入 {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="β 加密跑前检查 / 分界点与锚定分析")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("precheck")
    pa = sub.add_parser("analyze")
    pa.add_argument("--real-roots", nargs="*", default=[], help="真实主表变体的 test 目录")
    pa.add_argument("--out", default="")
    args = ap.parse_args()
    return precheck(args) if args.cmd == "precheck" else analyze(args)


if __name__ == "__main__":
    sys.exit(main())
