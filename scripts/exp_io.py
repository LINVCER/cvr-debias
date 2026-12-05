"""实验方案（28 号）各脚本共用的读数与配对统计工具。

只读不写：从 run 目录读 val 的 metrics.json、test 的 pred/test_metrics.json 或汇总 JSON，
按 `<model>_<loss>/seed<k>` 解析配置键与种子。

三条纪律（来自 12 号的三类错误）：
1. 同一配置同一种子在多个来源里出现 → 直接报错，不静默取其一（防「声明 ≠ 产物」）；
2. 每个数都带来源路径，打印时可追溯到文件；
3. 配对检验只用两侧都有的种子，并把种子列表一起返回。
"""

import json
from pathlib import Path

import numpy as np

# 主表三指标：(短名, metrics 内点号路径)
METRICS = (
    ("ctr", "ctr_exposure.auc"),
    ("cvr", "cvr_click_space.auc"),
    ("ctcvr", "ctcvr_exposure.auc"),
)
VARIANTS = ("uc_escm/ips", "uc_escm/dr", "uc_escm/vrdr")
BASELINE = "mmoe/esmm"
N3_SEEDS = (0, 3, 4)  # 10% 档 MMoE seed1/2 触发坍缩判据（A1 §6），n=3 口径对所有配置统一用 0/3/4


def dig(d: dict, path: str) -> float:
    """按点号路径取数，缺失返回 nan。"""
    cur = d
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return float("nan")
        cur = cur[part]
    try:
        return float(cur)
    except (TypeError, ValueError):
        return float("nan")


def key_seed(run_path) -> tuple:
    """从 `.../<model>_<loss>/seed<k>` 解析 (`model/loss`, k)。

    loss 名不含下划线（esmm/bce/ips/dr/vrdr/snips），model 可能含（uc_escm、mlp_cvr），
    所以从右边切一刀。
    """
    p = Path(str(run_path).replace("\\", "/"))
    if not p.name.startswith("seed"):
        raise ValueError(f"不是 seed 目录：{run_path}")
    seed = int(p.name[len("seed"):])
    model, loss = p.parent.name.rsplit("_", 1)
    return f"{model}/{loss}", seed


class Store:
    """{配置键: {种子: (metrics 字典, 来源路径)}}，重复即报错。"""

    def __init__(self):
        self.data = {}

    def add(self, key: str, seed: int, metrics: dict, src: str, allow_dup: bool = False):
        slot = self.data.setdefault(key, {})
        if seed in slot and not allow_dup:
            raise RuntimeError(
                f"[重复] {key} seed{seed} 出现在两个来源：\n  {slot[seed][1]}\n  {src}\n"
                "请用 --roots/--summary 只给一个批次，或先确认哪一批才是主表来源。")
        slot[seed] = (metrics, src)

    def keys(self):
        return sorted(self.data)

    def seeds(self, key: str) -> list:
        return sorted(self.data.get(key, {}))

    def value(self, key: str, seed: int, path: str) -> float:
        return dig(self.data[key][seed][0], path)

    def values(self, key: str, path: str, seeds=None) -> dict:
        slot = self.data.get(key, {})
        use = sorted(slot) if seeds is None else [s for s in seeds if s in slot]
        return {s: dig(slot[s][0], path) for s in use}

    def source(self, key: str, seed: int) -> str:
        return self.data[key][seed][1]


def load_val(roots, store: Store = None) -> Store:
    """扫 roots 下所有 metrics.json（训练进程写的 val 口径）。"""
    store = store or Store()
    for root in roots:
        root = Path(root)
        if not root.exists():
            raise FileNotFoundError(f"找不到目录：{root}")
        for p in sorted(root.rglob("metrics.json")):
            if "_stale" in p.parts or "pred" in p.parts:
                continue
            try:
                key, seed = key_seed(p.parent)
            except ValueError:
                continue
            payload = json.loads(p.read_text(encoding="utf-8"))
            store.add(key, seed, payload.get("metrics", {}), str(p))
    return store


def load_test(roots=(), summaries=(), store: Store = None) -> Store:
    """test 口径：roots 下的 pred/test_metrics.json，加上汇总 JSON（list[{run, metrics}]）。"""
    store = store or Store()
    for root in roots:
        root = Path(root)
        if not root.exists():
            raise FileNotFoundError(f"找不到目录：{root}")
        for p in sorted(root.rglob("pred/test_metrics.json")):
            if "_stale" in p.parts:
                continue
            key, seed = key_seed(p.parent.parent)
            payload = json.loads(p.read_text(encoding="utf-8"))
            store.add(key, seed, payload.get("metrics", payload), str(p))
    for f in summaries:
        f = Path(f)
        if not f.exists():
            raise FileNotFoundError(f"找不到汇总：{f}")
        for rec in json.loads(f.read_text(encoding="utf-8")):
            if rec.get("split", "test") != "test":
                continue
            key, seed = key_seed(rec["run"])
            store.add(key, seed, rec["metrics"], f"{f}#{rec['run']}")
    return store


def mean_sd(vals) -> tuple:
    x = np.asarray(list(vals), dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan"), float("nan")
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else float("nan")


def paired(a: dict, b: dict, seeds=None) -> dict:
    """种子配对：返回均值差、差的 SD、双侧 t / p、MDD80 与实际配对种子。

    MDD80 = (t_{0.975, n−1} + t_{0.80, n−1}) · sd_d / √n，
    即双侧 α=0.05、检验力 80% 下能检出的最小平均差（12 号 E74 的口径）。
    """
    common = sorted(set(a) & set(b))
    if seeds is not None:
        common = [s for s in common if s in set(seeds)]
    d = np.array([a[s] - b[s] for s in common], dtype=float)
    n = len(d)
    out = {"n": n, "seeds": common, "diff": float(d.mean()) if n else float("nan"),
           "sd": float("nan"), "t": float("nan"), "p": float("nan"), "mdd80": float("nan")}
    if n < 2:
        return out
    sd = float(d.std(ddof=1))
    out["sd"] = sd
    from scipy import stats
    crit = float(stats.t.ppf(0.975, n - 1) + stats.t.ppf(0.80, n - 1))
    out["mdd80"] = crit * sd / np.sqrt(n)
    if sd > 0:
        t = float(d.mean() / (sd / np.sqrt(n)))
        out["t"] = t
        out["p"] = float(2 * stats.t.sf(abs(t), n - 1))
    return out


def fmt(x, nd: int = 4) -> str:
    if x is None:
        return "—"
    try:
        if np.isnan(x):
            return "—"
    except TypeError:
        return str(x)
    return f"{x:.{nd}f}"


def read_history(run_dir) -> list:
    """读 state_history.jsonl，只保留最后一次完整训练（从最后一个 epoch=0 行开始）。

    文件是追加写，重跑会在后面再接一段；同一 epoch 出现多次时取最后一段。
    """
    p = Path(run_dir) / "state_history.jsonl"
    if not p.exists():
        return []
    rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    start = 0
    for i, r in enumerate(rows):
        if int(r.get("epoch", -1)) == 0:
            start = i
    seg = rows[start:]
    # 段内若仍有重复 epoch（不应出现），取最后一次
    by_epoch = {}
    for r in seg:
        by_epoch[int(r.get("epoch", -1))] = r
    return [by_epoch[e] for e in sorted(by_epoch)]
