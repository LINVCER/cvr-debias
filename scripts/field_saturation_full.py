"""建议 8：在全量数据上复核「wide 通路 6 个域就够用」（19 号 §2 的结论原在 10% 开发集上得出）。

口径与 19 号「边际可加组合」一致：每个域用 CTR 目标编码（slot0、alpha=20、prior=表内点击率），
把各域 logit 直接相加，无交互、无 embedding，算 CTR AUC。比较 5 个域集合：
  S5  = 206 508 210 853 216        （19 号 OOS 峰值）
  S6  = S5 + 207                   （当前 wide 通路，aliccp_full_f6）
  S21 = 全部 23 域 − {101, 128}
  S22 = S21 + 101（用户 ID，看用户记忆红利）
  S23 = 全部 23 域
判读（事前写定）：|AUC(S21) − AUC(S6)| < 0.002 → 「6 域饱和」在全量上成立；否则改写成「在 10% 上成立」。
措辞边界：这只说明 **wide 通路** 6 个域就够，不能说「模型只需要 6 个特征」——deep 主体用全部 23 域。

步骤：
1. 在全量 train 上建 23 域 CTR 表（行集用训练同一套 SplitSource + uid 谓词，读 configs/data/aliccp.yaml）；
2. **逐位对表**：新表里那 6 个域的 cnt/pos/prior 必须与现有 artifacts/te/aliccp_full_f6.npz 完全一致，
   否则说明建表口径与主表不同，停止（exit 1），不出数；
3. 在 val、test 上流式查表（use_full=True），算 5 个集合的加性 AUC 与逐域 AUC。

不用 GPU；建表要扫一遍全量 train（约 4,000 万行），预计半天以内。
用法：
    python scripts/field_saturation_full.py \
        --out data/aliccp/90_reports/03_dataset/field_saturation_full.json
    # 已建过表：加 --table artifacts/te/aliccp_full_f23.npz --skip-build
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset import SplitSource, aliccp_paths, uid_keep_mask  # noqa: E402
from src.data.prepare_aliccp import SPARSE_FIELDS  # noqa: E402
from src.evaluation.metrics import auc_score  # noqa: E402
from src.features.target_encoding import MAX_LEN, TargetEncoder  # noqa: E402

F6 = ["206", "508", "210", "853", "216", "207"]
SETS = {
    "S5": F6[:5],
    "S6": F6,
    "S21": [f for f in SPARSE_FIELDS if f not in ("101", "128")],
    "S22": [f for f in SPARSE_FIELDS if f != "128"],
    "S23": list(SPARSE_FIELDS),
}
BATCH = 65536
SAT_TOL = 0.002


def check_against_f6(enc23: TargetEncoder, f6_path: Path) -> list:
    """新表里的 6 个域与现有 f6 表逐位比对，返回不一致项。"""
    ref = TargetEncoder.load(f6_path)
    bad = []
    if abs(enc23.prior - ref.prior) > 0:
        bad.append(f"prior {enc23.prior!r} != {ref.prior!r}")
    if enc23.alpha != ref.alpha or enc23.n_folds != ref.n_folds:
        bad.append(f"alpha/n_folds {enc23.alpha}/{enc23.n_folds} != {ref.alpha}/{ref.n_folds}")
    for f in ref.fields:
        i, j = enc23.fields.index(f), ref.fields.index(f)
        if not np.array_equal(enc23.cnt[i], ref.cnt[j]):
            bad.append(f"cnt_{f} 不一致")
        if not np.array_equal(enc23.pos[i], ref.pos[j]):
            bad.append(f"pos_{f} 不一致")
    return bad


def score_split(enc: TargetEncoder, src) -> tuple:
    """流式查表：返回 (te [N, 23], click [N])。只取 slot0，避免把 23×32 整列读进内存。"""
    cols = [f"f_{f}" for f in enc.fields]
    te_parts, click_parts = [], []
    for path in src.files():
        for rb in pq.ParquetFile(path).iter_batches(batch_size=BATCH, columns=cols + ["uid", "click"]):
            names = rb.schema.names
            uid = np.asarray(rb.column(names.index("uid")).to_numpy(zero_copy_only=False), np.int64)
            keep = uid_keep_mask(uid, src.uid_filter) if src.uid_filter else np.ones(uid.size, bool)
            if not keep.any():
                continue
            s0 = []
            for c in cols:
                col = rb.column(names.index(c))
                if hasattr(col, "combine_chunks"):
                    col = col.combine_chunks()
                flat = np.asarray(col.values.to_numpy(zero_copy_only=False))
                s0.append(flat.reshape(-1, MAX_LEN)[keep, :1])
            ids = torch.from_numpy(np.stack(s0, axis=1).astype(np.int64))   # [B, 23, 1]
            uids = torch.from_numpy(uid[keep])
            te_parts.append(enc.transform(ids, uids, use_full=True, cols=list(range(len(cols)))).numpy())
            click_parts.append(np.asarray(rb.column(names.index("click")).to_numpy(), np.float32)[keep])
    return np.concatenate(te_parts), np.concatenate(click_parts)


def main() -> int:
    ap = argparse.ArgumentParser(description="全量数据上的 wide 域饱和复核")
    ap.add_argument("--data-cfg", default="configs/data/aliccp.yaml")
    ap.add_argument("--table", default="artifacts/te/aliccp_full_f23.npz")
    ap.add_argument("--f6-table", default="artifacts/te/aliccp_full_f6.npz")
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--out", default="data/aliccp/90_reports/03_dataset/field_saturation_full.json")
    args = ap.parse_args()

    data_cfg = yaml.safe_load((ROOT / args.data_cfg).read_text(encoding="utf-8"))
    raw = aliccp_paths(data_cfg)
    # 统一成「项目根下的 SplitSource」：val/test 无 uid 谓词，train 沿用配置里的谓词
    paths = {k: (SplitSource([ROOT / d for d in v.dirs], v.uid_filter) if isinstance(v, SplitSource)
                 else SplitSource([ROOT / v])) for k, v in raw.items()}
    table = ROOT / args.table
    t0 = time.time()
    if args.skip_build:
        enc = TargetEncoder.load(table)
    else:
        tr = paths["train"]
        print(f"[build] 23 域 CTR 表：{tr}", flush=True)
        enc = TargetEncoder.build(tr.dirs, list(SPARSE_FIELDS), ROOT / data_cfg["vocab"], alpha=20.0,
                                  uid_filter=tr.uid_filter)
        enc.save(table)
        print(f"[build] rows={enc.stats['rows']:,} prior={enc.prior:.6f} -> {table} "
              f"({time.time() - t0:.0f}s)", flush=True)

    bad = check_against_f6(enc, ROOT / args.f6_table)
    if bad:
        print("[停止] 新表的 6 个域与主表 f6 表不一致，建表口径不同，不出数：")
        for b in bad:
            print("   ", b)
        return 1
    print("[对表] 6 个域的 cnt/pos/prior 与 aliccp_full_f6 逐位一致", flush=True)

    res = {"table": args.table, "f6_check": "identical", "alpha": enc.alpha, "prior": enc.prior,
           "sets": SETS, "splits": {}, "rule": f"|S21−S6| < {SAT_TOL} → 饱和成立"}
    for split in args.splits:
        src = paths[split]
        te, click = score_split(enc, src)
        idx = {f: i for i, f in enumerate(enc.fields)}
        add = {name: float(auc_score(click, te[:, [idx[f] for f in fs]].sum(axis=1)))
               for name, fs in SETS.items()}
        per = {f: float(auc_score(click, te[:, i])) for f, i in idx.items()}
        gap = add["S21"] - add["S6"]
        res["splits"][split] = {"rows": int(click.size), "click": int(click.sum()),
                                "additive_auc": add, "per_field_auc": per,
                                "S21_minus_S6": gap, "saturated": abs(gap) < SAT_TOL,
                                "user_id_bonus_S22_minus_S21": add["S22"] - add["S21"]}
        print(f"[{split}] rows={click.size:,} " + " ".join(f"{k}={v:.4f}" for k, v in add.items())
              + f" | S21−S6={gap:+.4f} → {'饱和成立' if abs(gap) < SAT_TOL else '不成立'}", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写入 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
