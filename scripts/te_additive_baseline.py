"""6 域加性基线（1.1 口径）：在指定 split 上用目标编码表逐行求和算 CTR AUC。

口径固定为与 2.1b 接线判据一致：同样的 6 个域、slot0、alpha / prior 取自表本身
（建表时 alpha=20）、评估侧查全量 train 表（use_full=True）。
表不同 → 建表样本不同，所以结果必须连同「表路径 + split 路径」一起落盘，避免再把
test 上的 0.568111 当成新 val 的门槛（14 号 D11）。

用法：
    python scripts/te_additive_baseline.py --split data/aliccp/30_sample/val_uid \
        --table artifacts/te/aliccp_10p_f6_uid.npz --out <json>
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.metrics import auc_score  # noqa: E402
from src.features.target_encoding import TargetEncoder  # noqa: E402

BATCH = 65536


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, help="split 分片目录，如 data/aliccp/30_sample/val_uid")
    ap.add_argument("--table", required=True, help="目标编码表 .npz")
    ap.add_argument("--out", required=True, help="结果 json 路径")
    ap.add_argument("--tag", default="", help="结果里的口径标签")
    args = ap.parse_args()

    t0 = time.time()
    enc = TargetEncoder.load(ROOT / args.table)
    fields = enc.fields
    assert len(fields) == 6, f"加性基线要求 6 域，表里有 {fields}"
    cols = [f"f_{f}" for f in fields]
    files = sorted((Path(ROOT / args.split)).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"{args.split} 下没有 parquet 分片")

    te_parts, click_parts, uid_parts = [], [], []
    for path in files:
        for rb in pq.ParquetFile(path).iter_batches(batch_size=BATCH, columns=cols + ["uid", "click"]):
            names = rb.schema.names
            ids = []
            for c in cols:
                col = rb.column(names.index(c))
                if hasattr(col, "combine_chunks"):
                    col = col.combine_chunks()
                ids.append(np.asarray(col.values.to_numpy(zero_copy_only=False)).reshape(-1, 32))
            ids_t = torch.from_numpy(np.stack(ids, axis=1).astype(np.int64))   # [B, 6, 32]
            uids = torch.from_numpy(np.asarray(rb.column(names.index("uid")).to_numpy()).astype(np.int64))
            te_parts.append(enc.transform(ids_t, uids, use_full=True, cols=list(range(len(fields)))).numpy())
            click_parts.append(np.asarray(rb.column(names.index("click")).to_numpy(), np.float32))
            uid_parts.append(uids.numpy())

    te = np.concatenate(te_parts)          # [N, 6]
    click = np.concatenate(click_parts)
    uid = np.concatenate(uid_parts)
    add = te.sum(axis=1)
    res = {
        "tag": args.tag,
        "table": args.table,
        "split": args.split,
        "alpha": enc.alpha,
        "prior": enc.prior,
        "fields": fields,
        "rows": int(click.size),
        "click": int(click.sum()),
        "n_uid": int(np.unique(uid).size),
        "n_unique_scores": int(np.unique(add).size),
        "additive6_auc": float(auc_score(click, add)),
        "per_domain_auc": {f: float(auc_score(click, te[:, i])) for i, f in enumerate(fields)},
        "seconds": round(time.time() - t0, 1),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
