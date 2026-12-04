"""把 uid 哈希抽样后的训练子集物化成独立分片（A1 稳定性分析用）。

为什么必须物化：训练侧若在流式读分片时按 uid 谓词过滤，每个 epoch 仍要解码全量
40,184,732 行、只把其中 90% 丢掉，10% 档的 epoch 与 100% 档几乎同价（实测首个 run
20 分钟未跑完第 1 轮）。物化后 epoch 只解码抽样行。

行集口径与 `TargetEncoder.build` 完全同一份谓词（`uid_keep_mask`），因此 TE 表统计的
行集与训练行集逐位一致。

用法：python scripts/materialize_sample.py --hash-mod 100 --hash-keep-max 10 \
        --out data/aliccp/30_sample/p10/train
"""
import argparse
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import uid_keep_mask  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default="data/aliccp/20_processed/train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hash-mod", type=int, default=100)
    ap.add_argument("--hash-keep-max", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=100_000)
    args = ap.parse_args()

    src_dir = ROOT / args.shards if not Path(args.shards).is_absolute() else Path(args.shards)
    out_dir = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(src_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"{src_dir} 下没有 parquet 分片")

    filt = {"hash_mod": args.hash_mod, "hash_keep_max": args.hash_keep_max}
    rows_in = rows_out = pos_out = 0
    for i, f in enumerate(files):
        writer = None
        try:
            for rb in pq.ParquetFile(f).iter_batches(batch_size=args.batch_size):
                uid = rb.column(rb.schema.names.index("uid")).to_numpy()
                rows_in += uid.size
                keep = uid_keep_mask(uid, filt)
                if not bool(keep.any()):
                    continue
                sub = pa.Table.from_batches([rb]).filter(pa.array(keep))
                if writer is None:
                    writer = pq.ParquetWriter(out_dir / f"part-{i:05d}.parquet", rb.schema)
                writer.write_table(sub)
                rows_out += sub.num_rows
                pos_out += int(sum(sub.column("click").to_pylist()))
        finally:
            if writer is not None:
                writer.close()
    print(f"rows_in={rows_in:,} rows_out={rows_out:,} clicks={pos_out:,} -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
