"""按真实 uid 重切 val：物化 30_sample/val_uid，train 侧只做谓词过滤（不落盘）。

背景（14 号 D9a）：
- 旧 val 按 `user_id`（公共特征组索引）切，同一真实用户的曝光会横跨 train/val，
  评估侧存在用户级泄漏；
- 目标：val ∩ train 的 uid 数 = 0。

切分口径（确定性、O(1)/行）：
    val   := uid % MOD <  KEEP_MIN
    train := uid % MOD >= KEEP_MIN

本脚本只做两件事：
1. 扫「旧 train + 旧 val」两源，把 val 谓词命中的行原样（全 28 列、ZSTD）写到 `30_sample/val_uid`；
2. 统计并对账：uid 交集必须为 0；train+val 合计行数 / click / conversion 与重切前一致；
   test 目录只读不写（记录 mtime 与 md5 供前后比对）。

不写 train、不删任何旧目录、不动 `20_processed`。
"""

import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]


def _dir_stats(path: Path) -> dict:
    files = sorted(path.glob("*.parquet"))
    return {
        "files": len(files),
        "bytes": sum(f.stat().st_size for f in files),
        "mtime": {f.name: round(f.stat().st_mtime, 3) for f in files},
    }


def _md5_aggregate(path: Path) -> str:
    h = hashlib.md5()
    for f in sorted(path.glob("*.parquet")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description="按 uid 重切 val（只物化 val，train 侧不落盘）")
    ap.add_argument("--src-train", default="data/aliccp/30_sample/train")
    ap.add_argument("--src-val", default="data/aliccp/30_sample/val")
    ap.add_argument("--out", default="data/aliccp/30_sample/val_uid")
    ap.add_argument("--test", default="data/aliccp/30_sample/test")
    ap.add_argument("--mod", type=int, default=100)
    ap.add_argument("--keep-min", type=int, default=5, help="val 谓词：uid %% mod < keep_min")
    ap.add_argument("--shard-rows", type=int, default=25000)
    ap.add_argument("--batch-rows", type=int, default=65536)
    ap.add_argument("--report-dir", default="data/aliccp/90_reports/03_dataset")
    ap.add_argument("--overwrite", action="store_true", help="out 已存在时清空重写")
    args = ap.parse_args()

    src_train, src_val = ROOT / args.src_train, ROOT / args.src_val
    out, test = ROOT / args.out, ROOT / args.test
    for d in (src_train, src_val, test):
        if not d.exists():
            raise FileNotFoundError(d)

    train_files = sorted(src_train.glob("*.parquet"))
    val_files = sorted(src_val.glob("*.parquet"))
    if not train_files or not val_files:
        raise FileNotFoundError("源目录缺少 parquet 分片")

    if out.exists():
        if not args.overwrite:
            raise SystemExit(f"{out} 已存在；确认要重写请加 --overwrite")
        shutil.rmtree(out)
    out.mkdir(parents=True)

    # test 只读基线：任何写入都会被前后 mtime / md5 比对抓出来
    test_before = {**_dir_stats(test), "md5": _md5_aggregate(test)}
    free_before = shutil.disk_usage(ROOT).free

    schema = pq.ParquetFile(train_files[0]).schema_arrow
    if pq.ParquetFile(val_files[0]).schema_arrow != schema:
        raise SystemExit("旧 train 与旧 val 的 schema 不一致，无法合并物化")

    stats = {"val": {"rows": 0, "click": 0, "conversion": 0},
             "train": {"rows": 0, "click": 0, "conversion": 0}}
    val_uids, train_uids = set(), set()
    buf: list = []
    buf_rows = 0
    shard_idx = 0

    def flush_shard():
        """把缓冲区落成一个 ≤ shard_rows 的分片。"""
        nonlocal buf, buf_rows, shard_idx
        if not buf:
            return
        table = pa.concat_tables(buf) if len(buf) > 1 else buf[0]
        path = out / f"part-{shard_idx:02d}.parquet"
        with pq.ParquetWriter(path, schema, compression="zstd") as w:
            w.write_table(table)
        shard_idx += 1
        buf, buf_rows = [], 0

    def write_val(table):
        nonlocal buf, buf_rows
        start = 0
        while start < table.num_rows:
            take = min(args.shard_rows - buf_rows, table.num_rows - start)
            buf.append(table.slice(start, take))
            buf_rows += take
            start += take
            if buf_rows >= args.shard_rows:
                flush_shard()

    for files in (val_files, train_files):
        for f in files:
            for rb in pq.ParquetFile(f).iter_batches(batch_size=args.batch_rows):
                table = pa.Table.from_batches([rb])
                uid = table.column("uid")
                if uid.null_count:
                    raise SystemExit(f"{f.name} 存在 null uid，不能按 uid 切分")
                uid_np = uid.to_numpy(zero_copy_only=False).astype(np.int64)
                in_val = (uid_np % args.mod) < args.keep_min
                for tag, mask in (("val", in_val), ("train", ~in_val)):
                    if not mask.any():
                        continue
                    sub = table.filter(pa.array(mask))
                    click = sub.column("click").to_numpy(zero_copy_only=False)
                    conv = sub.column("conversion").to_numpy(zero_copy_only=False)
                    stats[tag]["rows"] += sub.num_rows
                    stats[tag]["click"] += int((click > 0).sum())
                    stats[tag]["conversion"] += int((conv > 0).sum())
                    (val_uids if tag == "val" else train_uids).update(
                        np.unique(uid_np[mask]).tolist())
                    if tag == "val":
                        write_val(sub)
                    del sub
    flush_shard()

    # ---------------------------------------------------------------- 对账
    total_rows = stats["val"]["rows"] + stats["train"]["rows"]
    total_click = stats["val"]["click"] + stats["train"]["click"]
    total_conv = stats["val"]["conversion"] + stats["train"]["conversion"]
    overlap = len(val_uids & train_uids)
    out_stats = _dir_stats(out)
    test_after = {**_dir_stats(test), "md5": _md5_aggregate(test)}
    free_after = shutil.disk_usage(ROOT).free

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "predicate": f"uid % {args.mod} < {args.keep_min}",
        "sources": {"train": len(train_files), "val": len(val_files)},
        "new_val": stats["val"],
        "new_train_derived": stats["train"],
        "combined": {"rows": total_rows, "click": total_click, "conversion": total_conv},
        "uid": {"n_val": len(val_uids), "n_train": len(train_uids), "overlap": overlap},
        "out": {"files": out_stats["files"], "bytes": out_stats["bytes"]},
        "test_unchanged": test_before["mtime"] == test_after["mtime"]
                          and test_before["md5"] == test_after["md5"],
        "test_files": test_before["files"],
        "test_bytes": test_before["bytes"],
        "test_md5": test_before["md5"],
        "disk": {"out_bytes": out_stats["bytes"], "free_before": free_before,
                 "free_after": free_after, "free_delta": free_after - free_before},
    }

    print(f"predicate            : {report['predicate']}")
    print(f"new val              : rows={stats['val']['rows']:,} click={stats['val']['click']:,} "
          f"conv={stats['val']['conversion']:,} shards={out_stats['files']} "
          f"bytes={out_stats['bytes']:,}")
    print(f"new train (derived)  : rows={stats['train']['rows']:,} click={stats['train']['click']:,} "
          f"conv={stats['train']['conversion']:,}")
    print(f"combined             : rows={total_rows:,} click={total_click:,} conv={total_conv:,}")
    print(f"uid                  : val={len(val_uids):,} train={len(train_uids):,} overlap={overlap}")
    print(f"test unchanged       : {report['test_unchanged']} (md5 {report['test_md5'][:12]}…)")
    print(f"disk                 : out={out_stats['bytes']/2**20:.1f} MiB "
          f"free_delta={report['disk']['free_delta']/2**20:.1f} MiB")

    if overlap != 0:
        raise SystemExit(f"FAIL: val∩train uid = {overlap}，必须为 0")
    if stats["val"]["rows"] == 0:
        raise SystemExit("FAIL: 新 val 为空")

    rep_dir = ROOT / args.report_dir
    rep_dir.mkdir(parents=True, exist_ok=True)
    rep_path = rep_dir / f"resplit_val_uid_{datetime.now().strftime('%Y%m%d-%H%M')}.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"report               : {rep_path}")


if __name__ == "__main__":
    main()
