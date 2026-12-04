"""目标编码：6 个强域的值级平滑 CTR（14 号 D7 / 批次 2 的 2.1）。

口径与 19 号 §2 的 diag 保持一致：
- 值取该行 slot0（vocab 按曝光加权频次降序，id 越小越热门）；
- p = (n_click + alpha * prior) / (n + alpha)，alpha = 20；
- 表只用 train 统计；训练行用 5 折 OOF（fold = uid % 5，同一用户所有行落同一折），
  val / test 用全量 train 表；未见值 n = 0，p 自然回退全局先验；
- 输出 logit(p)，因为 p 在 0.039 量级，与 logit 空间不同量纲。

`n` 的差异（训练行查 4/5 表、val/test 查全量表）会让评估侧编码质量略高，
这是 OOF 的预期代价，不是实现错误。
"""

import json
from pathlib import Path

import numpy as np
import torch

N_FOLDS = 5
MAX_LEN = 32


class TargetEncoder:
    """多域目标编码器：建表一次，训练/评估按行查表。"""

    def __init__(self, fields, col_idx, dims, alpha, prior, cnt, pos, n_folds=N_FOLDS,
                 label_col: str = "click", sample_filter=None):
        self.fields = list(fields)
        self.col_idx = [int(c) for c in col_idx]
        self.dims = [int(d) for d in dims]
        self.alpha = float(alpha)
        self.prior = float(prior)
        self.n_folds = int(n_folds)
        # 建表口径（provenance）：CTR 用 click；CVR/插补用 conversion，且只在点击行上统计
        self.label_col = str(label_col)
        self.sample_filter = dict(sample_filter) if sample_filter else None
        self.cnt = [np.asarray(a, dtype=np.int64) for a in cnt]   # 每个 [n_folds, dim]
        self.pos = [np.asarray(a, dtype=np.int64) for a in pos]

    @property
    def n_fields(self) -> int:
        return len(self.fields)

    # ------------------------------------------------------------------ 建表

    @classmethod
    def build(cls, shard_dirs, fields, vocab_path, alpha: float = 20.0,
              n_folds: int = N_FOLDS, batch_size: int = 65536, uid_filter=None,
              label_col: str = "click", sample_filter=None):
        """流式扫 train 分片，累计每个域每个 fold 的样本数与正例数。

        shard_dirs 可以是单目录或目录列表（val 重切后 train = 旧 train + 旧 val 两源）；
        uid_filter 给出 `uid % mod >= keep_min` 的行级过滤，与训练侧读分片的谓词一致。

        label_col / sample_filter 用于在别的标签空间建表（14 号 D7 附注）：
        - CTR：默认 label_col=click，不过滤；
        - CVR / 插补：label_col=conversion，sample_filter={"col": "click", "min": 0.5}
          只在点击样本上统计，prior 因此是点击空间的转化率。
        sample_filter 语义是「保留该列取值 >= min 的行」。
        """
        import pyarrow.parquet as pq

        vocab = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
        all_fields = list(vocab["fields"])
        dims_all = [int(d) for d in vocab["field_dims"]]
        col_idx = [all_fields.index(f) for f in fields]
        dims = [dims_all[i] for i in col_idx]

        cnt = [np.zeros((n_folds, d), np.int64) for d in dims]
        pos = [np.zeros((n_folds, d), np.int64) for d in dims]
        cols = [f"f_{f}" for f in fields]
        rows = positives = 0

        filter_col = (sample_filter or {}).get("col")
        read_cols = cols + ["uid", label_col]
        if filter_col and filter_col not in read_cols:
            read_cols.append(filter_col)

        if isinstance(shard_dirs, (str, Path)):
            shard_dirs = [shard_dirs]
        files = []
        for d in shard_dirs:
            fs = sorted(Path(d).glob("*.parquet"))
            if not fs:
                raise FileNotFoundError(f"{d} 下没有 parquet 分片")
            files.extend(fs)

        for path in files:
            for rb in pq.ParquetFile(path).iter_batches(
                batch_size=batch_size, columns=read_cols
            ):
                names = rb.schema.names
                uid = np.asarray(
                    rb.column(names.index("uid")).to_numpy(zero_copy_only=False), dtype=np.int64
                )
                label = np.asarray(
                    rb.column(names.index(label_col)).to_numpy(zero_copy_only=False),
                    dtype=np.float32,
                )
                keep = np.ones(uid.size, dtype=bool)
                if sample_filter:
                    fv = np.asarray(
                        rb.column(names.index(filter_col)).to_numpy(zero_copy_only=False),
                        dtype=np.float32,
                    )
                    keep &= fv >= float(sample_filter.get("min", 0.5))
                if uid_filter:
                    # 与训练侧读分片共用同一个谓词：切分过滤 + 抽样桶必须逐位一致，
                    # 否则表统计的行集与训练行集不同，会静默泄漏或漏统计
                    from src.data.dataset import uid_keep_mask

                    keep &= uid_keep_mask(uid, uid_filter)
                uid, label = uid[keep], label[keep]
                fold = uid % n_folds
                positive = label > 0.5
                rows += label.size
                positives += int(positive.sum())
                for i, c in enumerate(cols):
                    col = rb.column(names.index(c))
                    if hasattr(col, "combine_chunks"):
                        col = col.combine_chunks()
                    flat = np.asarray(col.values.to_numpy(zero_copy_only=False))
                    s0 = flat.reshape(-1, MAX_LEN)[:, 0].astype(np.int64)[keep]
                    key = fold * dims[i] + s0
                    cnt[i] += np.bincount(key, minlength=n_folds * dims[i]).reshape(n_folds, dims[i])
                    if positive.any():
                        pos[i] += np.bincount(
                            key[positive], minlength=n_folds * dims[i]
                        ).reshape(n_folds, dims[i])
        if rows == 0:
            raise ValueError("train 分片为空，无法建目标编码表")
        enc = cls(fields, col_idx, dims, alpha, positives / rows, cnt, pos, n_folds,
                  label_col=label_col, sample_filter=sample_filter)
        enc.stats = {
            "rows": rows,
            "positives": positives,
            # 旧字段名保留，CLI 与历史记录仍在读 clicks
            "clicks": positives,
            "label_col": label_col,
            "sample_filter": sample_filter,
        }
        return enc

    # ------------------------------------------------------------------ 存取

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "fields": np.array(self.fields),
            "col_idx": np.array(self.col_idx),
            "dims": np.array(self.dims),
            "alpha": np.array(self.alpha),
            "prior": np.array(self.prior),
            "n_folds": np.array(self.n_folds),
            # 新增键只做 provenance；旧表没有这两个键时按 CTR 口径读取
            "label_col": np.array(self.label_col),
            "sample_filter": np.array(json.dumps(self.sample_filter, ensure_ascii=False)),
        }
        for i, f in enumerate(self.fields):
            payload[f"cnt_{f}"] = self.cnt[i]
            payload[f"pos_{f}"] = self.pos[i]
        np.savez(path, **payload)

    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=False)
        fields = [str(f) for f in data["fields"]]
        label_col = str(data["label_col"]) if "label_col" in data else "click"
        raw_filter = str(data["sample_filter"]) if "sample_filter" in data else ""
        sample_filter = json.loads(raw_filter) if raw_filter not in ("", "null") else None
        return cls(
            fields,
            data["col_idx"],
            data["dims"],
            float(data["alpha"]),
            float(data["prior"]),
            [data[f"cnt_{f}"] for f in fields],
            [data[f"pos_{f}"] for f in fields],
            int(data["n_folds"]),
            label_col=label_col,
            sample_filter=sample_filter,
        )

    # ------------------------------------------------------------------ 查表

    def _logit(self, cnt: np.ndarray, pos: np.ndarray) -> np.ndarray:
        p = (pos + self.alpha * self.prior) / (cnt + self.alpha)
        return np.log(p / (1.0 - p)).astype(np.float32)

    def table_logit(self, i: int, fold=None) -> np.ndarray:
        """返回某个域一张表（fold=None 时用全量 train）的 logit。"""
        cnt = self.cnt[i].sum(axis=0) if fold is None else self.cnt[i][fold]
        pos = self.pos[i].sum(axis=0) if fold is None else self.pos[i][fold]
        return self._logit(cnt, pos)

    def transform(self, ids: torch.Tensor, uids: torch.Tensor, use_full: bool = False,
                  cols=None) -> torch.Tensor:
        """ids [B, F, K] + uids [B] → te_logit [B, n_fields]（CPU 张量）。

        use_full=True 用全量 train 表（val / test）；False 按 uid 的折查 OOF 表（train）。
        cols 用于传入已裁掉其它域的 ids（离线评估脚本），默认按 vocab 全列下标取。
        """
        col_idx = self.col_idx if cols is None else list(cols)
        s0 = ids[:, col_idx, 0].detach().cpu().numpy().astype(np.int64)
        folds = (uids.detach().cpu().numpy().astype(np.int64) % self.n_folds) if not use_full else None
        out = np.empty(s0.shape, dtype=np.float32)
        for i in range(self.n_fields):
            if use_full:
                c = self.cnt[i].sum(axis=0)[s0[:, i]]
                p = self.pos[i].sum(axis=0)[s0[:, i]]
            else:
                c = self.cnt[i][folds, s0[:, i]]
                p = self.pos[i][folds, s0[:, i]]
            out[:, i] = self._logit(c, p)
        return torch.from_numpy(out)


def main():
    """建表 CLI：python -m src.features.target_encoding --shards ... --fields ..."""
    import argparse

    ap = argparse.ArgumentParser(description="在 train 分片上建目标编码表（可多源 + uid 过滤）")
    ap.add_argument("--shards", nargs="+", required=True, help="一个或多个 train 分片目录")
    ap.add_argument("--fields", nargs="+", required=True, help="域号，如 206 508 210 853 216 207")
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=20.0)
    ap.add_argument("--n-folds", type=int, default=N_FOLDS)
    ap.add_argument("--mod", type=int, default=0, help="给定时启用 uid 过滤：uid %% mod >= keep_min")
    ap.add_argument("--keep-min", type=int, default=0)
    ap.add_argument("--hash-mod", type=int, default=0,
                    help="给定时再按 splitmix64(uid) %% hash_mod < hash_keep_max 抽样")
    ap.add_argument("--hash-keep-max", type=int, default=0)
    ap.add_argument("--label-col", default="click", help="正例列；CVR/插补用 conversion")
    ap.add_argument("--filter-col", default=None,
                    help="给定时只保留该列 >= --filter-min 的行（CVR 传 click）")
    ap.add_argument("--filter-min", type=float, default=1.0)
    args = ap.parse_args()

    uid_filter = None
    if args.mod or args.hash_mod:
        uid_filter = {"mod": args.mod, "keep_min": args.keep_min}
        if args.hash_mod:
            uid_filter["hash_mod"] = args.hash_mod
            uid_filter["hash_keep_max"] = args.hash_keep_max
    sample_filter = (
        {"col": args.filter_col, "min": args.filter_min} if args.filter_col else None
    )
    enc = TargetEncoder.build(args.shards, args.fields, args.vocab,
                              alpha=args.alpha, n_folds=args.n_folds, uid_filter=uid_filter,
                              label_col=args.label_col, sample_filter=sample_filter)
    enc.save(args.out)
    print(f"rows={enc.stats['rows']:,} positives={enc.stats['positives']:,} "
          f"prior={enc.prior:.6f} label={enc.label_col} filter={enc.sample_filter} "
          f"fields={enc.fields} -> {args.out}")


if __name__ == "__main__":
    main()
