"""`data_name=semisynth` 的数据路径：row_id 回 L2 取特征 + 严格切分（B5 前提）。

用 2 个 train 分片（6 + 4 行）和 1 个 val 分片（5 行）构造最小闭环：

1. 能加载：标签按 row_id 跨文件拼到 L2 特征上，顺序 / uid / 标签逐行对齐；
2. 特征不复制：L2 里的 click / conversion 被 β 标签替换，不是原表标签；
3. val 与 train 的 row_id（复合键 `(split, row_id)`）无交集，特征目录与标签文件也不同；
4. 误用即报错：train 分片当 val 源、train 标签当 val 标签、train 源做评估、行数不齐。
"""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from src import train
from src.data import dataset

TRAIN_SIZES = (6, 4)      # 两个分片，跨文件才能验证 row_id 偏移
VAL_ROWS = 5
BASE_UID = 100


def _write_features(dir_path: Path, n_rows: int, uid_start: int, value_start: int) -> None:
    """写一个特征分片；f_206 第 0 位 = 全局行号 + 2，L2 标签故意全 1 以便识别是否被替换。"""
    dir_path.mkdir(parents=True, exist_ok=True)
    lists = [[value_start + i] + [0] * 31 for i in range(n_rows)]
    pq.write_table(
        pa.table({
            "uid": pa.array(np.arange(uid_start, uid_start + n_rows), type=pa.int64()),
            "click": pa.array(np.ones(n_rows, dtype=np.int8), type=pa.int8()),
            "conversion": pa.array(np.ones(n_rows, dtype=np.int8), type=pa.int8()),
            "f_206": pa.array(lists, type=pa.list_(pa.int32(), 32)),
        }),
        dir_path / f"part-{dir_path.name}-{uid_start:04d}.parquet",
    )


def _write_labels(path: Path, n_rows: int, click: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({
            "row_id": pa.array(np.arange(n_rows), type=pa.int64()),
            "click": pa.array(np.asarray(click, dtype=np.int8), type=pa.int8()),
            "conversion": pa.array(np.asarray(click, dtype=np.int8) & 1, type=pa.int8()),
            "propensity": pa.array(np.full(n_rows, 0.04, dtype=np.float32)),
        }),
        path,
    )


@pytest.fixture()
def bundle(tmp_path: Path) -> dict:
    l2 = tmp_path / "l2"
    start = 0
    for i, n in enumerate(TRAIN_SIZES):
        _write_features(l2 / "train", n, BASE_UID + start, start + 2)
        start += n
    _write_features(l2 / "val", VAL_ROWS, BASE_UID + 50, 2)

    labels = tmp_path / "labels"
    n_train = sum(TRAIN_SIZES)
    train_click = [i % 2 for i in range(n_train)]
    val_click = [1 if i < 3 else 0 for i in range(VAL_ROWS)]
    _write_labels(labels / "beta_0" / "train.parquet", n_train, train_click)
    _write_labels(labels / "beta_0" / "val.parquet", VAL_ROWS, val_click)

    cfg = {
        "data_name": "semisynth",
        "data": {
            "l2": str(l2),
            "labels": str(labels),
            "beta_dir": "beta_0",
            "splits": ["train", "val"],
        },
    }
    return {
        "l2": l2, "labels": labels, "cfg": cfg,
        "n_train": n_train, "train_click": train_click, "val_click": val_click,
    }


def _collect(source, batch_size=4, shuffle=False, generator=None) -> dict:
    parts = list(source.iter_batches(
        batch_size, shuffle=shuffle, generator=generator
    ))
    return {k: torch.cat([p[k] for p in parts], dim=0) for k in parts[0]}


def test_load_data_returns_semisynth_sources(bundle):
    data = train.load_data(bundle["cfg"])

    assert set(data) == {"train", "val"}
    assert all(isinstance(v, dataset.SemisynthSource) for v in data.values())
    assert data["train"].n_rows == bundle["n_train"]
    assert data["val"].n_rows == VAL_ROWS
    # β 目录来自配置，不是代码写死
    assert data["train"].label_path == bundle["labels"] / "beta_0" / "train.parquet"
    assert data["train"].feature_dir == bundle["l2"] / "train"


def test_batches_join_labels_by_row_id(bundle):
    src = dataset.semisynth_paths(bundle["cfg"]["data"])["train"]
    out = _collect(src, batch_size=4)

    # 跨 2 个分片按 row_id 顺序拼接：特征值 2..11、uid 100..109
    assert out["ids"][:, 0, 0].tolist() == list(range(2, 2 + bundle["n_train"]))
    assert out["user_ids"].tolist() == list(
        range(BASE_UID, BASE_UID + bundle["n_train"])
    )
    # 标签来自 β 文件，而不是 L2 里那列全 1 的原始标签
    assert out["click"].tolist() == [float(v) for v in bundle["train_click"]]
    assert out["conv"].tolist() == [float(v) for v in bundle["train_click"]]
    assert torch.allclose(out["propensity"], torch.full((bundle["n_train"],), 0.04))

    # 打乱分片顺序后，uid → click 的对应关系不能错位
    gen = torch.Generator().manual_seed(0)
    shuffled = _collect(src, batch_size=4, shuffle=True, generator=gen)
    mapping = dict(zip(shuffled["user_ids"].tolist(), shuffled["click"].tolist()))
    for i, click in enumerate(bundle["train_click"]):
        assert mapping[BASE_UID + i] == float(click)


def test_val_and_train_row_ids_are_disjoint(bundle):
    data = dataset.semisynth_paths(bundle["cfg"]["data"])
    train_src, val_src = data["train"], data["val"]

    raw_train = set(range(train_src.n_rows))
    raw_val = set(range(val_src.n_rows))
    # 两个 split 的 row_id 都从 0 起，单看 row_id 本来就会重合——身份是复合键
    assert raw_train & raw_val
    assert {(train_src.split, i) for i in raw_train}.isdisjoint(
        {(val_src.split, i) for i in raw_val}
    )
    # 真正保证「没见过」的是目录与文件不同
    assert train_src.feature_dir != val_src.feature_dir
    assert train_src.label_path != val_src.label_path


def test_train_shards_rejected_for_eval(bundle):
    labels = bundle["labels"] / "beta_0"
    # 1) 拿 train 特征目录冒充 val
    with pytest.raises(ValueError, match="split=train"):
        dataset.SemisynthSource("val", bundle["l2"] / "train", labels / "val.parquet")
    # 2) 拿 train 标签冒充 val
    with pytest.raises(ValueError, match="train.parquet"):
        dataset.SemisynthSource("val", bundle["l2"] / "val", labels / "train.parquet")
    # 3) train 源不许当评估集
    train_src = dataset.semisynth_paths(bundle["cfg"]["data"])["train"]
    with pytest.raises(ValueError, match="不能用于评估"):
        train_src.as_eval()
    # 4) 真实入口 predict 在碰模型之前就拦住
    with pytest.raises(ValueError, match="不能用于评估"):
        train.predict(None, train_src, batch_size=4, device="cpu")


def test_row_count_mismatch_is_rejected(bundle, tmp_path):
    bad = tmp_path / "bad" / "beta_0" / "train.parquet"
    _write_labels(bad, sum(TRAIN_SIZES) - 1, [0] * (sum(TRAIN_SIZES) - 1))
    with pytest.raises(ValueError, match="特征行数"):
        dataset.SemisynthSource("train", bundle["l2"] / "train", bad)

    # row_id 不是从 0 开始的连续行号时也要挡住
    shifted = tmp_path / "shifted" / "beta_0" / "train.parquet"
    shifted.parent.mkdir(parents=True)
    pq.write_table(
        pa.table({
            "row_id": pa.array(np.arange(1, sum(TRAIN_SIZES) + 1), type=pa.int64()),
            "click": pa.array(np.zeros(sum(TRAIN_SIZES), dtype=np.int8), type=pa.int8()),
            "conversion": pa.array(np.zeros(sum(TRAIN_SIZES), dtype=np.int8), type=pa.int8()),
        }),
        shifted,
    )
    with pytest.raises(ValueError, match="row_id"):
        dataset.SemisynthSource("train", bundle["l2"] / "train", shifted)


def test_semisynth_paths_requires_beta_dir_and_heldout_val(bundle):
    cfg = dict(bundle["cfg"]["data"])
    cfg.pop("beta_dir")
    with pytest.raises(KeyError, match="beta_dir"):
        dataset.semisynth_paths(cfg)

    no_val = dict(bundle["cfg"]["data"], splits=["train"])
    with pytest.raises(ValueError, match="val"):
        dataset.semisynth_paths(no_val)
