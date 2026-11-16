"""B7 两臂：纠偏权重的倾向来源 = 真实 π_β（logged）vs 估计倾向（estimated）。

1. 同一 β 上两臂的倾向输入确实不同，默认仍是估计值；
2. 真实 π_β 缺失（文件 / propensity 列）时明确报错，不静默退化；
3. 臂目录与 run 记录的 propensity_source 必须一致，否则逐对比较会串臂；
4. 训练侧 `data.propensity_source=logged` 时 compute_loss 用 batch 的 π_β。
"""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from src import train
from src.data import build_semisynth as bs
from src.data import dataset

BETA = 0.5


def _write_labels(labels: Path, beta: float, split: str = "val", with_propensity=True):
    """按 build 的列口径写一份最小标签文件（row_id / click / conversion / propensity）。"""
    path = labels / bs._beta_dir(beta) / f"{split}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 8
    columns = {
        "row_id": np.arange(n, dtype=np.int64),
        "click": np.array([1, 0, 1, 1, 0, 1, 0, 0], dtype=np.int8),
        "conversion": np.array([0, 0, 1, 0, 0, 1, 0, 0], dtype=np.int8),
    }
    if with_propensity:
        columns["propensity"] = np.array(
            [0.02, 0.04, 0.08, 0.16, 0.02, 0.08, 0.32, 0.04], dtype=np.float32
        )
    pq.write_table(pa.table({k: pa.array(v) for k, v in columns.items()}), path)
    return path


def _write_manifest(labels: Path, mean_propensity: float = None):
    e = np.asarray([0.02, 0.04, 0.08, 0.16, 0.02, 0.08, 0.32, 0.04])
    labels.mkdir(parents=True, exist_ok=True)
    (labels / "manifest.json").write_text(json.dumps({
        "parquet": "data/aliccp/30_sample",
        "beta_detail": {
            f"{BETA:g}": {"splits": {"val": {
                "n_rows": 8,
                "mean_propensity": float(e.mean()) if mean_propensity is None else mean_propensity,
            }}}
        },
    }), encoding="utf-8")


def _estimated() -> np.ndarray:
    return np.full(8, 0.04, dtype=np.float64)


def test_resolve_propensity_two_arms_differ(tmp_path):
    labels = tmp_path / "labels"
    _write_labels(labels, BETA)
    _write_manifest(labels)
    est = _estimated()

    logged = bs.resolve_propensity("logged", est, labels=str(labels), beta=BETA)
    estimated = bs.resolve_propensity("estimated", est, labels=str(labels), beta=BETA)

    assert logged.shape == estimated.shape == est.shape
    assert not np.allclose(logged, estimated)
    assert np.allclose(logged, [0.02, 0.04, 0.08, 0.16, 0.02, 0.08, 0.32, 0.04])
    assert np.allclose(estimated, est)


def test_default_source_keeps_estimated(tmp_path):
    est = _estimated()
    # 不传 labels / beta 也能走默认 estimated：默认行为不依赖 B7 产物
    assert np.allclose(bs.resolve_propensity(None, est), est)
    assert np.allclose(bs.resolve_propensity("", est), est)


def test_missing_propensity_column_errors(tmp_path):
    labels = tmp_path / "labels"
    _write_labels(labels, BETA, with_propensity=False)
    with pytest.raises(ValueError, match="propensity"):
        bs.load_propensity(str(labels), BETA)


def test_missing_propensity_file_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="真实 π_β"):
        bs.load_propensity(str(tmp_path / "empty"), BETA)


def test_manifest_mean_mismatch_errors(tmp_path):
    labels = tmp_path / "labels"
    _write_labels(labels, BETA)
    _write_manifest(labels, mean_propensity=0.99)
    with pytest.raises(ValueError, match="manifest"):
        bs.load_propensity(str(labels), BETA)


def _write_run(root: Path, arm: str, method: str, seed: int, source: str):
    run = root / bs._beta_dir(BETA) / arm / method / f"seed{seed}"
    run.mkdir(parents=True)
    (run / "metrics.json").write_text(
        json.dumps({"config": {"data": {"propensity_source": source}}}), encoding="utf-8"
    )
    return run


def test_arm_layout_discovery_and_consistency(tmp_path):
    root = tmp_path / "runs"
    _write_run(root, "pi_true", "uc_escm_ips", 0, "logged")
    _write_run(root, "pi_est", "uc_escm_ips", 0, "estimated")
    _write_run(root, "pi_est", "uc_escm_ips", 1, "estimated")

    per_arm = bs.discover_arm_runs(str(root), betas=[BETA], seeds=[0, 1])
    assert set(per_arm) == {"pi_true", "pi_est"}
    assert len(per_arm["pi_true"][BETA]["uc_escm_ips"]) == 1
    assert len(per_arm["pi_est"][BETA]["uc_escm_ips"]) == 2
    bs._check_arm_consistency(per_arm)

    run = per_arm["pi_true"][BETA]["uc_escm_ips"][0]
    assert bs.run_propensity_source(run) == "logged"
    assert bs.arm_propensity_source("pi_true") == "logged"
    assert bs.b7_arm("logged") == "pi_true"
    assert bs.b7_arm(None) == "pi_est"


def test_arm_mismatch_errors(tmp_path):
    root = tmp_path / "runs"
    # 记录的是估计倾向，却放进 pi_true 臂：逐对比较会串臂，必须报错
    _write_run(root, "pi_true", "uc_escm_dr", 0, "estimated")
    per_arm = bs.discover_arm_runs(str(root), betas=[BETA], seeds=[0])
    with pytest.raises(ValueError, match="串臂"):
        bs._check_arm_consistency(per_arm)


def _fake_out(propensity_like_logit: float = 0.0):
    return {
        "ctr_logit": torch.full((4,), propensity_like_logit),
        "cvr_logit": torch.zeros(4),
        "imp": torch.zeros(4),
    }


def _weighting(losses):
    return sum(losses.values()), dict(losses)


def test_compute_loss_logged_uses_batch_propensity():
    out = _fake_out()
    batch = {
        "click": torch.ones(4),
        "conv": torch.zeros(4),
        "propensity": torch.full((4,), 0.02),
    }
    loss_cfg = {"name": "ips"}
    calib = {"temperature": 1.0, "tau": 0.0}

    estimated, est_detail = train.compute_loss(out, batch, loss_cfg, calib, _weighting)
    _, logged_detail = train.compute_loss(
        out, batch, loss_cfg, calib, _weighting, propensity_source="logged"
    )
    assert not torch.allclose(est_detail["cvr"], logged_detail["cvr"])

    delta = torch.nn.functional.binary_cross_entropy_with_logits(
        out["cvr_logit"], batch["conv"], reduction="none"
    )
    manual = (batch["click"] * delta / batch["propensity"]).mean()
    assert torch.allclose(logged_detail["cvr"], manual)


def test_compute_loss_logged_without_propensity_errors():
    out = _fake_out()
    batch = {"click": torch.ones(4), "conv": torch.zeros(4)}
    with pytest.raises(ValueError, match="propensity"):
        train.compute_loss(
            out, batch, {"name": "ips"}, {"temperature": 1.0, "tau": 0.0},
            _weighting, propensity_source="logged",
        )


def _write_feature_dir(root: Path, split: str, n: int):
    path = root / split
    path.mkdir(parents=True)
    pq.write_table(
        pa.table({
            "uid": pa.array(np.arange(n), type=pa.int64()),
            "click": pa.array(np.ones(n, dtype=np.int8), type=pa.int8()),
            "conversion": pa.array(np.zeros(n, dtype=np.int8), type=pa.int8()),
            "f_206": pa.array([[i] + [0] * 31 for i in range(n)],
                              type=pa.list_(pa.int32(), 32)),
        }),
        path / f"part-{split}.parquet",
    )


def test_semisynth_logged_requires_propensity_column(tmp_path):
    l2 = tmp_path / "l2"
    _write_feature_dir(l2, "train", 8)
    _write_feature_dir(l2, "val", 8)
    labels = tmp_path / "labels"
    _write_labels(labels, BETA, split="train", with_propensity=False)
    _write_labels(labels, BETA, split="val", with_propensity=False)

    cfg = {
        "l2": str(l2), "labels": str(labels), "beta_dir": bs._beta_dir(BETA),
        "splits": ["train", "val"],
    }
    with pytest.raises(ValueError, match="propensity"):
        dataset.semisynth_paths(dict(cfg, propensity_source="logged"))
    # 默认 estimated 不受影响
    sources = dataset.semisynth_paths(dict(cfg))
    assert not sources["train"].require_propensity
