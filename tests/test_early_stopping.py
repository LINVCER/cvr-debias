"""早停 monitor 的方向与点击空间口径。"""

import pytest
import torch

from src.train import (
    ES_MIN_EPOCH,
    ES_MONITORS,
    _assert_selected_healthy,
    _es_better,
    _es_improved,
    _es_metric,
    _val_cvr_logloss,
    resolve_early_stopping,
)


def test_monitor_must_be_declared_when_enabled() -> None:
    with pytest.raises(ValueError, match="必须显式声明"):
        resolve_early_stopping({"enabled": True, "patience": 2})


def test_monitor_direction_is_resolved() -> None:
    enabled, monitor, mode, patience, min_delta = resolve_early_stopping(
        {"enabled": True, "monitor": "val_cvr_logloss", "patience": 2, "min_delta": 1e-4}
    )
    assert (enabled, monitor, mode, patience) == (True, "val_cvr_logloss", "min", 2)
    assert abs(min_delta - 1e-4) < 1e-12
    assert resolve_early_stopping({"enabled": False})[0] is False


def test_monitor_registry_directions() -> None:
    assert ES_MONITORS == {"val_ctr_auc": "max", "val_cvr_logloss": "min"}


def test_improvement_respects_direction_and_min_delta() -> None:
    assert _es_improved(0.6, 0.5, "max", 0.0)
    assert not _es_improved(0.5, 0.5, "max", 1e-4)
    assert _es_improved(0.4, 0.5, "min", 0.0)
    assert not _es_improved(0.49995, 0.5, "min", 1e-4)


def test_selection_is_strict_argmax_regardless_of_min_delta() -> None:
    """选点不看 min_delta：+5e-5 在旧规则下不换，argmax 必须换。"""
    assert ES_MIN_EPOCH == 1
    assert _es_better(0.57645, 0.57640, "max")
    assert _es_better(0.57645, None, "max")
    assert not _es_better(0.57640, 0.57645, "max")
    assert _es_better(0.0300, 0.0301, "min")
    # 同一对数让 patience 不累计（增益未超 1e-4），但选点仍会切换
    assert not _es_improved(0.57645, 0.57640, "max", 1e-4)
    assert _es_better(0.57645, 0.57640, "max")


def test_selected_checkpoint_must_be_trained() -> None:
    _assert_selected_healthy({"deep_std": 0.31, "cvr_logit_std": 0.2}, 1)
    with pytest.raises(RuntimeError, match="deep_std"):
        _assert_selected_healthy({"deep_std": 0.0, "cvr_logit_std": 6e-5}, 1)
    # 无 wide 通路（mlp_cvr）时退回看 CVR 头方差
    with pytest.raises(RuntimeError, match="cvr_logit_std"):
        _assert_selected_healthy({"cvr_logit_std": 1e-7}, 1)
    _assert_selected_healthy({"cvr_logit_std": 0.3}, 1)


def test_cvr_logloss_only_uses_clicked_rows() -> None:
    pred = {
        "cvr": torch.tensor([10.0, -10.0, -10.0, 10.0]),
        "click": torch.tensor([1.0, 0.0, 1.0, 0.0]),
        # 非点击行即使 conv=1 也不得进入点击空间损失
        "conv": torch.tensor([1.0, 0.0, 0.0, 1.0]),
    }
    assert _val_cvr_logloss(pred) < 1e-4


def test_ctr_monitor_requires_ctr_head() -> None:
    pred = {"cvr": torch.zeros(2), "click": torch.ones(2), "conv": torch.zeros(2)}
    with pytest.raises(ValueError, match="CTR"):
        _es_metric(pred, {}, "val_ctr_auc")
