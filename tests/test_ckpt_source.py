"""ckpt 与 metrics.json 同源：落盘的是 best_epoch 那一轮的权重，不是末轮权重。

批次 4 有 8 份 ckpt 的 metrics 相同但权重字节不同，根因就是保存点拿到的是末轮
`model.state_dict()`，而 `metrics.json` 报的是 `best_epoch`。这里用一个 best < last
的最小场景把这条契约钉死。
"""

import copy
from pathlib import Path

import pytest
import torch
from torch import nn

from src.train import select_ckpt_state


class _Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(1, 1, bias=False)


def _fill(model: nn.Module, value: float) -> None:
    with torch.no_grad():
        model.fc.weight.fill_(value)


def test_ckpt_keeps_best_epoch_weights_not_last(tmp_path: Path) -> None:
    model = _Tiny()
    _fill(model, 3.0)                      # epoch 1：被早停选中
    best_state = copy.deepcopy(model.state_dict())
    _fill(model, -7.0)                     # 末轮（best_epoch < 末轮）

    path = tmp_path / "tiny.pt"
    torch.save(select_ckpt_state(True, best_state, model), path)
    saved = torch.load(path, weights_only=True)

    assert torch.all(saved["fc.weight"] == 3.0)
    assert not torch.all(saved["fc.weight"] == -7.0)
    assert not torch.equal(saved["fc.weight"], model.state_dict()["fc.weight"])


def test_without_early_stopping_ckpt_is_last_epoch(tmp_path: Path) -> None:
    model = _Tiny()
    _fill(model, 1.5)

    path = tmp_path / "tiny.pt"
    torch.save(select_ckpt_state(False, None, model), path)
    saved = torch.load(path, weights_only=True)

    assert torch.all(saved["fc.weight"] == 1.5)


def test_enabled_but_missing_best_state_fails_loudly() -> None:
    model = _Tiny()
    with pytest.raises(RuntimeError, match="best_state"):
        select_ckpt_state(True, None, model)
