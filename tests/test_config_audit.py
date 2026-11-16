"""配置键孤儿检查（P8 的通用解）：启动时断言，而不是靠人眼比对文档。"""

import pytest

from src.config_audit import audit_config


def _cfg() -> dict:
    return {
        "data_name": "synthetic",
        "model_name": "mlp_cvr",
        "loss_name": "bce",
        "exp_name": "smoke",
        "data": {"n_samples": 100, "field_dims": [2, 2], "dirs": {"raw": "x"}},
        "model": {"emb_dim": 16, "hidden": [64, 32], "n_wide": 0},
        "loss": {"name": "bce", "alpha": 0, "weights": {"cvr": 1.0}},
        "exp": {"name": "smoke", "overrides": {"te.enabled": False}},
        "train": {"epochs": 1},
        "calibration": {"enabled": False},
        "early_stopping": {
            "enabled": True, "monitor": "val_ctr_auc", "patience": 2, "min_delta": 1e-4,
        },
        "te": {"enabled": False, "tables": {"ctr": "x.npz"}},
    }


def test_valid_config_passes_and_echoes_effective_values(capsys) -> None:
    flat = audit_config(_cfg())
    out = capsys.readouterr().out
    assert flat["train.epochs"] == 1
    assert flat["early_stopping.monitor"] == "val_ctr_auc"
    assert flat["te.tables.ctr"] == "x.npz"
    assert "train.epochs=1" in out


def test_early_stop_typo_fails_at_startup_with_suggestion() -> None:
    cfg = _cfg()
    cfg["train"]["early_stop"] = {"enabled": True}
    with pytest.raises(ValueError) as exc:
        audit_config(cfg)
    message = str(exc.value)
    assert "train.early_stop" in message
    assert "early_stopping" in message       # 给出最接近的合法键


def test_unused_train_and_calibration_keys_are_orphans() -> None:
    cfg = _cfg()
    cfg["train"]["val_ratio"] = 0.05
    cfg["calibration"]["refit_every"] = 1
    with pytest.raises(ValueError) as exc:
        audit_config(cfg)
    assert "train.val_ratio" in str(exc.value)
    assert "calibration.refit_every" in str(exc.value)


def test_top_level_typo_is_orphan() -> None:
    cfg = _cfg()
    cfg["early_stop"] = {"enabled": True}
    with pytest.raises(ValueError, match="early_stop"):
        audit_config(cfg)


def test_nested_typo_inside_group_tree_is_orphan() -> None:
    cfg = _cfg()
    cfg["data"]["dirs"] = {"raww": "x"}
    with pytest.raises(ValueError, match="data.dirs.raww"):
        audit_config(cfg)


def test_nested_free_prefixes_are_allowed() -> None:
    cfg = _cfg()
    cfg["te"]["tables"] = {"ctr": "a.npz", "cvr": "b.npz", "imp": "c.npz"}
    cfg["loss"]["weights"] = {"ctr": 1.0, "cvr": 1.0, "imp": 1.0}
    cfg["exp"]["overrides"] = {"train.seed": 0, "model.wide_mode": "frozen"}
    audit_config(cfg, echo=False)
