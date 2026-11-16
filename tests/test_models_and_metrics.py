"""模型输出契约与指标实现自检。"""

import numpy as np
import torch

import src.models  # noqa: F401
from src.evaluation.metrics import (
    auc_score,
    average_precision,
    bias_and_mse,
    binary_metrics,
    ece,
    gauc,
    pcoc,
)
from src.models.base import MODEL_REGISTRY, build_model
from src.models.uc_escm import IMP_MAX


def test_all_models_follow_output_contract():
    field_dims = [50, 50, 30]
    ids = torch.randint(0, 30, (7, 3, 8))  # [B, F, K] 多值定长契约
    for name in ("mlp_cvr", "esmm", "mmoe", "uc_escm"):
        model = build_model(name, {}, field_dims)
        out = model(ids)
        assert set(out) == {"ctr_logit", "cvr_logit", "imp", "extras"}
        assert out["cvr_logit"].shape == (7,)
        # 防坍缩回归：CVR 头输出不能是常数（12 号 E30 曾坍缩，AUC 恒为 0.5）
        assert float(out["cvr_logit"].std()) > 1e-6
        if name == "mlp_cvr":
            assert out["ctr_logit"] is None
        else:
            assert out["ctr_logit"].shape == (7,)
        if name == "uc_escm":
            # δ̂ 拟合非负 BCE，必须落在 [0, IMP_MAX]
            imp = out["imp"]
            assert imp.shape == (7,)
            assert float(imp.min()) >= 0.0
            assert float(imp.max()) <= IMP_MAX + 1e-6
    assert "uc_escm" in MODEL_REGISTRY


def test_mmoe_supports_wide_contract() -> None:
    """mmoe 本来就是双头，必须与 esmm 同口径接 wide（14 号 D14）。"""
    field_dims = [50, 50, 30]
    ids = torch.randint(0, 30, (7, 3, 8))
    wide = torch.randn(7, 6)
    model = build_model("mmoe", {"wide_mode": "frozen"}, field_dims, n_wide=6)
    assert model.wide_heads == ("ctr",)
    out = model(ids, wide=wide)
    assert torch.allclose(out["extras"]["deep_logit"], torch.zeros(7), atol=1e-7)
    assert torch.allclose(out["ctr_logit"], wide.mean(dim=-1), atol=1e-6)

    only = build_model("mmoe", {"backbone": "wide_only", "wide_mode": "frozen"},
                       field_dims, n_wide=6)
    assert only.wide_heads == ("ctr", "cvr")
    out = only(ids, wide=wide, wide_cvr=wide)
    assert torch.allclose(out["ctr_logit"], wide.mean(dim=-1), atol=1e-6)
    assert torch.allclose(out["cvr_logit"], wide.mean(dim=-1), atol=1e-6)


def test_metrics_perfect_and_inverted_ranking():
    labels = torch.tensor([0, 0, 1, 1], dtype=torch.float32)
    assert auc_score(labels, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auc_score(labels, [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert average_precision(labels, [0.1, 0.2, 0.8, 0.9]) == 1.0


def test_ece_and_pcoc():
    labels = torch.tensor([0.0, 0.0, 1.0, 1.0])
    probs = torch.tensor([0.0, 0.0, 1.0, 1.0])
    assert ece(labels, probs, n_bins=2) == 0.0
    # 预测翻倍 => PCOC 约为 2
    assert abs(pcoc(labels, probs * 2) - 2.0) < 1e-6


def test_binary_metrics_reports_n_unique_scores():
    """M2：唯一分数个数只记录，不影响 AUC/AP 既有算法。"""
    labels = torch.tensor([0, 0, 1, 1])
    probs = torch.tensor([0.1, 0.1, 0.9, 0.9])
    out = binary_metrics(labels, probs)
    assert out["n_unique_scores"] == 2
    assert out["n"] == 4
    assert out["auc"] == 1.0


def test_bias_and_mse_decomposes_to_bias2_plus_var():
    """M1：mse == bias² + var（ddof=0），残差应为浮点误差量级。"""
    rng = np.random.default_rng(0)
    pred = rng.random(1000) * 0.5
    truth = rng.random(1000)
    out = bias_and_mse(pred, truth)
    assert set(out) == {"bias", "var", "mse", "mse_bias2_var_gap"}
    assert abs(out["mse"] - (out["bias"] ** 2 + out["var"])) < 1e-12
    assert out["mse_bias2_var_gap"] < 1e-12


def test_gauc_drops_pure_groups():
    labels = torch.tensor([0, 0, 1, 1, 0, 0])
    scores = torch.tensor([0.1, 0.2, 0.8, 0.9, 0.3, 0.5])
    groups = torch.tensor([0, 0, 0, 0, 1, 1])
    value, kept = gauc(labels, scores, groups)
    assert value == 1.0
    assert abs(kept - 4 / 6) < 1e-6


def test_gauc_vectorized_matches_per_group_auc():
    """向量化 GAUC 必须与逐用户 auc_score（平均秩口径）逐位一致，含并列分数。"""
    rng = np.random.default_rng(0)
    for _ in range(5):
        n = 3000
        groups = rng.integers(0, 40, n)
        labels = rng.integers(0, 2, n)
        # 刻意制造大量并列：分数只取 7 个离散值
        scores = rng.choice(np.array([0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95]), n)

        total_w, total_auc = 0.0, 0.0
        for gid in np.unique(groups):
            idx = groups == gid
            yy = labels[idx]
            if yy.sum() == 0 or (1 - yy).sum() == 0:
                continue
            total_auc += auc_score(yy, scores[idx]) * idx.sum()
            total_w += idx.sum()
        expect = total_auc / total_w
        expect_kept = total_w / n

        got, got_kept = gauc(labels, scores, groups)
        assert abs(got - expect) < 1e-9, (got, expect)
        assert abs(got_kept - expect_kept) < 1e-9
