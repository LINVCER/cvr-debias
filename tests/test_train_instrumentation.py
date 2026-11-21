"""插桩契约：逐轮损失标量、点击样本 1/ẽ 分布、ESS 与截断阈值网格。

插桩只读：不截断权重、不改分母，因此这里只断言统计口径的数值关系，
不涉及训练结果。
"""

import math

import torch
import torch.nn.functional as F

from src.losses.causal import vr_dr_loss
from src.train import (
    compute_loss, e_quantiles, ess_of, prop_weight_stats, rdr_weight, solve_cap_for_ess,
)


def test_ess_equals_n_for_uniform_weights():
    weights = torch.full((50,), 7.0)
    assert abs(ess_of(weights) - 50.0) < 1e-5


def test_ess_collapses_under_one_dominant_weight():
    weights = torch.ones(100)
    weights[0] = 1e6
    assert ess_of(weights) < 2.0


def test_prop_weight_stats_grid_monotone_and_bounded():
    torch.manual_seed(0)
    weights = torch.exp(torch.randn(2000) * 3.0)
    stats = prop_weight_stats(weights)

    assert stats["n_click"] == 2000
    assert stats["p50"] <= stats["p90"] <= stats["p99"] <= stats["max"]
    ratios = sorted((g["c"], g["ess_ratio"]) for g in stats["caps"].values())
    assert all(a >= 1.0 / 2000 - 1e-9 for _, a in ratios)
    # ESS 对截断 c 单调不增：c 越小截断越狠、权重越均匀
    assert all(b <= a + 1e-9 for (_, a), (_, b) in zip(ratios, ratios[1:]))
    # 未截断口径相当于 c→∞，ESS 最低；任何截断都不会更低
    assert stats["ess_ratio"] <= ratios[0][1] + 1e-9
    assert ratios[-1][1] <= 1.0
    caps = [c for c, _ in ratios]
    for key in ("cap_min_ess10", "cap_max_ess10"):
        if stats[key] is not None:
            assert stats[key] in caps
    if stats["cap_max_ess10"] is not None:
        assert stats["cap_max_ess10"] >= stats["cap_min_ess10"]


def test_mrdr_stats_truncation_cost_and_e_floor():
    e = torch.tensor([0.5, 0.1, 0.01, 1e-3])
    stats = prop_weight_stats(rdr_weight(e), kind="mrdr")
    caps = sorted((g["c"], g) for g in stats["caps"].values())

    # c 越大截断越少：截断比例与权重质量损失都单调不增；c=max 时无损失
    assert all(b["trunc_frac"] <= a["trunc_frac"] + 1e-12
               for (_, a), (_, b) in zip(caps, caps[1:]))
    assert all(b["mass_loss"] <= a["mass_loss"] + 1e-12
               for (_, a), (_, b) in zip(caps, caps[1:]))
    assert stats["caps"]["max"]["mass_loss"] == 0.0

    # c 与等价 ẽ 下界互为反解：解 (1−e)/e² = c
    floor = stats["caps"]["10000"]["e_floor"]
    assert abs(floor - (math.sqrt(1 + 4 * 1e4) - 1) / (2e4)) < 1e-12
    assert abs((1 - floor) / floor ** 2 - 1e4) < 1e-6


def test_e_quantiles_on_clicked_samples():
    e = torch.linspace(0.001, 0.5, 1000)
    stats = e_quantiles(e)
    assert stats["n_click"] == 1000
    assert stats["p1"] < stats["p50"] < stats["p99"] <= stats["max"]


def test_compute_loss_stats_has_four_losses_and_clicked_weights():
    out = {
        "ctr_logit": torch.tensor([-2.0, 0.5, -1.0, 3.0]),
        "cvr_logit": torch.zeros(4),
        "imp": torch.zeros(4),
    }
    batch = {
        "click": torch.tensor([0.0, 1.0, 0.0, 1.0]),
        "conv": torch.tensor([0.0, 1.0, 0.0, 0.0]),
    }
    total, detail, stats = compute_loss(
        out, batch, {"name": "vrdr"}, {"temperature": 1.0, "tau": 0.0},
        lambda losses: (sum(losses.values()), dict(losses)), collect_stats=True,
    )

    assert set(stats["losses"]) == {"ctr", "ctcvr", "cvr", "imp"}
    assert stats["propensity_source"] == "estimated"
    e = torch.sigmoid(out["ctr_logit"])[batch["click"] > 0]
    assert stats["w_clicked"].shape == (2,)
    assert torch.allclose(stats["w_clicked"], 1.0 / e)


def test_compute_loss_default_return_stays_two_tuple():
    out = {"cvr_logit": torch.zeros(3)}
    batch = {"click": torch.ones(3), "conv": torch.zeros(3)}
    pair = compute_loss(
        out, batch, {"name": "bce"}, {"temperature": 1.0, "tau": 0.0},
        lambda losses: (sum(losses.values()), dict(losses)),
    )
    assert len(pair) == 2


def test_vrdr_imp_self_normalized_is_weighted_mean_and_cap_bounds_weight():
    """自归一化后 imp 是 (δ−imp)² 的加权平均（尺度与 Σw 无关）；截断把 w_max 封住。"""
    cvr_logit = torch.zeros(4)
    conv = torch.tensor([0.0, 1.0, 0.0, 0.0])
    click = torch.ones(4)
    e = torch.tensor([0.5, 0.1, 0.01, 1e-3])
    imp = torch.full((4,), 0.5)

    delta = F.binary_cross_entropy_with_logits(cvr_logit.detach(), conv.float(), reduction="none")
    w = (1.0 - e) / e.pow(2)
    _, imp_loss, st = vr_dr_loss(cvr_logit, imp, click, conv, e,
                                 self_normalized_imp=True, return_stats=True)
    expect = (w * (delta - imp).pow(2)).sum() / w.sum()
    assert torch.allclose(imp_loss, expect, rtol=1e-5)
    # 加权平均不可能超过逐样本平方误差的最大值——这正是「与其余三项可比」的来源
    assert float(imp_loss) <= float((delta - imp).pow(2).max()) + 1e-6
    assert st["w_max"] > 1e5                       # 未截断：1/ẽ² 尾部到 1e6 量级

    _, _, st_cap = vr_dr_loss(cvr_logit, imp, click, conv, e, w_cap=1e3,
                              self_normalized_imp=True, return_stats=True)
    assert st_cap["w_max"] <= 1e3 + 1e-6
    assert st_cap["gamma"] == 1.0


def test_solve_cap_for_ess_hits_target():
    torch.manual_seed(0)
    w = torch.exp(torch.randn(5000) * 2.0)
    sol = solve_cap_for_ess(w, 0.1)
    assert sol["c"] is not None and sol["iters"] >= 1
    assert abs(sol["ess_ratio"] - 0.1) < 1e-3
    assert sol["bracket_ratio"] <= 1.01
    # 反解出的 c 再截断一次必须复现目标 ESS（不动点自洽）
    assert abs(ess_of(w.clamp_max(sol["c"])) / w.numel() - sol["ess_ratio"]) < 1e-9


def test_vrdr_cap_hits_counts_samples_not_ratio():
    """cap 触发必须是可验证的计数：全 0 才能写「兜底未触发」。"""
    cvr_logit = torch.zeros(4)
    conv = torch.tensor([0.0, 1.0, 0.0, 0.0])
    click = torch.ones(4)
    e = torch.tensor([0.5, 0.1, 0.01, 1e-3])     # 权重 2 / 90 / 9900 / 999000
    imp = torch.zeros(4)

    _, _, tight = vr_dr_loss(cvr_logit, imp, click, conv, e, w_cap=1e3, return_stats=True)
    assert tight["w_cap_hits"] == 2               # 9900 与 999000 被截
    _, _, loose = vr_dr_loss(cvr_logit, imp, click, conv, e, w_cap=1e7, return_stats=True)
    assert loose["w_cap_hits"] == 0
    # 未点击样本不参与（权重为 0，不计入）
    click2 = torch.zeros(4)
    _, _, none = vr_dr_loss(cvr_logit, imp, click2, conv, e, w_cap=1e3, return_stats=True)
    assert none["w_cap_hits"] == 0
