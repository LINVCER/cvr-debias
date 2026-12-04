"""A2 自归一化 IPS（Hájek）的无偏性自检。

SNIPS 与 IPS 的差别只有分母：n → Σ(o/ẽ)。两条性质必须同时成立：

1. **β=0（完全随机暴露、ẽ 恒定）时退化为点击空间朴素风险**：
   Σ(o·δ/c)/Σ(o/c) ≡ Σ(o·δ)/Σo，即自归一化不会在本来无偏的设定里引入偏差。
2. **ẽ 异质时仍是 L_ideal 的相合估计**，且比 IPS 方差更小（Hájek 的降方差来源）。
"""

import torch
import torch.nn.functional as F

from src.losses.causal import ips_loss, naive_cvr_loss, snips_loss


def _synthetic(n: int, e: torch.Tensor, p_conv: float, seed: int):
    g = torch.Generator().manual_seed(seed)
    click = (torch.rand(n, generator=g) < e).float()
    conv = (torch.rand(n, generator=g) < p_conv).float() * click  # 只在点击时可观测
    return click, conv


def test_snips_equals_naive_when_propensity_constant():
    """β=0：e 恒定 ⇒ SNIPS 与点击空间朴素风险逐位相等（分母改动不引入偏差）。"""
    n = 200_000
    e = torch.full((n,), 0.04)
    click, conv = _synthetic(n, e, p_conv=0.3, seed=0)
    logit = torch.randn(n, generator=torch.Generator().manual_seed(1)) * 0.5

    snips = snips_loss(logit, click, conv, e)
    naive = naive_cvr_loss(logit, click, conv)
    assert torch.allclose(snips, naive, atol=1e-6), (float(snips), float(naive))


def test_snips_unbiased_with_heterogeneous_propensity():
    """异质 ẽ 下，SNIPS 的期望等于全空间理想风险，且方差小于 IPS。"""
    n, reps = 200_000, 200
    g = torch.Generator().manual_seed(2)
    e = 0.01 + 0.19 * torch.rand(n, generator=g)  # 异质倾向：0.01–0.20
    logit = torch.randn(n, generator=g) * 0.5

    snips_v, ips_v, ideal_v = [], [], []
    for r in range(reps):
        click, conv = _synthetic(n, e, p_conv=0.3, seed=1000 + r)
        delta = F.binary_cross_entropy_with_logits(logit, conv, reduction="none")
        ideal_v.append(float(delta.mean()))
        ips_v.append(float(ips_loss(logit, click, conv, e)))
        snips_v.append(float(snips_loss(logit, click, conv, e)))

    ideal = torch.tensor(ideal_v).mean()
    snips = torch.tensor(snips_v)
    ips = torch.tensor(ips_v)
    se = snips.std() / (reps ** 0.5)
    assert abs(float(snips.mean() - ideal)) < 3 * float(se), (
        float(snips.mean()), float(ideal), float(se))
    assert float(snips.std()) < float(ips.std()), (float(snips.std()), float(ips.std()))
