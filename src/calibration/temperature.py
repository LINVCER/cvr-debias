"""校准层：温度标度与分位数截断（C1）。

三个纪律：
1. 温度 T 是后验拟合，不进主训练图；训练完 CTR 头后在验证集单独拟合；
2. τ 取训练集 pCTR 的 α 分位数，α 的选择准则不是 AUC，而是校准误差与权重方差的加权和；
3. 校准参数单独落盘，服务侧可热更新（分钟级），不动模型（小时级）。
"""

import math

import torch
import torch.nn.functional as F

from src.evaluation.metrics import ece

EPS = 1e-6


def fit_temperature(
    logits,
    labels,
    grid=None,
    t_min: float = 0.1,
    t_max: float = 20.0,
    steps: int = 200,
) -> float:
    """在验证集上最小化 NLL 拟合温度 T。

    只用普通 NLL，**不要加正样本权重**。实测在合成数据上（点击率 4.3%、原始 pCTR
    均值 0.0458）普通 NLL 给出 T≈0.96（校准前后均值一致），而按负正比加权后 T 被拉到
    5.57，预测均值升到 0.23、PCOC 从 1.0 变成 5.6——加权把「均值偏差」引进了温度，
    而温度标度本身只能调整分布形状，无法纠正均值，于是校准被破坏。
    """
    logits = torch.as_tensor(logits, dtype=torch.float32)
    labels = torch.as_tensor(labels, dtype=torch.float32)
    if grid is None:
        grid = torch.logspace(math.log10(t_min), math.log10(t_max), steps)

    def nll(t: float) -> float:
        return float(F.binary_cross_entropy_with_logits(logits / t, labels))

    # 以 T = 1 为基准，避免平坦区间上网格把边界值选成最优
    best_t, best_nll = 1.0, nll(1.0)
    for t in grid:
        value = nll(float(t))
        if value < best_nll - 1e-6:
            best_t, best_nll = float(t), value
    return best_t


def select_tau(logits, temperature: float, alpha: float) -> float:
    """截断下界 τ = 验证集 / 训练集 pCTR 的 α 分位数。"""
    calib = torch.sigmoid(torch.as_tensor(logits, dtype=torch.float32) / float(temperature))
    if alpha <= 0:
        return 0.0
    return max(float(torch.quantile(calib, float(alpha))), EPS)


def ips_ess(click, e) -> dict:
    """全曝光集上 IPS 权重 o/ẽ 的 ESS，供 α 准则与 MRDR 共用一个口径。

    ESS = (Σw)²/Σw²，w = o/ẽ（未点击样本权重为 0，因此 ESS ≤ 点击数）。
    ESS 随 τ 增大而增大（截断压掉低 ẽ 的长尾），其倒数就是 IPS 估计量的方差项。
    """
    click_t = torch.as_tensor(click, dtype=torch.float32)
    e_t = torch.as_tensor(e, dtype=torch.float32)
    w = (click_t / e_t).double()
    n_click = int((click_t > 0.5).sum())
    denom = w.pow(2).sum()
    if float(denom) <= 0:
        return {"ess": 0.0, "n_click": n_click, "n_all": int(w.numel())}
    return {"ess": float(w.sum().pow(2) / denom), "n_click": n_click, "n_all": int(w.numel())}


def select_alpha(
    logits,
    click,
    alphas=(0.001, 0.005, 0.01, 0.05),
    temperature: float = 1.0,
    var_weight: float = 0.5,
) -> dict:
    """在验证集上选 α。

    准则 = ECE（校准误差）+ var_weight × IPS 权重方差项，两项都归一化到
    「不截断（τ→0）」参考点，1.0 表示与不截断持平。

    两处 D6 修复：
    1. 量纲：ECE ~1e-3、方差项 ~O(1)，直接相加等于只优化方差项。各自除以参考值后
       才可比，且不改变准则的单峰结构；
    2. 取样集：方差项原先只在**点击样本**上算 1/ẽ 的变异系数。截断影响的是
       e<τ 的样本，而这些样本最不容易被点击（α=0.05 时点击样本里 e<τ 仅约 0.3%），
       于是方差项对 α 几乎不动，准则退化成只看 ECE，而 ECE 在 τ→0 时最小——
       这正是 α 退化的机制。估计量 Var[(1/N)Σ oδ/ẽ] 的每项含 δ²(1−e)/e，
       低 e 样本即使很少被点击，一旦被点击就贡献巨大方差，只看点击等于把尾部切掉。
       现在改为**全曝光集**上 w=o/ẽ 的 ESS 倒数，与 MRDR 的阈值口径同一套代码。

    ECE 仍算在**截断后**的 ẽ 上：若用未截断的 calib，ECE 对 α 是常数，准则就只剩方差项。
    """
    logits = torch.as_tensor(logits, dtype=torch.float32)
    click_t = torch.as_tensor(click, dtype=torch.float32)
    calib = torch.sigmoid(logits / float(temperature))
    e_ref = calib.clamp_min(EPS)
    ref_ess = ips_ess(click_t, e_ref)["ess"]
    var_ref = 1.0 / max(ref_ess, EPS)
    ece_ref = float(ece(click_t.numpy(), e_ref.numpy()))
    best = {"alpha": 0.0, "tau": 0.0, "score": float("inf")}
    candidates = []
    for a in alphas:
        tau = select_tau(logits, temperature, a)
        e = calib.clamp_min(max(tau, EPS))
        ess_a = ips_ess(click_t, e)
        var_term = 1.0 / max(ess_a["ess"], EPS)
        ece_a = float(ece(click_t.numpy(), e.numpy()))
        ece_ratio = ece_a / max(ece_ref, 1e-12)
        var_ratio = var_term / max(var_ref, 1e-12)
        score = ece_ratio + var_weight * var_ratio
        # REC-2：分量逐 α 留存，图 8 的单峰曲线只能靠这组数画，事后无法补算
        candidates.append({
            "alpha": float(a), "tau": float(tau), "ece": ece_a,
            "var_term": var_term, "ess": ess_a["ess"],
            "ess_click_ratio": ess_a["ess"] / max(ess_a["n_click"], 1),
            "score": float(score),
            "ece_ratio": float(ece_ratio), "var_ratio": float(var_ratio),
        })
        if score < best["score"]:
            best = {"alpha": float(a), "tau": float(tau), "score": float(score)}
    best["candidates"] = candidates
    best["ref"] = {"ece": ece_ref, "var_term": var_ref, "ess": ref_ess}
    return best
