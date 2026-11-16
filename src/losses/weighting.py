"""多任务损失加权。

四项损失尺度差异极大（CTCVR 正样本率仅 0.021%），因此 log_var 参数化并初始化为 0，
否则前几百步就数值溢出。

默认仍是 uncertainty（不改既有 30 份正式 run 的口径），但 log_var 现在有上下界：
`exp(-log_var)` 就是任务权重，此前无约束，实测（12 号 E37/E38）从 −2.5 漂到 −24.9，
权重 12 → 6.5e10 后训练发散。边界取 ±6，对应权重 ∈ [2.5e-3, 403]。
超出边界的参数仍可继续漂移（梯度在该区间内被截断），但有效权重不再变化。
"""

import torch
from torch import nn

# log_var 的上下界：下界防权重爆炸，上界防某任务被彻底关掉
LOG_VAR_MIN = -6.0
LOG_VAR_MAX = 6.0


class UncertaintyWeighting(nn.Module):
    """同方差不确定性加权（C4）：权重由可学习的 log σ_k 决定，并对 log_var 截断。"""

    def __init__(self, task_names, init: float = 0.0):
        super().__init__()
        self.task_names = list(task_names)
        self.log_var = nn.Parameter(torch.full((len(self.task_names),), float(init)))

    def forward(self, losses: dict) -> tuple:
        """按不确定性加权汇总各项损失。

        :param losses: 任务名到标量损失的字典
        :return: (总损失, 各任务当前权重明细)
        """
        total = 0.0
        detail = {}
        for i, name in enumerate(self.task_names):
            if name not in losses:
                continue
            log_var = self.log_var[i].clamp(LOG_VAR_MIN, LOG_VAR_MAX)
            total = total + torch.exp(-log_var) * losses[name] + 0.5 * log_var
            detail[f"w_{name}"] = torch.exp(-log_var).detach()
        return total, detail


class FixedWeighting(nn.Module):
    """手工固定权重：去 C4 的消融口径。"""

    def __init__(self, weights: dict):
        super().__init__()
        self.weights = dict(weights)

    def forward(self, losses: dict) -> tuple:
        total = 0.0
        detail = {}
        for name, w in self.weights.items():
            if name in losses:
                total = total + float(w) * losses[name]
                detail[f"w_{name}"] = torch.tensor(float(w))
        return total, detail


def build_weighting(kind: str, task_names, weights=None):
    if kind == "uncertainty":
        return UncertaintyWeighting(task_names)
    if kind == "fixed":
        return FixedWeighting(weights or {n: 1.0 for n in task_names})
    raise ValueError(f"未知加权方式 {kind}")
