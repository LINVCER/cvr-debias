"""任务塔：CTR 塔、CVR 塔、插补塔各一个，互不共参。"""

from torch import nn


class Tower(nn.Module):
    """MLP 塔，输出单个 logit。

    zero_init=True 时把最后一层 Linear 的权重与偏置置零，使该塔在训练前输出恒为 0。
    wide 直连（14 号 D7 / 2.1）要求 epoch 0 的 CTR 分数恰好等于 wide 通路，
    所以 n_wide > 0 的 CTR 塔必须用这个开关，而不是在模型里手写一遍。
    """

    def __init__(self, in_dim: int, hidden=(64, 32), dropout: float = 0.0,
                 zero_init: bool = False):
        super().__init__()
        layers = []
        last = in_dim
        for h in hidden:
            layers += [nn.Linear(last, int(h)), nn.ReLU(), nn.Dropout(dropout)]
            last = int(h)
        layers.append(nn.Linear(last, 1))
        self.net = nn.Sequential(*layers)
        if zero_init:
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x).squeeze(-1)
