"""模型注册表与统一输出契约。

所有模型 `forward(ids, wide=None)` 都返回同一组键：
- ctr_logit: [B]，缺失时为 None
- cvr_logit: [B]，缺失时为 None
- imp:       [B]，插补塔输出，缺失时为 None
- extras:    结构正则需要的中间量（u_p / u_c）与 wide 诊断分量，缺失时为空字典

wide 是目标编码直连的通路（14 号 D7 / 2.1）：`wide=None` 表示不接；
形状 [B, n_wide] 时按 w 加权后与 deep_logit 相加。支持的模型在 `__init__` 里调用
`self._init_wide(...)`，在 `forward` 里调用 `self.apply_wide(deep, wide)`。
不支持的模型由 `build_model` 在 n_wide > 0 时直接报错，避免静默丢输入。

`backbone` 是主干模式开关（14 号 D7 附注 / 04 号 §1.1）：
- `deep_wide`：默认，沿用 2.1 的 deep + wide 残差结构；
- `wide_only`：R2 降级形态，CTR/CVR/插补三头都只走目标编码加性通路，
  deep 分支结构保留但输出恒为 0 且不参与梯度。

损失与模型正交：任一模型可配任一损失，这是 12 个基线能写成「结构 × 损失」笛卡尔积的前提。
"""

import torch
from torch import nn

MODEL_REGISTRY = {}

# 主干模式与 wide 头。ctr 是 2.1 起就有的；cvr/imp 只在 wide_only 下接入。
BACKBONES = ("deep_wide", "wide_only")
WIDE_HEADS = ("ctr", "cvr", "imp")


def wide_param_name(head: str, kind: str) -> str:
    """ctr 头沿用历史命名 w / theta，旧 ckpt（serve.py）才能继续 strict load。"""
    return kind if head == "ctr" else f"{head}_{kind}"


def register(name):
    def _wrap(cls):
        MODEL_REGISTRY[name] = cls
        return cls

    return _wrap


class WideMixin:
    """wide 直连的公共契约：n_wide=0 时完全关闭，行为与无 wide 模型一致。

    wide_mode 控制 w 如何更新（12 号 E37：w 与塔同用 1e-3 且无约束时一个 epoch
    内 Σw 从 1.0 漂到 4.2，wide 从 −3.23 掉到 −13.6，CTCVR 损失爆到 2.3e11）：
    - free：w 作为自由参数（2.1 初版，已证发散，仅留作对照）
    - frozen：w 固定 1/n_wide 不参与优化，deep 只学残差（2.1c-① / ②）
    - softmax：w = softmax(θ)，θ 零初始化，恰好等于 1/n_wide，是 ① 的严格推广且 Σw≡1

    backbone=wide_only 时（14 号 D7 附注）三头各自持有同一套 wide_mode 的权重，
    `apply_wide` 不再叠加 deep：输出严格等于该头的目标编码加性项，deep 塔结构保留
    但输出恒为 0（`deep_output` 乘零 buffer），因此不接收梯度。
    """

    n_wide: int = 0

    def _init_wide(self, n_wide: int = 0, wide_mode: str = "free",
                   backbone: str = "deep_wide", heads=("ctr",)) -> None:
        self.n_wide = int(n_wide)
        self.wide_mode = str(wide_mode)
        self.backbone = str(backbone)
        if self.backbone not in BACKBONES:
            raise ValueError(f"未知 backbone {self.backbone}，可用：{BACKBONES}")
        if self.backbone == "wide_only":
            if self.n_wide <= 0:
                raise ValueError("backbone=wide_only 需要 n_wide > 0（目标编码表未接入）")
            # buffer 而非普通属性：跟着模型上 device；0 乘保证 deep 无梯度
            self.register_buffer("deep_scale", torch.zeros(()))
        else:
            self.deep_scale = 1.0
        self.wide_heads = tuple(heads) if self.n_wide > 0 else ()
        if self.n_wide <= 0:
            return
        if self.wide_mode not in ("free", "frozen", "softmax"):
            raise ValueError(f"未知 wide_mode {self.wide_mode}，可用：free / frozen / softmax")
        for head in self.wide_heads:
            if head not in WIDE_HEADS:
                raise ValueError(f"未知 wide 头 {head}，可用：{WIDE_HEADS}")
            if self.wide_mode == "frozen":
                self.register_buffer(
                    wide_param_name(head, "w"), torch.full((self.n_wide,), 1.0 / self.n_wide)
                )
            elif self.wide_mode == "softmax":
                self.register_parameter(
                    wide_param_name(head, "theta"), nn.Parameter(torch.zeros(self.n_wide))
                )
            else:
                self.register_parameter(
                    wide_param_name(head, "w"),
                    nn.Parameter(torch.full((self.n_wide,), 1.0 / self.n_wide)),
                )

    def wide_weights(self, head: str = "ctr"):
        """当前生效的 wide 权重；state.json 的 w 轨迹按此口径记录。"""
        if self.n_wide <= 0 or head not in self.wide_heads:
            return None
        if self.wide_mode == "softmax":
            return torch.softmax(getattr(self, wide_param_name(head, "theta")), dim=-1)
        return getattr(self, wide_param_name(head, "w"))

    def deep_output(self, deep):
        """deep 分支的生效输出；wide_only 下恒为 0，且不把梯度传回塔。"""
        return deep * self.deep_scale

    def apply_wide(self, deep, wide, head: str = "ctr"):
        """返回 (logit, wide_logit)；wide=None 时按主干模式决定是否直通 deep。"""
        if wide is None:
            if self.backbone == "wide_only":
                raise ValueError(f"backbone=wide_only 需要 {head} 头的 wide 输入")
            return deep, None
        if head not in self.wide_heads:
            raise ValueError(
                f"{type(self).__name__} 未接 {head} 头 wide"
                f"（backbone={self.backbone}, heads={self.wide_heads}）"
            )
        if wide.shape[-1] != self.n_wide:
            raise ValueError(f"wide 最后一维应为 n_wide={self.n_wide}，收到 {wide.shape[-1]}")
        wide_logit = (wide * self.wide_weights(head)).sum(dim=-1)
        if self.backbone == "wide_only":
            return wide_logit, wide_logit
        return deep + wide_logit, wide_logit


def build_model(name: str, cfg: dict, field_dims, n_wide: int = 0) -> nn.Module:
    """按注册名建模型；n_wide 是 wide 直连的域数，> 0 时由契约层统一注入。"""
    if name not in MODEL_REGISTRY:
        raise KeyError(f"未知模型 {name}，可用：{sorted(MODEL_REGISTRY)}")
    cls = MODEL_REGISTRY[name]
    kwargs = dict(cfg)
    if int(n_wide) > 0:
        if not hasattr(cls, "apply_wide"):
            raise TypeError(f"{name} 未实现 WideMixin 契约，不能接 n_wide={n_wide}")
        kwargs["n_wide"] = int(n_wide)
    return cls(field_dims=field_dims, **kwargs)


def empty_output(batch_size: int, device=None) -> dict:
    """构造标准输出字典，缺的项置 None。"""
    return {"ctr_logit": None, "cvr_logit": None, "imp": None, "extras": {}}
