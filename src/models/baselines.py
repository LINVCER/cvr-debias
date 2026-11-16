"""对照基线与结构基线：朴素 CVR、ESMM、MMoE。"""

from torch import nn

from src.features.embedding import EmbeddingBank
from src.models.base import WideMixin, register
from src.models.experts import GatedExperts
from src.models.towers import Tower


@register("mlp_cvr")
class MLPCVR(nn.Module):
    """朴素 CVR：只在点击空间训练，SSB 完全未处理。"""

    def __init__(self, field_dims, emb_dim=16, hidden=(64, 32), dropout=0.0):
        super().__init__()
        self.emb = EmbeddingBank(field_dims, emb_dim)
        self.cvr_tower = Tower(self.emb.out_dim, hidden, dropout)

    def forward(self, ids, wide=None):
        if wide is not None:
            raise ValueError("mlp_cvr 不支持 wide 直连")
        x = self.emb(ids)
        return {"ctr_logit": None, "cvr_logit": self.cvr_tower(x), "imp": None, "extras": {}}


@register("esmm")
class ESMM(WideMixin, nn.Module):
    """ESMM：共享 embedding，在全空间监督 CTR 与 CTCVR，pCVR 隐式学得。

    n_wide > 0 时接入目标编码 wide 直连（14 号 D7 / 2.1）：
    `final_ctr_logit = deep_logit + sum_f w_f * te_logit_f`，w 初值 1/n_wide。
    接线判据要求 epoch 0 的 CTR AUC 恰好等于同表同口径的 6 域加性基线，
    所以 CTR 塔最后一层零初始化（Tower(zero_init=...)），保证 deep_logit 在训练前恒为 0。

    wide 权重与共用实现见 `base.WideMixin`；本类只负责把 wide 接进 forward，不再内联零初始化。
    """

    def __init__(self, field_dims, emb_dim=16, hidden=(64, 32), dropout=0.0, n_wide=0,
                 wide_mode="free", backbone="deep_wide"):
        super().__init__()
        # wide_only 下 CTR/CVR 两个头都要接各自的目标编码表；deep_wide 保持只接 CTR
        heads = ("ctr", "cvr") if backbone == "wide_only" else ("ctr",)
        self._init_wide(n_wide, wide_mode, backbone, heads)
        self.emb = EmbeddingBank(field_dims, emb_dim)
        self.ctr_tower = Tower(self.emb.out_dim, hidden, dropout, zero_init=self.n_wide > 0)
        self.cvr_tower = Tower(self.emb.out_dim, hidden, dropout)

    def forward(self, ids, wide=None, wide_cvr=None, wide_imp=None):
        x = self.emb(ids)
        deep = self.ctr_tower(x)
        ctr, wide_logit = self.apply_wide(deep, wide, "ctr")
        cvr_deep = self.cvr_tower(x)
        cvr, cvr_wide = self.apply_wide(cvr_deep, wide_cvr, "cvr")
        extras = {}
        if wide is not None:
            # 诊断量放在 extras 里，保持 {ctr_logit, cvr_logit, imp, extras} 的输出契约不变
            # （wide_only 时 deep_logit 恒为 0，是「deep 无害化」的直接证据）
            extras.update(deep_logit=self.deep_output(deep), wide_logit=wide_logit)
        if wide_cvr is not None:
            extras.update(cvr_deep_logit=self.deep_output(cvr_deep), cvr_wide_logit=cvr_wide)
        return {"ctr_logit": ctr, "cvr_logit": cvr, "imp": None, "extras": extras}


@register("mmoe")
class MMoE(WideMixin, nn.Module):
    """MMoE：专家分解 + 门控缓解任务冲突，但不触及 SSB。

    它本来就是 CTR/CVR 双头，因此与 ESMM 采用同一套 WideMixin 契约（14 号 D14）：
    有 CTR 通路的五个批次 4 配置 wide 开关必须一致，mmoe 不能是唯一缺口。
    """

    def __init__(self, field_dims, emb_dim=16, expert_dim=32, n_experts=8, hidden=(32,),
                 dropout=0.0, n_wide=0, wide_mode="free", backbone="deep_wide"):
        super().__init__()
        heads = ("ctr", "cvr") if backbone == "wide_only" else ("ctr",)
        self._init_wide(n_wide, wide_mode, backbone, heads)
        self.emb = EmbeddingBank(field_dims, emb_dim)
        self.experts = GatedExperts(self.emb.out_dim, expert_dim, n_experts, tasks=("ctr", "cvr"))
        # 与 ESMM 同口径：n_wide > 0 时 CTR 塔最后一层零初始化，epoch 0 恰好等于加性基线
        self.ctr_tower = Tower(expert_dim, hidden, dropout, zero_init=self.n_wide > 0)
        self.cvr_tower = Tower(expert_dim, hidden, dropout)

    def forward(self, ids, wide=None, wide_cvr=None, wide_imp=None):
        x = self.emb(ids)
        reps = self.experts(x)
        deep = self.ctr_tower(reps["ctr"])
        ctr, wide_logit = self.apply_wide(deep, wide, "ctr")
        cvr_deep = self.cvr_tower(reps["cvr"])
        cvr, cvr_wide = self.apply_wide(cvr_deep, wide_cvr, "cvr")
        extras = {}
        if wide is not None:
            extras.update(deep_logit=self.deep_output(deep), wide_logit=wide_logit)
        if wide_cvr is not None:
            extras.update(cvr_deep_logit=self.deep_output(cvr_deep), cvr_wide_logit=cvr_wide)
        return {"ctr_logit": ctr, "cvr_logit": cvr, "imp": None, "extras": extras}
