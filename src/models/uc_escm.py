"""UC-ESCM（本科口径为 C1 + C2 + C5；C3/C4 结构保留但进展望章）。

四层：共享特征层 → 解耦专家层 → 任务塔层 → 因果损失层。
三塔：CTR 塔输出 ê、CVR 塔输出 ẑ、插补塔输出 δ̂（不与 CVR 塔共参）。

wide 直连由 `base.WideMixin` 统一提供（n_wide=0 时完全关闭），本类不另写一套。
"""

import torch.nn.functional as F
from torch import nn

from src.features.embedding import EmbeddingBank
from src.models.base import WideMixin, register
from src.models.experts import DisentangledExperts
from src.models.towers import Tower

# δ̂ 拟合的是逐样本 BCE（下界 0、量级 0–20），必须非负且有上界，
# 否则 dr/vr_dr 里的线性项会让它无界漂移（12 号 E30：曾漂到 −1e12）
IMP_MAX = 20.0


@register("uc_escm")
class UCESCM(WideMixin, nn.Module):
    def __init__(
        self,
        field_dims,
        emb_dim: int = 16,
        expert_dim: int = 32,
        n_propensity: int = 2,
        n_conversion: int = 2,
        n_shared: int = 4,
        hidden=(64, 32),
        dropout: float = 0.0,
        n_wide: int = 0,
        wide_mode: str = "free",
        backbone: str = "deep_wide",
    ):
        super().__init__()
        # wide_only 下 CTR/CVR/插补三头都走各自的目标编码表（14 号 D7 附注）
        heads = ("ctr", "cvr", "imp") if backbone == "wide_only" else ("ctr",)
        self._init_wide(n_wide, wide_mode, backbone, heads)
        self.emb = EmbeddingBank(field_dims, emb_dim)
        self.experts = DisentangledExperts(
            self.emb.out_dim, expert_dim, n_propensity, n_conversion, n_shared
        )
        self.ctr_tower = Tower(expert_dim, hidden, dropout, zero_init=self.n_wide > 0)
        self.cvr_tower = Tower(expert_dim, hidden, dropout)
        self.imp_tower = Tower(expert_dim, hidden, dropout)

    def forward(self, ids, wide=None, wide_cvr=None, wide_imp=None):
        x = self.emb(ids)
        reps = self.experts(x)
        deep = self.ctr_tower(reps["ctr"])
        ctr, wide_logit = self.apply_wide(deep, wide, "ctr")
        cvr_deep = self.cvr_tower(reps["cvr"])
        cvr, cvr_wide = self.apply_wide(cvr_deep, wide_cvr, "cvr")
        # 插补头：wide_only 时等价于 softplus(加性目标编码)，即 -log(1-pCVR) 的 BCE 估计；
        # softplus 保非负 + clamp 上界，负值无物理意义（12 号 E30）
        imp_sum, imp_wide = self.apply_wide(self.imp_tower(reps["cvr"]), wide_imp, "imp")
        imp = F.softplus(imp_sum).clamp(max=IMP_MAX)
        extras = {"u_p": reps["u_p"], "u_c": reps["u_c"]}
        if wide is not None:
            extras.update(deep_logit=self.deep_output(deep), wide_logit=wide_logit)
        if wide_cvr is not None:
            extras.update(cvr_deep_logit=self.deep_output(cvr_deep), cvr_wide_logit=cvr_wide)
        if wide_imp is not None:
            extras.update(imp_wide_logit=imp_wide)
        return {"ctr_logit": ctr, "cvr_logit": cvr, "imp": imp, "extras": extras}
