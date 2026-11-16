"""wide-only 主干（14 号 D7 附注 / 04 号 §1.1）的接线自检。

覆盖三件事：
1. deep_wide 的既有契约不退化：n_wide=0/6 × free/frozen/softmax 参数与输出逐位一致；
2. wide_only 下 CTR/CVR/插补输出严格等于各自的目标编码加性项，deep 输出恒 0 且无梯度；
3. 目标编码支持按标签列建表（CVR 在点击空间用 conversion 标签）。
"""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn.functional as F

import src.models  # noqa: F401
from src.features.target_encoding import TargetEncoder
from src.models.base import build_model

DIMS = [50, 50, 30]
FIELDS = ["206", "508"]
N_WIDE = 6


def _ids(batch: int = 7):
    return torch.randint(0, 30, (batch, len(DIMS), 8))


def test_deep_wide_contract_unchanged():
    """deep_wide 的既有行为不退化：只加 CTR wide 头，其余塔与输出逐位一致。"""
    ids = _ids()
    for mode in ("free", "frozen", "softmax"):
        torch.manual_seed(0)
        m0 = build_model("esmm", {"wide_mode": mode}, DIMS, n_wide=0)
        torch.manual_seed(0)
        m6 = build_model("esmm", {"wide_mode": mode}, DIMS, n_wide=N_WIDE)
        assert m6.wide_heads == ("ctr",) and m6.backbone == "deep_wide"
        assert m6.n_wide == N_WIDE

        # 除 CTR 塔（n_wide>0 时最后一层零初始化）外，主干逐位一致
        d0, d6 = m0.state_dict(), m6.state_dict()
        for key in d0:
            if key.startswith("ctr_tower."):
                continue
            assert torch.equal(d0[key], d6[key]), key
        extra = sum(p.numel() for p in m6.parameters()) - sum(p.numel() for p in m0.parameters())
        assert extra == (0 if mode == "frozen" else N_WIDE)   # frozen 是 buffer，不算参数

        wide = torch.randn(ids.shape[0], N_WIDE)
        with torch.no_grad():
            out = m6(ids, wide=wide)
        # 既有口径：ctr = deep_logit + Σ w_f · te_logit_f，deep 在 epoch 0 为零
        assert torch.allclose(out["extras"]["deep_logit"], torch.zeros(ids.shape[0]), atol=1e-7)
        expect = out["extras"]["deep_logit"] + (wide * m6.wide_weights()).sum(dim=-1)
        assert torch.allclose(out["ctr_logit"], expect, atol=1e-6)
        assert out["cvr_logit"].shape == (ids.shape[0],)


def test_wide_only_outputs_are_additive_target_encoding():
    ids = _ids()
    w_ctr = torch.randn(ids.shape[0], N_WIDE)
    w_cvr = torch.randn(ids.shape[0], N_WIDE)
    w_imp = torch.randn(ids.shape[0], N_WIDE)

    model = build_model("uc_escm", {"backbone": "wide_only", "wide_mode": "frozen"},
                        DIMS, n_wide=N_WIDE)
    out = model(ids, wide=w_ctr, wide_cvr=w_cvr, wide_imp=w_imp)
    assert set(out) == {"ctr_logit", "cvr_logit", "imp", "extras"}
    # frozen 的 w≡1/6：加性项是 6 域 te_logit 的均值（与加性基线 AUC 等价）
    assert torch.allclose(out["ctr_logit"], w_ctr.mean(dim=-1), atol=1e-6)
    assert torch.allclose(out["cvr_logit"], w_cvr.mean(dim=-1), atol=1e-6)
    assert torch.allclose(out["imp"], F.softplus(w_imp.mean(dim=-1)), atol=1e-6)
    # deep 分支输出恒 0
    assert torch.equal(out["extras"]["deep_logit"], torch.zeros(ids.shape[0]))
    assert torch.equal(out["extras"]["cvr_deep_logit"], torch.zeros(ids.shape[0]))

    esmm = build_model("esmm", {"backbone": "wide_only", "wide_mode": "frozen"},
                       DIMS, n_wide=N_WIDE)
    assert esmm.wide_heads == ("ctr", "cvr")
    out = esmm(ids, wide=w_ctr, wide_cvr=w_cvr)
    assert torch.allclose(out["ctr_logit"], w_ctr.mean(dim=-1), atol=1e-6)
    assert torch.allclose(out["cvr_logit"], w_cvr.mean(dim=-1), atol=1e-6)
    assert out["imp"] is None


def test_wide_only_deep_branch_gets_no_gradient():
    ids = _ids()
    model = build_model("uc_escm", {"backbone": "wide_only", "wide_mode": "free"},
                        DIMS, n_wide=N_WIDE)
    out = model(ids, wide=torch.randn(7, N_WIDE), wide_cvr=torch.randn(7, N_WIDE),
                wide_imp=torch.randn(7, N_WIDE))
    (out["ctr_logit"].sum() + out["cvr_logit"].sum() + out["imp"].sum()).backward()
    for tower in (model.ctr_tower, model.cvr_tower, model.imp_tower):
        for p in tower.parameters():
            assert p.grad is None or torch.count_nonzero(p.grad) == 0
    # 可学的 wide 权重仍能收到梯度（wide_only 不冻结优化通路，只摘掉 deep）
    assert model.wide_weights("ctr").grad is not None
    assert torch.count_nonzero(model.wide_weights("ctr").grad) > 0


def test_wide_only_requires_wide_inputs_and_tables():
    ids = _ids()
    model = build_model("esmm", {"backbone": "wide_only", "wide_mode": "frozen"},
                        DIMS, n_wide=N_WIDE)
    with pytest.raises(ValueError, match="wide 输入"):
        model(ids)
    with pytest.raises(ValueError, match="n_wide"):
        build_model("esmm", {"backbone": "wide_only"}, DIMS, n_wide=0)


def _write_shard(path: Path, rows: list[dict]) -> None:
    columns = {
        "uid": pa.array([r["uid"] for r in rows], type=pa.int64()),
        "click": pa.array([r["click"] for r in rows], type=pa.int8()),
        "conversion": pa.array([r["conversion"] for r in rows], type=pa.int8()),
    }
    for fid in FIELDS:
        columns[f"f_{fid}"] = pa.array(
            [r[fid] for r in rows], type=pa.list_(pa.int32(), 32)
        )
    pq.write_table(pa.table(columns), path)


def _write_vocab(path: Path) -> None:
    path.write_text(
        json.dumps({"fields": FIELDS, "field_dims": [4, 4], "vocab": {}}, ensure_ascii=False),
        encoding="utf-8",
    )


def test_target_encoding_builds_on_cvr_label(tmp_path: Path):
    shard = tmp_path / "train"
    shard.mkdir()
    _write_shard(shard / "part-00.parquet", [
        {"uid": 0, "click": 1, "conversion": 1, "206": [2] * 32, "508": [3] * 32},
        {"uid": 1, "click": 1, "conversion": 0, "206": [2] * 32, "508": [3] * 32},
        # click=0 的行不得进入 CVR 表
        {"uid": 2, "click": 0, "conversion": 0, "206": [2] * 32, "508": [3] * 32},
        {"uid": 3, "click": 1, "conversion": 0, "206": [1] * 32, "508": [1] * 32},
    ])
    vocab = tmp_path / "vocab.json"
    _write_vocab(vocab)

    enc = TargetEncoder.build(
        shard, FIELDS, vocab, alpha=20.0,
        label_col="conversion", sample_filter={"col": "click", "min": 0.5},
    )
    assert enc.stats["rows"] == 3          # 只统计点击样本
    assert enc.stats["positives"] == 1
    assert abs(enc.prior - 1 / 3) < 1e-12
    assert int(enc.cnt[0].sum()) == 3
    assert int(enc.pos[0].sum()) == 1

    p = (enc.pos[0].sum(axis=0) + 20.0 * enc.prior) / (enc.cnt[0].sum(axis=0) + 20.0)
    expect = np.log(p / (1.0 - p)).astype(np.float32)
    assert np.allclose(enc.table_logit(0), expect, atol=1e-6)

    # provenance 必须随表落盘，否则 CVR/CTR 表混用时无从追溯
    out = tmp_path / "cvr.npz"
    enc.save(out)
    loaded = TargetEncoder.load(out)
    assert loaded.label_col == "conversion"
    assert loaded.sample_filter == {"col": "click", "min": 0.5}
    assert np.allclose(loaded.table_logit(0), enc.table_logit(0))

    # CTR 口径仍按旧行为：不过滤，prior = click 数 / 全量行数
    ctr = TargetEncoder.build(shard, FIELDS, vocab)
    assert ctr.stats["rows"] == 4
    assert ctr.stats["positives"] == 3
    assert abs(ctr.prior - 0.75) < 1e-12
    assert ctr.label_col == "click" and ctr.sample_filter is None


def test_wide_only_matches_additive_baseline_sum(tmp_path: Path):
    """接线判据：frozen w≡1/n 时，n × ctr_logit 必须等于加性基线脚本的 te.sum(axis=1)。"""
    shard = tmp_path / "train"
    shard.mkdir()
    _write_shard(shard / "part-00.parquet", [
        {"uid": 0, "click": 1, "conversion": 1, "206": [2] * 32, "508": [3] * 32},
        {"uid": 1, "click": 1, "conversion": 0, "206": [2] * 32, "508": [3] * 32},
        {"uid": 2, "click": 1, "conversion": 0, "206": [1] * 32, "508": [1] * 32},
        {"uid": 3, "click": 0, "conversion": 0, "206": [0] * 32, "508": [0] * 32},
    ])
    vocab = tmp_path / "vocab.json"
    _write_vocab(vocab)
    enc = TargetEncoder.build(shard, FIELDS, vocab, label_col="click")

    ids = torch.zeros(4, len(FIELDS), 32, dtype=torch.long)
    ids[:, 0, 0] = torch.tensor([2, 2, 1, 0])
    ids[:, 1, 0] = torch.tensor([3, 3, 1, 0])
    uids = torch.arange(4)
    wide = enc.transform(ids, uids, use_full=True)          # [B, 2]
    add = wide.sum(dim=-1)                                  # 与 te_additive_baseline 的 add 同口径

    model = build_model("esmm", {"backbone": "wide_only", "wide_mode": "frozen"},
                        [4, 4], n_wide=len(FIELDS))
    with torch.no_grad():
        out = model(ids, wide=wide, wide_cvr=wide)
    assert torch.allclose(out["ctr_logit"] * len(FIELDS), add, atol=1e-6)
