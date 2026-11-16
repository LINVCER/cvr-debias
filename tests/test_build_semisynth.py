"""C5 半合成基准生成器的端到端自检（02 §4.2 / 14 号 C5 B1-B4）。

用 4096 行、1 个特征域的假数据 + 手写权重的教师/pCTR ckpt，把 `build()` 的四步
完整跑一遍。断言覆盖：

1. 产物结构：work 下分数缓存、outputs 下 d_full / 每个 β / manifest；
2. B3 硬校验：教师有区分度时 P90/P10 ≥ 5 通过并报出实测比；教师塌缩时抛 AssertionError；
3. β=0 严格 MCAR：倾向分常数且整体点击率等于 target_ctr；
4. 标签一致性：conversion = z · o，且 β 越大点击越向高 p* 集中（SSB 生效）；
5. 可复现：同配置两次独立运行 + 一次复用缓存运行，产物逐位一致。
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

import src.models  # noqa: F401  触发模型注册
from src.data import build_semisynth as bs
from src.models.base import build_model

DIMS = [12]
N_ROWS = 4096
VALUES = np.arange(N_ROWS) % 10 + 2      # 2..11 循环，p* = sigmoid(id - 11)


def _write_data(root: Path) -> None:
    """train / val 两个 split：f_206 是 K=32 定长多值列，只有第 0 位有效。"""
    for split, values in (("train", VALUES), ("val", VALUES[:1024])):
        split_dir = root / split
        split_dir.mkdir(parents=True)
        lists = [[int(v)] + [0] * 31 for v in values]
        columns = {
            "uid": pa.array(np.arange(len(values)), type=pa.int64()),
            "click": pa.array(np.zeros(len(values), dtype=np.int8), type=pa.int8()),
            "conversion": pa.array(np.zeros(len(values), dtype=np.int8), type=pa.int8()),
            "f_206": pa.array(lists, type=pa.list_(pa.int32(), 32)),
        }
        pq.write_table(pa.table(columns), split_dir / "part-00.parquet")


def _save(path: Path, model, name: str, cfg: dict) -> Path:
    torch.save(
        {"state_dict": model.state_dict(), "model_name": name, "model_cfg": cfg,
         "field_dims": DIMS},
        path,
    )
    return path


def _teacher_ckpt(path: Path, slope: bool) -> Path:
    """教师 CVR：slope=True 时 logit = id - 11；False 时恒为 -3（故意塌缩）。"""
    cfg = {"emb_dim": 1, "hidden": []}
    model = build_model("mlp_cvr", cfg, DIMS)
    sd = model.state_dict()
    emb = torch.zeros_like(sd["emb.tables.0.weight"])
    if slope:
        for k in range(2, 12):
            emb[k, 0] = float(k)
        sd["cvr_tower.net.0.weight"] = torch.ones(1, 1)
        sd["cvr_tower.net.0.bias"] = torch.tensor([-11.0])
    else:
        sd["cvr_tower.net.0.weight"] = torch.zeros(1, 1)
        sd["cvr_tower.net.0.bias"] = torch.tensor([-3.0])
    sd["emb.tables.0.weight"] = emb
    model.load_state_dict(sd)
    return _save(path, model, "mlp_cvr", cfg)


def _ctr_ckpt(path: Path) -> Path:
    """真实 pCTR 模型（B1 的 ξ）：ctr_logit = id - 5。"""
    cfg = {"emb_dim": 1, "hidden": []}
    model = build_model("esmm", cfg, DIMS)
    sd = model.state_dict()
    emb = torch.zeros_like(sd["emb.tables.0.weight"])
    for k in range(2, 12):
        emb[k, 0] = float(k)
    sd["emb.tables.0.weight"] = emb
    sd["ctr_tower.net.0.weight"] = torch.ones(1, 1)
    sd["ctr_tower.net.0.bias"] = torch.tensor([-5.0])
    model.load_state_dict(sd)
    return _save(path, model, "esmm", cfg)


def _tree_bytes(root: Path) -> dict:
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


@pytest.fixture(scope="module")
def bundle(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("c5")
    _write_data(root / "parquet")
    return {
        "root": root,
        "parquet": str(root / "parquet"),
        "teacher": str(_teacher_ckpt(root / "teacher.pt", slope=True)),
        "teacher_flat": str(_teacher_ckpt(root / "teacher_flat.pt", slope=False)),
        "ctr": str(_ctr_ckpt(root / "ctr.pt")),
    }


def test_build_end_to_end(bundle, tmp_path: Path):
    out_root = tmp_path / "out_run"
    meta = bs.build(
        parquet=bundle["parquet"], teacher=bundle["teacher"], ctr_model=bundle["ctr"],
        work=str(tmp_path / "work_run"), out=str(out_root),
        splits=("train",), batch_size=512, device="cpu",
    )
    run = out_root / "seed0"

    # 1. 产物结构
    assert (tmp_path / "work_run" / "seed0" / "scores" / "train.parquet").exists()
    assert (run / "d_full" / "train.parquet").exists()
    for beta_dir in ("beta_0", "beta_0p5", "beta_1", "beta_2", "beta_4"):
        assert (run / beta_dir / "train.parquet").exists(), beta_dir
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["benchmark"] == "C5_semisynth"
    assert manifest["n_rows"] == N_ROWS
    # B7：两臂目录命名与逐对口径写进 manifest，B5 的 evaluate 直接按臂聚合
    assert manifest["b7"]["arms"] == {"pi_true": "logged", "pi_est": "estimated"}
    assert manifest["b7"]["run_layout"].endswith("<arm>/<method>/seed<k>")
    assert manifest["b7"]["compare_artifact"] == "b7_compare.json"
    assert abs(manifest["beta_detail"]["0"]["splits"]["train"]["mean_propensity"] - 0.04) < 1e-6

    # 2. B3：教师 logit = id-11，P90/P10 应远大于 5
    ratio = meta["p_star"]["ratio"]
    print(f"\n[C5 self-test] p* P90/P10 = {ratio:.2f}")
    assert ratio >= bs.MIN_P_QUANTILE_RATIO

    # 3. β=0 严格 MCAR
    b0 = pq.read_table(run / "beta_0" / "train.parquet").to_pydict()
    e0 = np.asarray(b0["propensity"], dtype=np.float64)
    assert float(np.ptp(e0)) < 1e-6
    assert abs(float(e0.mean()) - 0.04) < 1e-6

    # 4. 标签一致性 + SSB 随 β 增强
    full = pq.read_table(run / "d_full" / "train.parquet").to_pydict()
    z = np.asarray(full["z"], dtype=np.int8)
    p_star = np.asarray(full["p_star"], dtype=np.float64)
    click_pstar = {}
    for beta_dir in ("beta_0", "beta_0p5", "beta_1", "beta_2", "beta_4"):
        tbl = pq.read_table(run / beta_dir / "train.parquet").to_pydict()
        o = np.asarray(tbl["click"], dtype=np.int8)
        z_hat = np.asarray(tbl["conversion"], dtype=np.int8)
        assert np.all(z_hat <= o) and np.all(z_hat <= z)
        click_pstar[beta_dir] = float(p_star[o == 1].mean())
        rec = manifest["beta_detail"][beta_dir.replace("beta_", "").replace("p", ".")]
        assert rec["clicks"] == int(o.sum())
        assert rec["conversions"] == int(z_hat.sum())   # B2：记录真实转化数
    assert click_pstar["beta_4"] > click_pstar["beta_1"] > click_pstar["beta_0"]

    # 5. 可复现：完全独立的第二次运行逐位一致
    again = bs.build(
        parquet=bundle["parquet"], teacher=bundle["teacher"], ctr_model=bundle["ctr"],
        work=str(tmp_path / "work_again"), out=str(tmp_path / "out_again"),
        splits=("train",), batch_size=512, device="cpu",
    )
    assert again["p_star"]["ratio"] == meta["p_star"]["ratio"]
    assert _tree_bytes(out_root) == _tree_bytes(tmp_path / "out_again")

    # 5b. 复用分数缓存也要逐位一致（中间产物与最终产物解耦）
    bs.build(
        parquet=bundle["parquet"], teacher="", ctr_model="",
        work=str(tmp_path / "work_run"), out=str(tmp_path / "out_reuse"),
        splits=("train",), batch_size=512, device="cpu", reuse_scores=True,
    )
    assert _tree_bytes(out_root) == _tree_bytes(tmp_path / "out_reuse")


def test_flat_teacher_triggers_p_star_assertion(bundle, tmp_path: Path):
    """B3 是硬校验：教师输出塌缩时必须抛 AssertionError，而不是只告警。"""
    with pytest.raises(AssertionError, match="分位比"):
        bs.build(
            parquet=bundle["parquet"], teacher=bundle["teacher_flat"],
            ctr_model=bundle["ctr"], work=str(tmp_path / "work_flat"),
            out=str(tmp_path / "out_flat"), splits=("train",), batch_size=512,
            device="cpu",
        )
    assert not (tmp_path / "out_flat").exists()


# ---------------------------------------------------------------- B5 自检


def _esmm_cvr_ckpt(path: Path) -> Path:
    """待评估的纠偏模型：CVR 头与教师同映射（logit = id - 11）。"""
    cfg = {"emb_dim": 1, "hidden": []}
    model = build_model("esmm", cfg, DIMS)
    sd = model.state_dict()
    emb = torch.zeros_like(sd["emb.tables.0.weight"])
    for k in range(2, 12):
        emb[k, 0] = float(k)
    sd["emb.tables.0.weight"] = emb
    sd["cvr_tower.net.0.weight"] = torch.ones(1, 1)
    sd["cvr_tower.net.0.bias"] = torch.tensor([-11.0])
    model.load_state_dict(sd)
    return _save(path, model, "esmm", cfg)


def _wide_ckpt(path: Path) -> Path:
    """带 wide 头（n_wide=6）的 ESMM，用于验证缺目标编码表时必须报错。"""
    cfg = {"emb_dim": 1, "hidden": [], "wide_mode": "frozen"}
    model = build_model("esmm", cfg, DIMS, n_wide=6)
    return _save(path, model, "esmm", cfg)


def _write_run(runs_root: Path, models_root: Path, beta: float, method: str, seed: int,
               ckpt_src: Path, model_name: str, loss_name: str,
               layout: str = "model_dir", te_tables=None) -> Path:
    """造一个 run 目录，覆盖两种布局：

    - model_dir：ckpt 放在 artifacts/models 风格的独立目录（批次 4 布局）；
    - run_dir：ckpt 与 metrics.json 放同一目录。
    """
    run_dir = runs_root / bs._beta_dir(beta) / method / f"seed{seed}"
    run_dir.mkdir(parents=True)
    name = f"{model_name}_{loss_name}_seed{seed}.pt"
    if layout == "model_dir":
        ckpt_dir = models_root / f"beta_{beta:g}" / method / f"seed{seed}"
        ckpt_dir.mkdir(parents=True)
        target = ckpt_dir / name
        train = {"seed": seed, "ckpt_dir": str(ckpt_dir)}
    else:
        target = run_dir / name
        train = {"seed": seed}
    shutil.copyfile(ckpt_src, target)
    cfg = {
        "data": {"field_dims": DIMS},
        "model": {"emb_dim": 1, "hidden": []},
        "model_name": model_name,
        "loss_name": loss_name,
        "train": train,
        "te": {"tables": te_tables} if te_tables else {},
    }
    (run_dir / "metrics.json").write_text(
        json.dumps({"config": cfg, "metrics": {}}, ensure_ascii=False), encoding="utf-8"
    )
    return run_dir


def test_b5_selfcheck_end_to_end(bundle, tmp_path: Path):
    """β=0 时朴素 CVR 与三个纠偏方法的偏差一致 → 自检通过并落 JSON。

    两种 run 布局各用一次：基线用独立 models 目录，纠偏方法用 run 目录内置权重。
    """
    labels = tmp_path / "c5"
    bs.build(
        parquet=bundle["parquet"], teacher=bundle["teacher"], ctr_model=bundle["ctr"],
        work=str(tmp_path / "work_b5"), out=str(labels), splits=("train", "val"),
        batch_size=512, device="cpu",
    )
    runs_root, models_root = tmp_path / "runs", tmp_path / "models"
    esmm = _esmm_cvr_ckpt(tmp_path / "esmm_cvr.pt")
    for beta in (0.0, 1.0):
        _write_run(runs_root, models_root, beta, bs.BASELINE_METHOD, 0,
                   Path(bundle["teacher"]), "mlp_cvr", "bce", layout="model_dir")
        for method in bs.DEBIAS_METHODS:
            _write_run(runs_root, models_root, beta, method, 0, esmm,
                       "esmm", method.replace("uc_escm_", ""), layout="run_dir")

    result = bs.run_selfcheck(
        labels=str(labels / "seed0"), runs_root=str(runs_root),
        parquet=bundle["parquet"], split="val", seeds=(0,), batch_size=512,
    )
    assert result["beta0_pass"] is True
    assert result["n_rows"] == 1024
    assert result["missing_methods"] == []
    beta0 = result["betas"]["0"]
    assert beta0["max_abs_gap"] < 1e-6
    assert set(beta0["gap_vs_baseline"]) == set(bs.DEBIAS_METHODS)
    assert (labels / "seed0" / "b5_selfcheck.json").exists()
    # β=1 也要有记录，gap 随 β 的趋势才可读（此处模型未训练，只验结构）
    assert [p["beta"] for p in result["gap_series"]["uc_escm_dr"]] == [0.0, 1.0]

    # 省略 parquet 时按 manifest 回读；换成别的目录必须当场报错（row_id 会对不齐）
    again = bs.run_selfcheck(
        labels=str(labels / "seed0"), runs_root=str(runs_root), split="val",
        seeds=(0,), batch_size=512,
    )
    assert again["parquet"] == result["parquet"]
    with pytest.raises(ValueError, match="manifest"):
        bs.run_selfcheck(
            labels=str(labels / "seed0"), runs_root=str(runs_root),
            parquet=str(tmp_path / "other"), split="val", seeds=(0,), batch_size=512,
        )


def test_assert_beta0_gap_rejects_drift():
    """纠偏方法在 β=0 凭空造出偏差时，自检必须失败（对应 exit(1)）。"""
    result = {
        "betas": {
            "0": {
                "methods": {
                    bs.BASELINE_METHOD: {"bias": 0.0},
                    "uc_escm_dr": {"bias": 0.01},
                },
                "gap_vs_baseline": {"uc_escm_dr": 0.01},
            }
        }
    }
    with pytest.raises(AssertionError, match="tol="):
        bs.assert_beta0_gap(result)
    bs.assert_beta0_gap(result, tol=0.02)   # 放宽后可通过，容差是显式参数


def test_truth_and_observation_streams_are_disjoint():
    """真值 z 与每个 β 的观测 o 必须用不同随机流。

    旧实现把 `seed*1000003 + round(beta*1000)` 当种子，seed=0、β=0 时等于 z 的
    default_rng(0)，β=0 的点击与转化几乎完全重叠（实测点击空间转化率 13.9%）。
    """
    z_draws = bs._rng(0, bs.Z_STREAM).random(10_000)
    for beta in bs.DEFAULT_BETAS:
        o_draws = bs._rng(0, bs.O_STREAM, beta).random(10_000)
        assert not np.array_equal(z_draws, o_draws), f"β={beta:g} 与 z 撞流"
    # 同一 (seed, stream, β) 必须可复现
    assert np.array_equal(
        bs._rng(0, bs.O_STREAM, 1.0).random(64),
        bs._rng(0, bs.O_STREAM, 1.0).random(64),
    )


def test_solve_bias_reaches_target_at_beta4():
    """β=4 的 β·g 约 -32，二分区间必须允许 b>20，否则点击率钉不到 4%。"""
    g = torch.full((10_000,), -8.0)
    b = bs.solve_bias_for_target_ctr(g, 4.0, 0.04)
    assert b > 20.0
    ctr = float(bs.logging_policy(g, 4.0, b).mean())
    assert abs(ctr - 0.04) < 1e-4


def test_wide_run_without_te_tables_is_rejected(bundle, tmp_path: Path):
    """wide 模型必须带 te.tables，缺表要报错而不是静默退化成 deep-only。"""
    run = _write_run(
        tmp_path / "runs", tmp_path / "models", 0.0, "uc_escm_dr", 0,
        _wide_ckpt(tmp_path / "wide.pt"), "esmm", "dr", layout="run_dir",
    )
    scorer = bs.load_scorer(str(run), "cvr")
    scorer["model"].eval()
    src = bs.SplitSource([Path(bundle["parquet"]) / "train"])
    with pytest.raises(ValueError, match="te.tables"):
        bs._predict_cvr(scorer, src, batch_size=512, device="cpu")

