"""28 号实验方案配套脚本的自检：全部用合成的 run 目录，不依赖真实产物。"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import audit_main_source as ams  # noqa: E402
import audit_noise_batches as anb  # noqa: E402
import dod_candidates as dod  # noqa: E402
import exp_io  # noqa: E402
import significance_p10 as sp10  # noqa: E402


def _metrics(ctr, cvr, ctcvr, pcoc=1.0):
    m = {"ctcvr_exposure": {"auc": ctcvr}, "cvr_click_space": {"auc": cvr, "pcoc": pcoc}}
    if ctr is not None:
        m["ctr_exposure"] = {"auc": ctr}
    return m


def _write_run(root: Path, key: str, seed: int, metrics: dict, test: bool = True, history=None,
               config=None):
    model, loss = key.split("/")
    rd = root / "b5_full" / f"{model}_{loss}" / f"seed{seed}"
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "metrics.json").write_text(json.dumps({"config": config or {}, "metrics": metrics}), encoding="utf-8")
    if test:
        (rd / "pred").mkdir(exist_ok=True)
        (rd / "pred" / "test_metrics.json").write_text(json.dumps({"metrics": metrics}), encoding="utf-8")
    if history is not None:
        (rd / "state_history.jsonl").write_text("\n".join(json.dumps(r) for r in history) + "\n", encoding="utf-8")
    return rd


# ---------------------------------------------------------------- exp_io


def test_key_seed_parses_underscored_models():
    assert exp_io.key_seed("a/b5_full/uc_escm_vrdr/seed3") == ("uc_escm/vrdr", 3)
    assert exp_io.key_seed(r"C:\x\mlp_cvr_bce\seed0") == ("mlp_cvr/bce", 0)
    with pytest.raises(ValueError):
        exp_io.key_seed("a/b/metrics")


def test_store_rejects_duplicate_seed(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _write_run(a, "uc_escm/ips", 0, _metrics(0.6, 0.65, 0.63))
    _write_run(b, "uc_escm/ips", 0, _metrics(0.6, 0.66, 0.63))
    with pytest.raises(RuntimeError, match="重复"):
        exp_io.load_test([a, b])


def test_paired_matches_manual_t_and_mdd():
    from scipy import stats
    a = {0: 0.60, 1: 0.62, 2: 0.61, 3: 0.63, 4: 0.60}
    b = {0: 0.61, 1: 0.62, 2: 0.63, 3: 0.635, 4: 0.62}
    r = exp_io.paired(a, b)
    d = np.array([a[s] - b[s] for s in range(5)])
    t, p = stats.ttest_rel(list(a.values()), list(b.values()))
    assert r["n"] == 5 and r["seeds"] == [0, 1, 2, 3, 4]
    assert r["t"] == pytest.approx(t) and r["p"] == pytest.approx(p)
    crit = stats.t.ppf(0.975, 4) + stats.t.ppf(0.8, 4)
    assert r["mdd80"] == pytest.approx(crit * d.std(ddof=1) / np.sqrt(5))
    r3 = exp_io.paired(a, b, seeds=exp_io.N3_SEEDS)
    assert r3["seeds"] == [0, 3, 4]


def test_read_history_keeps_last_segment(tmp_path):
    rows = [{"epoch": 0}, {"epoch": 1, "val_ctr_auc": 0.1}, {"epoch": 0}, {"epoch": 1, "val_ctr_auc": 0.2},
            {"epoch": 2, "val_ctr_auc": 0.3}]
    (tmp_path / "state_history.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    hist = exp_io.read_history(tmp_path)
    assert [r["epoch"] for r in hist] == [0, 1, 2]
    assert hist[1]["val_ctr_auc"] == 0.2


def test_load_test_reads_summary_json(tmp_path):
    summ = tmp_path / "_test.json"
    summ.write_text(json.dumps([
        {"run": "C:/x/b_a1_p10/b5_full/uc_escm_ips/seed0", "split": "test", "metrics": _metrics(0.5, 0.6, 0.55)},
        {"run": "C:/x/b_a1_p10/b5_full/uc_escm_ips/seed1", "split": "val", "metrics": _metrics(0.5, 0.6, 0.55)},
    ]), encoding="utf-8")
    st = exp_io.load_test(summaries=[summ])
    assert st.seeds("uc_escm/ips") == [0]


# ---------------------------------------------------------------- 必做 1


def _table4_store(tmp_path, shift=0.0):
    """构造均值恰好等于表 4 的 5 种子结果（种子间加对称扰动）。"""
    root = tmp_path / f"cand{shift}"
    offs = np.array([-0.002, -0.001, 0.0, 0.001, 0.002])
    for key in exp_io.VARIANTS:
        ref = ams.TABLE4[key]
        for s in range(5):
            _write_run(root, key, s, _metrics(ref["ctr"] + offs[s] + shift, ref["cvr"] + offs[s] + shift,
                                              ref["ctcvr"] + offs[s] + shift))
    return root


def test_audit_main_source_means_hit_and_miss(tmp_path):
    good = exp_io.load_test([_table4_store(tmp_path)])
    bad = exp_io.load_test([_table4_store(tmp_path, shift=0.003)])
    base = exp_io.Store()
    for s in range(5):
        base.add("mmoe/esmm", s, _metrics(0.62, 0.67, 0.63), "x")
    rows_g, _, _, _ = ams.check(good, base)
    rows_b, _, _, _ = ams.check(bad, base)
    assert all(r[-1] for r in rows_g)          # 9 个均值全中
    assert not any(r[-1] for r in rows_b)      # 偏 0.003 全不中


# ---------------------------------------------------------------- 必做 2 / 3


def test_dod_gap_uses_common_seeds_and_relative():
    st = exp_io.Store()
    for s in range(5):
        st.add("mmoe/esmm", s, _metrics(0.60, 0.60, 0.6), "x")
        for v in exp_io.VARIANTS:
            st.add(v, s, _metrics(0.59, 0.62, 0.6), "x")
    g = dod.gaps(st, list(exp_io.VARIANTS), "mmoe/esmm", "ctr_exposure.auc", None)
    assert list(g) == [0, 1, 2, 3, 4] and g[0] == pytest.approx(-0.01)
    g3 = dod.gaps(st, list(exp_io.VARIANTS), "mmoe/esmm", "ctr_exposure.auc", exp_io.N3_SEEDS)
    assert list(g3) == [0, 3, 4]
    rel = dod.gaps(st, ["uc_escm/ips"], "mmoe/esmm", "cvr_click_space.auc", None, relative=True)
    assert rel[0] == pytest.approx(0.02 / 0.60)


def test_significance_family_has_nine_and_n3(tmp_path):
    rng = np.random.default_rng(0)
    st = exp_io.Store()
    for s in range(5):
        st.add("mmoe/esmm", s, _metrics(*(0.6 + rng.normal(0, 0.003, 3))), "x")
        for v in exp_io.VARIANTS:
            st.add(v, s, _metrics(*(0.6 + rng.normal(0, 0.003, 3))), "x")
    fam5 = sp10.family(st, "mmoe/esmm")
    fam3 = sp10.family(st, "mmoe/esmm", exp_io.N3_SEEDS)
    assert len(fam5) == 9 and all(r["n"] == 5 for r in fam5.values())
    assert all(r["seeds"] == [0, 3, 4] for r in fam3.values())
    corr = sp10.corrections(fam5)
    assert len(corr["holm3"]) == 3 and len(corr["bonf9"]) == 9


# ---------------------------------------------------------------- 必做 6


def test_audit_noise_batches_flags_shared_data(tmp_path, monkeypatch):
    c5 = tmp_path / "c5" / "beta_2"
    for arm in ("b8_s05", "b8_s10", "b8_s15"):
        _write_run(c5 / arm, "uc_escm/ips", 0, {}, test=False,
                   config={"model_name": "uc_escm", "loss_name": "ips",
                           "data": {"labels": f"outputs/semisynth/{arm}"}})
    for arm in ("e_noise_x075", "e_noise_x068"):
        _write_run(c5 / arm, "uc_escm/ips", 0, {}, test=False,
                   config={"model_name": "uc_escm", "loss_name": "ips",
                           "data": {"labels": "outputs/semisynth/seed0_10p",
                                    "e_noise": f"outputs/semisynth/seed0_10p/e_noise/{arm}/train.npy"}})
    monkeypatch.setattr(sys, "argv", ["x", "--c5-root", str(c5)])
    assert anb.main() == 0
    # 篡改一个 e_noise run 的 labels → 必须判不一致
    bad = c5 / "e_noise_x068" / "b5_full" / "uc_escm_ips" / "seed0" / "metrics.json"
    p = json.loads(bad.read_text(encoding="utf-8"))
    p["config"]["data"]["labels"] = "outputs/semisynth/b8_s05"
    bad.write_text(json.dumps(p), encoding="utf-8")
    assert anb.main() == 2


# ---------------------------------------------------------------- 必做 4


def test_training_curves_render(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    import make_fig_training as mft
    root = tmp_path / "runs"
    for key in ("mmoe/esmm", "uc_escm/ips", "mlp_cvr/bce"):
        for s in range(2):
            hist = [{"epoch": 0, "val_ctr_auc": 0.5, "val_cvr_auc": 0.5, "best_epoch": 0}]
            for e in (1, 2, 3):
                hist.append({"epoch": e, "train_loss": {"ctr": 1.0 / e, "cvr": 0.5 / e},
                             "val_ctr_auc": None if key == "mlp_cvr/bce" else 0.6 - 0.01 * (e - 1),
                             "val_cvr_auc": 0.65, "best_epoch": 1})
            _write_run(root, key, s, {}, test=False, history=hist)
    out = tmp_path / "fig"
    monkeypatch.setattr(sys, "argv", ["x", "--roots", str(root), "--out-dir", str(out),
                                      "--csv", str(tmp_path / "c.csv")])
    assert mft.main() == 0
    assert (out / "figA-training-curves.png").exists()
    lines = (tmp_path / "c.csv").read_text(encoding="utf-8-sig").splitlines()
    assert len(lines) == 1 + 3 * 2 * 4


# ---------------------------------------------------------------- 新增分析 A：集成 + DeLong


def test_delong_matches_bruteforce_variance():
    """小样本上用 U 统计量直接算 DeLong 方差，与快速算法逐位一致。"""
    import ensemble_bootstrap as eb
    rng = np.random.default_rng(3)
    y = np.r_[np.ones(30), np.zeros(70)].astype(int)
    a = y * 0.6 + rng.normal(0, 1, 100)
    b = y * 0.3 + rng.normal(0, 1, 100) + 0.3 * a
    r = eb.delong_paired(y, a, b)

    def comps(s):
        pos, neg = s[y == 1], s[y == 0]
        psi = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
        return psi.mean(), psi.mean(axis=1), psi.mean(axis=0)
    aa, v10a, v01a = comps(a)
    ab, v10b, v01b = comps(b)
    s10 = np.cov(np.vstack([v10a, v10b]))
    s01 = np.cov(np.vstack([v01a, v01b]))
    s = s10 / 30 + s01 / 70
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    assert r["auc_a"] == pytest.approx(aa) and r["auc_b"] == pytest.approx(ab)
    assert r["se"] == pytest.approx(np.sqrt(var))


def test_ensemble_rejects_misaligned_rows(tmp_path):
    import ensemble_bootstrap as eb
    y = np.array([1, 0, 1, 0], np.int8)
    for s, click in ((0, y), (1, y[::-1])):
        rd = _write_run(tmp_path, "mmoe/esmm", s, {}, test=False)
        (rd / "pred").mkdir()
        np.savez(rd / "pred" / "test.npz",
                 ctr=np.zeros(4, np.float16), cvr=np.arange(4, dtype=np.float16),
                 click=click, conv=np.array([1, 0, 0, 0], np.int8))
        (rd / "pred" / "test_metrics.json").write_text(json.dumps({"calibration": {"temperature": 1.0}}))
    e = eb.Ensemble()
    e.add(tmp_path / "b5_full" / "mmoe_esmm" / "seed0")
    with pytest.raises(SystemExit, match="行序"):
        e.add(tmp_path / "b5_full" / "mmoe_esmm" / "seed1")


# ---------------------------------------------------------------- 新增分析 B/C：β


def test_beta_crossings_and_anchor():
    import beta_anchor as ba
    xs = [0, 0.5, 1, 2, 4]
    cx = ba.crossings(xs, [1.06, 1.02, 0.9, 0.62, 0.5])
    assert len(cx) == 1 and cx[0][1] == "亏→赚"
    assert cx[0][0] == pytest.approx(0.5 + 0.5 * 0.02 / (0.02 + 0.10))
    x, why = ba.inverse_interp(xs, [0.1, 0.2, 0.3, 0.5, 0.7], 0.25)
    assert x == pytest.approx(0.75) and why == ""
    assert ba.inverse_interp(xs, [0.1, 0.3, 0.2, 0.5, 0.7], 0.25)[0] is None      # 不单调
    assert ba.inverse_interp(xs, [0.1, 0.2, 0.3, 0.5, 0.7], 0.9)[0] is None       # 越界不外推


def _precheck_env(tmp_path, monkeypatch, train_stats=None, missing=()):
    """临时 seed0_10p：两个新 β 的 train/val/test + manifest（按真实结构写 splits.train）。"""
    import beta_anchor as ba

    labels = tmp_path / "outputs" / "semisynth" / "seed0_10p"
    labels.mkdir(parents=True)
    for b in ba.NEW_BETAS:
        d = labels / b
        d.mkdir()
        for split in ("train", "val", "test"):
            if (b, split) not in missing:
                (d / f"{split}.parquet").write_bytes(b"")
    stats = {"0.5": {"mean_propensity": 0.04}, "4": {"mean_propensity": 0.04}} \
        if train_stats is None else train_stats
    detail = {k: {"splits": {"train": v}} for k, v in stats.items()}
    (labels / "manifest.json").write_text(
        json.dumps({"beta_detail": detail}), encoding="utf-8")
    monkeypatch.setattr(ba, "ROOT", tmp_path)
    monkeypatch.setattr(ba, "LABELS", labels)
    monkeypatch.setattr(ba, "RUNS", tmp_path / "artifacts" / "runs" / "c5")
    return ba


def test_precheck_flags_missing_split(tmp_path, monkeypatch, capsys):
    ba = _precheck_env(tmp_path, monkeypatch, missing={("beta_4", "val")})
    assert ba.precheck(None) == 1
    out = capsys.readouterr().out
    miss = (ba.LABELS / "beta_4" / "val.parquet").relative_to(ba.ROOT)
    assert f"[缺] {miss}" in out
    assert "[停止] 1 项不满足" in out


def test_precheck_flags_click_rate_drift(tmp_path, monkeypatch, capsys):
    ba = _precheck_env(
        tmp_path, monkeypatch,
        train_stats={"0.5": {"mean_propensity": 0.043}, "4": {"mean_propensity": 0.04}},
    )
    assert ba.precheck(None) == 1
    out = capsys.readouterr().out
    assert "[偏] β=0.5 train click_rate=4.3000%" in out
    assert "[OK] β=4 train click_rate=4.0000%" in out
    assert "[停止] 1 项不满足" in out


def test_precheck_passes_with_train_mean_propensity_at_target(tmp_path, monkeypatch, capsys):
    ba = _precheck_env(tmp_path, monkeypatch)
    assert ba.precheck(None) == 0
    out = capsys.readouterr().out
    assert out.count("[有]") == 6
    assert "[OK] β=0.5 train click_rate=4.0000%" in out
    assert "[OK] β=4 train click_rate=4.0000%" in out
    assert "数据齐全" in out


def test_precheck_falls_back_to_train_clicks_over_rows(tmp_path, monkeypatch, capsys):
    ba = _precheck_env(
        tmp_path, monkeypatch,
        train_stats={"0.5": {"clicks": 160962, "n_rows": 4018471},
                     "4": {"mean_propensity": 0.04}},
    )
    assert ba.precheck(None) == 0
    out = capsys.readouterr().out
    assert "[OK] β=0.5 train click_rate=4.0056%" in out
    assert "数据齐全" in out


def test_fig6_renders_five_betas(tmp_path, monkeypatch):
    import make_fig6_beta as f6
    for beta, exps in (("beta_0", ("c5_b0_fixed", "c5_b0_fixed_mlp")), ("beta_0p5", ("c5_b5", "c5_b5_mlp")),
                       ("beta_1", ("c5_b5", "c5_b5_mlp")), ("beta_2", ("c5_b5", "c5_b5_mlp")),
                       ("beta_4", ("c5_b5", "c5_b5_mlp"))):
        for key, exp in (("uc_escm/ips", exps[0]), ("uc_escm/dr", exps[0]), ("uc_escm/vrdr", exps[0]),
                         ("mlp_cvr/bce", exps[1])):
            for s in range(3):
                m, l = key.split("/")
                rd = tmp_path / beta / exp / f"{m}_{l}" / f"seed{s}"
                rd.mkdir(parents=True)
                var = 1e-4 * (1.0 if key.startswith("mlp") else 0.5 + 0.1 * s)
                (rd / "metrics.json").write_text(json.dumps(
                    {"metrics": {"bias_vs_pstar": {"mse": 2e-4, "bias": -1e-3, "var": var}}}))
    monkeypatch.setattr(f6, "RUNS", tmp_path)
    out = tmp_path / "fig"
    monkeypatch.setattr(sys, "argv", ["x", "--out-dir", str(out), "--stem", "t",
                                      "--betas", "beta_0,beta_0p5,beta_1,beta_2,beta_4"])
    f6.main()
    assert (out / "t.png").exists()
