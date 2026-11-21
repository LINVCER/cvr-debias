"""受控 ẽ 实验的噪声生成与标定（跑之前一次性完成，产物进 manifest）。

口径（用户事前给定）：
- 只改进入 CVR 损失权重的 ẽ 一列，数据 / 切分 / 标签 / 噪声实现全部不动；
- 对 ctr logit 加零均值高斯噪声，实现固定（显式 stream 种子，两档各一份，全 run 共用），
  再走训练同一套 clamp(sigmoid((ctr+ε)/T), min=τ)；
- 两档目标 x = AUC(ẽ, π_true) ≈ 0.75 / 0.68，目标值与 σ 必须在跑前写进 manifest；
- 零均值是「只降精度」的前提：若加噪后 ẽ 均值明显偏移，用常数 c 重新配平（e 的均值对齐基线）。

步骤：
1. 用 B5 β=2 的 uc_escm_ips seed0 ckpt 在 **train** 上做一次前向，取 ctr logit；
2. 读 beta_2/train.parquet 的真实 π_β；
3. 对每档：二分 σ 命中外层目标 AUC，内层二分 c 使 ẽ 均值对齐基线；
4. 落盘 `e_noise/<tag>/train.npy`（σ·z − c）与 `manifest.json`。

用法：
    python scripts/build_e_noise.py --dry-run
    python scripts/build_e_noise.py
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import iter_batches  # noqa: E402,F401
from src.models.base import build_model  # noqa: E402
from src.train import load_config, load_data, resolve_field_dims  # noqa: E402
BETA_DIR = ROOT / "outputs" / "semisynth" / "seed0_10p" / "beta_2"
OUT_ROOT = ROOT / "outputs" / "semisynth" / "seed0_10p" / "e_noise"
CKPT = ROOT / "artifacts" / "models" / "c5" / "beta_2" / "uc_escm_ips" / "seed0" / "uc_escm_ips_seed0.pt"
CALIB_SRC = ROOT / "artifacts" / "runs" / "c5" / "beta_2" / "c5_b5" / "uc_escm_ips" / "seed0" / "metrics.json"

# 事前写定的目标（用户口径），不得跑后挑选
TARGETS = [("e_noise_x075", 0.75), ("e_noise_x068", 0.68)]
NOISE_SEED = 20261121  # 显式 stream 种子：两档共用同一实现（只差缩放）
PAIRS = 400_000


def auc_cont(score, target, rng):
    n = len(score)
    i = rng.integers(0, n, PAIRS); j = rng.integers(0, n, PAIRS)
    keep = target[i] != target[j]
    i, j = i[keep], j[keep]
    dt = np.sign(target[i] - target[j]); ds = np.sign(score[i] - score[j])
    return float(((dt * ds) > 0).mean() + 0.5 * ((dt * ds) == 0).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    meta = json.loads(CALIB_SRC.read_text(encoding="utf-8"))
    T = float(meta["metrics"]["calibration"]["temperature"])
    tau = float(meta["metrics"]["calibration"]["tau"])
    print(f"[calib] T={T:.4f} tau={tau:.6f} ← {CALIB_SRC.relative_to(ROOT).as_posix()}")

    cache = OUT_ROOT / "train_ctr.npz"
    if cache.exists():
        z = np.load(cache)
        ctr, pi = z["ctr"].astype(np.float64), z["pi"].astype(np.float64)
        print(f"[cache] {cache.name} n={len(ctr):,}")
    else:
        if args.dry_run:
            print("[dry] 需要先做 train 前向")
            return 0
        import pyarrow.parquet as pq
        cfg = load_config(ROOT / "configs" / "config.yaml", [
            "data=semisynth", "data.labels=outputs/semisynth/seed0_10p",
            "data.beta_dir=beta_2", "data.l2=data/aliccp/30_sample",
            "data.splits=[train,val,test]", "model=uc_escm", "loss=ips",
            "exp=c5_b5", "train.seed=0",
        ])
        data = load_data(cfg)
        field_dims = resolve_field_dims(cfg)
        model = build_model(cfg["model_name"], cfg["model"], field_dims, n_wide=0)
        model.load_state_dict(torch.load(CKPT, map_location="cpu"))
        model.eval()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        out_ctr = []
        bs = int(cfg["train"]["batch_size"])
        with torch.no_grad():
            for batch in data["train"].iter_batches(bs):
                o = model(batch["ids"].to(device))
                out_ctr.append(o["ctr_logit"].detach().cpu().numpy().astype(np.float32))
        ctr = np.concatenate(out_ctr).astype(np.float64)
        t = pq.read_table(BETA_DIR / "train.parquet", columns=["propensity"])
        pi = np.asarray(t["propensity"]).astype(np.float64)
        assert len(ctr) == len(pi), (len(ctr), len(pi))
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, ctr=ctr.astype(np.float32), pi=pi.astype(np.float32))
        print(f"[forward] n={len(ctr):,} → {cache.name}")

    rng = np.random.default_rng(NOISE_SEED)
    zs = rng.standard_normal(len(ctr)).astype(np.float64)

    # x 轴一律在 test 上实测（与 B7/B8 同一把尺）；mean 配平只在 train 上做，
    # 因为噪声只作用于 train 行。
    tp = ROOT / "artifacts" / "runs" / "c5" / "beta_2" / "c5_b5" / "uc_escm_ips" / "seed0" / "pred" / "test.npz"
    tz = np.load(tp)
    ctr_t = tz["ctr"].astype(np.float64)
    pi_t = tz["propensity"].astype(np.float64)
    print(f"[test] n={len(ctr_t):,} ← {tp.relative_to(ROOT).as_posix()}")

    def e_of(shift):
        return np.maximum(1.0 / (1.0 + np.exp(-(ctr + shift) / T)), tau)

    # test 侧噪声用独立 stream 的同分布实现（只用于量 x，不参与训练）
    zs_t = np.random.default_rng(NOISE_SEED + 1).standard_normal(len(ctr_t)).astype(np.float64)

    def e_of_test(sigma, c):
        return np.maximum(
            1.0 / (1.0 + np.exp(-(ctr_t + sigma * zs_t - c) / T)), tau)

    e0 = e_of(0.0)
    m0 = float(e0.mean())
    base_auc_train = auc_cont(e0, pi, np.random.default_rng(7))
    base_auc_test = auc_cont(e_of_test(0.0, 0.0), pi_t, np.random.default_rng(7))
    print(f"[base] mean_e(train)={m0:.6f} AUC(train)={base_auc_train:.4f} "
          f"AUC(test)={base_auc_test:.4f} tau_hit={float((e0 <= tau + 1e-12).mean()):.4f}")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = {"decided_before_run": True, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "calibration_source": CALIB_SRC.relative_to(ROOT).as_posix(),
                "ckpt": CKPT.relative_to(ROOT).as_posix(), "temperature": T, "tau": tau,
                "noise_seed": NOISE_SEED,
                "baseline": {"mean_e_train": m0, "auc_pi_train": base_auc_train,
                             "auc_pi_test": base_auc_test},
                "x_axis": "AUC(e, pi_true) on test，与 B7/B8 同一把尺",
                "arms": {}}

    for tag, target in TARGETS:
        # 外层：二分 σ 使 **test** 上的 AUC(ẽ, π_true) 命中目标；
        # 内层：二分常数 c 使 **train** 上 ẽ 均值对齐基线（噪声只作用于 train）。
        lo, hi = 1e-3, 12.0
        e = None
        for _ in range(40):
            sigma = 0.5 * (lo + hi)
            a, b = -10.0, 10.0
            for _ in range(50):
                c = 0.5 * (a + b)
                if float(e_of(sigma * zs - c).mean()) > m0:
                    a = c
                else:
                    b = c
            c = 0.5 * (a + b)
            e = e_of(sigma * zs - c)
            x = auc_cont(e_of_test(sigma, c), pi_t, np.random.default_rng(7))
            if x > target:
                lo = sigma
            else:
                hi = sigma
        sigma = 0.5 * (lo + hi)
        a, b = -10.0, 10.0
        for _ in range(50):
            c = 0.5 * (a + b)
            if float(e_of(sigma * zs - c).mean()) > m0:
                a = c
            else:
                b = c
        c = 0.5 * (a + b)
        e = e_of(sigma * zs - c)
        e_t = e_of_test(sigma, c)
        x_test = auc_cont(e_t, pi_t, np.random.default_rng(7))
        x_train = auc_cont(e, pi, np.random.default_rng(7))
        shift = (sigma * zs - c).astype(np.float32)
        d = OUT_ROOT / tag
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "train.npy", shift)
        qs = np.percentile(e, [10, 50, 90, 99])
        manifest["arms"][tag] = {
            "target_auc_pi": target, "sigma": float(sigma), "shift_c": float(c),
            "achieved_auc_pi_test": float(x_test),
            "achieved_auc_pi_train": float(x_train),
            "mean_e": float(e.mean()), "mean_e_baseline": m0,
            "mean_e_rel_diff": float(e.mean() / m0 - 1.0),
            "q10": float(qs[0]), "q50": float(qs[1]), "q90": float(qs[2]), "q99": float(qs[3]),
            "tau_hit": float((e <= tau + 1e-12).mean()),
            "test_mean_e": float(e_t.mean()),
            "test_q10_q50_q90": [float(v) for v in np.percentile(e_t, [10, 50, 90])],
            "noise_std": float(shift.std()), "noise_mean": float(shift.mean()),
            "path": (d / "train.npy").relative_to(ROOT).as_posix(),
        }
        print(f"[{tag}] target={target:.2f} sigma={sigma:.3f} c={c:.4f} "
              f"AUC(test)={x_test:.4f} AUC(train)={x_train:.4f} "
              f"mean_e={e.mean():.6f} (rel {e.mean()/m0-1:+.3%}) "
              f"q10/q50/q90={qs[0]:.4f}/{qs[1]:.4f}/{qs[2]:.4f}")

    (OUT_ROOT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {OUT_ROOT / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
