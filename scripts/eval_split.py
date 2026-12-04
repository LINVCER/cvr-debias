"""同一推理路径的纯前向评估：先在 val 上复现，再出 test 主表。

两个模式共用一套代码，保证「验过的路径」就是「出数的路径」：
1. --mode verify：在 val 上用每个 run 自己的 ckpt / TE 表 / metrics.calibration 复现它
   自己的 metrics.json，逐字段比对（AUC 四位、其余浮点六位）；对不上即 exit(1)。
2. --mode test：在 test 上做纯前向，用同一个 calib（不在 test 上重拟任何参数），
   产出 pred/test_metrics.json，并按压缩口径落盘预测（logits float16 + 标签 int8）。

用法：
    python scripts/eval_split.py --mode verify --roots artifacts/runs/b5_te
    python scripts/eval_split.py --mode test --roots artifacts/runs/b5_te \
        artifacts/runs/b5_full artifacts/runs/b5_full_mlp --dump
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.target_encoding import TargetEncoder
from src.models.base import build_model
from src.train import (
    ROOT,
    _attach_p_star,
    _dump_pred,
    check_te_encoders,
    evaluate,
    load_data,
    predict,
    resolve_drop_cols,
    resolve_field_dims,
    resolve_te_tables,
)

# 比对精度：AUC 四位、其余浮点六位（与验收口径一致）
AUC_DP = 4
FLOAT_DP = 6


def iter_runs(roots: list, only: set, skip_zero: bool) -> list:
    out = []
    for root in roots:
        for p in sorted(Path(root).rglob("metrics.json")):
            if skip_zero and "seed0" not in p.parent.name:
                continue
            payload = json.loads(p.read_text(encoding="utf-8"))
            name = f"{payload['config']['model_name']}_{payload['config']['loss_name']}"
            if only and name not in only:
                continue
            out.append((Path(root), p.parent, payload))
    return out


def out_run_dir(root: Path, rd: Path, out_root: Path) -> Path:
    """--out-root 给定时按 run 在各根目录内的相对路径重定向产物（支持 E/C 分处两盘）。"""
    if out_root is None:
        return rd
    return out_root / rd.relative_to(root)


def build(seed_payload: dict, device):
    """按 metrics.json 里存的 config 重建数据/模型，与训练时逐项一致。"""
    cfg = seed_payload["config"]
    data = load_data(cfg)
    field_dims = resolve_field_dims(cfg)
    drop_cols = resolve_drop_cols(cfg)
    te_cfg = cfg.get("te") or {}
    te_encoders, n_wide = {}, 0
    if te_cfg.get("enabled"):
        tables = resolve_te_tables(te_cfg)
        te_encoders = {head: TargetEncoder.load(ROOT / p) for head, p in tables.items()}
        check_te_encoders(te_encoders, cfg["model_name"], str(cfg["model"].get("backbone", "deep_wide")))
        n_wide = int(te_encoders["ctr"].n_fields)
    model = build_model(cfg["model_name"], cfg["model"], field_dims, n_wide=n_wide).to(device)
    train_cfg = cfg["train"]
    ckpt = Path(train_cfg["ckpt_dir"]) / f"{cfg['model_name']}_{cfg['loss_name']}_seed{int(train_cfg['seed'])}.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"找不到 ckpt：{ckpt}")
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    return cfg, data, model, drop_cols, te_encoders, ckpt


def flatten(obj, prefix="") -> dict:
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else k))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out[prefix] = float(obj)
    return out


def compare(old: dict, new: dict) -> list:
    """返回不一致项；AUC 类按四位、其余按六位。数值型键名里带 auc 的用 AUC_DP。"""
    a, b = flatten(old), flatten(new)
    diffs = []
    for k in sorted(a):
        if k not in b:
            diffs.append((k, a[k], None))
            continue
        dp = AUC_DP if "auc" in k.lower() else FLOAT_DP
        if round(a[k], dp) != round(b[k], dp):
            diffs.append((k, a[k], b[k]))
    for k in sorted(set(b) - set(a)):
        diffs.append((k, None, b[k]))
    return diffs


def main() -> int:
    ap = argparse.ArgumentParser(description="纯前向 val 复现 / test 主表")
    ap.add_argument("--mode", choices=("verify", "test"), required=True)
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--split", default="", help="默认：verify=val，test=test")
    ap.add_argument("--only", default="", help="只跑指定 model_loss，逗号分隔")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dump", action="store_true", help="落盘样本级预测（test 模式压缩口径）")
    ap.add_argument("--out-root", default="", help="按 run 相对路径把产物重定向到该根（如 C:/BISHE_artifacts/runs/b_a1_p10）")
    ap.add_argument("--out", default="", help="汇总 JSON 落点")
    args = ap.parse_args()

    split = args.split or ("val" if args.mode == "verify" else "test")
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    runs = iter_runs(args.roots, only, skip_zero=False)
    if args.limit:
        runs = runs[: args.limit]
    if not runs:
        print("没有匹配的 run", flush=True)
        return 1
    out_root = Path(args.out_root) if args.out_root else None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch = int(runs[0][2]["config"]["train"]["batch_size"])
    results, failed = [], 0
    for root, rd, payload in runs:
        cfg, data, model, drop_cols, te_encoders, ckpt = build(payload, device)
        calib = payload["metrics"]["calibration"]
        tag = f"{cfg['model_name']}_{cfg['loss_name']}_seed{int(cfg['train']['seed'])}"
        t0 = time.time()
        pred = predict(model, data[split], batch, device, num_workers=0,
                       drop_cols=drop_cols, te_encoders=te_encoders)
        _attach_p_star(pred, cfg, split)
        metrics = evaluate(pred, calib)
        dt = time.time() - t0
        try:
            rel_run = rd.resolve().relative_to(ROOT)
        except ValueError:
            rel_run = rd
        rec = {"run": rel_run.as_posix(), "split": split, "n": int(len(pred["click"])),
               "seconds": round(dt, 1), "metrics": metrics}
        dump_dir = out_run_dir(root, rd, out_root)
        if args.dump:
            half = split == "test"
            rec["pred_path"] = _dump_pred(dump_dir, split, pred, half=half)
        if args.mode == "verify":
            diffs = compare(payload["metrics"], metrics)
            rec["diffs"] = diffs
            rec["ok"] = not diffs
            failed += 0 if not diffs else 1
            print(f"[verify] {tag} n={rec['n']} {dt:.0f}s diffs={len(diffs)} "
                  f"{'OK' if not diffs else 'FAIL'}", flush=True)
            for k, a, b in diffs[:8]:
                print(f"    {k}: old={a} new={b}", flush=True)
        else:
            out = dump_dir / "pred" / f"{split}_metrics.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"metrics": metrics, "calibration": calib,
                                       "ckpt": str(ckpt), "n": rec["n"],
                                       "seconds": rec["seconds"]}, ensure_ascii=False, indent=2),
                           encoding="utf-8")
            print(f"[test] {tag} n={rec['n']} {dt:.0f}s "
                  f"ctr_auc={metrics.get('ctr_exposure', {}).get('auc')} "
                  f"cvr_auc={metrics.get('cvr_click_space', {}).get('auc')} "
                  f"ctcvr_auc={metrics.get('ctcvr_exposure', {}).get('auc')}", flush=True)
        results.append(rec)

    default_out = (out_root or Path(args.roots[0])) / f"_{args.mode}_{split}.json"
    out = Path(args.out) if args.out else default_out
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== {args.mode} 结束：{len(results) - failed}/{len(results)} 通过，汇总 {out}", flush=True)
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
