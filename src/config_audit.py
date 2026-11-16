"""配置键审计：把 P8 从「一次性清理」升级为「启动时断言」。

共同事故形态是「配置 / 文档 / 代码三者脱钩且静默」：`max_len=8` 没同步、ADS 词表、
`early_stop` vs `early_stopping`。本模块在 `run(cfg)` 的第一秒比对
「配置中的叶子键 → 代码里的读取点」：

- 任何没有读取点的键（孤儿键）→ 当场 `ValueError`，并给出最接近的合法键；
- 所有被读取的键把生效值打印到 run 日志。

`data` / `model` / `loss` 的合法键取对应 `configs/<group>/*.yaml` 合并成的键树，
递归校验到叶子；`te.tables.*`、`exp.overrides.*`、`loss.weights.*` 的子键由运行期决定，
不逐项校验。
"""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

# 顶层：组名（load_group 后变成 dict）+ 组名记录 + 全局段
TOP_KEYS = {
    "train", "calibration", "early_stopping", "te", "exp",
    "data", "model", "loss",
    "data_name", "model_name", "loss_name", "exp_name",
}

_TRAIN_KEYS = {
    "epochs", "batch_size", "lr", "seed", "device", "num_workers",
    "run_dir", "ckpt_dir", "drop_fields",
    # 冒烟 / 数值兜底：代码里都有读取点（src/train.py run()）
    "max_steps", "eval_max_rows", "max_grad_norm", "eval_split",
}

_CALIBRATION_KEYS = {"enabled", "alphas", "var_weight"}

_EARLY_STOPPING_KEYS = {"enabled", "monitor", "patience", "min_delta"}

_TE_KEYS = {"enabled", "tables"}

_EXP_KEYS = {"name", "overrides"}


def _merge_tree(target: dict, source: dict) -> dict:
    """把多个组 yaml 合并成一棵合法键树；叶子记为 None。"""
    for key, value in source.items():
        if isinstance(value, dict):
            target.setdefault(key, {})
            if not isinstance(target[key], dict):
                target[key] = {}
            _merge_tree(target[key], value)
        else:
            target.setdefault(key, None)
    return target


def _group_tree(group: str) -> dict:
    tree = {}
    for path in sorted((ROOT / "configs" / group).glob("*.yaml")):
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        _merge_tree(tree, loaded)
    return tree


# data/model/loss 的合法键 = 各组 yaml 的并集树 + 代码动态写入/CLI 覆盖的键
_DATA_TREE = _group_tree("data")
_MODEL_TREE = _group_tree("model")
_MODEL_TREE.setdefault("n_wide", None)
_MODEL_TREE.setdefault("wide_mode", None)
_LOSS_TREE = _group_tree("loss")
_LOSS_TREE.setdefault("weighting", None)
_LOSS_TREE.setdefault("weights", {})
_LOSS_TREE.setdefault("self_normalized", None)

# 这些前缀下的子键是运行期决定的任务名 / 头名 / 覆盖项，不逐项校验
_FREE_PREFIXES = ("te.tables", "exp.overrides", "loss.weights")


def _suggest(key: str, allowed) -> str:
    # 最常见的事故形态：早停键被写进 train.*（E49 的 early_stop 笔误）
    if key in ("early_stop", "early_stopping"):
        return "，早停键应写在顶层 early_stopping.*（不是 train.early_stop.*）"
    import difflib

    matches = difflib.get_close_matches(key, sorted(allowed), n=1)
    return f"，最接近的合法键是 {matches[0]}" if matches else ""


def _check_children(top: str, value, allowed: set, errors: list) -> None:
    """扁平段逐键校验（train / calibration / early_stopping）。"""
    if not isinstance(value, dict):
        errors.append(f"{top} 应为映射，收到 {type(value).__name__}")
        return
    for key in value:
        if key not in allowed:
            errors.append(f"孤儿配置键 {top}.{key}{_suggest(key, allowed)}")


def _check_tree(path: str, value, schema: dict, errors: list) -> None:
    """按组 yaml 合并树递归校验；未在任一 yaml 出现的键即孤儿。"""
    if path in _FREE_PREFIXES:
        return
    if not isinstance(value, dict):
        if isinstance(schema, dict) and schema:
            errors.append(f"{path} 应为映射，收到 {type(value).__name__}")
        return
    for key, child in value.items():
        child_path = f"{path}.{key}"
        if child_path in _FREE_PREFIXES:
            continue
        if key not in schema:
            errors.append(f"孤儿配置键 {child_path}{_suggest(key, schema)}")
            continue
        _check_tree(child_path, child, schema[key] or {}, errors)


def _flatten(prefix: str, value, out: dict) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            _flatten(f"{prefix}.{k}", v, out)
    else:
        out[prefix] = value


def _free_nested(top: str, value, allowed: set, free: set, errors: list) -> None:
    """允许某些子键下再嵌套自由键（te.tables.* / exp.overrides.*）。"""
    if not isinstance(value, dict):
        errors.append(f"{top} 应为映射，收到 {type(value).__name__}")
        return
    for key in value:
        if key not in allowed:
            errors.append(f"孤儿配置键 {top}.{key}{_suggest(key, allowed)}")
        elif key not in free and isinstance(value[key], dict):
            errors.append(f"孤儿配置键 {top}.{key} 不应是嵌套映射")


def audit_config(cfg: dict, echo: bool = True) -> dict:
    """校验并回显配置。返回扁平化后的「键 → 生效值」。孤儿键存在时抛 ValueError。"""
    errors = []
    for key, value in cfg.items():
        if key not in TOP_KEYS:
            errors.append(f"孤儿配置键 {key}{_suggest(key, TOP_KEYS)}")
            continue
        if key == "train":
            _check_children(key, value, _TRAIN_KEYS, errors)
        elif key == "calibration":
            _check_children(key, value, _CALIBRATION_KEYS, errors)
        elif key == "early_stopping":
            _check_children(key, value, _EARLY_STOPPING_KEYS, errors)
        elif key == "te":
            _free_nested(key, value, _TE_KEYS, {"tables"}, errors)
        elif key == "exp":
            _free_nested(key, value, _EXP_KEYS, {"overrides"}, errors)
        elif key == "data":
            _check_tree(key, value, _DATA_TREE, errors)
        elif key == "model":
            _check_tree(key, value, _MODEL_TREE, errors)
        elif key == "loss":
            _check_tree(key, value, _LOSS_TREE, errors)

    if errors:
        raise ValueError(
            "配置审计失败（配置键与代码读取点脱钩）：\n  - " + "\n  - ".join(errors)
        )

    flat = {}
    for key, value in cfg.items():
        _flatten(key, value, flat)
    if echo:
        print("[config] 以下为本次 run 的生效配置（每个键都有代码读取点）", flush=True)
        for name in sorted(flat):
            print(f"[config] {name}={flat[name]}", flush=True)
    return flat
