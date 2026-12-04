"""Parquet 分片读取：训练 / 验证 / 测试三份，标签列 click 与 conversion。

约定（来自预处理流水线，K=32 定长契约）：
- 每片 ≤50 万行，按 data/aliccp/20_processed/{train,val,test}/part-*.parquet 组织；
- 特征列为 f_<field>，类型 list<int32>[K]，0=缺失/补齐、1=OOV、>=2 真实取值；
- 标签单独存 click / conversion 两列；user_id 是公共特征组索引（哈希），
  uid 是真实用户 ID（域 101，哈希），GAUC 按 uid 分组。

内存约束：K=32 下 train 全量拼接约 236 GB，不可整体 cat。本模块只做两件事——
按文件惰性产批（iter_batches），以及把分片读成 [B, F, K] 张量（load_split，
仅用于 val/test 或抽样后的子集）。训练循环应消费 iter_batches。
"""

import warnings
from pathlib import Path

import numpy as np
import torch

# D2 重建后的定长契约：2026-11-11 扫描 6 个 split 的 23 个 f_* 列，全部为 fixed_size_list<int32>[32]
EXPECTED_K = 32
_UID_WARNED = False


class SplitSource:
    """真实数据的惰性分片源：一个或多个目录 + 可选的 uid 谓词过滤。

    多目录用于 val 重切后的 train（14 号 D9a）：旧 train 与旧 val 都要读，但按
    `uid % mod >= keep_min` 跳过划入新 val 的行——顺序扫一遍丢 5%，不额外落盘。
    """

    __slots__ = ("dirs", "uid_filter")

    def __init__(self, dirs, uid_filter=None):
        self.dirs = tuple(Path(d) for d in dirs)
        self.uid_filter = dict(uid_filter) if uid_filter else None

    def files(self) -> list:
        out = []
        for d in self.dirs:
            fs = sorted(d.glob("*.parquet"))
            if not fs:
                raise FileNotFoundError(f"{d} 下没有 parquet 分片，先跑 prepare_aliccp.py")
            out.extend(fs)
        return out

    def __repr__(self) -> str:
        return f"SplitSource(dirs={[str(d) for d in self.dirs]}, uid_filter={self.uid_filter})"


_SM64_C1 = 0x9E3779B97F4A7C15
_SM64_C2 = 0xBF58476D1CE4E5B9
_SM64_C3 = 0x94D049BB133111EB


def _splitmix64(x: np.ndarray) -> np.ndarray:
    """splitmix64 混淆：把 uid 散到整个 64 位空间（uint64 回绕）。"""
    x = np.ascontiguousarray(x, dtype=np.uint64)
    with np.errstate(over="ignore"):
        x = x + np.uint64(_SM64_C1)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(_SM64_C2)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(_SM64_C3)
        x = x ^ (x >> np.uint64(31))
    return x


def uid_keep_mask(uid, uid_filter) -> np.ndarray:
    """统一的 uid 行级谓词（numpy bool 数组）。

    - 切分：`uid % mod >= keep_min`（val 重切，14 号 D9a）；
    - 抽样：`splitmix64(uid) % hash_mod < hash_keep_max`（A1 训练数据抽样）。
      抽样必须用独立哈希：`uid % 100 < 5` 已经是 val 的切分谓词，直接复用会让
      「抽样桶」与「val 桶」重合，10% 档会整档落进 val 而空掉。
    """
    arr = uid.detach().cpu().numpy() if hasattr(uid, "detach") else np.asarray(uid)
    arr = arr.astype(np.int64, copy=False)
    keep = np.ones(arr.shape, dtype=bool)
    if uid_filter.get("mod"):
        keep &= (arr % int(uid_filter["mod"])) >= int(uid_filter.get("keep_min", 0))
    if uid_filter.get("hash_mod"):
        bucket = (_splitmix64(arr) % np.uint64(int(uid_filter["hash_mod"]))).astype(np.int64)
        keep &= bucket < int(uid_filter["hash_keep_max"])
    return keep


def _apply_uid_filter(tensors: dict, uid_filter) -> dict:
    """按 uid 谓词保留行；整批都被切掉时返回 None。"""
    if not uid_filter:
        return tensors
    keep = torch.from_numpy(uid_keep_mask(tensors["user_ids"], uid_filter))
    if bool(keep.all()):
        return tensors
    if not bool(keep.any()):
        return None
    return {k: v[keep] for k, v in tensors.items()}


def _warn_missing_uid() -> None:
    """只告警一次：退回组索引后 GAUC 的分组口径会变，属于静默偏差。"""
    global _UID_WARNED
    if _UID_WARNED:
        return
    _UID_WARNED = True
    warnings.warn(
        "分片缺少 uid 列，GAUC 将退回 user_id（公共特征组索引）；分组口径由用户变为特征组，"
        "与主表不可比。请先跑 prepare_aliccp.py 重建分片。",
        RuntimeWarning,
        stacklevel=3,
    )


def _table_to_tensors(table, label_cols=("click", "conversion")) -> dict:
    """把一个 Arrow 表转成 {"ids": [B,F,K], "click", "conv", "user_ids"} 张量字典。

    label_cols 为空时只取特征与 uid（半合成数据用 L2 特征 + 外部标签拼装）。
    """
    names = table.column_names
    feat_cols = [c for c in names if c.startswith("f_")]
    if not feat_cols:
        raise ValueError(f"未找到 f_<field> 特征列，实际列：{names}")
    cols = []
    for c in feat_cols:
        col = table.column(c)
        # RecordBatch 里是 FixedSizeListArray，Table 里是 ChunkedArray，统一成连续数组
        if hasattr(col, "combine_chunks"):
            col = col.combine_chunks()
        # list<int32>[K] → [B, K]；先拍平再 reshape，规避 to_pandas 的对象列开销
        flat = col.values.to_numpy(zero_copy_only=False)
        n = len(table)
        if n == 0 or flat.size % n or flat.size // n != EXPECTED_K:
            raise ValueError(
                f"列 {c} 的 K 不是 {EXPECTED_K}：行数 {n}、元素 {flat.size}。"
                "旧 K=8 分片无法复现当前指标，请先重建编码。"
            )
        cols.append(flat.reshape(n, EXPECTED_K))
    ids = torch.as_tensor(np.stack(cols, axis=1), dtype=torch.long)  # [B, F, K]

    out = {"ids": ids}
    if label_cols:
        # 直接从 Arrow 数组取标签，避免 to_pandas 的对象列开销
        label_np = np.stack(
            [table.column(c).to_numpy(zero_copy_only=False) for c in label_cols], axis=1
        )
        out["click"] = torch.as_tensor(label_np[:, 0], dtype=torch.float32)
        out["conv"] = torch.as_tensor(label_np[:, 1], dtype=torch.float32)
    if "uid" in names:
        user = torch.as_tensor(table.column("uid").to_numpy(), dtype=torch.long)
    elif "user_id" in names:
        _warn_missing_uid()
        user = torch.as_tensor(table.column("user_id").to_numpy(), dtype=torch.long)
    else:
        _warn_missing_uid()
        user = torch.zeros(len(table), dtype=torch.long)
    out["user_ids"] = user
    return out


class ParquetIterableDataset(torch.utils.data.IterableDataset):
    """按 parquet 文件分片的 IterableDataset，配合 DataLoader 多 worker 并行读取。

    每个 worker 处理 files 的一个子集（按 worker_id 跨步取），逐文件流式产批，
    峰值内存只含一个 batch。shuffle=True 时打乱文件顺序（不打乱行内顺序，
    与原始 iter_batches 行为一致）。
    """

    def __init__(self, shard_dir, batch_size=8192, label_cols=("click", "conversion"),
                 files=None, shuffle=False, seed=0, uid_filter=None):
        self.shard_dir = Path(shard_dir)
        self.batch_size = batch_size
        self.label_cols = label_cols
        if files is None:
            files = sorted(self.shard_dir.glob("*.parquet"))
            if not files:
                raise FileNotFoundError(f"{self.shard_dir} 下没有 parquet 分片，先跑 prepare_aliccp.py")
        self.files = list(files)
        self.shuffle = shuffle
        self.seed = seed
        self.uid_filter = uid_filter

    def __iter__(self):
        import random
        import pyarrow.parquet as pq

        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
            files = self.files[worker_id::num_workers]
            seed = self.seed + worker_id
        else:
            files = self.files
            seed = self.seed

        if self.shuffle and len(files) > 1:
            rng = random.Random(seed)
            rng.shuffle(files)

        for f in files:
            for rb in pq.ParquetFile(f).iter_batches(batch_size=self.batch_size):
                batch = _table_to_tensors(rb, self.label_cols)
                batch = _apply_uid_filter(batch, self.uid_filter)
                if batch is not None:
                    yield batch


def load_split(shard, label_cols=("click", "conversion")) -> dict:
    """读取一个 split 的所有分片，拼成 [N, F, K] 张量字典（只适合 val/test 或子集）。

    shard 可以是目录，也可以是 SplitSource（多个目录 + uid 过滤）。
    """
    import pyarrow.parquet as pq  # 仅真实数据路径需要，合成数据不装 pyarrow 也能跑

    src = shard if isinstance(shard, SplitSource) else SplitSource([shard])
    parts = []
    for f in src.files():
        part = _table_to_tensors(pq.read_table(f), label_cols)
        part = _apply_uid_filter(part, src.uid_filter)
        if part is not None:
            parts.append(part)
    if not parts:
        raise FileNotFoundError(f"{src} 下没有可用分片")
    return {k: torch.cat([p[k] for p in parts], dim=0) for k in parts[0]}


def iter_batches(shard_dir, batch_size=8192, label_cols=("click", "conversion"), files=None,
                 uid_filter=None):
    """逐分片、逐 record batch 产批，峰值内存只含一个 batch。

    files 给定时按其顺序读取（训练侧用于按 epoch 打乱分片顺序）。
    uid_filter 命中被切掉的行直接丢弃，整批为空时跳过。
    """
    import pyarrow.parquet as pq

    shard_dir = Path(shard_dir)
    if files is None:
        files = sorted(shard_dir.glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"{shard_dir} 下没有 parquet 分片，先跑 prepare_aliccp.py")
    for f in files:
        for rb in pq.ParquetFile(f).iter_batches(batch_size=batch_size):
            batch = _table_to_tensors(rb, label_cols)
            batch = _apply_uid_filter(batch, uid_filter)
            if batch is not None:
                yield batch


def aliccp_paths(data_cfg: dict) -> dict:
    """返回三个分片源，由训练循环惰性产批（train 全量拼接约 62 GB，不可 load_split）。

    train_shards 支持字符串或多目录列表；train_uid_filter 给出 `uid % mod >= keep_min`
    的行级过滤（val 重切后 train 需要从旧 train + 旧 val 两源读取并跳过 val 行）。
    """
    train = data_cfg["train_shards"]
    dirs = [train] if isinstance(train, (str, Path)) else list(train)
    return {
        "train": SplitSource(dirs, data_cfg.get("train_uid_filter")),
        "val": Path(data_cfg["val_shards"]),
        "test": Path(data_cfg["test_shards"]),
    }


# ----------------------------------------------------------------- 半合成（C5 / B5）


_SEMISYNTH_REQUIRED = ("train", "val")


def _parquet_rows(path: Path) -> int:
    import pyarrow.parquet as pq

    return int(pq.ParquetFile(path).metadata.num_rows)


def _read_label_slice(path: Path, start: int, stop: int) -> dict:
    """只读覆盖 [start, stop) 的 row group，内存占用约一个 row group。

    半合成标签按 row_id 连续编号，特征分片也按文件名排序后顺序累加，
    因此一次只取一个分片对应的行段即可，不把整份标签读进内存。
    """
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    cols = [c for c in ("row_id", "click", "conversion", "propensity") if c in pf.schema.names]
    parts, pos = {}, 0
    for rg in range(pf.num_row_groups):
        n = int(pf.metadata.row_group(rg).num_rows)
        lo, hi = max(start, pos), min(stop, pos + n)
        begin = pos
        pos += n
        if lo >= hi:
            continue
        sub = pf.read_row_group(rg, columns=cols).slice(lo - begin, hi - lo)
        for c in cols:
            parts.setdefault(c, []).append(sub.column(c).to_numpy(zero_copy_only=False))
    if not parts:
        raise ValueError(f"{path} 没有覆盖行区间 [{start}, {stop})，标签与特征没对齐")
    return {k: np.concatenate(v) for k, v in parts.items()}


class SemisynthSource:
    """C5 半合成源：标签来自 `beta_<β>/<split>.parquet`，特征按 row_id 回 L2 取。

    标签文件只存 `row_id, click, conversion, propensity`，特征不复制；`row_id` 是
    split 内「文件按名排序、行顺序累加」的 0-based 行号（与 build_semisynth 的
    manifest 口径一致），所以两个 split 的 row_id 都从 0 起，身份是
    `(split, row_id)` 复合键。

    严格切分（B5 的前提：偏差必须来自没见过的样本）：

    - `feature_dir.name` 与 `label_path.stem` 都必须等于 `split`，拿 train 分片
      构造 val 源会当场报错，而不是静默读到训练样本；
    - 特征总行数与标签行数必须一致，row_id 必须是从 0 开始的连续行号；
    - `as_eval()` 拒绝 train 源，训练循环只消费 `data["train"]`。
    """

    __slots__ = ("split", "feature_dir", "label_path", "n_rows", "require_propensity",
                 "e_noise")

    def __init__(self, split: str, feature_dir, label_path, require_propensity: bool = False,
                 e_noise_path=None):
        self.split = str(split)
        self.feature_dir = Path(feature_dir)
        self.label_path = Path(label_path)
        self.require_propensity = bool(require_propensity)
        self.n_rows = self._validate()
        # 受控 ẽ 实验：逐行固定噪声（logit 尺度），加在倾向得分用的 ctr logit 上。
        # 数组长度必须等于 split 行数；只挂在 train 上，评估永远用干净 ctr。
        self.e_noise = None
        if e_noise_path:
            self.e_noise = np.load(str(e_noise_path)).astype(np.float32).reshape(-1)
            if len(self.e_noise) != self.n_rows:
                raise ValueError(
                    f"e_noise 长度 {len(self.e_noise)} 与 {self.split} 行数 {self.n_rows} 不一致"
                )

    def files(self) -> list:
        fs = sorted(self.feature_dir.glob("*.parquet"))
        if not fs:
            raise FileNotFoundError(f"{self.feature_dir} 下没有 parquet 分片，先跑 build_semisynth")
        return fs

    def _validate(self) -> int:
        """构造期就把「分片串用 / 行数不齐 / row_id 不对」挡掉。"""
        import pyarrow.parquet as pq

        if self.feature_dir.name != self.split:
            raise ValueError(
                f"特征目录 {self.feature_dir} 属于 split={self.feature_dir.name}，"
                f"不能当作 split={self.split} 使用：半合成的 train / val 必须按目录隔离，"
                "B5 的偏差只能在没见过的样本上量"
            )
        if self.label_path.stem != self.split:
            raise ValueError(
                f"标签文件 {self.label_path} 属于 split={self.label_path.stem}，"
                f"与请求的 split={self.split} 不一致；不要拿 train.parquet 冒充 val 标签"
            )
        if not self.label_path.exists():
            raise FileNotFoundError(f"标签文件不存在：{self.label_path}；先跑 build_semisynth")

        names = pq.ParquetFile(self.label_path).schema.names
        required = ["row_id", "click", "conversion"]
        if self.require_propensity:
            required.append("propensity")
        missing = [c for c in required if c not in names]
        if missing:
            raise ValueError(
                f"{self.label_path} 缺少列 {missing}，"
                + (
                    "data.propensity_source=logged 必须用生成器落盘的真实 π_β，"
                    "不能用 click 反推或静默退化成估计倾向"
                    if "propensity" in missing
                    else "不是 C5 标签文件"
                )
            )

        n_label = _parquet_rows(self.label_path)
        n_feat = sum(_parquet_rows(f) for f in self.files())
        if n_feat != n_label:
            raise ValueError(
                f"split={self.split}: 特征行数 {n_feat} ≠ 标签行数 {n_label}。"
                "row_id 依赖造数时的 L2 分片顺序，data.l2 必须与 build 的 --parquet 一致"
            )

        pf = pq.ParquetFile(self.label_path)
        first = pf.read_row_group(0, columns=["row_id"]).column("row_id")
        last = pf.read_row_group(pf.num_row_groups - 1, columns=["row_id"]).column("row_id")
        lo, hi = int(first[0].as_py()), int(last[len(last) - 1].as_py())
        if lo != 0 or hi != n_label - 1:
            raise ValueError(
                f"{self.label_path} 的 row_id 不是 0..{n_label - 1}：首行 {lo}、末行 {hi}；"
                "row_id 必须是从 0 开始的连续行号，否则无法按行回 L2 取特征"
            )
        return n_label

    def as_eval(self) -> "SemisynthSource":
        """标记为评估源：train 分片直接拒绝，保证 B5 只用留出样本。"""
        if self.split == "train":
            raise ValueError(
                "train 分片不能用于评估：B5 量的偏差必须来自没见过的样本，请改用 val 源"
            )
        return self

    @staticmethod
    def _offsets(files) -> dict:
        """文件 → split 内全局起始行号（row_id 的编号口径）。"""
        out, start = {}, 0
        for f in files:
            out[f] = start
            start += _parquet_rows(f)
        return out

    def iter_batches(self, batch_size: int, files=None, shuffle: bool = False,
                     generator=None):
        """逐分片、逐 record batch 产批；标签按分片的 row_id 行段拼到特征上。"""
        import pyarrow.parquet as pq

        all_files = self.files()
        offsets = self._offsets(all_files)
        chosen = list(files) if files is not None else all_files
        if shuffle and len(chosen) > 1:
            order = torch.randperm(len(chosen), generator=generator).tolist()
            chosen = [chosen[i] for i in order]

        for f in chosen:
            start = offsets[f]
            n_file = _parquet_rows(f)
            lab = _read_label_slice(self.label_path, start, start + n_file)
            pos = 0
            for rb in pq.ParquetFile(f).iter_batches(batch_size=batch_size):
                n = rb.num_rows
                if n == 0:
                    continue
                batch = _table_to_tensors(rb, label_cols=())
                batch["click"] = torch.from_numpy(
                    lab["click"][pos : pos + n].astype(np.float32)
                )
                batch["conv"] = torch.from_numpy(
                    lab["conversion"][pos : pos + n].astype(np.float32)
                )
                if "propensity" in lab:
                    batch["propensity"] = torch.from_numpy(
                        lab["propensity"][pos : pos + n].astype(np.float32)
                    )
                if self.e_noise is not None:
                    base = start + pos
                    batch["e_noise"] = torch.from_numpy(self.e_noise[base : base + n])
                pos += n
                yield batch
            if pos != n_file:
                raise ValueError(
                    f"{f} 读出 {pos} 行，与 parquet 元数据 {n_file} 行不一致"
                )


class SemisynthIterableDataset(torch.utils.data.IterableDataset):
    """多 worker 版 SemisynthSource：按特征文件分片，每个 worker 只读自己那段标签。"""

    def __init__(self, source: SemisynthSource, batch_size: int = 8192,
                 seed: int = 0, shuffle: bool = False):
        self.source = source
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle

    def __iter__(self):
        import random

        worker_info = torch.utils.data.get_worker_info()
        files = self.source.files()
        seed = self.seed
        if worker_info is not None:
            files = files[worker_info.id :: worker_info.num_workers]
            seed += worker_info.id
        if self.shuffle and len(files) > 1:
            random.Random(seed).shuffle(files)
        yield from self.source.iter_batches(self.batch_size, files=files)


def semisynth_paths(data_cfg: dict) -> dict:
    """C5 半合成：按 data.l2 / data.labels / data.beta_dir 组出各 split 的源。

    - `l2`：特征根目录（与 build 的 `--parquet` 同一份，row_id 才能对齐）；
    - `labels`：build 的 run 目录（内含 `beta_<β>/` 与 `d_full/`）；
    - `beta_dir`：显式指定 `beta_0` / `beta_0p5` / …，不在代码里写死 β。
    """
    l2, labels = data_cfg.get("l2"), data_cfg.get("labels")
    beta = data_cfg.get("beta_dir")
    if not l2 or not labels:
        raise KeyError("data.l2 / data.labels 缺失：半合成数据需要特征根目录与标签 run 目录")
    if not beta:
        raise KeyError("data.beta_dir 缺失：请显式指定 beta_<β>（如 beta_0）")
    beta_root = Path(labels) / str(beta)

    splits = list(data_cfg.get("splits") or _SEMISYNTH_REQUIRED)
    allowed = _SEMISYNTH_REQUIRED + ("test",)
    unknown = [s for s in splits if s not in allowed]
    if unknown:
        raise ValueError(f"data.splits 含未知 split {unknown}，可用：{allowed}")
    missing = [s for s in _SEMISYNTH_REQUIRED if s not in splits]
    if missing:
        raise ValueError(
            f"data.splits 必须同时包含 {list(_SEMISYNTH_REQUIRED)}，缺 {missing}：val 必须留出"
        )
    source = str(data_cfg.get("propensity_source", "estimated")).lower()
    if source not in ("estimated", "logged"):
        raise ValueError(
            f"data.propensity_source 只能是 estimated / logged，收到 {data_cfg.get('propensity_source')}"
        )
    require_propensity = source == "logged"
    e_noise = data_cfg.get("e_noise")
    out = {
        s: SemisynthSource(
            s, Path(l2) / s, beta_root / f"{s}.parquet",
            require_propensity=require_propensity,
            e_noise_path=e_noise if s == "train" else None,
        )
        for s in splits
    }
    for a, b in (("train", "val"), ("train", "test")):
        if b in out and out[a].feature_dir.resolve() == out[b].feature_dir.resolve():
            raise ValueError(f"{a} 与 {b} 指向同一个特征目录，评估会读到训练样本")
    return out


def load_aliccp(data_cfg: dict) -> dict:
    """train / val 由 train 分片按用户哈希切分，test 分片原样做测试集。

    切分在管道侧完成（按 user_id 哈希，防同一用户跨 train/val 泄漏），
    这里只读现成目录。val 是必选项：温度 T、截断分位数 α、早停、损失权重都在它上面定。
    """
    label_cols = data_cfg.get("label_cols", ("click", "conversion"))
    return {
        "train": load_split(data_cfg["train_shards"], label_cols),
        "val": load_split(data_cfg["val_shards"], label_cols),
        "test": load_split(data_cfg["test_shards"], label_cols),
    }
