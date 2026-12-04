# 实验记录归档（2026-12-04 建立）

> 用途：把散落在 12 号执行结果记录、14 号待修复清单、24/05 号论文正文与图件说明中的**实验结果类信息**，按批次/实验重新归类；对盘上已有 artifacts 但文档未落表的结果补成完整表格。
>
> 边界：本目录只做**归档与补表**，不改写历史条目、不删原文件、不动论文正文与图件。原文件仍是唯一历史出处；本目录是可检索的二次整理。唯一的一处原文更正是 12 号 E78 的过期状态句（见 [缺口与待确认](缺口与待确认.md)）。

## 1. 目录结构

| 文件 | 内容 | 主要来源 |
| --- | --- | --- |
| [索引-按批次与实验.md](索引-按批次与实验.md) | 批次/实验总表、E 编号到实验体系的映射、产物根 | 12 号索引与明细、14 号、24 号 |
| [A1-10%抽样档.md](A1-10%抽样档.md) | A1 10% 档 val/test 完整表（6 配置 × 5 种子）、逐种子 CVR AUC、坍缩判据核对 | `b_a1_p10` artifacts + E77/E78 + 24 号表 7 |
| [A2-SNIPS.md](A2-SNIPS.md) | A2 SNIPS 5 种子 val 完整表、与 IPS 同协议差值、缺口 | `b_snips` + `b5_te` artifacts |
| [B8-噪声强度扫描.md](B8-噪声强度扫描.md) | B8 σ=0.5/1.0/1.5 扫描表（36 run）、与 x075/x068 臂的归属待确认 | `c5/beta_2/b8_s*` + `outputs/semisynth/b8_s*` + 14 号 B8 段 |
| [训练记录.md](训练记录.md) | 训练过程记录与耗时口径、各批次耗时汇总、新增训练登记模板；今后训练记录唯一存放处 | `artifacts/runs` 的 `metrics.json` / `state.json` / `state_history.jsonl` / `logs` / `status.jsonl` / `batch.log` + 2026-12-05 统计 |
| [数字一致性核对.md](数字一致性核对.md) | 论文/记录中的数字与盘上 artifacts 的逐项核对结果 | 24 号表 4/表 7、12 号 E78、artifacts |
| [缺口与待确认.md](缺口与待确认.md) | 已记录/缺失/待确认清单与后续动作 | 本次核对结论 |

## 2. 口径约定

- **种子数**：A1、A2 为 5 个 training seed；B8 σ 扫描为 3 个 training seed。表中 `均值±SD` 的 SD 为样本标准差（ddof=1）。
- **指标字段**（与 `metrics.json` 对齐）：CTR = `metrics.ctr_exposure.auc`；CVR = `metrics.cvr_click_space.auc`；CTCVR = `metrics.ctcvr_exposure.auc`；PCOC = 对应节点的 `pcoc`。
- **小数位**：AUC/bias 统一 4 位小数，MSE 用科学计数法保留 4 位有效数字；不改变原始精度。
- **val / test**：A1 val 为 uid 隔离的验证集；test 为官方 test 切分。A2 只有 val，无 test 前向。B8 σ 扫描的 test 是 C5 的 `30_sample` test（4,301,660 行），不是主表的 43,016,614 行，二者不可并排比较。
- **“已记录”**：指 12/14/24/05 等原文已有对应条目；**“本归档补表”**：指本次从 artifacts 直接汇总、原文尚无表格。

## 3. 数据源根

| 标识 | 路径 | 用途 |
| --- | --- | --- |
| E-A1 | `E:\BISHE\artifacts\runs\b_a1_p10` | A1 在 E 盘的 10 个 run（ips/dr × seed0–4） |
| C-A1 | `C:\BISHE_artifacts\runs\b_a1_p10` | A1 在 C 盘的 20 个 run（esmm/mmoe/vrdr/mlp × seed0–4）及 test 汇总 |
| C-A2 | `C:\BISHE_artifacts\runs\b_snips` | A2 SNIPS 5 个 run |
| E-B8 | `E:\BISHE\artifacts\runs\c5\beta_2\` 下 `b8_s05` / `b8_s10` / `b8_s15` | B8 σ 扫描 36 个 run |
| DATA-B8 | `outputs/semisynth/` 下 `b8_s05` / `b8_s10` / `b8_s15` 的 `manifest.json` | 对应半合成数据 manifest |
| E-MAIN | `E:\BISHE\artifacts\runs\b5_full`、`b5_te`、`b5_full_mlp` | 100% 档主表 test 产物（核对用） |

## 4. 检索方式

- 按实验代号：`A1` / `b_a1_p10`、`A2` / `b_snips`、`B8` / `b8_s05`。
- 按批次：`批次1`…`批次5`、`C5-B5/B7/B8`、`批次A`。
- 按 E 编号：先在 [索引](索引-按批次与实验.md) 找到所属实验，再到 12 号对应 `### E..` 小节看原始记录。
- 文本检索示例（仓库根执行）：`rg "b_a1_p10|A1 10%" doc/202610-选题/实验归档 doc/202610-选题/12-执行结果记录.md`

## 5. 维护规则

1. **训练过程记录**自 2026-12-05 起统一追加到 [训练记录.md](训练记录.md)，不再写入 12 号；**实验结果/结论**仍按原规则追加到 12 号（只追加、不改历史），再在本目录对应实验页补一行表；表下必须写数据源路径与 mtime。
2. 无法从产物/配置确认归属的实验，标 **待确认**，不并入其他批次。
3. 论文正文与图件只作为数字核对来源，不在本目录复制全文。
