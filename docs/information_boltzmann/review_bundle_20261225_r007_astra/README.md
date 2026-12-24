# 远端审阅补充包（R007 C2 + Astra 24 JSON + 梦漓-N `r007-fill` 源码快照）

本目录为供 ChatGPT 在 GitHub 上直接审阅的**只读快照**，配合上层 [CGB_PHASE_SUMMARY_20261225_R007_ASTRA.md](../CGB_PHASE_SUMMARY_20261225_R007_ASTRA.md) 使用。所有源文件来自本地 `E:/mengli-runs/`，复制过程严格只读，未改动任何原始目录。

## 内容清单（共 104 个文件，4.22 MiB）

| 子目录 | 文件数 | 大小 | 来源与内容 |
|---|---:|---:|---|
| [`c2_analysis/`](c2_analysis/) | 14 | 1,315.6 KiB | `E:/mengli-runs/addressing/c2_analysis/` 全量报告、脚本与结果：`REPORT.md`、`results.json`、`rows.csv`、`c2_analyze.py`、`make_tables.py`、`run_log.txt`、`attribution/{REPORT.md,attribution.py,results.json}`、`attribution/gate_calib/{gate_calib.py,results.json}`、`attribution/two_hop/{REPORT.md,two_hop.py,results.json}` |
| [`head_plastic_20261223/`](head_plastic_20261223/) | 24 | 2,474.7 KiB | `E:/mengli-runs/head_plastic_20261223/*.json` 全量原始结果（含 `address_cost.json`、`discover.json`、`hierarchy.json`、`timed.json`、`carry.json` 等）；对应脚本位于主仓 [`experiments/20261223-head-transfer/`](../../../experiments/20261223-head-transfer/) |
| [`mengli_n_snapshot/`](mengli_n_snapshot/) | 66 | 533.1 KiB | `E:/mengli-runs/mengli_n`（分支 `r007-fill`，`HEAD = be6c7f1`）的当前工作树源码快照（含未提交的 `fill.v2` 修改与 `probes/core_tau.py`），另附 `git_log_30.txt`、`git_status.txt` 与精确补丁 `fill_v2_wip.patch` |

## 排除项与边界说明

- **仅用于审阅快照**：活实验仓仍位于本地 `E:/mengli-runs/mengli_n`（该仓本身未配置远端）。
- **已排除**：`book/a2_book_v1.txt`（1.7 MiB 背景书正文）、`runs/`、`pytest_tmp/`、`__pycache__/`、所有二进制权重/数据库及任何 `sealed/` 内容。
- **在途改动提醒**：`mengli_n_snapshot/` 中 `mengli_n/address.py`、`mengli_n/body.py`、`probes/r007_life.py`、`tests/test_address.py` 已包含 Claude 额度耗尽前尚未提交、尚未跑全测的 `fill.v2`（`line_context=True`）修改；对照基线 `be6c7f1` 的完整差异见 [`mengli_n_snapshot/fill_v2_wip.patch`](mengli_n_snapshot/fill_v2_wip.patch)。
