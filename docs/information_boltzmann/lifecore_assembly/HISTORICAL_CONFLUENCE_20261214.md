# Lifecore 历史合流报告（Stage 1–3）

2026-12-14 · [总装入口](README.md) · [总装核心](CORE_COMPACT.md) · [唯一主账本 LC01–LC24](Lifecore-assembly-progress.csv) · [发布结果 JSON `69a6434f708d`](../../../results/published/lifecore_historical_confluence_20261214.json) · [复验脚本](../../../scripts/witness/lifecore_kernel/confluence_study.py)

以远端提交 [`58c33a7c`](https://github.com/ywy366607/information-boltzmann-v1/commit/58c33a7c8267e289ee7343b37cb749757780658f) 为冻结核对基线，在不新增身体、不新增 LC 编号、不另起 V22、不修改冻结历史 JSON 与 `price='1/256', reward=4, rent=1, WORK_UNITS_PER_CASH=8` 计价的前提下，将 V 线与 GOB 线历史经验证结构按 **理念 / 数学合同 / 已有计算 / 当前运行体接入 / 累计能力保持** 五层合流至唯一运行体 [UnifiedLifecoreBody](../../../scripts/witness/lifecore_kernel/unified_body.py)（分阶段提交：`Stage 1 8a744b2` → `Stage 2 96e0859` → `Stage 3`）。

---

## 一、五层历史继承与前提边界表

| 历史原型与原件 | 最高落实层次 | 迁移与约化内容 | 原数学成立前提、历史负结果与当前运行体差异 |
|---|---|---|---|
| **V21.7 / GOB-8 三路停算与块级经济界**<br>`paid_organization.py:economic_bounded` | 第 5 层（累计能力保持） | 从 `depth=0` 到 `depth=depth_limit` 严格按 `certified_exact`、`certified_economic`、`budget_exhausted` 三路停算；上界计入冠军自身尚未展开残差与真边际现金增量 $\lceil(w+\Delta w)/u\rceil-\lceil w/u\rceil$（当 $\Delta\mathrm{cash}=0$ 处于同一计费块内时不作经济停算） | **前提**：经济停算与忽略求解费的充分求解**不等价**（例：已可执行 `100`、未展开最多 `102` 但再算必多付 `5` 现金时停止选 `100` 正确）；精确停止才要求同条件等价。预算停算不证明未展开方向无价值 |
| **GOB-12 临时同核质量归并**<br>`compact_plan.py:aggregate` | 第 5 层（累计能力保持） | `_aggregate_same_kernel_choices` 与 `ver_by_proj` 仅归并共享同一不可变后继转移矩阵、奖励核与分支签名的候选 | **差异**：只按 `_reveal_post` 分组不足以保证外部作用一致，必须同时保护 `p_no`/`p_yes` 立即值、真实付费、支持域及后继菜单，作为局部作用域内无失真商（不跨未知分支合并） |
| **V21.9 稳定行动商与两作用域独立神谕**<br>`kernel.py` / `contract.py` | 第 5 层（累计能力保持） | 新增独立 `solve_two_scope_exact_oracle`（`joint_public_oracle.py`），在 `H∈{1,2,3}` 核验 V21.9 `contract.dp` exact Parity 与次可加/超可加边界 | **差异**：跨作用域独立上包络之和仅在无资源争夺与无共享解锁成本时安全；紧钱包共享约束导致严格次可加（`gap=-126`），共享方法减免导致严格超可加（`gap=+2`） |
| **GOB-8 驻留资源合同与在途依赖保护**<br>`paid_organization.py:observe_peak` | 第 5 层（累计能力保持） | `inflight_pinned_use_keys` 检索 SQLite `ticket (status='pending')`、`slot (op IS NULL)` 与未结 continuation 引用，在可支付前提下禁止提前释放被待结算票据依赖的组织，同时守住 `P0 + Stock(0, floor)` 绝对优先权；另记审计指标 `gob8_extended_inflight_resident_clocks` | **历史负结果继承**：不将 GOB-8 特定环境实验的 `capacity=10` 设为普遍硬上限，也不为每个组织强加固定 `thinking_tax`（共享固定菜单与组合子集求值使边际求解工作显著非可加：`test_stage2_nonadditive_shared_solver_cost_refutes_fixed_thinking_tax`） |
| **五类职责不相交成本 / 工作账本**<br>Stage 2 运行时会计 | 第 5 层（累计能力保持） | `compute_five_role_costs` 将 `future-*` lease 现金与 `compute_burn` metered work 无重叠划分为 `residency`、`invocation`、`judgment`、`recertification`、`regeneration` | 所有 `renewal*` 27 条流全部满足 $\sum_k \mathrm{cash}_k = \sum_{\text{future-*}} \text{lease}$，$\mathrm{residency}$ 恒 `work=0` |
| **V21.32 用途触发休眠续存租约**<br>`paid_organization.py` / `paid.py` | 第 5 层（累计能力保持） | `_interval_eval_compiled_structure` 对 `[p_min, p_max] × [h_min, h_max] × belief box` 执行仿射端点区间 Bellman 递推，严格区分 `dormant_exact_dominant`（$L_{\text{kept}} > \max_{S\neq\text{kept}}\max(0, U_S)$）与 `dormant_positive_acceptable` | **前提约束**：仅因 `surplus_lb > 0` 不能反推原保留集仍最优；仅当处于 `dormant_exact_dominant`、作用域未被当前触发、`struct_digest` 与 `h_min` 有效且无钱包竞争时允许 `verify_dormant_cert`（1 单位）跳过全重算 |
| **V21.9 Theorem D / V21.1 事前行动商分片**<br>`future_use.py` + `unified_body.py` | 第 5 层（累计能力保持） | 对 `verified_branches` 事前生成两类 `partition_cells`：**Regime A（`affine_halfspace`）** 用于后继与读数无关（如 `renewal_once`），以线性半空间守卫精确覆盖连续 $[-1,1]^m$；**Regime B（`monotone_box`）** 用于多读连续后继，以单调箱界 $[l,u]^m$ 保护区间包络并在箱界未命中时支付 `recertify_branch`（失败退回安全可行动作） | **关键对齐修正**：实测验证揭示在线分支立即回报使用未校准原始测量 `s_tup`（`future_use.py:3556` `cal_x[i] = val_i`），而 `_calibrated_scores_for_record` 仅写入 `st_ver` 用于后续访次；对齐后在线点评估与反事实求解零分歧 |

---

## 二、Lean 4 形式化与全量检验

[LifecoreFutureUse.lean](../../../lean/CGBAxioms/reviews/LifecoreFutureUse.lean) 在本轮合流中新增 **7 条无 `sorryAx` 证明**（全文件共 **48 条 `theorem`** 零 `sorryAx`；Stage 1 3 条 + Stage 2 2 条 + Stage 3 2 条），全部 **8 份** `lean/CGBAxioms/reviews/Lifecore*.lean` 均通过 `lake env lean -DwarningAsError=true`（`8/8 exit=0`）：

- Stage 1：`nonmyopic_visit_retention_dominates`、`ceil_marginal_cash_zero_vs_pos`、`visit_horizon_envelope_sound`。
- Stage 2：`affine_prob_interval_bellman_sound`（证明即便 $M < V$ 致 Bellman 步关于 $p$ 非单调递减，仿射极值仍在端点 $\{p_{\min}, p_{\max}\}$ 取得）、`subset_interval_dominance_exact`。
- Stage 3：`affine_halfspace_quotient_sound`、`monotone_box_quotient_sound`。
- 全量回归（`tests/test_lifecore_*.py` 与 `tests/test_v_gob_*.py`）：**`150 passed in 714.25s (0:11:54)`**（`ALL_PYTEST_RC=0`）。

---

## 三、七项强制正确性审计实测结果

数据源：[lifecore_historical_confluence_20261214.json](../../../results/published/lifecore_historical_confluence_20261214.json)（SHA-256 前 12 位 `69a6434f708d`）；全部 **31 份**既有 `results/published/lifecore_*.json` SHA-256 逐字节未改。

1. **审计 1（180 个冻结切口按 `stop_kind` 分层核对）**：总计 `180` 个切口：`certified_exact=145`（`145/145` 与关闭经济停算及展开稠密 DP `compress=False` 完全等价）、`certified_economic=13`（`13/13` 满足 $0 < U - L < \Delta\mathrm{cash}$ 且 $\Delta\mathrm{cash} \ge 1$）、`budget_exhausted=20`（`20/20` 保住可用 `plan_need <= wallet` 且残值 $\ge P_0$）、`pre_frontier_exhausted=2`（`quota=8`）。
2. **审计 2（`58c33a7c` 同切口求解对照）**：同一 `180` 切口下，当前充分求解工作量 `20,153` 与 `58c33a7c` `20,153` 保持同尺度基线等价（经济停算节费主要体现在配额边界切口）。
3. **审计 3（26 次非支撑读数分层 `19+7` 零偷窥审计）**：严格事前不偷看真实后验 `scores`，按 `lifecore_visit_marks_20261214.json` 分层统计：
   - **`same_terms=true` 组（19 例）**：事前 `partition_cells` 直接命中 **`12/19`**，盒界外付费局部再认证 **`7/19`**，假命中 `0`；5 项等价轴（`action_eq`、`cond_prog_eq`、`post_class_eq`、`value_eq`、`resource_duty_eq`）全部 **`19/19`** 通过。
   - **`same_terms=false` 组（7 例）**：事前分区 **`0/7` 假命中**，全部 **`7/7`** 识别为未覆盖并执行付费局部再认证，5 项等价轴全部 **`7/7`** 通过。
4. **审计 4（`w=476` 与 `w=490` 踏脚石因果复验）**：`w=476` 产后 43 拍保持 `divergent_clocks_after=0`；`w=490` 同 `reuse='renewal'` 切断 `future:renewal_method` 严格闭合 **Tier 1**（`intact` `meta='hit'` 生成 `body:16` `truncated_by_budget=False` vs `lesion` `compile` `truncated_by_budget=True`），41 拍续跑诚实保留 **Tier 2/3 为 `False`**。
5. **审计 5（GOB-12 同核合并等价性与单测）**：线上 `38/38` 切片 `allow_kernel_merge=True/False` 全字段及动作全等（线上 38 切片尾部未发生投影碰撞，真实 `9074 == 9074`；可控投影碰撞由单元测试 `test_stage1_gob12_kernel_merge_parity_and_work_reduction` 直接证实 `merged_ver_branches > 0` 且总工作严格下降）。
6. **审计 6（V21.32 休眠租约命中与唤醒统计）**：27 条真实流累计命中 `dormant_cert_hits=7`，真实唤醒 **113 次**（`belief_or_structure_changed=57`、`purpose_triggered=50`、`lease_expired=6`），`0` 次在不确定度或预算竞争下违规跳过，并通过 `test_stage2_v2132_dormant_dominant_skip_vs_ambiguity_and_competition_wake` 逐项验证。
7. **审计 7（独立两作用域精确神谕与 V21.9 DP 对齐）**：`audit_v219_dp_oracle` 与 `H ∈ {1,2,3}` 两作用域神谕全 `v219_diff == 0`、`exact_additive` `gap == 0`（`254`、`887/2`、`4685/8`），紧钱包严格次可加 `gap = -126`，共享方法严格超可加 `gap = +2`。

---

## 四、27 条 48 拍真实文件流对照表与诚实负结果

冻结契约：`price='1/256', reward=4, rent=1, WORK_UNITS_PER_CASH=8`，每条流 48 拍，开发标准（`35,135,235`，`grant=360`）、开发紧预算（`35,135,235`，`wallet=430, grant=190`）与留出切片紧预算（`335,435,535`，`wallet=430, grant=190`）× 3 策略（`never / renewal / renewal_once`）。全部 **27 条流**保住 `6/6` 原义务（合计 `18/18` per arm），`never` **9/9** 与 `58c33a7c` 逐字节全同，`late_refused_wallet=0`。

| 处境与模式（3 种子均值） | 平均得分（本轮 vs `58c33a7c`） | 得分变化 | 平均完成 / 总费 | 五类现金 `[驻留 / 调用 / 求证 / 再证 / 再生]`（总工作） | CPU (s) / Peak RSS (MiB) |
|---|---|---:|---:|---|---:|
| 开发标准 · `never` | `96.9818` vs `96.9818` | `+0.0000` | `34.33` / `10,330.00` | `0 / 0 / 0 / 0 / 0` (`0`) | `2.07` / `522.3` |
| 开发标准 · `renewal` | `94.4304` vs `94.2637` | **`+0.1667`** | `34.33` / `11,056.00` | `243 / 1296 / 1745 / 31 / 210` (`23,348`) | `24.28` / `522.4` |
| 开发标准 · `renewal_once` | `95.5701` vs `95.5792` | `-0.0091` | `34.33` / `10,742.67` | `253 / 1296 / 837 / 0 / 203` (`15,718`) | `7.00` / `522.4` |
| 开发紧预算 · `never` | `89.4883` vs `89.4883` | `+0.0000` | `31.33` / `9,176.33` | `0 / 0 / 0 / 0 / 0` (`0`) | `1.48` / `522.4` |
| 开发紧预算 · `renewal` | `84.9568` vs `83.6189` | **`+1.3379`** | `30.33` / `9,321.00` | `157 / 1300 / 1336 / 0 / 100` (`18,939`) | `9.08` / `522.4` |
| 开发紧预算 · `renewal_once` | `85.2529` vs `85.0277` | **`+0.2253`** | `30.33` / `9,254.33` | `153 / 1296 / 732 / 0 / 101` (`14,070`) | `3.96` / `522.4` |
| 留出紧预算 · `never` | `91.8099` vs `91.8099` | `+0.0000` | `32.00` / `9,264.67` | `0 / 0 / 0 / 0 / 0` (`0`) | `1.52` / `522.5` |
| 留出紧预算 · `renewal` | `86.3144` vs `85.2780` | **`+1.0365`** | `30.67` / `9,373.00` | `144 / 1296 / 1409 / 9 / 153` (`19,900`) | `10.60` / `522.5` |
| 留出紧预算 · `renewal_once` | `89.1338` vs `90.3525` | `-1.2187` | `31.33` / `9,287.67` | `112 / 1296 / 715 / 0 / 129` (`14,130`) | `3.35` / `522.5` |

> 代表流 Python 堆峰值（`tracemalloc`, `dev_tight seed=35`）：`never = 651.26 KiB`、`renewal_once = 1,464.46 KiB`、`renewal = 1,379.46 KiB`。

**诚实保留的负结果与开放边界**：
1. 在冻结参数 `price='1/256', reward=4, rent=1, clocks=48` 下，**`never` 在全部三组处境仍然保持总分第一**（`96.9818 > 95.5701 > 94.4304`、`89.4883 > 85.2529 > 84.9568`、`91.8099 > 89.1338 > 86.3144`）。原因如实可见：现役 48 拍任务下 `renewal` 的五类治理支出（尤其 `judgment` 求解工作量 `10k–13k` 对应约 `1,336–1,745` 现金及多读幸存驻留 `144–243`）仍高出其多读正编辑边际，且偶发预算止损影响下游完成数（开发/留出紧预算 `renewal` 相对 `58c33a7c` 分别净增 `+1.3379` 与 `+1.0365`，仍负于 `never`）。
2. `heldout_tight seed=435 renewal_once` 因上游三路停止切口差异触发一次保守停算使得分由 `103.578` 降至 `99.754`（`delta = -3.824`）；`w=490` 踏脚石 Tier 2/3 仍未闭合；`LC18–LC24` 验收层级保持原状不人工拔高。
