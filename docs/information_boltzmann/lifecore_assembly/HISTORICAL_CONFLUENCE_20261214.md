# Lifecore 历史合流报告（Stage 1–3 与合流收口）

2026-12-14 · [总装入口](README.md) · [总装核心](CORE_COMPACT.md) · [唯一主账本 LC01–LC24](Lifecore-assembly-progress.csv) · [发布结果 JSON `28cf92c7cb8f`](../../../results/published/lifecore_historical_confluence_20261214.json) · [复验脚本](../../../scripts/witness/lifecore_kernel/confluence_study.py)

以远端提交 [`58c33a7c`](https://github.com/ywy366607/information-boltzmann-v1/commit/58c33a7c8267e289ee7343b37cb749757780658f) 为冻结核对基线，在不新增身体、不新增 LC 编号、不另起 V22、不修改既有冻结历史 JSON 与 `price='1/256', reward=4, rent=1, WORK_UNITS_PER_CASH=8` 计价的前提下，将 V 线与 GOB 线历史经验证结构合流至唯一运行体 [UnifiedLifecoreBody](../../../scripts/witness/lifecore_kernel/unified_body.py)（分阶段提交：`Stage 1 8a744b2` → `Stage 2 96e0859` → `Stage 3 d3f1d791` → 本轮合流收口）。

本轮收口同步消解了 [future_use.py](../../../scripts/witness/lifecore_kernel/future_use.py) 内部重复求值链：以单一 `_post_reveal_step`、`build_post_reveal_terms`、`_compile_scope_structure`、`_build_exact_lattice_options` 与 `_eval_scope_lattice(..., mode='exact' | 'interval')` 共同服务 `scope_residual_value`、`_eval_compiled_structure`、`_interval_eval_compiled_structure` 与 `enumerate_public_renewal_dp`；补齐精确全局经济界（`method_ub_d0`、`w_min_d1`、`w_min(k)` 与预边界耗尽 `upper_bound_known=False`）、付费分区守卫 `verify_partition_guard`（无隐式 `meter=None` 正式路径）与仅用于只读审计的内存影子通道 `_shadow_audit_inputs`（严格计时隔离 `formal_cpu_s` 与 `shadow_audit_cpu_s`）。

---

## 一、诚实五层历史继承与前提边界表

> 分级严格按实证到达层次标注（不将全表统一拔高至第 5 层）：**L1 理念继承 / L2 数学合同 / L3 已有计算 / L4 当前运行体接入 / L5 累计能力保持**。

| 历史原型与原件 | 最高落实层次 | 迁移与约化内容 | 原数学成立前提、历史负结果与当前实盘边界 |
|---|---|---|---|
| **V21.7 / GOB-8 三路停算与块级经济界**<br>`paid_organization.py:economic_bounded` | **L4（当前运行体接入）** | 从 `depth=0` 到 `depth=depth_limit` 严格按 `certified_exact`、`certified_economic`、`budget_exhausted`（含 `pre_frontier_exhausted` `upper_bound_known=False`）停算；计入 `method_ub_d0`、`w_min_d1`/`w_min(k)` 与真实边际现金增量 $\lceil(w+\Delta w)/u\rceil-\lceil w/u\rceil$；`AUDIT 1` 对 10 次经济停算逐一执行独立无停算稠密 DP 核验通过 | **边界**：经济停算与免费充分求解**不等价**（例：已可执行 `100`、未展开最多 `102` 但再算需多付 `5` 现金时停算选 `100` 正确）。受全额计量后求解费开销约束，27 流全局得分尚低于 `never`（故停在 L4，未达 L5 正收益保持） |
| **GOB-12 临时同核质量归并**<br>`compact_plan.py:aggregate` | **L3–L4（机制接入 / 线上零碰撞等见证）** | `_aggregate_same_kernel_choices` 接入 `_post_reveal_step` 与 `ver_by_proj`，仅归并共享不可变转移核、奖励核、即时值、付费与合法后继菜单的候选 | **实测边界**：线上 `38/38` 切片 `real_path_equivalence_witness` 均未触发投影碰撞（`merged_branches=0`，`work=13,419 == 13,419`）；真碰撞减算由合成反例单测实证 |
| **V21.9 稳定行动商与两作用域独立神谕**<br>`kernel.py` / `contract.py` | **L3（已有计算 + 独立神谕 parity）** | 独立 `solve_two_scope_exact_oracle`（[joint_public_oracle.py](../../../scripts/witness/lifecore_kernel/joint_public_oracle.py)）在 `H∈{1,2,3}` 与 `audit_v219_dp_oracle` 20 项上与统一格点精确对齐 | **前提**：跨作用域上包络可加仅在无资源竞争与无共享解锁成本下成立；紧钱包导致严格次可加（`gap=-126`），共享方法导致严格超可加（`gap=+2`），多作用域运行体内部以显式 `cross_scope_additive_certified` 守卫 |
| **GOB-8 驻留资源合同与在途依赖保护**<br>`paid_organization.py:observe_peak` | **L4–L5（在途与义务硬守卫已保；全经济仍负）** | `inflight_pinned_use_keys` 检索待结 `ticket`/`slot` 与在途延续引用并守住 `P0 + floor`；`compute_five_role_costs` 无重叠划分 `residency / invocation / judgment / recertification / regeneration` | **历史负结果继承**：不将 GOB-8 局部 `capacity=10` 设作普遍硬限，也不强加固定 `thinking_tax`（`27/27` 流保住全部 `6/6` 原义务，`late_refused_wallet=0`） |
| **V21.32 用途触发休眠续存租约**<br>`paid_organization.py` / `paid.py` | **L4（当前运行体接入 · 全额计费）** | `_certify_dormant_lease` 复用统一区间求值器 `_eval_scope_lattice(..., mode='interval')` 并保留主求解 `>=24` 活跃工时；仅当 `dormant_exact_dominant`、无 `pinned_set_changed`、无 `cross_scope_coupling` 且无竞争时跳过重算 | **实测边界**：`27` 流全额计费后命中 `2` 次、真实唤醒 `105` 次（含 `cross_scope_coupling=6`）、`0` 误跳；严守局部主导条件 |
| **V21.9 Theorem D / V21.1 事前行动商分片**<br>`future_use.py` + `unified_body.py` | **L4（当前运行体接入 · 付费守卫 + 隔离审计）** | 对 `verified_branches` 事前构造 Regime A（`affine_halfspace`）与 Regime B（`monotone_box`，验证 `monotonicity_premises_verified`）；运行时支付 `verify_partition_guard`（`roles['recertification']`），未命中付费再认证，再认证预算耗尽则安全回退 | **审计隔离边界**：真实受限钱包再认证偶发耗尽（`2/5` 未命中切换 `safe_fallback_executed`），与 `10^7` 隔离影子精确复算清晰区分 |

---

## 二、Lean 4 形式化与全量回归检验

- **Lean 4 证明**：[LifecoreFutureUse.lean](../../../lean/CGBAxioms/reviews/LifecoreFutureUse.lean) 累计 **51 条无 `sorryAx` `theorem`**（本轮合流收口新增 3 条：`bellman_continuation_monotone_in_scores`、`regime_b_bellman_box_sound`、`global_economic_stop_min_cost_sound`，连同先前 Stage 1–3 共新增 10 条）。全部 **8 份** `lean/CGBAxioms/reviews/Lifecore*.lean` 均通过 `lake env lean -DwarningAsError=true`（`8/8 exit=0`，零 `sorry`/`sorryAx`）。
- **全量 Pytest 回归**：串行运行 `tests/test_lifecore_*.py` 与 `tests/test_v_gob_*.py`（含新增 4 项 `test_closure_stage*` 反例测试）：**`154 passed in 667.05s (0:11:07)`**（`exit=0`）。
- **冻结校验**：全部 **31 份**既有 `results/published/lifecore_*.json` SHA-256 逐字节一致（`identical=true`）。

---

## 三、七项强制正确性审计实测结果

数据源：[lifecore_historical_confluence_20261214.json](../../../results/published/lifecore_historical_confluence_20261214.json)（`240,810 B`，SHA-256 前 16 位 `28cf92c7cb8f6bbd`）。

1. **审计 1（180 个冻结切口分层与独立无停算核验）**：`certified_exact=127`（`127/127` 精确等价）；`certified_economic=10`（`10/10` 内部界满足且 **`10/10` 通过独立未停算稠密 DP `v_full` 与热启动 `v_warm` 核验**：`bounds_sound=True`、`dc_sound=True`、`econ_opt_ok=True`）；`budget_exhausted=41`（`41/41` 已保可用基金）；`pre_frontier_exhausted=2`（诚实标 `upper_bound_known=False`）。
2. **审计 2（`58c33a7c` 同切口求解工作量对照）**：同一 `180` 切口充分求解下，当前计量工作量 `31,244` vs `58c33a7c` `20,153`。差异来自诚实补齐持久态 `_compile_scope_structure`、`interval_*` 与 `verify_partition_guard` 全额计量（消除了早期隐含零计费分支）。
3. **审计 3（26 次非支撑读数分层 `19+7` 零偷窥审计 · 真实受限钱包 vs `10^7` 隔离影子）**：
   - **`same_terms=true` 组（19 例：`17` 已验证分区 + `2` `no_verify_branches`）**：事前命中 `12`，`guard_budget_exhausted=0`，未命中 `5` -> 真实受限钱包再认证成功 `3`、预算耗尽 `2` 并执行 `safe_fallback_executed=2`（`guard_checks=16`）。只读 `10^7` 影子 exact 对齐：`action_eq=15`、`cond_prog_eq=15`、`value_eq=15`、`resource_duty_eq=15`、`post_class_eq=17`（2 例差异准确对应真实受限钱包退回安全策略）。
   - **`same_terms=false` 组（7 例：`6` 已验证分区 + `1` `no_verify_branches`）**：`0/7` 假命中，未命中 `6` 全部真实钱包再认证成功（`6/6`），全 5 轴与 `10^7` 影子 **`6/6`** 一致。
4. **审计 4（`w=476` 与 `w=490` 踏脚石因果复验）**：`w=476` 产后 `43` 拍 `divergent_clocks_after=0`；`w=490` 同 `reuse='renewal'` 下，`intact`（`meta='hit'`, `formation_choice='now'`, `solve_fee=24`, `free_room=89`, `p0_reserve=273`, `truncated_by_budget=True`）与 `lesion`（`meta='compile'`, `formation_choice='later'`, `solve_fee=24`）均创建 `body:16`（`tier1_formation_eligibility_changed=False`，形成形态由 `now` 变为 `later`），`41` 拍续跑 `divergent_clocks_after=1`、`tier2_downstream_action_or_birth_changed=True`、`tier3_completed_delta=0`（`25 vs 25`）、`tier3_cost_delta=-2`、`tier3_edit_term_delta=+0.4843`、`tier3_followup_score_with_cut_cost=+0.4921`、`tier3_sustainable_net_gain_closed=None`。
5. **审计 5（GOB-12 同核合并等价性）**：`38/38` 切片 `real_path_equivalence_witness` 通过（`merged_branches=0`，`work_merged=13,419 == work_unmerged=13,419`；碰撞减算由合成单测独立证明）。
6. **审计 6（V21.32 休眠租约）**：27 流全额计费后命中 `dormant_cert_hits=2`、真实唤醒 **`105` 次**（`purpose_triggered=51`、`belief_or_structure_changed=47`、`cross_scope_coupling=6`、`lease_expired=1`），`0` 违规跳过。
7. **审计 7（独立两作用域精确神谕与 V21.9 DP 对齐）**：`audit_v219_dp_oracle` `20/20` 项 `max_fraction_diff='0'`；`H∈{1,2,3}` 两作用域 `gap=0`（`254`、`887/2`、`4685/8`，`v219_diff='0'`），紧钱包次可加 `gap=-126`，共享方法超可加 `gap=+2`。

---

## 四、27 条 48 拍真实文件流累计对比与诚实负结果

### 4.1 九流模式累计总表（vs 基线 `58c33a7c`）与 $\Delta V$ 精确分解

每模式合计 9 条流（开发标准 3 + 开发紧 3 + 留出紧 3，共 `54` 项原义务），正式运行路径与只读影子审计 CPU 分开计时；$\Delta V = 4\Delta N + \Delta\mathrm{Edit} - \Delta C / 256$ 全部分解误差为 `0.0`。

| 模式（9 流合计） | 总得分 | 较 `58c33a7c` $\Delta V$（`4ΔN + ΔEdit - ΔC/256`） | 完成 / 总费 | 五类现金 `[驻留/调用/求证/再证/再生]`（总工作） | 正式 CPU / 影子 CPU |
|---|---:|---:|---:|---|---:|
| **`never`** | **`834.8398`** | `+0.000000`（`0 / 0.0 / 0`） | `293` / `86,313` | `0 / 0 / 0 / 0 / 0` (`0`) | `14.06s` / `0.00s` |
| **`renewal`** | `790.5633` | **`+1.081730`**（`+1 / -0.582333 / +598`） | `285` / `89,774` | `644 / 3,888 / 5,799 / 21 / 423` (`72,477`) | `147.52s` / `1.11s` |
| **`renewal_once`** | `807.4486` | `-5.429688`（`-1 / +0.0 / +366`） | `288` / `88,474` | `579 / 3,888 / 2,982 / 12 / 419` (`49,348`) | `38.83s` / `0.42s` |

### 4.2 分处境三随机种子均值表（`dev_standard` / `dev_tight` / `heldout_tight`）

| 处境与模式（3 种子均值） | 平均得分（本轮 vs `58c33a7c`） | 得分变化 | 平均完成 / 总费 | 五类现金 `[驻留 / 调用 / 求证 / 再证 / 再生]`（总工作） | 正式 CPU / 影子 CPU / Max RSS |
|---|---|---:|---:|---|---:|
| 开发标准 · `never` | `96.9818` vs `96.9818` | `+0.0000` | `34.33` / `10,330.00` | `0 / 0 / 0 / 0 / 0` (`0`) | `1.62s` / `0.00s` / `527.9 MiB` |
| 开发标准 · `renewal` | `93.6627` vs `94.2637` | `-0.6010` | `34.33` / `11,209.67` | `269 / 1296 / 2222 / 11 / 190` (`26,851`) | `24.56s` / `0.13s` / `528.0 MiB` |
| 开发标准 · `renewal_once` | `95.1352` vs `95.5792` | `-0.4440` | `34.33` / `10,854.00` | `264 / 1296 / 1152 / 11 / 200` (`18,155`) | `5.54s` / `0.13s` / `528.0 MiB` |
| 开发紧预算 · `never` | `89.4883` vs `89.4883` | `+0.0000` | `31.33` / `9,176.33` | `0 / 0 / 0 / 0 / 0` (`0`) | `1.49s` / `0.00s` / `528.0 MiB` |
| 开发紧预算 · `renewal` | `83.3812` vs `83.6189` | `-0.2378` | `30.00` / `9,389.00` | `199 / 1296 / 1911 / 2 / 107` (`23,694`) | `12.92s` / `0.00s` / `528.0 MiB` |
| 开发紧预算 · `renewal_once` | `83.7907` vs `85.0277` | `-1.2370` | `30.00` / `9,287.33` | `157 / 1296 / 904 / 0 / 97` (`15,426`) | `3.78s` / `0.00s` / `528.0 MiB` |
| 留出紧预算 · `never` | `91.8099` vs `91.8099` | `+0.0000` | `32.00` / `9,264.67` | `0 / 0 / 0 / 0 / 0` (`0`) | `1.58s` / `0.00s` / `528.0 MiB` |
| 留出紧预算 · `renewal` | `86.4773` vs `85.2780` | **`+1.1993`** | `30.67` / `9,326.00` | `176 / 1296 / 1666 / 8 / 126` (`21,932`) | `11.69s` / `0.24s` / `528.0 MiB` |
| 留出紧预算 · `renewal_once` | `90.2236` vs `90.3525` | `-0.1289` | `31.67` / `9,350.00` | `158 / 1296 / 926 / 1 / 122` (`15,767`) | `3.62s` / `0.01s` / `528.0 MiB` |

> 代表流 Python 堆峰值（`tracemalloc`, `dev_tight seed=35`）：`never = 648.11 KiB`、`renewal_once = 1,588.26 KiB`、`renewal = 1,874.34 KiB`。全 27 流均守住 `6/6` 原义务（`never` `9/9` 与 `58c33a7c` 逐字节全同）。

**诚实保留的负结果与开放边界**：
1. 在冻结计价 `price='1/256', reward=4, rent=1, clocks=48` 下，**`never` 在全部三组处境与 9 流汇总中均保持总分第一**（`834.8398 > 807.4486 > 790.5633`；开发标准 `96.9818`、开发紧 `89.4883`、留出紧 `91.8099`）。全额补齐持续求证与分区守卫计量后，`renewal` 虽相对 `58c33a7c` 总分仍有净增（`+1.08173`，主要来自留出紧 `+1.1993` 含 `seed=435 +3.676`），但治理求解总工作量 `72,477`（`judgment` 现金 `5,799`）仍明显超过现役短流正编辑收益。
2. `renewal_once` 较 `58c33a7c` 总计下降 `-5.429688`（主要源于 `dev_tight seed=135` 完成数少 1 项使紧预算下全额计量/守卫成本暴露）；`w=490` 踏脚石仅在形成策略切出 `now vs later` 与下游 `divergent_clocks_after=1`（`Tier 2`）上见效，`Tier 3` 持续净收益未闭合；`LC18–LC24` 验收层级严格保持原状（`[3, 0, 8, 9, 4]`）。
