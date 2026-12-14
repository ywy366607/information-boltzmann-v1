# Lifecore Stage B & Stage C：联合公开后续、独立精确神谕与结构/价值证书拆分（2026-12-14）

- **起点基线**：Stage A 本地提交 `330e0702d2e5b83d5a6c747d63cf79ef02cafb6e`（基于远端 `44c14f595edda00437fccbde122f9f2bdd19ba31`）；未开启 V22，不新增 LC 编号，沿用唯一 `UnifiedLifecoreBody` 与既有 `price='1/256', reward=4, rent=1, WORK_UNITS_PER_CASH=8`。
- **本阶段主报告**：[`results/published/lifecore_continuation_stage_bc_20261214.json`](../../../results/published/lifecore_continuation_stage_bc_20261214.json)（SHA-256 前缀 `1b2c1d9f88f7`；内含 `10/10` 源码/语料/单测/Lean 指纹全一致；10 份历史已发布 JSON 逐字节未改动）。
- **核心改动文件**：
  - [`scripts/witness/lifecore_kernel/joint_public_oracle.py`](../../../scripts/witness/lifecore_kernel/joint_public_oracle.py)（新增：独立精确 `Fraction` 两阶段联合公开 Bellman 神谕及 V21.9 `contract.py` 图导出器）
  - [`scripts/witness/lifecore_kernel/future_use.py`](../../../scripts/witness/lifecore_kernel/future_use.py)（B2/B3/B5 联合求值、`_solve_joint_renewal_exact`、四类剪枝、`_compile_scope_structure` / `_eval_compiled_structure` 拓扑结构证书与 `spent_pre_action` 剩余时窗）
  - [`scripts/witness/lifecore_kernel/unified_body.py`](../../../scripts/witness/lifecore_kernel/unified_body.py)（`_select_renewal` 直接执行已签发的 `branch_policy`，落账 `prune_counts` 与 `branch_recertified`）
  - [`scripts/witness/lifecore_kernel/future_use_study.py`](../../../scripts/witness/lifecore_kernel/future_use_study.py)（新增 `--continuation-stage-bc`）
  - [`tests/test_lifecore_future_use.py`](../../../tests/test_lifecore_future_use.py)（新增 5 项 Stage B/C 验收单测，累计规范测试 **135 项全过**）
  - [`lean/CGBAxioms/reviews/LifecoreFutureUse.lean`](../../../lean/CGBAxioms/reviews/LifecoreFutureUse.lean)（新增 5 组 Stage B/C 定理，累计 **27 条**定理零 `sorry`，全 8 份 `Lifecore*.lean` `-DwarningAsError=true` `exit=0`）

---

## 1. Stage B：联合公开后续与独立精确神谕（B1–B5）

### 1.1 B1 / B4 独立精确神谕与 V21.9 `contract.py` 逐项零误差对账
`joint_public_oracle.py` 仅依赖原始公开契约（`public_programs`、`contact_fees`、`remaining`、`envelope`、精确 `Fraction`），**不共享** `future_use.py` 内部的 `solve_renewal_cut`、`scope_residual_value`、`_visit_step_outcomes` 或 `folded_wait_value`。每个公开时钟展开为两阶段公开决策树（Stage 1 选 `(kept_orgs, verify_target, keep_method)`，Stage 2 对每个可观测 `e_ver` 选 `(form_mode, p)`），并直接导出至上游归档的 V21.9 `contract.py` 做 `validate / dp / evaluate` 交叉检验。

在 `wallet = P.SAFE + 240, grant_next = 40, wide = 500`、同时携带 1 个未验证 recipe（`en_reader`）与 1 个 quotient（`zh_prose`）的两作用域状态上，`H ∈ {1, 2, 3} × revoke_after_use ∈ {False, True}` 全部 6 组实现精确 `Fraction(0)` 一致：

| Horizon `H` | `revoke_after_use` | `jo_abs` = `v219_abs` | `jo_rel` = `fu_rel` | `diff_v219` / `diff_fu` | `jo_states` / `v219_states` |
|---:|---|---:|---:|---:|---:|
| 1 | `False` | `10781/2` | `4988` | `0` / `0` | `2` / `10` |
| 1 | `True` | `10781/2` | `4988` | `0` / `0` | `2` / `10` |
| 2 | `False` | `27709/4` | `12407/2` | `0` / `0` | `306` / `838` |
| 2 | `True` | `49793/8` | `44003/8` | `0` / `0` | `216` / `546` |
| 3 | `False` | `29899/4` | `53373/8` | `0` / `0` | `2158` / `5768` |
| 3 | `True` | `104217/16` | `91367/16` | `0` / `0` | `1088` / `2796` |

### 1.2 B2 消除“先贪心选 `p_br` 再算未来”并打通运行期 `branch_policy`
- **改动**：`solve_renewal_cut` 不再先用 `max(avail_p, key=lambda p: p.value(kn_br))` 淘汰动作，而是对每个合法候选 `p_cand ∈ avail_p` 共同计算 `q_c = imm_c + fut_c`，签发 `branch_policy`（确定性 `chosen_idx` 或验证后分枝表 `by_scores` + 离线回退 `future_bonus_by_idx`），`_select_renewal` 直接执行已签发分支。
- **反例与活体实证（`test_stageBC_b2_runtime_executes_joint_two_step_over_immediate_greedy`）**：
  - 在 `rows = [['zh_prose', 16, 51], ['en_reader', 16, 49]]`、`en_reader` 历史编辑均值 `+3`、`zh_prose` 均值 `0` 时：`H=1` 贪心选择 `['zh_prose', 8, False]` / `skip`（`41201/100`）；`H=2` 神谕、精确联合求解器、长视窗运行求解器与实机 `UnifiedLifecoreBody`（`reuse='renewal'` vs `reuse='never'`）均牺牲步 1 的 `51 vs 49` 即时微弱优势，执行 `['en_reader', 8, False]` / `later`（`977607/1000`）以形成步 2 高价值组织，且 `reconcile_v6` 零误差通过。

### 1.3 B3 消除独立残值直接相加与 5 类非加性反例
- **改动**：
  1. `_joint_post_reveal_value` 将揭晓后的幸存组织与新生组织合入**单一联合后继状态** `kept_map ∪ {s_rev: newborn}`，彻底移除 `new_tail_val - new_replay_cost + surv_tail_val` 的双算相加；同步修正 `rfee` 票据字节计数与 `spent_pre_action` 剩余时长（不再将临时比较底线 `comparison` 误当已消耗现金扣除）。
  2. 跨作用域保留集合在可行作用域数 `≤ 3` 时枚举全部子集组合，并经 `_coupled_other_surplus` 按当前剩余现金重新估算各保留作用域的耦合有效视窗 `eff_h_other`。
  3. **显式适用边界**：短视窗（`H ≤ 3`）启用 `_solve_joint_renewal_exact` 并与独立神谕逐项零差；长视窗（`horizon = 16`）受实时 `ComputeMeter` 配额限制，采用拓扑编译结构 + 耦合剩余预算重估与小规模子集组合，**不将其包装为大规模全局精确枚举**。
- **5 类非加性反例实测结果（`test_stageBC_b3_five_nonadditivity_counterexamples`）**：
  1. **冗余**：同作用域两个等价 quotient（`en_reader` 与 `zh_prose`，`H=1`），`V(A)=126, V(B)=126, V(AB)=126 < 252`，联合求解仅留 1 个并释放冗余第 2 个。
  2. **互补**：① `H=2` 双组织保留 `V(A)=381, V(B)=381, V(AB)=507 > 381` 且 `507 ≠ 762`（同保 2 个）；② 双源阈值程序 `p_syn` 上 `net(A)=-1, net(B)=-1, net(AB)=3/2 > 0`（严格超可加）。
  3. **资源竞争**：共享稀缺钱包 `wallet = min_need + P.EDIT + 1 = 18` 仅能支撑 1 个外部作用域租金；两作用域各自独立为正，联合求解仅保留高收益的 `en_reader`（`plan_need = 17 ≤ 18`）。
  4. **跨作用域成本协同**：`wallet = 209` 且缺 `method` 需多付 `15` 求解费时，保留 `method`（付 `1` 租金，`keep_method = True`）解锁 `207`-need 履约动作（`v_abs = 803/2`）。
  5. **新生与幸存替换冲突**：已有 `score = 1/2` 的 `en_reader` 幸存组织遇高收益新生候选，联合后继在单一替换状态上求值，`jo_rel = fu_rel = 477`（`diff = 0`）。

### 1.4 B5 四类显式剪枝与预算中途耗尽保底
`solve_renewal_cut` 在搜索前先以 `P0` 初始化 `best_plan`，显式区分并统计 4 类剪枝计数：`infeasible`（不可行）、`dominated`（已被共同支配，如非正 quotient）、`upper_bound`（有证上界不超当前最佳或候选落后于当前已得解）、`budget_unexplored`（因 `ComputeMeter` 中途触发 `BudgetExhausted` 未继续探索）。`test_stageBC_b5_four_way_pruning_and_partial_meter_preserves_best` 验证四类计数分别命中且中途耗尽时返回已认证的 `best_plan ≥ P0`（`plan_need ≤ wallet`、`truncated_by_budget = True`）。

---

## 2. Stage C：结构证书与价值证书拆分及五轴零失真审计（C1–C3）

- **结构 / 价值拆分**：
  - `structure_digest` 仅绑定真正跨拍不变的离散拓扑结构：`m_full`、`emp_sig`、`sup_sig`、目标支撑 `[[src, span]]`、活跃交付上限 `active_caps`、菜单动作/需求骨架 `menu_skeleton` 与钱包可行性掩码 `feas0_mask / ver_feas_masks`（不含随揭示逐拍漂移的后验需求权重 `pred_rows`、`pred_wide`、`p_match` 或 `eff_h`）。
  - `value_digest` 在 `structure_digest` 之上完整绑定 `pred_rows`、`pred_wide`、`menu_sig_v`、`p_match_sc`、`eff_h_sc`、`max_visits`。
  - `_compile_scope_structure` 将子集/验证/揭晓状态转移图编译为 JSON 整数转移表；当 `structure_digest` 命中而后验或视窗变化时，`_eval_compiled_structure` 在缓存拓扑上按当前 `(pred_rows, pred_visit_menu, pred_wide, p_match_sc, eff_h_sc)` **精确重算当前 Bellman 价值**（与冷 `scope_residual_value` 差值为精确 `Fraction(0)`）。
- **三随机种子五轴审计结果（种子 `35, 135, 235`，标准 + 紧预算 `renewal` 共 `284` 次调用）**：

| 指标 | 实测值 | 说明 |
|---|---:|---|
| 证书总命中（`cert_hits`） | **32** | 全部 `32` 次为 `compiled_structure` 命中（`exact_value_hits = 0`；单测另已覆盖 `exact_value` 命中） |
| 价值改变（`value_changed` / `unlim`） | **0 / 0** | 精确有理数 `Fraction` 零误差 |
| 组织集改变（`org_set_changed` / `unlim`） | **0 / 0** | 保留/释放集合逐源一致 |
| 行动/形成/验证改变（`action_changed` / `unlim`） | **0 / 0** | `(action, form_choice, verify_sources)` 一致 |
| 资源需求改变（`need_changed` / `unlim`） | **0 / 0** | `plan_need` 逐单位一致 |
| 完整后继策略改变（`cont_changed` / `unlim`） | **0 / 0** | `branch_policy` 逐字段一致 |

*(注：32 次命中中恰有 `1` 次在运行期因 `budget_clocks < horizon` 标为 `trunc_hits = 1`；在等配额 `ComputeMeter(100000)` 与非截断运行期双口径下，五轴失真均为 `0`。)*

---

## 3. Lean 形式化与全量回归

- **`LifecoreFutureUse.lean`** 新增 5 组 Stage B/C 定理（累计 **27 条**，零 `sorry`，全 8 份 `reviews/Lifecore*.lean` `-DwarningAsError=true` `exit=0`）：
  1. `greedy_immediate_suboptimal` / `greedy_immediate_suboptimal_witness`（映射 B2 `solve_renewal_cut` 与 `10+0 < 8+5` 反例）；
  2. `joint_bellman_decoupled_additive`（映射 B3 无耦合乘积空间的可加性成立条件）；
  3. `joint_bellman_coupled_nonadditive`（映射 B3 冗余/稀缺钱包次可加与阈值协同超可加反例）；
  4. `argmax_invariant_not_value_invariant`（映射 C1 / Astra 问题 #3 局部 argmax 不变而价值变化导致跨作用域竞争翻转）；
  5. `structure_cert_exact_reeval`（映射 C1–C3 `_compile_scope_structure` / `_eval_compiled_structure` 拓扑不变时跨后验精确重估零差）。
- **规范测试**：8 份 `tests/test_lifecore_*.py` + 全部 `tests/test_v_gob_*.py` 合计 **135 passed**（`0` 失败）。

---

## 4. 三臂配对复验与诚实开放边界（对比 `44c14f59` 与 Stage A）

非续存基线 `never` 与 `cover` 在紧预算（`35, 135, 235`）`6/6` 与 `44c14f59` 逐字段完全一致；全部 27 条 Stage B/C 续存流均满足 `late_refused_wallet = 0`、`p1_rejected_after_fee = 0`、`original_duties = 6/6`（每切片 `18/18`）。

| 切片与模式 | `44c14f59` 完成 / 分数 / 费用 | Stage A 完成 / 分数 / 费用 | Stage B/C 完成 / 分数 / 费用 | Stage B/C 租金 / `bstop` / 增益 |
|---|---:|---:|---:|---:|
| 开发紧 `renewal` | 85 / 230.53 / 28,118 | 92 / 258.46 / 28,042 | **88 / 242.68 / 28,019** | 95 / 4 / `+0.1266` |
| 开发紧 `renewal_once` | 88 / 242.92 / 27,917 | 90 / 251.41 / 28,009 | **92 / 258.14 / 28,125** | 47 / 2 / `0.0000` |
| 开发紧 `renewal_direct` | 85 / 230.83 / 27,927 | 91 / 254.03 / 28,079 | **88 / 242.48 / 28,069** | 95 / 4 / `+0.1266` |
| 留出紧 `renewal` | 90 / 250.55 / 28,063 | 93 / 263.30 / 28,075 | **91 / 254.60 / 28,043** | 83 / 0 / `+0.1464` |
| 留出紧 `renewal_once` | 91 / 255.09 / 27,897 | 94 / 266.72 / 28,019 | **92 / 259.05 / 27,942** | 63 / 1 / `+0.1957` |
| 留出紧 `renewal_direct` | 87 / 239.20 / 27,866 | 93 / 262.65 / 28,070 | **90 / 250.40 / 28,096** | 82 / 0 / `+0.1464` |
| 开发标准 `renewal` | 103 / 285.92 / 32,536 | 103 / 285.79 / 32,569 | **103 / 282.02 / 33,501** | 113 / 0 / `+0.8853` |
| 开发标准 `renewal_once` | 103 / 287.27 / 32,226 | 103 / 287.19 / 32,246 | **103 / 284.44 / 32,887** | 112 / 0 / `+0.9008` |
| 开发标准 `renewal_direct` | 102 / 281.24 / 32,709 | 103 / 284.87 / 32,769 | **103 / 281.50 / 33,634** | 106 / 0 / `+0.8853` |

**诚实记录的负结果与机制解释**：
1. 消除 `new_tail_val + surv_tail_val` 双算与贪心 `p_br` 后，开发/留出紧预算 `renewal` 均显著优于 `44c14f59`（`88/242.68 > 85/230.53`、`91/254.60 > 90/250.55`），但较 Stage A 的虚高双算略回落；同时全切片仍存在 `renewal < renewal_once < never`。
2. 标准档下 `renewal` 组织租费由 `128` 进一步降至 `113`，但总费由 `32,536` 增至 `33,501`（`+965`，约 `+6.7` 现金/拍），直接反映了全行动联合评估（B2）与结构重估（C2/C3）引入的真实计量算力成本。这一负结果为 **Stage D（四层玄关分解）** 与 **Stage E（钱包 476 踏脚石后用追踪）** 提供了干净的正确性起点。
