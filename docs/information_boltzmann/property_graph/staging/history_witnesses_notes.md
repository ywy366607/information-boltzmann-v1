# G24 历史继承入库草稿说明（Stage 3 Synthesis）

- **日期**：2026-12-22
- **产物**：[history_witnesses.yaml](file:///D:/information-boltzmann-v1/docs/information_boltzmann/property_graph/staging/history_witnesses.yaml)（暂存，**100% 关系为 `status: candidate`**，未经 Claude 审阅不得并入正式库）
- **来源**：
  - `g24-gob-lc-miner`（`#238`，GOB 27 + Lifecore 16 = **43** 见证、**26** 候选关系、**4** `new_properties`、**5** `excluded_plans`）
  - `g24-v-oldbody-miner`（`#237`，V-series 21 + OldBodies 21 = **42** 见证、**25** 候选关系、**4** `new_properties`、**3** `excluded_plans`）
- **去重与合并**：
  - 见证：0 重复，保留 **85** 条唯一见证（`W.hist.*`）；在 `W.hist.v21_28_supply_cap_refill` 的 `notes` 中交叉引用 `W.hist.gob_production_lemma_cut` 涉及的 V21.28 cap 22 refresh-reader 核对。
  - 关系：发现 **1 对**完全同签名的跨矿工重复关系（`not_implies: [P.reuse_total_cheaper] -> P.saving_carries_forward` under `P.w_supply_saturates_capacity`），已将 `R.hist.cap_erases_saving` 并入最早来源 `R.hist.v21_28_supply_cap_erases_saving`（汇集 3 个见证：`W.hist.v21_28_supply_cap_refill`、`W.hist.gob_binding_return_cap`、`W.hist.lc18_resource_gate_alt101`）。合并后共 **50** 条唯一候选关系（`R.hist.*`），零伪造 `kappa`/`interaction`。
  - 新性质：0 重复，保留 **8** 条候选 `P.hist.*` 性质。
- **边界与安全**：严格只读矿工输出与原文，仅新建 `staging/history_witnesses.yaml` 与本文件；未修改 `properties.yaml`、`relations.yaml`、`witnesses.yaml`、`check.py`；未执行 `git commit`；未接触任何受保护存档或封存路径；纯 CPU 校验。

---

## 1. 总体统计

### 1.1 见证（共 85 条：正例 33，反例/负例 52）

| 维度 | 分类与计数 |
|---|---|
| 正负分布 | 正例 `negative: false` **33**（38.8%），负例/反例 `negative: true` **52**（61.2%） |
| 按 `kind` | `intervention`: **34**，`experiment`: **32**，`counterexample`: **17**，`construction`: **2** |
| 按 `grade` | `controlled`: **45**，`intervention`: **35**，`construction`: **5** |
| 按来源线 | **GOB**: 27（正 19 / 负 8）；**Lifecore**: 16（正 6 / 负 10）；**V**: 21（正 7 / 负 14）；**OldBodies**: 21（正 1 / 负 20） |
| 含 `overturned_by` | `W.hist.gob_priced_reopening_463`（→ `W.hist.gob_receipt_path_463`）；`W.hist.day_one_retraction_default`（→ `DAY_ONE_TWO_BODY_SPEC_20261219.md#L132`） |

> 观察：历史档案呈鲜明的“构建/正向探索集中在 GOB（19/27），故障与负证集中在旧体（20/21）与 V 系列（14/21）”。

### 1.2 候选关系（共 50 条，全部 `status: candidate`）

| 图（`check.py` `GRAPH`） | 总计 | 按类型明细 |
|---|---|---|
| 逻辑图（`logic`） | **22** | `not_implies`: 22 |
| 构造图（`construction`） | **4** | `constructs`: 1，`generates`: 3 |
| 动力学图（`dynamics`） | **0** | （无历史见证直接确立的 `feedback` 边） |
| 经济图（`economy`） | **24** | `catalysis`: 14，`inhibition`: 7，`substitute`: 1，`tension`: 2 |
| **合计** | **50** | 无 `kappa` / `interaction`（原文未以 `check.py` 口径报告，禁止捏造） |

### 1.3 提议的新性质（`new_properties`，共 8 条）

| ID | 名称 | 来源线 |
|---|---|---|
| `P.hist.nonlocal_guard_dependency` | 联合反证支撑的最小条件守卫 | GOB |
| `P.hist.domain_splitting_counterexample` | 未命中叶但参与分域的反证保留 | Lifecore |
| `P.hist.multistep_evidence_chain_value` | 多步证据链价值反求 | GOB |
| `P.hist.direct_scan_dominance_guard` | 直算支配界（编译准入下界） | Lifecore |
| `P.hist.shared_slot_residual_aliasing` | 共享槽位复用残留串扰 | OldBodies (G8) |
| `P.hist.orphan_parent_reference` | 孤儿父引用（引已撤回或已淘汰父项） | OldBodies (G8) |
| `P.hist.version_peeking_read` | 跨版本越界偷看读取 | OldBodies (G8) |
| `P.hist.post_eval_rebinding` | 评估后执行边界重绑定 | OldBodies (Gen 3) |

---

## 2. 复用阶数分布（R1 / R2 / R3 / R4 / unclear / non-reuse）

| 阶数 | 总数 | 正 / 负 | 见证 ID 清单 |
|---|---|---|---|
| **R1**（执行复用） | **11** | 8 / 3 | **正**：`W.hist.gob_residual_strict_replay`、`W.hist.gob_living_domains_reuse`、`W.hist.gob_local_audit_direct`、`W.hist.gob_placement_cut`、`W.hist.gob_membrane_growth`、`W.hist.lc_gen_confluence_d1`、`W.hist.lc_contract_body53_5arm`、`W.hist.lc14_metagen_dominance`<br>**负**：`W.hist.gob_production_lemma_cut`、`W.hist.lc18_local_continuation_neg`、`W.hist.v19_9_proxy_vs_wall` |
| **R2**（同族/跨例迁移与条件复用） | **12** | 6 / 6 | **正**：`W.hist.gob_condition_discovery_joint`、`W.hist.gob_purpose_formula_cut`、`W.hist.lc18_multigen_economy`、`W.hist.lc18_resource_gate_alt101`、`W.hist.v18_10_shared_vs_split`、`W.hist.oldbody_s22_newton_skip_benchmark`<br>**负**：`W.hist.lc18_multigen_seq_negative`、`W.hist.lc18_criticality_monotonic`、`W.hist.lc18_timing_only_negative`、`W.hist.lc_contract_ci49748698675`、`W.hist.v21_28_supply_cap_refill`、`W.hist.b_coord_p06_unseen_failure` |
| **R3**（组合生成） | **9** | 6 / 3 | **正**：`W.hist.gob_residual_cross_compose`、`W.hist.gob_makers_regen_cut`、`W.hist.gob_discovered_makers`、`W.hist.v19_7_autocat_recovery`、`W.hist.v21_8_scarce_tool_certs`、`W.hist.v21_27_single_catalyst_recovery`<br>**负**：`W.hist.stage2_language_use_122`、`W.hist.v21_25_shared_decode_slower`、`W.hist.s1_two_layer_cost_2_17x` |
| **R4**（生成能力迁移） | **0** | **0 / 0** | **（空：零条已核实历史 R4 见证！）** |
| **unclear**（阶数不明/边界负例） | **15** | 3 / 12 | **正**：`W.hist.gob_residual_read_cut`、`W.hist.gob_autonomy_reroute`、`W.hist.lc_marginal_106_4arm`<br>**负**：`W.hist.gob_condition_discovery_weak_fail`、`W.hist.gob_variable_receipt_path`、`W.hist.gob_binding_return_cap`、`W.hist.gob_credit_reader_unread`、`W.hist.gob_confluence_negative`、`W.hist.lc_cont_review_304_cuts`、`W.hist.lc_contract_body50_harmful`、`W.hist.lc21_lease32_boundary`、`W.hist.day_one_retraction_default`、`W.hist.v20_6_postuse_scarce_negative`、`W.hist.v21_10_dynamic_spectrum_loses`、`W.hist.v21_24_learning_loses_to_fixed` |
| **non-reuse**（非复用/基础机制/故障诊断） | **38** | 10 / 28 | **正**：`W.hist.gob_condition_inquiry_bifurcation`、`W.hist.gob_reopening_depletion`、`W.hist.gob_evidence_reopening`、`W.hist.gob_receipt_path_463`、`W.hist.gob_niche_switch`、`W.hist.gob_edit_use_cut`、`W.hist.gob_common_objects_probe`、`W.hist.v18_11_drift_vs_rewire`、`W.hist.v19_8_active_vs_fixed_probes`、`W.hist.v19_11_shared_budget_drift`<br>**负**：`W.hist.gob_priced_reopening_463`、`W.hist.gob_receipt_menu_lookahead`、`W.hist.v18_7_nll_vs_query_regret`、`W.hist.v18_8_reply_target_flip`、`W.hist.v18_12_1step_vs_cond_tv`、`W.hist.v19_6_joint_xor_vs_marginal`、`W.hist.v20_9_6step_rare_gain`、`W.hist.v21_2_sync_not_recover_past`、`W.hist.v21_9_tv_breaks_sure_safety`、`W.hist.v21_20_linear_rank_lower_bound`、`W.hist.g7_plan_expand_zero`、`W.hist.g8_comp_slot_residual`、`W.hist.g8_orphan_child_relations`、`W.hist.g8_version_peeking_reads`、`W.hist.g8_restore_nondeterminism`、`W.hist.g14_coupling_scc_breaks`、`W.hist.oldbody_1192_global_interference`、`W.hist.oldbody_16025_law_revocation`、`W.hist.gen3_receipt_g_sign_flip`、`W.hist.gen3_dispatch_mismatch_29_38`、`W.hist.gen3_online_preview_heldout_worse`、`W.hist.oldbody_x_y_x_utility_retention`、`W.hist.oldbody_feedback_delta_cost`、`W.hist.oldbody_model_route_mse_vs_disc`、`W.hist.oldbody_kanli_horizon_and_entropy`、`W.hist.oldbody_opt_adam_beta2_and_wiener`、`W.hist.oldbody_fast_table_spike_and_residual`、`W.hist.s1_three_arm_zero_action_diff` |

### R4 缺失的核心诊断

历史档案在 R1（11 条，8 正）、R2（12 条，6 正）、R3（9 条，6 正）均已有实证支撑与失败边界，但 **R4（生成能力迁移 / `P.reuse_generative_transfer`）为 0/0**：
- 没有任何历史实验在配对多族、多随机种子、计入完整物理成本与截尾的条件下，证实“已学方法/生成程序本身降低了学习**全新族生成机制**的成本”（即负 `log C_k` 斜率且可被正向切断）。
- 已知最接近的候选均停在 R3（组合生成已有构件）或被反例击穿（`stage2_language_use_122` 递归开销爆炸、`s1_two_layer_cost_2_17x` 两层比冷算慢 2.17×、`b_coord_p06_unseen_failure` 类外族泛化出错、`v21_25_shared_decode_slower` 实测更慢）。
- **一代旧体 `16351` 历史 R1–R4 冻结在 `0/4`**。

---

## 3. 性质覆盖度诊断（对照 `properties.yaml` 共 261 个正式性质）

本次 50 条候选关系共引用 **68 / 261** 个正式性质（**193** 个正式性质在 G24 历史关系中零覆盖）：
- **仅有正向见证关系（22 个）**
- **同时存在正向与负向见证关系（14 个）**
- **仅有负向/反例见证关系（32 个）**

### 3.1 具有正向见证的关键正式性质

- **复用与构造核心（R1/R3 正证）**：`P.reuse_execution`（3 正 / 0 负）、`P.compositional_reuse`（3 正 / 1 负）、`P.reuse_compositional`（1 正 / 1 负）、`P.recipe_retention`（3 正 / 0 负）、`P.addressable_parts`（1 正 / 0 负）、`P.regenerable`（1 正 / 0 负）、`P.path_compensation`（1 正 / 0 负）、`P.persists`（1 正 / 0 负）。
- **成本与可达性**：`P.reachability_expansion`（5 正 / 2 负）、`P.reuse_total_cheaper`（3 正 / 5 负）、`P.reuse_cost_reduction`（2 正 / 1 负）、`P.overhead_below_avoided_work`（1 正 / 0 负）、`P.stepping_stone_investment`（1 正 / 0 负）、`P.tool_use`（1 正 / 0 负）。
- **主动探询与环境耦合**：`P.active_targeted_probing`（1 正 / 0 负）、`P.calibrated_uncertainty`（1 正 / 0 负）、`P.bounded_exploration_reopening`（2 正 / 1 负）、`P.niche_construction`（1 正 / 0 负）、`P.worlds_distinguished`（1 正 / 0 负）。
- **世界前提（仅正证）**：`P.w_compositional_world`（3）、`P.world_nonstationarity`（2）、`P.world_persistent_causal_continuity`（1）、`P.world_savings_not_capped`（1）、`P.world_budget_scarcity`（1）、`P.world_delayed_interleaved_receipts`（1）、`P.world_adaptive_withdrawable_support`（1）、`P.world_action_contingent_response`（1）。

### 3.2 仅有负向 / 反例见证的关键正式性质（32 个）

高频踩雷区（多为旧体与早期实验揭示的“充分性断裂”）：
- **认识未进入行动 / 组织无消费者**：`P.causal_efficacy_of_knowledge`（0 正 / 2 负）、`P.paid_organization_with_consumer`（0 正 / 1 负）、`P.self_record_addressable`（0 正 / 1 负）。
- **迟到学习与局部性**：`P.delayed_credit`（0 正 / 1 负）、`P.late_credit_exact`（0 正 / 1 负）、`P.update_locality`（0 正 / 1 负）、`P.retrospective_recompute`（0 正 / 1 负）、`P.realizations_agree`（0 正 / 2 负）。
- **界膜、版本与派发**：`P.information_boundary`（0 正 / 1 负）、`P.dispatch_binding`（0 正 / 1 负）、`P.commitment_fulfillment`（0 正 / 2 负）、`P.commitment_persistence`（0 正 / 1 负）。
- **预测不保证辨识 / 生存**：`P.obs_fit`（0 正 / 3 负）、`P.interventional_discrimination`（0 正 / 1 负）、`P.can_persist`（0 正 / 1 负）、`P.bisimilar`（0 正 / 1 负）、`P.retains_history`（0 正 / 1 负）。
- **学会如何学习与净收益**：`P.autocatalytic_slope`（0 正 / 1 负）、`P.learning_method_revision`（0 正 / 1 负）、`P.realized_net_gain`（0 正 / 3 负）、`P.execution_condensation`（0 正 / 1 负）、`P.counterfactual_rollout`（0 正 / 1 负）、`P.multi_timescale_plasticity`（0 正 / 1 负）。
- **容量与预算张力**：`P.budget_closure`（0 正 / 1 负）、`P.state_capacity_covers_histories`（0 正 / 1 负）、`P.w_binding_budget`（0 正 / 1 负）、`P.world_timely_productive_opportunity`（0 正 / 1 负）。
- **其他**：`P.local_patch_exact`、`P.readout_sufficient`、`P.retains_intermediate_results`、`P.same_next_observation`、`P.true_to_world`（各 0 正 / 1 负）。

### 3.3 重点关注性质的“零证或仅负证”缺口

| 性质 ID | 名称 | G24 历史证据（正 / 负关系数） | 备注 |
|---|---|---|---|
| `P.autocatalytic_slope` | 自催化指数为负且可切断 | **0 / 1**（仅负） | `R.hist.timing_alone_not_birth`：时机本身不产生新出生与自催化 |
| `P.reuse_generative_transfer` | 生成能力迁移（R4） | **0 / 0**（零证） | 对应 R4 空白 |
| `P.delayed_credit` | 迟到学习 | **0 / 1**（仅负） | `R.hist.no_reader_wastes_cmp`（缺乏消费读取者时算完白费） |
| `P.regeneration_priced_release` | 按重建代价释放 | **0 / 0**（零证） | 尚无独立历史关系直接绑定该节点 |
| `P.sub_power_law_risk` | 固定任务破幂律 | **0 / 0**（零证） | 仅见于 Lean 理论线，无历史实验见证 |
| `P.positive_transfer` | 正迁移 | **0 / 0**（零证） | 未在历史关系中显式落点 |
| `P.release_profitable` / `P.safe_to_forget` | 释放划算 / 遗忘安全 | **0 / 0** / **0 / 0** | 尚无直接历史见证关系 |
| `P.later_use_settlement` | 按独立后用裁决组织 | **0 / 0**（零证） | 虽有 V20.6/LC 讨论，但未形成独立候选边 |
| `P.typed_addressable_self_edit` | 自我修改可寻址且类型正确 | **0 / 0**（零证） | 仅理论/构造线覆盖 |
| `P.self_edit_outcome_readable` / `P.fold_respects_self_edit` | 自身修改后果可读 / 折叠保持 | **0 / 0** / **0 / 0** | 仅 Lean 审阅线覆盖 |
| `P.do_fit` / `P.cf_fit` | 干预/反事实预测达标 | **0 / 0** / **0 / 0** | 历史文档未以正式考卷口径验证 |
| `P.path_compensation` | 路径补偿 | **1 / 0**（已现单证） | `R.hist.reroute_path_compensation`（`W.hist.gob_autonomy_reroute`，单个情景 `rich/27200 t=2` 绕行，需多世界复验） |

> 注：`R.hist.v21_28_supply_cap_erases_saving` 同时包含 1 条正例见证（`W.hist.lc18_resource_gate_alt101`：余额未顶满时放行 alt:101）和 2 条负例见证（`W.hist.v21_28_supply_cap_refill`、`W.hist.gob_binding_return_cap`：补给顶满上限时抹平节余），因此在统计脚本的混合计数中，其关联的 `P.saving_carries_forward` 与 `P.w_supply_saturates_capacity` 显示为 1 正 / 1 负（其实正证来自“反例条件不触发”的对照分支）。

---

## 4. 排除的计划 / 猜想 / 未计入项（`excluded_plans`）

### 来自 V 与旧体矿工（`#237`，3 项）
1. `docs/information_boltzmann/CGB_STAGE3_SECOND_ORDER_AUTOCATALYTIC_LOOP_20261127.md` — 二阶自催化闭环工程设计文档，已于 2026-11-28 撤回归档，无执行实证结果，不计作见证。
2. `docs/information_boltzmann/CGB_OPTIMIZER_UPGRADE_GUIDE_20261126.md#L34` — 第 34 行 `0.01607`（第 693 步）转引自 `CGB_ADAM_CONTINUAL_PLASTICITY_20261125.md`，未作独立最早原件计入。
3. `docs/information_boltzmann/CGB_EVENT_CREDIT_TRANSITION_20261118.md#L70` — `2469→2473` 配对两臂均未发生自然合并（冷独立事件 0），仅验证正常路径相容，未触发修复分支。

### 来自 GOB 与 Lifecore 矿工（`#238`，5 项）
1. `LC18_19_21_WORLD_TRAINING_PROTOCOL_20261215.md#L68` — `CI49715200963` 6 臂投资与方法对照（排队中，无结果）。
2. `LC18_19_21_WORLD_TRAINING_PROTOCOL_20261215.md#L74` — `CI49715766246` 终态阴影收缩（排队中，无结果）。
3. `Lifecore-assembly-contract.md#L570,L594,L605,L615,L623,L633,L642,L651,L660` — 排队/未返回结果的 CI 快照。
4. `DAY_ONE_TWO_BODY_SPEC_20261219.md#L20-L106` — 统一身体替换计划与封存盲测（阻塞于语料/世界）。
5. `V_GOB_CONTINUATION/WHEN_TO_ACT/ORGANIZATION/USE_TIME_20261212.md` — 概念规格书，已被 12-12/12-13 实测运行替代。

---

## 5. 开放问题、限制与待 Claude 审阅事项

1. **V18–V21 原始 `.zip` 未解压**：`lean/纯粹数学模型/` 下的 V18–V21 原始归档包未解压，相应 V 系列见证的 `ref` 指向盘上最早的已提取索引/摘要文档（`逐组研究索引.md`、`Compact-V21.10.md`、`V21-GOB-合流对读.md`、`研究继承与合流账本.md`）。若将来升格为 `verified`，需解包核对原始 JSON/CSV。
2. **一代旧体 `16351` R1–R4 冻结为 `0/4`**：G7/G8/G14 等见证定位的是旧体结构缺陷（残留串扰、孤儿父引用、版本偷看、恢复漂移、SCC 大耦合），不构成正向复用见证。
3. **无动力学图（`dynamics`）候选边**：50 条关系中 `feedback` 为 0 条；跨时间闭环（如信用回传塑造后续探询）在历史记录里多被记作经济催化或逻辑反例，尚未形成经核实的 `feedback` 关系。
4. **经济图无 `kappa` / `interaction`**：14 条 `catalysis` 和 1 条 `substitute`（`R.hist.reroute_path_compensation`）均按“严禁捏造”原则省略了 `kappa` 与 `interaction`。后续若要升格 `verified`，须在同一成本账本、同一质量门槛下实测补齐。
5. **绝对路径引用与外部工作树**：部分见证指向 `D:/ib-codex-worktrees/...`、`D:/ib-project-temp/...` 或 `D:/mengli-oldhost-20261209/...`。这些文件当前在盘上可验证，但并非全都在主仓库 `git` 追踪内；并入正式库前建议确认持久归档策略。
6. **需 Claude 重点核对的边与性质**：
   - `R.hist.v21_28_supply_cap_erases_saving` 已合并了 `R.hist.cap_erases_saving`，但其见证列表中混有正例 `W.hist.lc18_resource_gate_alt101`（该见证验证的是“未顶满时放行”这一对照侧）；审阅时可决定是否将其拆出为独立正向边（前提 `world_savings_not_capped`）。
   - `R.hist.discovered_makers_table_fail` 与 `R.hist.b_coord_open_class_aliasing` 均引用 `P.w_unstructured_world`，请复核 V/GOB/B-coord 的世界结构是否严格符合 `P.w_unstructured_world` 定义（“完全无共享规律的查表世界”），或是否应另建“局部可复用但存在类外例外”的弱世界性质。
   - 8 条 `P.hist.*` 新性质中有 4 条出自旧体工程缺陷（G8/Gen3），审阅时可判断它们应作为载体无关的正式性质入库，还是归入实现约束/界膜不变量检查项。
   - `V` 与 `OldBodies` 中有 8 条未填 `reuse_order` 的见证在关键词扫描中被标记为涉及“成本/复用/预算”（`v18_8_reply_target_flip`、`v18_11_drift_vs_rewire`、`v19_11_shared_budget_drift`、`v21_2_sync_not_recover_past`、`g8_comp_slot_residual`、`g8_version_peeking_reads`、`g8_restore_nondeterminism`、`oldbody_feedback_delta_cost`）；经语义核对它们均非 R1–R4 意义下的知识/方法复用（属于探询归属、槽位残留、版本越界、恢复漂移或校准耗时），故维持 `non-reuse` 未填 `reuse_order`。
   - **关于 `git status`**：`README.md`、`check.py`、`properties.yaml`、`relations.yaml`、`witnesses.yaml` 等在 G24 装配前已处于工作区脏状态；G24 仅新增 `staging/history_witnesses.yaml` 与 `staging/history_witnesses_notes.md`，未触碰任何既有文件（并经 mtime 核对）。

---

## 6. 机械校验脚本原样输出（6/6 通过，0 错误）

执行命令：
```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'; $env:PYTHONDONTWRITEBYTECODE = '1'; D:/conda_envs/vox/python.exe -B C:/Users/85750/.gemini/antigravity/brain/144cc856-fab0-4ae8-9608-84b387b98693/scratch/verify_staging.py
```

输出（原样粘贴）：
```text
[CHECK 1] yaml.safe_load OK: keys=['witnesses', 'relations', 'new_properties'], witnesses=85, relations=50, new_properties=8
[CHECK 2] ref files exist: 85/85
[CHECK 3] verbatim quotes in exact #Lstart-Lend range: 85/85 (in file: 85/85)
[CHECK 4] relation property refs valid: 50/50 (formal=261, new=8)
[CHECK 5] relation schema/status=candidate/witnesses OK: 50/50; NEEDS[type] OK: 50/50
[CHECK 6] git status docs/information_boltzmann/property_graph/ (pre-existing repo changes untouched by G24):
  M docs/information_boltzmann/property_graph/README.md
   M docs/information_boltzmann/property_graph/check.py
   M docs/information_boltzmann/property_graph/properties.yaml
   M docs/information_boltzmann/property_graph/relations.yaml
   M docs/information_boltzmann/property_graph/witnesses.yaml
  ?? docs/information_boltzmann/property_graph/families.yaml
  ?? docs/information_boltzmann/property_graph/lean_axioms.py
  ?? docs/information_boltzmann/property_graph/staging/families_draft.yaml
  ?? docs/information_boltzmann/property_graph/staging/families_draft_notes.md
  ?? docs/information_boltzmann/property_graph/staging/history_witnesses.yaml
[CHECK 6b] mtime guard OK: all 4 formal files strictly older than staging/history_witnesses.yaml

VERDICT: 0 error(s), 0 warning(s)
```
