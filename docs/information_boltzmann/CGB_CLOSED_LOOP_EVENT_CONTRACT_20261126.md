# 梦漓闭环事件与可塑性修订统一合同（CGB-CPD v1 共同入口）

日期：2026-11-26。状态：v19a / v19b 共同冻结接口合同。

本文固定问题链（关切与证据）、四态延迟信用（后果与信用）、`CGB-CPD v1`（可塑性执行）与 `encoder_subspace_metric` + 归因组预算反馈（持存与再评价）之间的事件顺序、数据身份与双臂对照口径。

---

## 1. 单次事件统一时序

每个执行拍（外部世界交互或内部 `self_evolution`）与每个平静阅读片，严格按以下顺序流转：

1. **关切召回与选择**：`navigation_generative_cycle._question_choices()` 从 `unknown_bindings`、`retained_receipt`、`_active_concern` 与 8 维固定坐标 `progress_features`（含 `contradiction_pressure` 与 `consecutive_stagnant`）共同打分，通过 `binding_choice + question_progress_choice` 选择本拍关切 `unknown:ID`。
2. **上下文作用域表达**：`_utter()` 与 `_condition_mother_question()` 将选定问题注入 `model._question_context` 并严格限定在自听前缀 `observation_scope(own)` 内；自听及策略回放结束后立即 `_clear_question_context(model)`，防止污染世界预测。
3. **外部观察或内部演化**：
   - `self_evolution_beat=True`（`in == 'none'`）：不伪造外界字节与经历槽；仍记录 `question_context`、`shared_unknown`（`committed=False, participation_recorded=True`）、`concern_transition`、`autonomous_event(kind='self_evolution', new_world_evidence=False)` 与 `unknown_participation`。
   - 外部世界到达：写入物理经历并分配唯一 `episode:eid`。
4. **前提证据归属判定（木预演 / 金结算 / 水提交共用）**：`causal_relation_program.revise()` 调用 `evaluate_evidence_admission()`，仅检视 `(source, action)` 前提相似度、关系算子对齐度与 RKHS 条件相关 $\rho^2$，**严禁读 `outcome`**。离题经历仅记入 `unknown_participation(admitted=0)`，预演收益与结算贡献均严格为 `0.0`。
5. **四态延迟信用与固定坐标进展**：
   - 依据真实证据状态标记 `measured_external` / `defined_zero_immediate` / `internal_consolidation` / `pending_unmeasured`，沿 `engine.prev` 传入下一次 `_settle_previous()` 与严格决策前情境基线 `_pre_decision_baseline_context()`。
   - 在当前同一 `model.encoder` 坐标下通过 `measure_question_progress()` 记录 `consequence_shift`、`uncertainty_delta`、`posterior_kl`、`surprise_z2`、`contradiction_detected`。
6. **可塑性执行与支撑受限记忆保护**：
   - 优化器（`v19a`：`BudgetedAdamW` schema 2；`v19b`：`ClosedLoopPlasticityAdamW` schema 3）接收裁剪后真实梯度，执行同权重相干门 $k_b$、快尺度 $s_b$、归一化单纯形形状 $h_b$ 与带宽裁剪分母 $\tilde r_i \in [s_b/R_{\text{band}}, R_{\text{band}}s_b]$，对受门控冻结的列保持精确零写入，并执行正下界四格分配。
   - 对 `model.encoder`，`encoder_subspace_metric.apply_to_step()` 在实际允许写入的列集合 $S_r$ 上执行支撑受限近端投影 $D_{r,S_r}=U_{r,S_r}(I+\bar C_{S_r,S_r}/\lambda_t)^{-1}$，冻结列严格保持 `0`；同时沿固定版本功能锚点 $(x, z_0, b)$ 求解最大安全推进比例 $a^*\in[0,1]$。
7. **位移回执与归因组反馈**：
   - `plasticity_contract.record_step_receipt()` 将本拍 `change_id`、`group_budget_mode`、作用组写出率/分母比/实际位移 RMS、`unknown_id`、`unknown_version`、`evidence_kind`、`anchor_version`、`anchor_count`、`anchors_pending_review` 写入 `row['optimizer_plasticity']`。
   - **真实训练集锚点与二次印证重锚**（“保留经历、不因单拍惊讶立即重设参考坐标”）：`encoder_subspace_metric.configure()` 启动时从 `engine.model.memory` 已有真实有效训练槽确定性播下至多 `anchor_capacity` 个初始功能锚点（绝不读取任何验证集），新提交的 `shared_unknown` 经历同步登记为锚点。单拍出现 `contradiction_detected=True` 时仅在对应 `unknown_id` 锚点上标记 `pending_review=True`，不重置 `z0`；直到同一 `unknown_id` 后续新获接纳经历且实际 `metal_g > 0`（无矛盾）时才触发 `revise_anchors_for_unknown()` 重置 `z0` 并推进 `anchor_version`。
   - **v19a / v19b 组预算只读对照口径（`group_budget_mode='observe'`）**：由于 `fresh_use` 跨回合材料比较及 `self_cons_norm_g` 联合更新尚不能单独剥离编码器净因果贡献，`v19a` 与 `v19b` 全程保持 `group_budget_mode='observe'`，全部 5 个作用组预算严格固定在 $\rho_g=1.0$；`settle_attributed_encoder_feedback()` 仅以只读方式核对 `unknown_id` 归属及固定目标差 `self_cons_fixed_pre - self_cons_fixed_post` 并记录回执（`group_budget_mode='apply'` 保留为显式单元/后续研究开关）。

---

## 2. 迁移交叉恒等式与 5 个规范作用组

- 参数映射 `classify_param_group(name)` 固定划分为 5 组：`backbone`（`body.base.*`）、`encoder`（`encoder.*`）、`language_ports`（`question_to_*` / `handover*` / `mouth*` / `gaze_pointer*`）、`causal_inquiry`（`binding_choice` / `question_progress_choice` / `causal_*` / `relation_*` / `kanli*`）与 `other`。
- 由 `BudgetedAdamW` 迁移到 `CGB-CPD v1` 时保留全部权重、`m`、`V_0=mean(v)`、`h=v/V_0`、`b_m=1-\beta_1^{\text{step}}$、`N_0=\operatorname{mean}(m_0^2)` 与 `b_E`。首拍有梯度观测精确满足：
  $$S_1 - N_1 = 2\beta(1-\beta)\langle m_0, g_1\rangle_b,$$
  同向证据第一拍立即开门，反向/正交与零历史首拍均弃权。

---

## 3. `v19a` vs `v19b` 严格对照协议

| 对照项 | `v19a`（固定优化器对照臂） | `v19b`（闭环可塑性臂） |
|---|---|---|
| 物理起点 | 同一 v18 检查点 `last.pt.gz`（含同一 `last.metadata.json` 与 `causal_archive`） | 同左 |
| 妈妈与环世界隔离 | 独立 `--branch-id`、独立复制的 `--mother-notes`、固定 `--mirror-ratio 0.25 --context-baseline --mother-policy umwelt_mother_v1` | 与 `v19a` 同参数、另一独立 `--branch-id` 与笔记副本 |
| 问题链与延迟信用 | Option-1 `question_evidence_chain` + 四态信用 + 决策前基线 + 澄清提示 | 完全一致 |
| 优化器与记忆保护 | 现行 `BudgetedAdamW`（schema 2）+ 相同 `encoder_subspace_metric`（含真实训练集初始锚点与二次印证重锚）+ 组预算 `observe`（全组 $\rho_g=1.0$） | `ClosedLoopPlasticityAdamW`（`cgb_cpd` schema 3）+ 完全相同的 `encoder_subspace_metric` 与组预算 `observe`（全组 $\rho_g=1.0$） |
