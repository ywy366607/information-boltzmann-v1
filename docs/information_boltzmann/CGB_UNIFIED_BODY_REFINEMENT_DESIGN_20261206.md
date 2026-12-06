# 梦漓：统一身体精化设计书（第二步：现役 32 层身体源码审计与收敛方案）

> [!IMPORTANT] 架构收口说明（2026-12-06）
> 本文的四支柱/四切刀协调骨架已由第二时代**实质性生成替换主线** [lifecore_atlas/FUSION.md](lifecore_atlas/FUSION.md) 与 [lifecore_atlas/S01_BODY_SYNTHESIS.md](lifecore_atlas/S01_BODY_SYNTHESIS.md)（配双层图谱 [lifecore_atlas/README.md](lifecore_atlas/README.md)）全面替代。本文**仅保留作为 `cycle=16025` 张量盘点、WDDM 4 GiB 显存约束与 SQLite 基线实测附录**，不再作为施工排期依据。

> **设计红线**：理论指导身体怎样消掉割裂，但绝不机械翻译成“一比一外挂新神经网络模块”。严守 `2026-11-28` 五行闭环回退边界，从现役 `cycle=16025` 活身体出发，在复用已有 `31,574,872` 参数主干与零额外结构割裂的前提下完成统一精化。

---

## 1. 文档定位、基线事实与不可违背边界

### 1.1 文档定位

本设计书是三步总路线中的**第二步交付物**：在第一步完成“开放高阶生成因果域理论 V0 规格 + Lean 4 `V1` 上下汇合三模块 + Step 1B 五处真实性封口与具体笛卡尔闭 QBS 模型”的基础上，对照统一理论核对现役 32 层 Python 身体源码进行根因审计，给出可从 `cycle=16025` 活身体渐进落地的**四支柱统一精化方案**与**第三步实盘检验/证伪标准**。

按项目命名规范：梦漓周围的生存与交互小世界统称为**环世界（Umwelt）**，身体与外界相接的单一 UTF-8 字节边界端口称为**界膜（Membrane）**，共读书页与状态镜映构成的可观测窗口称为**视界（Horizon）**。

### 1.2 第一步理论与 Lean 基线（PR #2 `V1C–V13` 与 `V1E` 大汇合已验收）

- **理论规格**：[CGB_OPEN_GENERATIVE_CAUSAL_DOMAIN_V0_20261205.md](CGB_OPEN_GENERATIVE_CAUSAL_DOMAIN_V0_20261205.md)（`T1–T8`、`B1–B16`、四处身体割裂收敛原则及第 9 节 `V1C–V13` 大汇合）及 [CGB_CHANGE_ALGEBRA_LEARNING_DYNAMICS_V0_20261206.md](CGB_CHANGE_ALGEBRA_LEARNING_DYNAMICS_V0_20261206.md)（`V1D`/`V1E` 统一变化代数与 `V1C–V13` 汇合边界）。
- **已验证 Lean 内核**（合入 PR #2 提交 `04db08c` 后全库重编与审计通过：零 `sorry`、零未登记 `axiom`、仅依赖基础公理 `propext` / `Classical.choice` / `Quot.sound`）：
  - `CGBAxioms.GenerativeCausalDomain` 现含 **`77` 个模块**（`75` 个声明模块 + `V8_Unified` / `V9_Unified` 两个汇合入口），共计 **`4,759` 条声明（`2,421` 定义/结构 + `2,338` 定理）**：涵盖原有的 `Core`、`BlockA–D`、`V1_*`、`V1B`、`V1C_OmegaQBSAndCertifiedExec`、`V1D`（`336` 声明 / `160` 定理）、`V1E`（`425` 声明 / `250` 定理），以及 PR #2 并入的 **`V1C–V9 + V9_V1EIntegration`**（`52` 模块、`2,330` 声明、`1,209` 定理，含 $\omega$QBS 归一化概率单子 $\mathsf P$、Beck 分配律 $L\mathsf P \to \mathsf P L$ 与混合变差递归域解 $D \simeq B + (D \times D + (\mathcal S D)^D)$）、**`V10`** 开放能力接口与跨类型程序迁移（`10` 模块、`505` 声明、`193` 定理）和 **`V11–V13`** 协议学习、目标驱动行动与影子合同（`3` 模块、`204` 声明、`65` 定理：[V11_ProtocolBridge.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V11_ProtocolBridge.lean)、[V12_GoalDirectedTool.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V12_GoalDirectedTool.lean)、[V13_ShadowActionContract.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V13_ShadowActionContract.lean)）。
  - **全库审计汇总（`CGB_AUDIT_SUMMARY`）**：`213` 个受审模块、`12,106` 条声明、`7,142` 条定理，`NON_FOUNDATIONAL_COUNT: 0`。
  - **身体演进准入与理论边界**：`T1/T2` 最高层单子、Beck 律与混合变差递归域存在性已在 Lean 内核证毕；同时按 [V13 身体接入合同](../../lean/CGBAxioms/reviews/V13_BODY_HANDOFF.md) 明确“抽象理论层到此收口”，正式启用身体改造前须先通过 `cycle=16025` 副本上的**第零刀（只读影子开关回放零扰动验证）**，并始终诚实保留不可计算语义变化（`V9_SemanticComputabilityBoundary`）、同轨迹不可辨别（`V11`）及身体端有限槽位/有限深度的近似边界。

### 1.3 现役 32 层活身体基线（`cycle=16025`，`schema=24`）

实测只读盘点来自 `F:\mengli-context-compositional-15957-20261205\body\last.pt.gz` 与发布报告 [cgb_context_compositional_15957_20261205.json](../../results/published/cgb_context_compositional_15957_20261205.json)：

| 维度 | 实测基线值 | 说明与来源 |
|---|---|---|
| **唯一继续起点** | `cycle=16025` | `SHA-256: 9ef88f533da2132c2168015644e402fcd5e38e4ac4f4cbdf0f96c6e4575b6d83` |
| **神经网络参数量** | `31,574,872` | `state_dict` 总元素（含缓冲区）`48,192,575` |
| **优化器状态** | `BudgetedAdamW`（Wiener 门控），`20` 个 `param_groups` | `optimizer_alive_frac = 0.325316`、`optimizer_mean_gate = 0.069257` |
| **实盘性能与显存** | `1,218.70 s`，外部输入 `88,447 B`（`72.58 B/s`） | 峰值显存 `2.4212 GiB`（WDDM `4 GiB` 上限约束）、`waiting_count = 0` |
| **严格重载完整性** | `restore_exact = true`、`nan_rows = 0` | 两份 SQLite 均 `quick_check = ok`、瞬态键残留 `0` |
| **语言与事实指标** | 16KB 英文 NLL `1.517236`；64 锁定事实开放 MSE `0.192811`（`-3.02%`） | 隔离发现 MSE `0.178197`；15832 留出面板 MSE `0.155605` |
| **接触对照方向** | `word_contrast_ge12 = +0.005613`（`6/8` 正） | `all_word_contrast = +0.000324`、3 笔正向后用（跨 `3,976–7,469 B` 合计 `+0.2020`） |
| **在线发现关系** | 总计 `20` 条（`8` 激活 / `12` 撤销） | `15957→16025` 新准入 `12` 条（`9` 条含非空 `parent_ids`）；`disc_rel:3` 复用 `89` 次、累计 `+1.1281` |

### 1.4 不可违背红线（回退边界与防膨胀原则）

1. **严格守住 `2026-11-28` 回退边界**（[CGB_FIVE_PHASE_ROLLBACK_20261128.md](CGB_FIVE_PHASE_ROLLBACK_20261128.md)）：不得复活退役的 Stage I–IV 模板归纳池、私有回放调度器或独立额外 VOI 层。
2. **禁止机械一比一新增孤立器官**（[V0 规格 §2.4](CGB_OPEN_GENERATIVE_CAUSAL_DOMAIN_V0_20261205.md#4-四处身体割裂的统一理论指导原则非机械映射)）：不新设独立 HyperNetwork、独立冲突检测网络、独立反事实多头，或强行把各部分优化器物理熔断为单学习率单组。
3. **保留核心现役设施**：保留 H-Net `4+24+4`（`enc_layers=4, dec_layers=4, target_ratio=4.0`）、`PastPresentField`（`slots=32, rank=32`）、ALIF 节律（`piece_bytes=1600`）、单一 UTF-8 `UnifiedWorldPort` 界膜、`GazeObjectPointer`、`encoder_subspace_metric`、`plasticity_contract` 及 `CausalArchive`（`512 MiB` 上限、`65,536` 条经历/关系上限）。
4. **物理与工程边界**：从 `cycle=16025` 零丢失平迁，不丢失现有记忆、快表、优化器动量与 SQLite 因果账本；运行峰值显存必须稳守 `<= 2.8 GiB`（适配本机 `4 GiB` WDDM GPU）。

---

## 2. 现役 32 层身体源码级根因审计

### 2.1 现役主要张量与持久化状态盘点（实测 `16025` 存档）

入口 [run_unified_mengli_life.py](../../scripts/run_unified_mengli_life.py) 通过静态依赖可触达 `200` 个 `scripts/ib_local/` 模块；真正承担在线计算与状态持久化的核心结构如下：

| 子系统 / 存储载体 | 实测元素数 / 表结构 | 现役代码落点 | 当前承担的职责边界 |
|---|---|---|---|
| **32 层语言主干与动力学** | `body.base` (`29,737,984`)、`body.hnet_chunker` (`196,615`)、`body.table_key/value` (`65,536 × 2`)、`momentum_to_boundary` (`1,048,576`) | [causal_water_body.py](../../scripts/ib_local/causal_water_body.py)、[alif_executive.py](../../scripts/ib_local/alif_executive.py)、[shared_contact.py](../../scripts/ib_local/shared_contact.py) | 字节流自回归预测、1600B 平静阅读与执行脉冲、480B 跨块重计算实收后果学习 |
| **快表与共演化工作记忆** | `body.coevolution` (`57,636`, `slots=32, rank=32`)、`memory.{source,successor,long_successor,action,intervening,internal_next,mother_next}` (`1,048,576 × 7`)、`memory.history/pending` | [past_present_coevolution.py](../../scripts/ib_local/past_present_coevolution.py) | 仅向 32 层 GDN 每层注入 `32` 槽原始经历四元组锚点，并携带 `ReadParticipation` 读信用 |
| **直觉潜预测与关系推理** | `long_predictor.0` (`32,896`)、`predictor.0` (`32,896`)、`encoder.weight` (`32,768`)、`causal_relations.scope_axes` (`524,288`)、`head_coupling.*` (`7,340,193`) | [causal_relation_program.py](../../scripts/ib_local/causal_relation_program.py)、[causal_use_value.py](../../scripts/ib_local/causal_use_value.py)、[three_tier_gate.py](../../scripts/ib_local/three_tier_gate.py)、[root_latent_planning.py](../../scripts/ib_local/root_latent_planning.py) | 基于 `RelationBank`（`capacity=64`）与 `long_predictor` 做有限 U 效用评估、岭回归高斯后验与潜空间意图比较 |
| **外置因果账本（SQLite）** | `CausalArchive`：`episodes`、`relations`、`evidence`、`relation_program`、`unknown_bindings`、`unknown_evidence`、`unknown_turns`、`unknown_participation`、`unknown_progress`、`discovered_relations` | [causal_archive.py](../../scripts/ib_local/causal_archive.py)、[shared_unknown_bindings.py](../../scripts/ib_local/shared_unknown_bindings.py)、[question_evidence_chain.py](../../scripts/ib_local/question_evidence_chain.py)、[relation_discovery.py](../../scripts/ib_local/relation_discovery.py) | 持久化经历、开放问题、证据准入进展，以及最多 `32` 条低秩非线性残差发现规律 JSON |
| **界膜与注意/节律控制头** | `gaze_pointer.target_to_action` (`65,536`)、`kanli.outcome/critic`、`alif_rhythm`（外加 `_dual_channel`、`_seq_head` 私有字典成员） | [event_world_runtime.py](../../scripts/ib_local/event_world_runtime.py)、[gaze_pointer.py](../../scripts/ib_local/gaze_pointer.py)、[learnable_alif_rhythm.py](../../scripts/ib_local/learnable_alif_rhythm.py)、[body_weight_update.py](../../scripts/ib_local/body_weight_update.py) | 收听/发言对象选择、等待队列（上限 4）、ALIF 节律信用，各自持有独立优化器或回调 |

以下对照 `V0/V1/Step 1B` 理论核，逐条定位现役代码中真实存在的**四处结构割裂**。

---

### 2.2 割裂一：工作对象割裂——“规律在 SQLite，经历在主干”

1. **`PastPresentField` 只认原始经历，规律彻底进不去 32 层 GDN 主干**：
   - 在 [past_present_coevolution.py](../../scripts/ib_local/past_present_coevolution.py#L21-L82) 中，`PastPresentField`（`slots=32, rank=32`）缓存的 `anchors` 缓冲区形状固定为 `(4, slots, width)`，仅在 `prepare()` 时通过 `owner.encoder(self.anchors)` 编码后喂给每一层的 `exchange()`，并通过 `ReadParticipation`（`slots_id` / `versions` / `valid` / `preference`）反传读信用梯度。
   - 与此同时，[relation_discovery.py](../../scripts/ib_local/relation_discovery.py#L34-L97) 把 `discovered_relations`（上限 `32` 条）以 JSON 文本存在 SQLite，其求值入口 `predict_discovered`（[relation_discovery.py](../../scripts/ib_local/relation_discovery.py#L224-L233)）全程运行在 `@torch.no_grad()` 下，只被 [causal_relation_program.py](../../scripts/ib_local/causal_relation_program.py#L699-L735)（`_bound_evidence_design_compute` 与 `mechanism`）读入。
   - **后果**：32 层 GDN 在 [shared_contact.py](../../scripts/ib_local/shared_contact.py#L305-L383) 执行 `forecast()` 与 `expression_logp()` 时，完全看不见 `discovered_relations` 和 `unknown_bindings` 的结构化规律；反之，规律也无法通过 `PastPresentField.preference` 接受语言/后果学习中的 `read_credit` 梯度选择与淘汰。
2. **因果上下文 $\Xi$ 在各处分裂定义**：
   - 表达与实收后果在 [shared_contact.py](../../scripts/ib_local/shared_contact.py#L33-L86) 使用 `observed_context(last_consumed)` + `PastPresentField` `(slot, version)` 作为 `anchors`；
   - 直觉关系推理在 [causal_relation_program.py](../../scripts/ib_local/causal_relation_program.py#L125-L152) 使用 `RelationState`（`slots` / `constraints` / `inherited`）；
   - 发现器在 [relation_discovery.py](../../scripts/ib_local/relation_discovery.py#L240-L260) 只抽最近 `64` 条单次 `(source, action, mother_next)`。三者缺少统一的随机源/作用域身份 $\Xi$。
3. **违反的理论与 Lean 义务**：割裂了 [V1_HybridMeasureBridge.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1_HybridMeasureBridge.lean) 的 `HybridSpace`（离散结构与连续参数余积统一表示）、[V1_HigherOrderCD.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1_HigherOrderCD.lean) 的 `HigherOrderProcess`，以及 [V1B_QBSModel.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1B_QBSModel.lean) 的 `QBS.hybrid` 同一工作对象要求。

---

### 2.3 割裂二：多实现求值割裂——“两套世界预测器与固定师徒等级”

1. **同一后果查询存在四套彼此不通气、方差与成本口径分裂的预测器**：
   - **实现 1（Direct MLP + SQLite + 岭回归后验）**：[causal_relation_program.py](../../scripts/ib_local/causal_relation_program.py#L705-L839) `mechanism()` 给出 `mean` 以及后验尺度 `scale2` / `noise` / `leverage`（支撑 `finite_U` 与假设采样 `response_hypotheses`）。
   - **实现 2（32 层 GDN 重激活）**：[shared_contact.py](../../scripts/ib_local/shared_contact.py#L305-L340) `forecast()` 按 480B 跨块重算全序列末态潜编码，仅产出点估计 `mean`，既不输出标定方差，也无运行耗时/字节预算合同。
   - **实现 3（硬编码标量混合，未校准方差）**：[event_world_runtime.py](../../scripts/ib_local/event_world_runtime.py#L214-L237) `_condition_use_values()` 用单一标量门 `act_gate`（[shared_contact.py](../../scripts/ib_local/shared_contact.py#L287-L303)，仅统计最近 8 笔 `word_contrast` / `recipient_contrast` 均值）把两者线性混合为 `g * y + (1 - g) * mean`，且只在 `len(addressed) == 1` 时触发，**完全未修正 `d['scale2']`、`d['noise']` 与 `response_hypotheses`**。
   - **实现 4（固定师徒周期升级，而非合同竞争）**：[root_latent_planning.py](../../scripts/ib_local/root_latent_planning.py#L34-L43) 硬编码 `full_search_every=8`、`teacher_cal_every=4`，默认认为原生 4 稿搜索永远是“老师”；[three_tier_gate.py](../../scripts/ib_local/three_tier_gate.py#L69-L160) 只衡量 `slow vs Water posterior` 残差，完全不把 `shared_contact.forecast` 与 `discovered_relations` 纳入同一备选实现池。
2. **残差拟合基准互相打架**：
   - [relation_discovery.py](../../scripts/ib_local/relation_discovery.py#L235-L238) `_body_mother_prior()` 只用 `long_predictor + mother_from_boundary` 当背景基线来拟合残差规律；哪怕 32 层 GDN `forecast()` 已经能低误差预测该语境，`relation_discovery` 仍在对已经被 GDN 解决掉的误差重复拟合低秩规律，无法衡量真正的“相对全身体最优已知实现的增量压缩收益”。
3. **违反的理论与 Lean 义务**：违反 [Core.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/Core.lean) 的 `CausalQueryContract` / `ExecMachine` / `Realization`（必须由实际执行机产生规范输出、核验 `fidelity` 与 `within_budget`），以及 [BlockD_RealizationAndLifeBridge.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/BlockD_RealizationAndLifeBridge.lean) 的 `cheaper_realization_preserves_contract`、`B8`、`B10` 与 `B13`（`agreement_not_implies_truth`：没有对真实世界到达结果做逐实现独立校准前，多个预测器接近或加权混合不等于对世界正确）。

---

### 2.4 割裂三：发现与纠错割裂——“手工固定通道 + 事后孤立切割，非拼接障碍驱动”

1. **手工固定六通道特征模板，无法随新组合自然长出结构**：
   - [relation_discovery.py](../../scripts/ib_local/relation_discovery.py#L22-L26) 与 [`_compose_features`](../../scripts/ib_local/relation_discovery.py#L128-L148) 写死了 `6` 个输入切片：`_ROLE_NAMES = ('condition', 'action', 'even_tangent', 'composed_parents', 'composed_even', 'parent_modulation')`，上限写死 `MAX_PARENT_SLOTS = 8`、`COMP_RANK = 2`，并且按 `created_clock ASC` 单向顺序执行。高阶规律无法按工作集内实际激活的因果对象动态接入端口。
2. **“产生未知”不看拼接冲突，只看规律位移模长**：
   - [relation_discovery.py](../../scripts/ib_local/relation_discovery.py#L593-L653) `propose_unknown_binding()` 在所有命中的已激活规律中，仅按 `mag = float(shift.norm().item())` 选最大位移那条去生成 `Port.MOTHER` 未知绑定——即使两条激活规律或 `M_gdn` 与 `M_slow` 在当前语境互相打架，系统也不会自动因“局部冲突/情境性环路不自洽”生成指向冲突分离变量（`CONDITION`/`ACTION`/`PARTICIPANT`/`SCOPE`）的未知问题。
3. **三条纠错信号互不连通**：
   - 发现器冲突切割：[relation_discovery.py](../../scripts/ib_local/relation_discovery.py#L556-L588) `observe_consequence()`（`proj < -0.25 * shift_norm2` 加半空间切割，或 `post_uses >= 4 and cumulative_post_gain < 0` 撤销）；
   - 问题链矛盾压：[question_evidence_chain.py](../../scripts/ib_local/question_evidence_chain.py#L63-L64) `contradiction_pressure` 与 `last_surprise_z2`；
   - 三层门否决：[three_tier_gate.py](../../scripts/ib_local/three_tier_gate.py#L99-L105) `vetoed_relations`；
   - 共享接触偏差：[shared_contact.py](../../scripts/ib_local/shared_contact.py#L777-L802) `perspective_revision`（发行时预测与到达时预测差）和 `word_contrast` / `recipient_contrast`。
   - 此外，[shared_unknown_bindings.py](../../scripts/ib_local/shared_unknown_bindings.py#L1031-L1060) `publish_discovery()` 仅在 `receipt['committed'] or surprise > 1.2` 时被动触发一次 `propose_and_validate()`，并未形成“拼接障碍 → 开放未知 → 成本过滤取证 $V(a)>0$ → 原子化非单调修订”的闭环。
4. **违反的理论与 Lean 义务**：违反 [BlockC_GluingAndRevision.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/BlockC_GluingAndRevision.lean) 的类型一/二障碍识别（`overlap_conflict_no_global`、`triangle_pairwise_sat_no_global` `B7`）、代价敏感取证（`contradiction_not_implies_positive_value`）以及 `closedLoopRevisionStep` / `obstruction_loop_strictly_reduces_loss`（`B3`）。

---

### 2.5 割裂四：共同信用与完整成本割裂——“多优化器、多币种各自记账，缺复用摊还与串行存活守卫”

1. **四套优化器执行路径彼此绕行**：
   - 主干与表达端使用 `engine.optimizer`（`16025` 中含 `20` 个 param group 的 `BudgetedAdamW`），经 [body_weight_update.py](../../scripts/ib_local/body_weight_update.py#L57-L96) 的 `step_optimizer()` 与 `protect_body_update()`（叠加 `encoder_subspace_metric` 与 `three_tier_gate.WriteObservation`）执行更新。
   - **绕行 1**：[gaze_pointer.py](../../scripts/ib_local/gaze_pointer.py#L150-L157,L251,L416,L1173) 自建了 `3–4` 个裸 `torch.optim.Adam`（`self._opt`、`self._dual_opt`、`self._seq_opt`、懒加载的 `self._other_opt`），且 `_dual_channel` / `_seq_head` 刻意绕开 `nn.Module` 注册藏在 `self.__dict__`，更新直接调 `self._opt.step()` / `opt.step()`，完全不经过 `protect_body_update()` 与 `count_optimizer_updates`。
   - **绕行 2**：[learnable_alif_rhythm.py](../../scripts/ib_local/learnable_alif_rhythm.py#L271-L286) 虽然复用了 `engine.optimizer` 实例，但手动清空其他参数 `.grad` 并直接调 `opt.step()`，仍绕过了 `step_optimizer()` / `protect_body_update()` 的写保护与审计计数。
   - **绕行 3**：[relation_discovery.py](../../scripts/ib_local/relation_discovery.py#L484-L589) 用纯无梯度岭回归奇异值分解直接在 SQLite 读写参数，不受可塑性门控或编码器锚点保护约束。
2. **至少六套互不换算的“收益/代价”货币，无统一复用净收益 $G_r(n)$**：
   - `causal_use_value`（nats / latent dim，另乘 `10 * calibrated(...)`）；
   - `shared_contact`（潜空间 MSE + `word_contrast` / `recipient_contrast`）；
   - `expression_feedback`（滞后对比数 `delta_benefit`）；
   - `GazeObjectPointer`（`baseline_g` 与 `target_g_ema`）；
   - `LearnableAlifRhythm`（`utility_ema`）；
   - `relation_discovery`（未计发现耗时 `discovery_ms`、维护占用、重读开销的原始 MSE `cumulative_post_gain`）。
   - 结果：现役代码在 [relation_discovery.py](../../scripts/ib_local/relation_discovery.py#L575-L587) 里即使某条规律每次只节省极微量 MSE、却耗费高频重激活与维护成本，依然显示“正收益”；反之真正省下大量 32 层前传/反传与外部 API 调用的规律没有获得对应的净成本回馈。
3. **缺少统一的串行非空存活守卫 `viabilityOp`**：
   - `15832 → 15859` 曾发生真实故障：因 `book` / `tool:calculator` 非 `'reply'` 因果链无法通过 `completed_reply` 检查，占满 [event_world_runtime.py](../../scripts/ib_local/event_world_runtime.py#L699-L707) 的 `8/8` 等待槽位，导致连续表达锁死 `express = 0`。虽然当时修复了陈旧槽位回收，但系统仍缺乏显式、统一的“动作集非空且后继态存在继续可行轨线”前置守卫。
4. **违反的理论与 Lean 义务**：违反 [BlockD_RealizationAndLifeBridge.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/BlockD_RealizationAndLifeBridge.lean) 的 `reuse_amortization_crossover`（`T7`）、`reuse_not_automatic_gain`（`B16`）与串行非空可存活核 `viabilityOp` / `viabilityKernel_invariant` / `viabilityKernel_exists_infinite_trajectory` / `empty_post_not_viable`（`T8`、`B14`、`B15`）。

---

## 3. 统一身体精化设计（四大支柱，零孤立新器官）

总策略：**不给身体造四套新器官，而是在现役关键数据结构之间做“同一对象、同一合同、同一障碍闭环、同一费用与可塑性账本”四重缝合**。

> **去中心共演化耦合原则（反中央官僚化）与 `TypedChangeSystem` 映射**：  
> 本文中的 `ProcessObject`、`RealizationRouter`、`ObstructionMaskLoop`、`BodyPlasticityRegistry`、`FullCostLedger` 与 `ViabilityGuard` **不是六个各自发号施令的中央行政管理器，而是同一个因果–变化生命动力学过程在软件接口上的六个耦合观察切面**：
> 1. **双向共演化而非单向管道**：新规律不是由生成模块造出后交给路由器单向调用；规律一旦入场，即通过工作槽与因果路由直接改变 32 层 GDN 的注意力接触、残差流向与预测几何，而 32 层身体的未解释残差、局部环路阻塞（$d_1 \neq 0$）与实收资源代价又反过来改写规律的生成、作用域分裂、表示形态与再激活权重；
> 2. **`BudgetedAdamW` 只是局部变分实现**：按 [V1D_ChangeAlgebraAndLearning.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1D_ChangeAlgebraAndLearning.lean)，连续权重的 `BudgetedAdamW` 更新对应 `TypedChangeSystem` 在 $\mathbb{R}^n$ 上局部二次代理极小化（`variational_step_recovers_gd`），而离散门控、拓扑槽位编辑、作用域切分与非交换动作序列则按各自 `ChangeAction` 协同更新并在同一 `FullCostLedger` 中按完整代价核算净收益。

### 3.1 支柱一：统一工作对象 `ProcessObject` 与 `PastPresentField` 共享共演化槽

#### 3.1.1 三层严格解耦的统一对象结构（防止跌回纯向量表示）

在 `CausalArchive` 与工作集边界引入轻量句柄 **`ProcessObject`**（纯数据结构 + SQLite/内存索引映射，零新增神经网络参数），显式分离**对象身份**、**生成结构**与**局部表示视图**三层，绝不把 4 锚点向量当成规律或过程的本体：

```text
ProcessObject:
  # 1. 对象身份（Identity）
  obj_id: str                  # "ep:<eid>" | "law:<rid>" | "unk:<uid>" | "xform:<tid>"
  kind: Enum                   # EPISODE | LAW | UNKNOWN | TRANSFORM   (对应 HybridSpace 离散分支)
  version: int                 # 单调版本号，任何修订/分裂/撤销立刻递增
  ctx_scope Ξ:                 # 统一因果上下文身份（消除三处上下文分裂）
    parent_event_ids: tuple[str, ...]
    workset_anchors: tuple[tuple[int, int], ...]   # (slot_id, version)
    participant_id: str        # "mother" | "book" | "tool:calculator" | "open"
    span_bounds: tuple[int, int]
  # 2. 生成结构（GenerativeSpec：过程本体，而非观测向量）
  generative_spec:
    open_ports: tuple[Port, ...]        # 开放/绑定端口类型（CONDITION / ACTION / PARTICIPANT / RESPONSE）
    scope_pred: ScopeSpec | None        # 作用域谓词与半空间切割约束
    parent_dag: tuple[str, ...]         # 上游父过程依赖（用于级联失效与动态组合）
    eval_handle: CallableRef            # 绑定求值入口（M_law / 局部机制算子）
    expand_handle: CallableRef | None   # 进一步展开/细分入口（expand(ctx, budget)）
    capabilities: dict[str, CapabilityPort]  # V10 身份-能力解耦端口表（name -> 类型/版本化端口；旧调用走 legacy_retraction，未知键显式零权重）
  # 3. 局部表示视图（LocalChart：仅服务于当前有限槽位物理投喂）
  local_chart:
    anchors_quad: Tensor[4, d_raw] | None  # 投影进 PastPresentField 的 4 锚点局部视图
  # 4. 独立三态与账本索引（详见 §3.4）
  truth_status: Enum           # VALID | SCOPED_SPLIT | FALSIFIED_REVOKED
  call_status: Enum            # CALLABLE | DEFERRED_BY_BUDGET
  residency: Enum              # HOT_COEVOLUTION | WARM_SQLITE | DORMANT_ARCHIVE
  cost_ref: str                # 指向 FullCostLedger 的条目键
```

#### 3.1.2 作为“硬件调度视图”复用 `body.coevolution`（`PastPresentField`，`slots=32, rank=32`）

**不改变 `anchors[4, 32, width]`、`slots_id`、`versions`、`valid`、`preference` 与 `key`/`bind`/`memory_ffn` 参数维度（零模型架构破坏，参数量零增加）**：

- **`24 + 8` 仅为当前 32 槽缓冲区的动态调度策略，而非认知对象分类配额**：`PastPresentField` 物理容量上限为 `32` 槽；当前策略默认保留至多 `24` 个 `EPISODE` 槽与按需求竞争上槽的至多 `8` 个高频 `LAW`/`UNKNOWN` 槽，全部属于 `residency = HOT_COEVOLUTION` 的可配置调度视图，绝不把 `8` 写死为系统可拥有规律的总数上限。
- **局部投影视图（`LocalChart`）的 4-锚点编码规范**（确保 `encoder(anchors)` 语义兼容 `PastPresentField.prepare()`，且发现新类型高阶关系时不依赖修改神经网络结构）：
  - `EPISODE`：保持现有 `(source, action, mother_next, internal_next)` 不变。
  - `LAW`：由 `generative_spec` 在当前上下文 $\Xi$ 下**现算生成**的局部 4-锚点观测视图 `(mu_cond_raw, action_probe_raw, pred_delta_raw, scope_boundary_raw)`；真正决定作用域判断、父依赖耦合与精化展开的仍是 `generative_spec` 与 `RealizationRouter`。
  - `UNKNOWN`：`(premise_source_raw, premise_action_raw, rival_outcome_a_raw, rival_outcome_b_raw)`——把“在同一条件 $\Xi$ 下尚未相容的局部预测/探索端点”作为局部工作锚点送入 32 层主干。
- **因果上下文 $\Xi$ 统一**：
  - [shared_contact.py](../../scripts/ib_local/shared_contact.py#L101) 的 `workset(model, anchors)`、[`observed_context`](../../scripts/ib_local/shared_contact.py#L33)、[relation_discovery.py](../../scripts/ib_local/relation_discovery.py) 与 [causal_relation_program.py](../../scripts/ib_local/causal_relation_program.py) 共享同一个 `ContextEnvelope(Ξ)` 对象；`shared_contact.forecast` 与 `expression_logp` 在计算字节概率与后果预测时，直接读取 `PastPresentField` 中的激活 `LAW`/`UNKNOWN` 槽。
  - **自然打通的逆向收益**：`PastPresentField.prepare()` 已自带 `ReadParticipation`（[past_present_coevolution.py](../../scripts/ib_local/past_present_coevolution.py#L71-L76)）。当一条规律或未知投影进共演化槽参与 `calm_sensory_piece` 与 `shared_contact` 时，**语言预测梯度与后果预测梯度自动通过 `bias = preference` 回传给该对象在热工作集中的 `residency` 保留偏好**，无需单设 HyperNetwork。

---

### 3.2 支柱二：内部多实现路由器 `RealizationRouter` 与真实世界行动 `WorldCommit` 的严格分离

对照 Lean `Core.CausalQueryContract`、`OpStepMachine` 与 `CausalRealization`（`V1C`），不仅要废除“GDN 永远当老师、直接 MLP 永远当学生、两者靠写死 `act_gate` 硬加权”的分裂局面，更要严格区分**内部认识求值 `Imagine(r, a)`** 与 **改变共同历史的真实世界行动 `Act(W, a)`**：

#### 3.2.1 严格二分：`InternalRealizer`（内部求值） vs `WorldCommit`（外部改变世界）

- **内部路由器 `RealizationRouter` 仅管理不改变外部环世界的认识实现 `{M_slow, M_law, M_gdn}`**（若后续引入如无副作用计算器等纯工具只读查询，也仅作为显式标记 `side_effect_free=True` 的外部计算算子纳入合同预算，**绝不把向妈妈发声、指向、翻书等会改变 $(S_t, W_t) \to (S_{t+1}, W_{t+1})$ 联合状态的真实交互行为塞进预测器路由器**）。
- **外部行动走显式 `WorldCommit / Act(W, a)` 因果提交**：只有由用途与探索价值 $V(a) > 0$ 共同驱动的外部行动决策，才经过界膜（[event_world_runtime.py](../../scripts/ib_local/event_world_runtime.py) `transport_take` + `UnifiedWorldPort.dispatch`）执行不可逆因果提交、冻结行动身份与条件合约、并在环世界中产生新经历。

每个内部预测查询统一封装为合同：

```text
CausalQueryContract:
  query_id: str
  query_kind: Enum             # OBS | INTERVENE | COUNTERFACTUAL   (V1C 分层语义)
  source_raw: Tensor
  action_raw: Tensor
  ctx_scope: ContextEnvelope   # 共享外生上下文 Ξ
  eps_tol: float               # 允许误差上界 ε（只在此合同与决策损失中核算）
  budget_ms: float             # 单步算力时间预算 b_time
```

内部路由器下统一注册三台平等内部实现机（先复用现役函数，零新增骨干参数）：

| 实现机编号 | 底层现役函数 | 估算开销 `(cost_ms, gpu_chunks)` | 输出结构 |
|---|---|---|---|
| **`M_slow`** | `long_predictor + mother_from_boundary`（[causal_relation_program.py](../../scripts/ib_local/causal_relation_program.py#L725-L729)） | 极低（`< 0.5 ms`, `0` 跨块重算） | `(mean_slow, cov_row_slow)` |
| **`M_law`** | `M_slow + predict_discovered + RelationBank/posterior`（[causal_relation_program.py](../../scripts/ib_local/causal_relation_program.py#L730-L839)） | 低（`1–3 ms`, `0` 跨块重算） | `(mean_law, scale2_posterior, cov_row_law)` |
| **`M_gdn`** | `shared_contact.forecast`（[shared_contact.py](../../scripts/ib_local/shared_contact.py#L305-L340)，480B 跨块 GDN + `PastPresentField` 共演化槽） | 中高（随 `condition_bytes` 与 `activation_chunks` 增长） | `(mean_gdn, cov_row_gdn)` |

#### 3.2.2 因果对齐的预到达残差协方差校准（严禁独立性假定）

`M_slow`、`M_law` 与 `M_gdn` 共享编码器与历史经历（`M_law` 甚至直接包含 `M_slow`），它们的误差高度正相关。因此**严禁沿用独立假设方差 $(\sum w_i)^{-1}$**：

- 按参与者/上下文桶 $c$ 维护三台内部实现机在**真实到达结果 `y_real` 上**的因果对齐 $3\times 3$ 经验残差协方差矩阵 $\widehat\Sigma(c)$（与正则项 $\widehat\Sigma_{\text{reg}}(c) = \widehat\Sigma(c) + \delta_0 I$），其中仅当实际到达 `y_real` 时利用各自发行时冻结预测 $e_i = y_{\text{real}} - \hat\mu_i^{\text{issued}}$ 滞后更新 $\widehat\Sigma(c)$（防 `B13` 一致性幻觉）。
- **单机优先与相关误差融合**：
  - 当单台廉价实现机 $i \in \mathcal A(q)$（满足预算 `cost_i <= budget_ms`、未触发局部否决）已经满足误差合同且决策排名已稳定时，**直接由该单机输出** $(\hat\mu_i, \widehat\Sigma_{ii}(c))$，零虚假降方差；
  - 当需要联合多台候选实现机 $i \in \mathcal A(q)$ 输出组合预测时，令归一化非负权重向量 $\boldsymbol\alpha$（$\sum_{i\in\mathcal A}\alpha_i = 1$，可选无约束/单形约束最优 $\boldsymbol\alpha \propto \widehat\Sigma_{\text{reg},\mathcal A}^{-1}\mathbf{1}$ 截断到非负单形），则融合均值与**真实相关方差**严格写为：
    $$\hat\mu_*(q) = \sum_{i\in\mathcal A} \alpha_i \hat\mu_i(q), \qquad \operatorname{Var}(e_*) = \boldsymbol\alpha^\top \widehat\Sigma_{\text{reg},\mathcal A}(c)\, \boldsymbol\alpha$$
    若两台实现机误差高度相关（例如相关系数 $\rho=0.80$、单机方差均为 $1$），相关公式给出 $\operatorname{Var}(e_*) = 0.90$，如实反映共享误差不可被重复消除，彻底堵死“靠多个同源小头互相叠加制造虚假高确定性”的漏洞。
- **统一排位翻转升级（替代固定 `full_search_every=8` 与孤立 `three_tier_gate`）**：
  - 先用轻量池 $\{M_{\text{slow}}, M_{\text{law}}\}$ 计算候选动作效用上界与次优差距 $\Delta V_{12} = V_{(1)} - V_{(2)}$。
  - 由 $M_{\text{gdn}}$ 相对轻量池的条件残差方差 $\operatorname{Var}(e_{\text{gdn}} - e_{\text{law}}) = \widehat\Sigma_{\text{gg}} + \widehat\Sigma_{\text{ll}} - 2\widehat\Sigma_{\text{gl}}$ 核算排序翻转风险；仅当潜在翻转期望值显著高于 `cost_gdn`（且在 `budget_ms` 内）时触发 $M_{\text{gdn}}$。
  - 仅保留低频随机/周期锚点校准抽样，彻底取消“固定某台永远为老师”的先验等级。
- **发现器残差重定锚**：[relation_discovery.py](../../scripts/ib_local/relation_discovery.py#L235-L238,L451-L455) 记录真实到达时当前身体已运行的最准基础实现基准（若该次运行过 `M_gdn` 则同步记录相对 `mean_gdn` 与 `mean_slow` 的残差），确保新发现规律体现真实增量压缩。

#### 3.2.3 陌生只读工具目标规划、三路统一权衡与提议–权限分离（V11–V13）

- **陌生只读工具协议边界（`V11`–`V12`）**：若路由器或工作集需要访问无副作用的只读外部资源（如本地书页/计算器/索引，明确标记 `side_effect_free=True`），调用执行器必须逐步核验允许动作作用域 `allowed(a)` 与剩余预算（对应 `V12_GoalDirectedTool.first_action_outside_scope_never_invoked`）；仅采集完成当前任务目标所需的最少证据，**未探索过的状态-动作分支强制输出零权重**（`V11_ProtocolBridge.registered_step_unknown_mass_zero`），一旦观测与先验模型失配即在同一预算内退回受约束重探索。
- **三路统一权衡与独立权限闸门（`V13`）**：把“查只读工具（`read`）、向妈妈提问澄清（`ask`）、凭真实到达事实回执回答（`answer`）与暂缓（`defer`）”放进同一代价比较框架；但无论候选提议来自结构化规律还是阈值权重网络（`weight_unit_exact`），**提议器本身都不享有行动授权**，下游必须统一穿过独立的版本/预算/作用域/事实回执闸门（`shadowAdmit` / `body_port.admit`），待外部真实到达回执按唯一 `nonce` 对账完成后才准入实际因果结算。

---

### 3.3 支柱三：拼接障碍驱动的因果掩码与非单调修订闭环 `ObstructionMaskLoop`

用 Lean `BlockC` 的三步闭环替换现役分散在三处的“按模长提问题 + 孤立切割 + 零星阈值触发”：

#### 3.3.1 严格区分四类现象：结构拼接障碍 ≠ 向量反向 ≠ 正常更新

在预测、局部推理与实收对账边界运行统一障碍检测时，必须显式分离以下四类性质完全不同的现象：

| 现象类别 | 数学/代码本质 | 正确响应（严禁混为一谈） |
|---|---|---|
| **1. 合法多过程竞争叠加** | 如重力与浮力方向相反（$\langle \Delta_a, \Delta_b\rangle < 0$），或组合体系内的多因子加和抵消 | **属于正常机制组合**，绝不直接判为矛盾或删去其中一方 |
| **2. 新证据条件化修订** | 到达时相对发行时获得了新上下文/新到达观察（$\Xi' \supset \Xi$，引起 `perspective_revision`） | 记为**条件更新**与 `ctx_scope` 推进，不把正常贝叶斯修订诬为规律冲突 |
| **3. 校准误差内数值差异** | 两个实现机之间的差值仍在相关残差方差 $\boldsymbol\alpha^\top \widehat\Sigma_{\text{reg}}(c) \boldsymbol\alpha$ 容差范围内 | 交由 `RealizationRouter` 精度管理与常规微调，不开结构障碍 |
| **4. 真实拼接障碍（两类）** | **同一条件、同一上下文 $\Xi$ 下出现无法共同成立的约束** | **触发 `ObstructionMaskLoop` 开放未知与取证过滤** |

其中**向量分歧仅作为低成本触发约束核查的候选线索，绝不单独充当结构矛盾的证明**：

1. **类型一（同条件重叠直接约束冲突 `Type1ConstraintConflict`）**：
   - 仅当**固定同一上下文 $\Xi$ 与共享控制条件**下，两个局部规律声称的确定性/高置信硬约束区间互斥（交集不可满足或均无法在可容许重构误差内同时贴合已验证同一批证据），或实收 `y_real` 直接证伪激活规律在其宣称无条件作用域内的预测（反例验证 `falsified` 成立，而不仅是多因子合力变化），才立为类型一冲突；
   - 发行时与到达时预测差 `perspective_revision` 若由中间新观测引起，先扣除上下文扩张 $\Xi \to \Xi'$ 贡献后再做一致性检验。
2. **类型二（局部可满足但全局不可实现 / 情境性障碍 `Type2ContextualObstruction`）**：
   - 检查三元组循环 `(participant p, context c, action a)` 与 [shared_contact.py](../../scripts/ib_local/shared_contact.py#L557-L586) 积累的对比信号：当各局部边缘配对（如同一收件人不同词 `word_diff`、同词不同收件人 `responder_diff`、同族继承子事实）分别满足各自局部证据约束且边缘相容，但**联合环路不存在能够同时满足所有局部约束的全局解释模型**（或 `question_evidence_chain` 连续停滞伴随 `contradiction_pressure` 抬升）时，判定为类型二全局拼接障碍（隐藏条件/作用域缺失或跨对象干预混淆）。

#### 3.3.2 障碍开放未知与成本敏感取证过滤

- **障碍 → 分离端口绑定 `open_unknown_from_obstruction`**：
  - 不再按 `shift.norm()` 盲选 `Port.MOTHER`，而是依据冲突发生的具体分离轴决定开放哪一个端口：
    - 同行动在不同背景/书页片段上违反同一全局约束 → 开放 `Port.CONDITION`（或细化 `scope_pred`）；
    - 同背景在不同措辞 `word_diff` 上边界无法拼合 → 开放 `Port.ACTION`；
    - 同话语在不同收件人 `responder_diff` 上形成环路矛盾 → 开放 `Port.PARTICIPANT`；
    - 新处境下后果自身无法被任何已有约束解释 → 开放 `Port.MOTHER` / `Port.RESPONSE`。
  - 同时严格保留**无矛盾前提下的主动探索分支**（当无冲突但信息增益指标高且未曾覆盖时，保留 `causal_use_value.information` 驱动边界试探），避免变成只会被动修错的保守系统。
- **取证价值过滤**：无论是障碍诱导的还是无矛盾探索产生的未知 $u$，一律通过统一取证值过滤（对应 `BlockC.contradiction_not_implies_positive_value`）：
  $$V(a \mid u) = \Delta J_{\text{use}}(u, a) - C_{\text{full}}(a) > 0$$
  此处 $\Delta J_{\text{use}}$ 是决策风险下降收益，$C_{\text{full}}(a)$ 是纯物理/交互资源全成本（无重复误差计费）。若期望收益不抵资源代价，则将问题记入**挂起/推迟队列**。

#### 3.3.3 原子化非单调修订步 `closed_loop_revision_step`（真实性修订 ≠ 经济性淘汰）

实收证据 `y_real` 到达并经 `question_evidence_chain.evaluate_evidence_admission` 归属核验后，由修订算子联动四个现有表/状态，严格按**真实性证据**执行结构更新：

1. **证真精化**：实收符合预测且扩大有效作用域 → 维持 `truth_status = VALID`，收缩相关协方差矩阵中该规律的对应分量、更新 `UnknownBindings` 支持集与 `version`。
2. **局部分裂 + 作用域收缩**：若实收在**同一控制条件 $\Xi$ 下构成确定反例** → `truth_status = SCOPED_SPLIT`，写入半空间 `scope_cuts` 缩小适用域，并**同步**向 `three_tier_gate.WaterSubspaceSketch.mark_veto()` 与 `RealizationRouter` 局部桶登记否决。
3. **证伪撤销 + 级联冻结（非单调删减）**：**仅当真实证据与反例持续证伪规律命题本身**（`reversal_count` 超阈且在受控条件上仍无法靠局部作用域收缩挽救）时，才将其置为 `truth_status = FALSIFIED_REVOKED`，按 `parent_dag` 冻结下游子规律，并立即释放其占用的 `PastPresentField` 热槽位、推进 `ProcessObject.version += 1`。
   *(注意：若一条规律并未被证伪，只是当前极少用到或暂时划算不来，其 `truth_status` 保持 `VALID`，仅由 §3.4 账本降级其 `call_status` / `residency`。)*

#### 3.3.4 动态有向图端口（收口手工 6 切片写死）

在后续第三刀中，将 [relation_discovery.py](../../scripts/ib_local/relation_discovery.py#L114-L148) 的固定 6 切片与 `MAX_PARENT_SLOTS=8` 替换为**基于当前工作集内活跃 `ProcessObject` 的动态端口序列**：基础条件/动作端口 + 活跃父对象坐标 + 来自 `shared_contact` 的成对差异切方向（`word_diff` / `responder_diff`）。规律不再按创建时钟死顺序扫描，而是按拓扑依赖顺序只在交叠上下文作用域内执行。

---

### 3.4 支柱四：共同信用、完整成本账本 `FullCostLedger` 与串行存活守卫 `ViabilityGuard`

#### 3.4.1 统一可塑性注册表 `BodyPlasticityRegistry`

**保留局部动力学与时间尺度分化**（`GazeObjectPointer` 的注意力与地址映射需要较快跟踪，`LearnableAlifRhythm` 的 10 个节律标量需要与脉冲跨度对齐），但彻底终止“四个裸 `Adam` + 绕行 `opt.step()`”的治理割裂：

- 所有含参子模块（`body.base` / `encoder` / `GazeObjectPointer` 含 `_dual_channel`、`_seq_head`、`_other_world_model` / `LearnableAlifRhythm`）必须通过 [body_weight_update.py](../../scripts/ib_local/body_weight_update.py) 的 **`BodyPlasticityRegistry`** 登记各自分化 `param_group`（保留各自 `lr`、动量配置）。
- **每一步真实参数写入必须经由统一 `protect_body_update` + `step_optimizer`**：统一计数、统一梯度有限性/范数审计、统一接受 `encoder_subspace_metric` 漂移检查与 `plasticity_contract` 可塑性观测；`GazeObjectPointer` 隐藏在 `__dict__` 里的 `_dual_channel` / `_seq_head` 纳入统一快照与参数组审计（向后兼容旧档加载）。
- **离散结构编辑的合法性守卫、反向表格信用与写代价（`V1E` + `V9`）**：对槽位增删、作用域分裂、父 DAG 重连与新能力端口注册等离散编辑，必须附带状态依赖的合法性检查（`TypedEditCategory.Valid`）；在候选结构较多的工作集里采用可分解反向表格拉回估算信用（对应 `V1E.reversePullbackOpMachine` 胜出 $2^n$ 无结构枚举的复杂度边界），并按实际改写物理单元数与重编译成本（`V9_ChangeCost`）记入同一本 `FullCostLedger`。

#### 3.4.2 同一本纯物理完整成本账本 `FullCostLedger` 与三态分离（严禁重复计费）

在 `CausalArchive` 新增 `process_cost_ledger` 表与内存视图，先彻底解决两个数学混账问题：

1. **消除精度与计算费用的重复计费**：
   - `FullCostLedger` **仅核算纯物理与交互资源开销**，原始费用向量为：
     $$\text{raw\_res} = (\text{wall\_ms},\; \text{gpu\_chunks},\; \text{ext\_bytes},\; \text{api\_calls})$$
     （显式剔除 `nats_error`！）。预测误差保留在两处各自明确的数学语义位置：**可靠度合同容差 $\varepsilon_{\text{tol}}$**（`Realization` 是否达标）以及**决策用途损失 $J$**（计算 $\Delta J_{\text{use}}$）。
   - **决策损失与物理资源单位显式分离（防伪货币换算）**：物理资源 $\text{raw\_res}$ 与决策用途收益 $\Delta J_{\text{use}}$ / 取证价值 $V(a)$ 属不可自然通约的多维目标，实盘记录同时落盘原始向量与 Pareto 边界；任何用于线上门控比较的换算权重 $(\lambda_t,\lambda_c,\lambda_b,\lambda_a,\beta_{\text{use}})$ 均作为显式可审计配置注入，严禁在底层账本内混同成无单位标量。
   - 纯资源标量换算为 $C_{\text{full}} = \lambda_t \cdot \text{wall\_ms} + \lambda_c \cdot \text{gpu\_chunks} + \lambda_b \cdot \text{ext\_bytes} + \lambda_a \cdot \text{api\_calls}$，同时随日志完整落盘 $\text{raw\_res}$ 与各权重 $\lambda$ 以便事后重算 Pareto 前沿。
   - **协方差样本选择与收缩校准防线**：`RealizationRouter` 对 $\{M_{\text{slow}}, M_{\text{law}}, M_{\text{gdn}}\}$ 估计相关残差协方差 $\widehat\Sigma_{\text{reg}}(c)$ 时，仅允许在**同条件与同上下文作用域切片内**累积在线残差样本（隔离历史换相/不同参与者混样），强制经由向对角先验的收缩估计 $\widehat\Sigma_{\text{shrink}} = (1-\gamma)\widehat\Sigma_{\text{emp}} + \gamma\,\mathrm{diag}(\widehat\Sigma_{\text{emp}})$ 与特征值正定下界钳制后再投入 $\boldsymbol\alpha^\top \widehat\Sigma_{\text{reg}}(c)\boldsymbol\alpha$ 与保留样本滚动验证，避免小样本病态协方差制造虚假的组合方差下降。
2. **严格分离知识的三重独立状态（`G_r(n) < 0` 绝不当作证伪依据）**：

| 正交状态轴 | 可选取值 | 唯一决定依据 | 与 `G_r(n)` 的关系 |
|---|---|---|---|
| **真实性 `truth_status`** | `VALID` / `SCOPED_SPLIT` / `FALSIFIED_REVOKED` | **只由真实证据与控制条件反例决定** | 与 $G_r(n)$ 正负**完全解耦**；一条正确但罕用的规律永不因此被标记为错误 |
| **调用资格 `call_status`** | `CALLABLE` / `DEFERRED_BY_BUDGET` | 查询合同的 $\varepsilon_{\text{tol}}$、`budget_ms` 与单次调用边际收益 | 若当前单步预算不足或替代实现更便宜，置为 `DEFERRED_BY_BUDGET` |
| **资源驻留 `residency`** | `HOT_COEVOLUTION` / `WARM_SQLITE` / `DORMANT_ARCHIVE` | 维护费用 $C_{\text{maint}}$、工作集槽位竞争及作为上游父规律的未来期权价值 | **$G_r(n) < 0$ 只触发降频、退出 32 槽热区（`residency` 降为 `WARM_SQLITE` / `DORMANT_ARCHIVE`）或更换执行方式**，绝不删除知识真实身份 |

- **摊还净收益实时核算**（在相同可靠性合同达标前提下比较完整资源节省，对应 `T7` 规格式 $G_r(n)$）：
  $$G_r(n) = \sum_{j=1}^{n} \Big( C_{\text{full}, j}^{\text{baseline\_no\_}r} - C_{\text{full}, j}^{\text{with\_}r} \Big) - C_{\text{discover}}(r) - C_{\text{maint}}(r, n)$$
  其中 $C_{\text{discover}}(r)$ 计入 SVD 拟合耗时、预演验证耗时与发现时耗费的外部资源；$C_{\text{maint}}(r, n)$ 计入在工作集评估与占据热槽位的维持成本。对高发现成本但具备跨任务复用潜力的父规律，保留**低维护态 `WARM_SQLITE` 驻留权**，待下游规律需要或上下文再次出现时按动态分辨率按需唤醒。
- **共同信用出口**：一次外部事件到达并产生净用途收益后（扣除实际发生的资源成本 $C_{\text{full}}$），以**守恒单回执（Single-Receipt Lineage）**按实际参与权重归属到：`shared_contact`（主干）、`PastPresentField`（热驻留偏好）、`GazeObjectPointer`（选对象/选接收者）、`LearnableAlifRhythm`（唤醒间隔），防止同一事件被多头重复奖励或相互推诿。

#### 3.4.3 串行非空存活守卫 `ViabilityGuard`

把 Lean [BlockD_RealizationAndLifeBridge.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/BlockD_RealizationAndLifeBridge.lean) 中修复后的串行存活算子 `viabilityOp`（安全动作集合非空且后继集合 `(Post s a).Nonempty`）落为每轮调度硬守卫，彻底根治类似 `15832 → 15859` 等待队列死锁的风险：

1. **界膜调度存活**：进入 `express` / `receive` 前核查待兑现合同队列；若 `pending >= capacity` 且不存在可由世界推进的活跃外部作业（无挂起在途请求或仅有陈旧已完成事件），必须确保至少一条非空后继动作可达（先退役陈旧槽或强制 `receive` 消解阻塞），绝不允许返回空后继死局。
2. **可塑性活性下限**：监控 `BudgetedAdamW` 的 `optimizer_alive_frac` 与 `mean_gate`；若 `alive_frac` 跌破安全警戒阈值，触发可塑性恢复保护（暂停低价值盲目更新或切换至低成本保守路由），避免身体陷入学习凝固死吸引态。
3. **显存/存储边界**：每次执行大块重计算（如 `M_gdn` 多块对比）前核查可用显存余量与 SQLite 页配额；超出 `budget_ms` 或显存余量不足时，合同路由器自动降级到 `M_slow` / `M_law` 保证闭环不断流。
4. **保底安全动作**：任何时刻若高阶组合或发现路径抛出数值异常/超时，自动回退到“只读冷静听读 + `M_slow` 估计 + 界膜安全等待”，保证连续生命流的轨迹永不中断。

---

## 4. 从 `cycle=16025` 切入第三步的渐进路线与验收标准

### 4.1 四阶渐进落地计划（向后兼容、可逐步回滚）

| 切刀阶段 | 核心改造内容 | 涉及主要文件 | 参数/状态变化 |
|---|---|---|---|
| **第零刀（只读影子接入准入闸门）** | 按 [V13 身体接入合同](../../lean/CGBAxioms/reviews/V13_BODY_HANDOFF.md) 在 `prepare_proposal_contact`、`_select_contact_draft`、`world_cycle_step` 与 `causal_use_value.begin/settle` 处挂入只读平数据影子观测（`shadowAdmit` 仅记日志）；验证同流同种子下影子开关关 vs 开对发射字节、接收者、S/P、权重、优化器、RNG、游标、经历与待结算信用完全一致，且模拟/过期/重复回执绝不入账 | [event_world_runtime.py](../../scripts/ib_local/event_world_runtime.py)、[navigation_joint_cycle.py](../../scripts/ib_local/navigation_joint_cycle.py)、[world_learning_cycle.py](../../scripts/ib_local/world_learning_cycle.py)、[causal_use_value.py](../../scripts/ib_local/causal_use_value.py) | **零行为改动、零参数修改**（仅作接入前只读确定性准入门槛） |
| **第一刀（最小核心闭环）** | 落地三层解耦的 `ProcessObject`（区分身份、`GenerativeSpec` 与局部 4 锚点视图）+ `PastPresentField` 动态槽调度（先以 24+8 策略起步）+ `ContextEnvelope(Ξ)` 统一；落地内部 `RealizationRouter`（`{M_slow, M_law, M_gdn}` 相关残差协方差校准与分离 `WorldCommit`）；落地 `ObstructionMaskLoop` 一期（同条件约束矛盾/环路障碍 → 开放未知 + 真实性修订与槽位释放） | [past_present_coevolution.py](../../scripts/ib_local/past_present_coevolution.py)、[shared_contact.py](../../scripts/ib_local/shared_contact.py)、[causal_relation_program.py](../../scripts/ib_local/causal_relation_program.py)、[event_world_runtime.py](../../scripts/ib_local/event_world_runtime.py)、[relation_discovery.py](../../scripts/ib_local/relation_discovery.py)、[shared_unknown_bindings.py](../../scripts/ib_local/shared_unknown_bindings.py) | **零新增神经网络参数**（保持 `31,574,872` 参数；`PastPresentField` 仅改变槽位投影与调度策略） |
| **第二刀（共同治理与完整成本）** | 落地 `BodyPlasticityRegistry`（收敛 `GazeObjectPointer` 与 `LearnableAlifRhythm` 更新通道至 `body_weight_update`）；落地纯资源 `FullCostLedger`、`truth_status / call_status / residency` 三态分离与 $G_r(n)$ 摊还；落地 `ViabilityGuard` 串行存活门控 | [body_weight_update.py](../../scripts/ib_local/body_weight_update.py)、[gaze_pointer.py](../../scripts/ib_local/gaze_pointer.py)、[learnable_alif_rhythm.py](../../scripts/ib_local/learnable_alif_rhythm.py)、[causal_archive.py](../../scripts/ib_local/causal_archive.py)、[alif_executive.py](../../scripts/ib_local/alif_executive.py) | 保留原有所有学习率与参数组，`state_dict` 对旧档向后兼容 |
| **第三刀（动态组合端口与高阶变换）** | 将 `relation_discovery` 的固定 6 切片/`MAX_PARENT_SLOTS=8` 替换为基于活跃 `ProcessObject.generative_spec` 的动态 DAG 端口；打通二阶机制变换对象（对应 `V1_HigherOrderCD.doTransform`）在工作集内的显式复用 | [relation_discovery.py](../../scripts/ib_local/relation_discovery.py)、[causal_relation_program.py](../../scripts/ib_local/causal_relation_program.py) | 升级 SQLite `discovered_relations` payload 版本，保留旧记录只读兼容迁移 |

#### 4.1.1 第零刀（Cut 0）精确源码锚点与零扰动回放规范

参照 [V13_BODY_HANDOFF.md](../../lean/CGBAxioms/reviews/V13_BODY_HANDOFF.md) 与 [body_port.py](../../lean/CGBAxioms/reviews/v13_body/body_port.py#L1-L113) 合同，实测核定现役 Python 四个锚点及只读影子切入要求如下：

1. **决策前只读采样锚点**（[event_world_runtime.py](../../scripts/ib_local/event_world_runtime.py#L451-L535) `prepare_proposal_contact` 与 [navigation_joint_cycle.py](../../scripts/ib_local/navigation_joint_cycle.py#L201-L232) `_select_contact_draft`）：
   - `prepare_proposal_contact` 调用 `prepare_recipients` 并在 `gp.select_action_recipients` 内消费 `engine.rng`，随后 `_select_contact_draft` 计算 `logits`/`probabilities`、调用 `choose(probabilities, stage='proposal')` 并写入 `self._joint_selection`（含 `selected`、`distribution`、`relation_identity`、`relation_version`、`budget`）。
   - **第零刀约束**：影子观测钩子只能挂在 `self._joint_selection` **生成之后**，仅抽取脱离计算图与引擎引用的纯数据快照喂给 `body_port.Frame` / `admit(..., shadow_only=True)` 并写入独立影子日志；严禁改写 `logits`、`probabilities`、`selected`、新增候选或消耗 `engine.rng`。
2. **行动后真实回执对账锚点**（[world_learning_cycle.py](../../scripts/ib_local/world_learning_cycle.py#L49-L135) `world_cycle_step` 与 [causal_use_value.py](../../scripts/ib_local/causal_use_value.py#L272-L395) `begin` / `settle`）：
   - `begin(engine, record)` 冻结 `engine.causal_use_pending`（`clock`、`prediction_event`、`prediction_update`、`unknown`、`participant_id`、`relation`、`choice`、`coordinate_hash`），`world_cycle_step` 在 `engine.world.take(...)` 后由 `info['membrane_batch']` 实收到达事件并经 `settle` 输出 `report`（含 `target_available`、`settlement_event`，`C2` 路另含 `finite_report['committed']`）。
   - **第零刀约束**：`settle_shadow` 仅在真实到达标志（`target_available=True` 或 `committed=True`）成立时构造唯一 `nonce` 与外部已见集合 `seen_nonces` 核对；`seen_nonces` 仅留在独立影子日志状态中，不得写入 `episodes`/`relations`/`causal_use_pending` 或篡改既有实际信用结算。
3. **同流同种子零扰动硬门槛**：在 `cycle=16025` 存档副本上运行“影子关闭 vs 影子开启”同输入流同种子对比回放（含保存–重载及挂起回执中断恢复），必须验证发射字节、选择接收者、S/P、神经网络权重、优化器状态、RNG 状态、世界游标、经历记录与待结算实际信用**逐位完全一致**，且所有过时版本、超预算、重复 `nonce` 与无回执回答提议均在独立诊断日志中被正确拦截。

### 4.2 `cycle=16025` 零丢失迁移合同

从 `F:\mengli-context-compositional-15957-20261205\body\last.pt.gz` 加载时必须满足：

1. **`state_dict` 严格兼容加载**：全部 `31,574,872` 神经网络权重、H-Net 路由状态、Fast-Table、`encoder_subspace_metric` 16 个锚点、`BudgetedAdamW` 20 个参数组（动量 `exp_avg`、二阶矩 `exp_avg_sq` 与步钟）**原样继承，零重置**；不改动原存档文件，所有实验在副本目录执行。
2. **`PastPresentField` 平滑迁移**：原有 `32` 槽中保留最近/最高效的 `24` 个 `EPISODE` 锚点；第 `24..31` 槽在首个激活周期从已有 `active` 规律（如 `disc_rel:3`、`disc_rel:11`、`disc_rel:16`）与挂起未知按 `G_r(n)` / 冲突紧迫度自动装入，支持热退回 `32` 全经历模式。
3. **SQLite 增量扩展**：在 `CausalArchive` 中仅采用 `CREATE TABLE IF NOT EXISTS` 新增 `process_cost_ledger` 与 `realization_calibration` 等增量表；对既有 `discovered_relations`（20 条历史记录）**严禁伪造 `cost_discover = 0` 后直接宣称正净收益**，必须显式标记 `discovery_cost_unknown = True`（并按 `epoch=migration_16025` 分层：旧规律仅统计迁移后的增量节余与维持费，新规律从发现步起全额计入 `cost_discover`），同时保持 `SQLite quick_check = ok` 与零数据丢失。

### 4.3 第三步硬验收标准与明确证伪判据

第三步实盘检验不以单一 MSE 微降作为成功标志，必须同时满足**工程健康判据**与**整圈动力学因果判据**：

#### 工程与守恒硬门槛
- `restore_exact = true`（零更新保存–重载逐元素校验通过）；`nan_rows = 0`；`SQLite quick_check = ok`。
- `peak_vram <= 2.8 GiB`（在 `4 GiB` WDDM GPU 上稳定运行，无 OOM 或块碎片崩溃）。
- 零回归破坏：既有核心回归套件（11 套 `112` 用例及新增统一闭环单测）`100%` 通过。

#### 理论硬判据（必须出现跨环节共同变化）
1. **摊还完整成本收益**：在未见过的妈妈变条件复现语境与书页混合任务中，对比“关闭新规律/仅 `M_gdn`”对照组，在相同预测准确率/回复质量下，**总求解全成本（`wall_ms` + `gpu_chunks` + `ext_bytes`）实现净下降且代表性规律 `G_r(n) > 0` 交叉超越发现与维持费用**。
2. **多实现路由真实分工与相关方差对齐**：`RealizationRouter` 表现出随任务难度动态切换 `M_slow` / `M_law` / `M_gdn` 的可观测曲线；多机组合预测方差按 $\boldsymbol\alpha^\top \widehat\Sigma_{\text{reg}}(c)\boldsymbol\alpha$ 严格匹配真实到达残差，且内部 `Imagine` 与外部 `WorldCommit` (`Act`) 边界清晰。
3. **障碍→提问→修订→行动整圈联动**：实盘日志可完整追踪至少多例因果闭环链条：**同条件约束矛盾/周期障碍（而非单纯反向向量）→ 自动生成对应分隔端口 `UNKNOWN` → 经 $V(a)>0$ 过滤后执行 `WorldCommit` → 实收妈妈回应 → 区分真实性修订与 `residency` 退槽降频 → 改写下一拍 `forecast`、对象选择与语言表达。**

#### 明确证伪与回滚触发条件
若出现以下任一情况，立即判定当前切刀失败、阻断合并并回滚调参或重审设计：
- 新精化打开后，16KB 英文 NLL 或 64 锁定事实 MSE 相比 `cycle=16025` 出现持续退化（超过 `+3%`）；
- `optimizer_alive_frac` 持续下跌或梯度范数异常放大导致参数漂移失稳；
- 障碍检测器产生大量无效伪冲突（超过 `70%` 被 `V(a) <= 0` 拒绝或实收证伪率为零），造成额外算力与 API 净亏损；
- `waiting_count` 再次出现界膜死锁或峰值显存突破 `2.8 GiB`。

---

## 5. 理论—Lean—身体三向映射与诚实开放边界

| 理论义务 / 边界 | Lean 4 形式化落点 | 精化后身体对应机制 | 诚实承认的有限资源近似与开放边界 |
|---|---|---|---|
| **T1 / T2**：混合空间、高阶过程、融合 $\omega$QBS、概率单子/Beck 律与混合递归双极限 | `V1_*`、`V1B`、`V1C_OmegaQBSAndCertifiedExec`、`V1C_OrderedPartiality`、`V1D`、`V1E`、`V3–V5`（`mixed_recursive_solution`、`semanticEditCategory`、`recursiveGround_lfp_change`、`V5_ConcreteRecursiveChange`）、`V7–V8`（`normalizedSpace`、`V8_PartialProbabilityBeck.distribute`）、`V10`（`Retraction`/`migrate`/`inventBounded`/`Capabilities`、`V10_DomainBridge`） | `ProcessObject`（`Identity + GenerativeSpec + LocalChart` 三层解耦）+ `PastPresentField` 动态槽调度 + 保持兼容的动态 DAG 端口分化/注册（`TypedEditCategory` + `V10.Capabilities`/`Retraction`） | 身体端以有限 `slots=32` 与有限拓扑深度近似无限 $D$；Lean 内已证毕 `P`、Beck 律 `distribute` 与 $D\simeq B+(D\times D+(\mathcal S D)^D)$，同时证明 `distribute_not_surjective` 且 `V9_SemanticComputabilityBoundary` 标定非可计算 $\Delta$ 极限 |
| **T4 / B5 / B6**：外生上下文接线与观测/干预/反事实三分 | `Core`（`CausalProcess`/`OpenProcess`）、`BlockA`（`TwoVarSCM`）、`V1C`（`obs_realization_not_implies_do_realization`/`do_realization_not_implies_cf_realization`）、`V1C_AbductiveCounterfactual`、`V1D`（`CfAbductRealization`/`do_realization_not_implies_abduct_cf_realization`） | `ContextEnvelope Ξ` + `shared_contact` 同父变词/换对象 `ceteris paribus` 配对 + `Imagine` / `WorldCommit` 分离 | 在自然生活流中无法任意克隆世界历史，主要依赖共享已读前缀与潜邻域控制变量近似 |
| **T5 / B11 / B12**：结构化时间压缩、原语计费、受限访问与协议学习 | `BlockB`（`CanonicalAffineMod`/`QueryTree`）、`V1C`（`OpStepMachine`/`LegalTrace`/`fastAffineOpMachine`/`queryTreeOpMachine`）、`V1D`（`InputRestrictedMachine`/`inputRestricted_zero_reads_constant`/`incModSum_beats_fullModSum`）、`V11_ProtocolBridge`（`compiled_table_correct`/`registered_step_unknown_mass_zero`/`same_transcript_no_universal_resolver`） | `M_law` 与 `M_gdn` 在同一查询合同下竞争，规律对独立随机噪声/未探索动作自动给零权并退回读取或提问 | 当前仿射低秩规律与有限协议转移表仍非图灵完备程序合成；受限观测同轨迹不可辨别界限制任意外推 |
| **T6 / B3 / B7**：拼接障碍驱动掩码、外微积分曲率、主动探针与非单调修订 | `BlockC`（`overlap_conflict_no_global`/`triangle_pairwise_sat_no_global`/`closedLoopRevisionStep`）、`V1D`（`d1_d0_eq_zero`/`nonzero_d1_no_potential`/`noncomm_world_consistent_nonzero_commutator`）、`V9_EvidenceEdit`/`V9_ActiveProbe`/`V10_InstitutiveSchema`（`legacy_collision`/`invented_breaks_collisions`） | `ObstructionMaskLoop`：同条件约束矛盾、局部三元环路障碍与碰撞证据触发分离端口未知/新能力分化 + 区分合理合力反向、非交换和乐与条件更新 | 高阶情境性循环优先覆盖高频子图；`V10` 新维度合成受限于显式提供的观测原语与搜索预算上限 `cap` |
| **T3 / T7 / B8 / B10 / B13 / B16**：合同多实现、目标规划、变化代价与纯资源摊还 | `Core`/`BlockD`、`V1D`（`incModSum_beats_fullModSum`）、`V9_ChangeCost`（`changed_cells_lower_bound`/`no_strict_gain_for_flat_broadcast`）、`V10_Budget`、`V12_GoalDirectedTool`（`success_is_observed_scoped_and_paid`/`first_action_outside_scope_never_invoked`） | `RealizationRouter`（收缩校准 $\widehat\Sigma_{\text{shrink}}(c)$）+ 目标驱动证据少步规划 + 纯资源 `FullCostLedger` + `truth/call/residency` 三态分离 + `discovery_cost_unknown` | 统一资源权重属于调度策略，须保留多维资源前沿；`V12` 目标规划额外使用显式先验文法，遇失配仍回退预算内重探索 |
| **T8 / B14 / B15**：统一变化动力学、可塑性、影子门控与串行非空可存活核 | `BlockD`（`viabilityOp`/`viabilityKernel_invariant`/`viabilityKernel_exists_infinite_trajectory`）、`V1D`/`V1E`（`TypedEditCategory`/`changePullback_comp`/`reversePullback_beats_forwardEval`）、`V13_ShadowActionContract`（`weight_unit_exact`/`shadowAdmit`/`accepted_scope`/`accepted_answer_has_fact`/`live_dispatch_is_disabled`） | `BodyPlasticityRegistry`（`BudgetedAdamW` 作为连续局部二次变分实现）+ 规律↔GDN 双向共演化 + 分解反向表格拉回信用 + `ViabilityGuard` 四重守卫 + 第零刀只读影子开关闸门 | 权重提议不等于执行授权；`V13` 影子闸门检查单次/有限视界快照、预算与真实回执，实盘接入前须经复制存档零扰动回放认证 |

---

## 6. 上下双向夹逼闭环：从第三步实盘反馈反推下一代理论（`V14+` 研究雷达）

坚持研究总方法论的**上下双向夹逼**：上层 Lean 4 `V1–V13` 为第三步实盘身体划定数学结构、接口安全与成本边界；反过来，第三步从 `cycle=16025` 实盘跑出的真实失败模式、数值摩擦与突破现象，必须持续向上提出新的理论与证明问题，牵引下一轮形式化演化（“理论→数学→身体→世界反馈→新理论”）：

1. **非平稳世界流下的近似溯因与遗忘边界（反哺 `V1C` / `V4`）**：现役身体只有 480B 跨块重计算窗与有限 `slots=32`，面对妈妈变条件复现与长周期概念漂移，实盘误差怎样制约有限样本经验协方差与局部溯因反事实的可靠性？需从实盘残差分布导出带时间贴现/非平稳漂移项的新收缩边界定理。
2. **无预设先验文法时的在线原语与特征发现（反哺 `V10` / `V12`）**：`V10`–`V12` 在 Lean 中以显式给出的特征配方和 `48` 变体文法为起点；实盘里 32 层 GDN 与 `shared_contact` 在连续潜空间碰撞中动态涌现候选切方向（`word_diff` / `responder_diff`）时，如何把连续潜表示分歧形式化为合法候选原语生成器并证明其误差可控？
3. **离散规律与连续 GDN 双向共演化的压缩与稳定条件（反哺 `V1E` / `V5`）**：当 `PastPresentField`（`24+8`）同时承载 `EPISODE` 与 `LAW`/`UNKNOWN` 并经 `ReadParticipation` 双向改写注意力接触时，在什么具体耦合李雅普诺夫/收缩条件下既能放大有用复用收益，又不会锁死可塑性或滑入假正交吸引子？
4. **多维物理成本 Pareto 前沿的在线自标定（反哺 `V9_ChangeCost` / `V13`）**：实盘运行同时受 `4 GiB` WDDM 显存上限、`wall_ms`、字节开销与妈妈对话打扰频次的多重挤压；需要用第三步实测的真实能耗与节余曲线，建立比固定单标量权重 $\lambda$ 更自然的多维自适应价格/门控法则。
