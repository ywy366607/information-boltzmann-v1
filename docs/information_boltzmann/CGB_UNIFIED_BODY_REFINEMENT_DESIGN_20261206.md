# 梦漓：统一身体精化设计书（第二步：现役 32 层身体源码审计与收敛方案）

> **设计红线**：理论指导身体怎样消掉割裂，但绝不机械翻译成“一比一外挂新神经网络模块”。严守 `2026-11-28` 五行闭环回退边界，从现役 `cycle=16025` 活身体出发，在复用已有 `31,574,872` 参数主干与零额外结构割裂的前提下完成统一精化。

---

## 1. 文档定位、基线事实与不可违背边界

### 1.1 文档定位

本设计书是三步总路线中的**第二步交付物**：在第一步完成“开放高阶生成因果域理论 V0 规格 + Lean 4 `V1` 上下汇合三模块 + Step 1B 五处真实性封口与具体笛卡尔闭 QBS 模型”的基础上，对照统一理论核对现役 32 层 Python 身体源码进行根因审计，给出可从 `cycle=16025` 活身体渐进落地的**四支柱统一精化方案**与**第三步实盘检验/证伪标准**。

按项目命名规范：梦漓周围的生存与交互小世界统称为**环世界（Umwelt）**，身体与外界相接的单一 UTF-8 字节边界端口称为**界膜（Membrane）**，共读书页与状态镜映构成的可观测窗口称为**视界（Horizon）**。

### 1.2 第一步理论与 Lean 基线（已锁盘推仓）

- **理论规格**：[CGB_OPEN_GENERATIVE_CAUSAL_DOMAIN_V0_20261205.md](CGB_OPEN_GENERATIVE_CAUSAL_DOMAIN_V0_20261205.md)（`T1–T8`、`B1–B16` 与四处身体割裂收敛原则）。
- **已验证 Lean 内核**（提交 `52b568c`，零 `sorryAx`、零未登记 `axiom`、仅依赖基础公理 `propext` / `Classical.choice` / `Quot.sound`）：
  - `CGBAxioms.GenerativeCausalDomain` 共 `9` 个模块、`602` 条声明：[Core.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/Core.lean)、[BlockA_CausalWiring.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/BlockA_CausalWiring.lean)、[BlockB_TimeCompression.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/BlockB_TimeCompression.lean)、[BlockC_GluingAndRevision.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/BlockC_GluingAndRevision.lean)、[BlockD_RealizationAndLifeBridge.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/BlockD_RealizationAndLifeBridge.lean)、[V1_HybridMeasureBridge.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1_HybridMeasureBridge.lean)、[V1_HigherOrderCD.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1_HigherOrderCD.lean)、[V1_DirectedBilimit.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1_DirectedBilimit.lean)、[V1B_QBSModel.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1B_QBSModel.lean)。
  - **全库审计汇总**：`145` 个受审模块、`7,949` 条声明、`5,091` 条定理，`Non-foundational count: 0`。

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

### 3.1 支柱一：统一工作对象 `ProcessObject` 与 `PastPresentField` 共享共演化槽

#### 3.1.1 统一对象结构

在 `CausalArchive` 与工作集边界引入轻量句柄 **`ProcessObject`**（纯数据结构 + SQLite 索引映射，零神经网络参数），作为经历、发现规律、开放未知与二阶变换的**共同工作对象**：

```text
ProcessObject:
  obj_id: str                  # "ep:<eid>" | "law:<rid>" | "unk:<uid>" | "xform:<tid>"
  kind: Enum                   # EPISODE | LAW | UNKNOWN | TRANSFORM   (对应 HybridSpace 离散分支)
  version: int                 # 单调版本号，任何修订/分裂/撤销立刻递增
  ctx_scope Ξ:                 # 统一因果上下文身份（消除三处上下文分裂）
    parent_event_ids: tuple[str, ...]
    workset_anchors: tuple[tuple[int, int], ...]   # (slot_id, version)
    participant_id: str        # "mother" | "book" | "tool:calculator" | "open"
    span_bounds: tuple[int, int]
  anchor_quad: Tensor[4, d_raw] # 映射到编码器潜空间的 4-锚点标准表示
  cost_ref: str                # 指向 FullCostLedger 的条目键
```

#### 3.1.2 直接复用 `body.coevolution`（`PastPresentField`，`slots=32, rank=32`）

**不改变 `anchors[4, 32, width]`、`slots_id`、`versions`、`valid`、`preference` 与 `key`/`bind`/`memory_ffn` 参数维度（零模型架构破坏，参数量零增加）**：

- **槽位动态配额**：现有 `32` 个槽位保持总容量不变，划分为 `24` 个经历锚点槽（`EPISODE`）+ 最多 `8` 个活跃规律/开放未知槽（`LAW` / `UNKNOWN`，按需动态抢占，空闲时退回给经历）。
- **统一 4-锚点编码规范**（确保 `encoder(anchors)` 语义兼容 `PastPresentField.prepare()`）：
  - `EPISODE`：保持现有 `(source, action, mother_next, internal_next)` 不变。
  - `LAW`：`(mu_cond_raw, action_probe_raw, pred_delta_raw, residual_probe_raw)`——其中 `mu_cond_raw`、`action_probe_raw` 为规律作用域中心与作用增量原型，`pred_delta_raw` 与 `residual_probe_raw` 分别编码规律典型预测偏移及其受压边界方向。
  - `UNKNOWN`：`(premise_source_raw, premise_action_raw, rival_outcome_a_raw, rival_outcome_b_raw)`——把“同一条件/动作下相互打架的两个局部预测端点”直接作为工作记忆锚点喂入 32 层主干。
- **因果上下文 $\Xi$ 统一**：
  - [shared_contact.py](../../scripts/ib_local/shared_contact.py#L101) 的 `workset(model, anchors)`、[`observed_context`](../../scripts/ib_local/shared_contact.py#L33)、[relation_discovery.py](../../scripts/ib_local/relation_discovery.py) 与 [causal_relation_program.py](../../scripts/ib_local/causal_relation_program.py) 共享同一个 `ContextEnvelope(Ξ)` 对象；`shared_contact.forecast` 与 `expression_logp` 在计算字节概率与后果预测时，直接读取 `PastPresentField` 中的激活 `LAW`/`UNKNOWN` 槽。
  - **自然打通的逆向收益**：`PastPresentField.prepare()` 已自带 `ReadParticipation`（[past_present_coevolution.py](../../scripts/ib_local/past_present_coevolution.py#L71-L76)）。当一条规律或未知放进共演化槽参与 `calm_sensory_piece` 与 `shared_contact` 时，**语言预测梯度与后果预测梯度自动通过 `bias = preference` 回传给该规律/未知的保留信用**，无需单设 HyperNetwork。

---

### 3.2 支柱二：统一多实现合同路由器 `RealizationRouter`

对照 Lean `Core.CausalQueryContract` 与 `Core.ExecMachine`，废除“GDN 永远当老师、直接 MLP 永远当学生、两者靠写死 `act_gate` 硬加权”的分裂局面，把所有世界预测与规划实现统一纳入 **`RealizationRouter`**：

#### 3.2.1 查询合同与四类平等实现机 `ExecMachine`

每次因果查询统一封装为合同：

```text
QueryContract:
  query_id: str
  source_raw: Tensor
  action_raw: Tensor
  ctx_scope: ContextEnvelope   # 共享外生上下文 Ξ
  eps_tol: float               # 允许误差上界 ε
  budget_ms: float             # 单步算力时间预算 b_time
  budget_ext: int              # 允许外部字节/API 预算 b_ext
```

同一查询合同下注册四台平等实现机（先复用现役函数，零新增骨干参数）：

| 实现机编号 | 底层现役函数 | 估算开销 `(cost_ms, cost_ext, cost_vram)` | 输出结构 |
|---|---|---|---|
| **`M_slow`** | `long_predictor + mother_from_boundary`（[causal_relation_program.py](../../scripts/ib_local/causal_relation_program.py#L725-L729)） | 极低（`< 0.5 ms`, `0 ext`, 零块重算） | `(mean_slow, var_cal_slow)` |
| **`M_law`** | `M_slow + predict_discovered + RelationBank/posterior`（[causal_relation_program.py](../../scripts/ib_local/causal_relation_program.py#L730-L839)） | 低（`1–3 ms`, `0 ext`） | `(mean_law, scale2_posterior, var_cal_law)` |
| **`M_gdn`** | `shared_contact.forecast`（[shared_contact.py](../../scripts/ib_local/shared_contact.py#L305-L340)，480B 跨块 GDN + `PastPresentField` 共演化槽） | 中高（随 `condition_bytes` 与 `activation_chunks` 增长，`0 ext`） | `(mean_gdn, var_cal_gdn)` |
| **`M_world`** | 真实边界动作发射与回执等待（`UnifiedWorldPort` + `Mother` / `Calculator` / `Book`） | 高（数秒至数十秒 + `ext_bytes` / API 配额） | 真实到达标签 `y_real` |

#### 3.2.2 因果对齐的预到达世界校准账本（防 `B13` 一致性幻觉）

- 每台实现机 $i \in \{\text{slow}, \text{law}, \text{gdn}\}$ 按参与者/上下文桶 $c$ 维护严格**基于真实到达结果 `y_real` 的指数滑动残差方差** $\hat\sigma_i^2(c)$ 与近期真实预测误差 EMA（只在 `shared_contact` 或 `event_world_runtime` 实收到 `y_real` 时滞后更新，**绝不以实现机彼此之间的一致性替代对世界的正确性**）。
- 废除 [event_world_runtime.py](../../scripts/ib_local/event_world_runtime.py#L225-L229) 中仅凭 `act_gate` 混合均值的做法：在所有激活且满足预算的实现机集合 $\mathcal A(q) = \{i : \text{cost}_i \le b\}$ 中，按**校准精度加权**：
  $$\hat\mu_*(q) = \frac{\sum_{i\in\mathcal A} w_i \hat\mu_i}{\sum_{i\in\mathcal A} w_i},\quad \hat\sigma_*^2(q) = \left(\sum_{i\in\mathcal A} w_i\right)^{-1},\quad w_i = \frac{\mathbf{1}[\text{veto}_i=0]}{\hat\sigma_i^2(c) + \delta_0}$$
- **统一排位翻转升级（替代固定 `full_search_every=8` 与孤立 `three_tier_gate`）**：
  - 先用轻量池 $\{M_{\text{slow}}, M_{\text{law}}\}$ 计算候选动作上界 $V_{\max}$ 与次优差距 $\Delta V_{12} = V_{(1)} - V_{(2)}$。
  - 若由 $\hat\sigma_{\text{law}}^2(c)$ 导出的预期排序翻转风险 $L_{\text{flip}} = \mathbb E[\max(0, Z_{\text{rem}} - \Delta V_{12})] > c_{\text{gdn}}$（且 `budget_ms` 允许），才触发 $M_{\text{gdn}}$ 跨块重演精算；只有当包含 $M_{\text{gdn}}$ 后仍未分胜负且 $V(a) > 0$（见支柱三），才升级到 $M_{\text{world}}$ 外部发声/提问。
  - **周期校准保底**：为防止冷启动盲区，仅保留低频随机/周期性锚点校准抽样（不再假设某种实现天生永远是老师；哪台在真实 `y_real` 下的 $\hat\sigma_i^2(c)$ 更低，哪台在合同路由中的精度权重就更高）。
- **发现器残差重定锚**：[relation_discovery.py](../../scripts/ib_local/relation_discovery.py#L235-L238,L451-L455) 记录真实到达时最优可用基础实现的基准（当 `M_gdn` 运行时记录 `y - mean_gdn`，否则记录 `y - mean_slow`），使新发现规律仅在能压缩“当前身体最准确快/慢实现仍未解释的残差”或提供更低全成本替代实现时才准入。

---

### 3.3 支柱三：拼接障碍驱动的因果掩码与非单调修订闭环 `ObstructionMaskLoop`

用 Lean `BlockC` 的三步闭环替换现役分散在三处的“按模长提问题 + 孤立切割 + 零星阈值触发”：

#### 3.3.1 两类拼接障碍的统一显式检测

在预测、局部推理与实收对账边界运行统一障碍检测器 `detect_obstruction()`：

1. **类型一（重叠直接冲突 `Type1OverlapConflict`）**：
   - **跨实现冲突**：在相同上下文 $\Xi$ 下，两个未冻结实现机（如 $M_{\text{gdn}}$ 与 $M_{\text{law}}$）或发行时预览 `issue_pred` 与新上下文 `arrival_pred` 的标准化分歧超过阈值：
     $$D_{ij}(\Xi) = \frac{\|\hat\mu_i - \hat\mu_j\|^2}{d_{\text{lat}}(\hat\sigma_i^2 + \hat\sigma_j^2)} > \tau_1$$
   - **同作用域规律对撞**：[relation_discovery.py](../../scripts/ib_local/relation_discovery.py#L170-L221) 执行中，两个同时命中的 `active` 规律给出反向偏移（$\langle\Delta_a, \Delta_b\rangle < -\eta \|\Delta_a\|\|\Delta_b\|$），或新实收结果与活跃规律预测反号（`proj < -0.25 * shift_norm2`）。
2. **类型二（局部可满足但全局不可实现 / 情境性障碍 `Type2ContextualObstruction`）**：
   - 检查三元组循环 `(participant p, context c, action a)` 与 [shared_contact.py](../../scripts/ib_local/shared_contact.py#L557-L586) 积累的对比信号：当各局部边缘配对（如同一收件人不同词 `word_diff`、同词不同收件人 `responder_diff`、同族继承子事实）分别看似局部拟合良好，但条件组合预测闭环残差持续显著大于各边误差之和（或 `question_evidence_chain` 连续停滞伴随 `contradiction_pressure` 抬升）时，判定为**隐藏条件/作用域缺失或跨对象干预混淆**。

#### 3.3.2 障碍开放未知与成本敏感取证过滤

- **障碍 → 分离端口绑定 `open_unknown_from_obstruction`**：
  - 不再按 `shift.norm()` 盲选 `Port.MOTHER`，而是依据冲突发生的具体差异轴决定开放哪一个端口：
    - 同行动在不同背景/书页片段上反转 → 开放 `Port.CONDITION`（或细化 `scope`）；
    - 同背景在不同措辞 `word_diff` 上未分清 → 开放 `Port.ACTION`；
    - 同话语在不同收件人 `responder_diff` 上冲突 → 开放 `Port.PARTICIPANT`；
    - 新处境下后果自身完全出人意料 → 开放 `Port.MOTHER` / `Port.RESPONSE`。
  - 同时严格保留**无矛盾前提下的主动探索分支**（当无冲突但信息增益指标高且未曾覆盖时，保留 `causal_use_value.information` 驱动边界试探），避免变成只会被动修错的保守系统。
- **取证价值过滤**：无论是障碍诱导的还是无矛盾探索产生的未知 $u$，一律通过统一取证值过滤（对应 `BlockC.contradiction_not_implies_positive_value`）：
  $$V(a \mid u) = \Delta J_{\text{use}}(u, a) - C_{\text{full}}(a) > 0$$
  若询问/实验的预期全成本 $C_{\text{full}}(a)$ 高于预期用途收益增量，直接将问题记入**挂起/推迟队列**（不硬发声抢占界膜带宽）。

#### 3.3.3 原子化非单调修订步 `closed_loop_revision_step`

实收证据 `y_real` 到达并经 `question_evidence_chain.evaluate_evidence_admission` 归属核验后，由同一个修订算子原子化联动四个现有表/状态（不再各自离散写入）：

1. **精化/增精**：收益严格为正且无反例 → 收缩该规律 `var_cal`、累加 `FullCostLedger` 正收益、更新 `UnknownBindings` 支持集与版本。
2. **局部分裂 + 路由否决**：若出现局部反例切割（`counterexample_split`）→ 写入半空间 `scope_cuts`，**同步**刷新 `three_tier_gate.WaterSubspaceSketch.mark_veto()` 与 `RealizationRouter` 局部桶校准，禁止 `M_slow` / `M_law` 在该切割邻域继续盲信。
3. **级联失效与整条撤销（非单调删减）**：当完整复用净收益 $G_r(n) < -\theta_{\text{rev}}$ 或反转达阈值 → 撤销该规律，按父依赖拓扑冻结所有依赖它的子规律，`evaluate_relations` 自动屏蔽，并**立即释放其在 `PastPresentField` 中的共演化槽位**，同步推进 `ProcessObject.version += 1`。

#### 3.3.4 动态有向图端口（收口手工 6 切片写死）

在后续第三刀中，将 [relation_discovery.py](../../scripts/ib_local/relation_discovery.py#L114-L148) 的固定 6 切片与 `MAX_PARENT_SLOTS=8` 替换为**基于当前工作集内活跃 `ProcessObject` 的动态端口序列**：基础条件/动作端口 + 活跃父对象坐标 + 来自 `shared_contact` 的成对差异切方向（`word_diff` / `responder_diff`）。规律不再按创建时钟死顺序扫描，而是按拓扑依赖顺序只在交叠上下文作用域内执行。

---

### 3.4 支柱四：共同信用、完整成本账本 `FullCostLedger` 与串行存活守卫 `ViabilityGuard`

#### 3.4.1 统一可塑性注册表 `BodyPlasticityRegistry`

**保留局部动力学与时间尺度分化**（`GazeObjectPointer` 的注意力与地址映射需要较快跟踪，`LearnableAlifRhythm` 的 10 个节律标量需要与脉冲跨度对齐），但彻底终止“四个裸 `Adam` + 绕行 `opt.step()`”的治理割裂：

- 所有含参子模块（`body.base` / `encoder` / `GazeObjectPointer` 含 `_dual_channel`、`_seq_head`、`_other_world_model` / `LearnableAlifRhythm`）必须通过 [body_weight_update.py](../../scripts/ib_local/body_weight_update.py) 的 **`BodyPlasticityRegistry`** 登记各自分化 `param_group`（保留各自 `lr`、动量配置）。
- **每一步真实参数写入必须经由统一 `protect_body_update` + `step_optimizer`**：统一计数、统一梯度有限性/范数审计、统一接受 `encoder_subspace_metric` 漂移检查与 `plasticity_contract` 可塑性观测；`GazeObjectPointer` 隐藏在 `__dict__` 里的 `_dual_channel` / `_seq_head` 纳入统一快照与参数组审计（向后兼容旧档加载）。

#### 3.4.2 同一本完整成本账本 `FullCostLedger`（真实对接 `T7` 摊还收益）

在 `CausalArchive` 新增 `process_cost_ledger` 表与内存视图，统一记录每个 `ProcessObject` 的原始多维费用与可校准标量折算值：

- **原始费用向量（不丢结构维度）**：`raw = (wall_ms, gpu_chunks, ext_bytes, api_calls, nats_error)`。
- **可审计统一换算成本**：$C_{\text{full}} = \lambda_t \cdot \text{wall\_ms} + \lambda_c \cdot \text{gpu\_chunks} + \lambda_b \cdot \text{ext\_bytes} + \lambda_a \cdot \text{api\_calls} + \lambda_e \cdot \text{nats\_error}$（各 $\lambda$ 随日志显式落盘，供审计回放重算不同权重下的 Pareto 前沿，杜绝暗箱常数调参）。
- **摊还净收益实时核算**（精确实现理论规格式 $G_r(n)$）：
  $$G_r(n) = \sum_{j=1}^{n} \Big( C_j^{\text{baseline\_no\_}r} - C_j^{\text{with\_}r} \Big) - C_{\text{discover}}(r) - C_{\text{maint}}(r, n)$$
  其中 $C_{\text{discover}}(r)$ 计入 SVD 拟合耗时、预演验证耗时与发现时触发的外部查询成本；$C_{\text{maint}}(r, n)$ 计入每次在工作集评估/占据 `PastPresentField` 槽位的维持与重读成本。
- **准入与信用统一出口**：
  - 只有 `G_r(n)` 呈现正摊还趋势的规律才能晋升进 `PastPresentField` 高价值工作槽；
  - 一次外部事件到达后产生的净信用（来自 `finite_U` / 实收后果 / 表达后用收益扣除实际发生的全成本），以**守恒单回执（Single-Receipt Lineage）**按实际参与权重归属到：`shared_contact`（主干）、`PastPresentField`（参与 `ProcessObject` 偏好）、`GazeObjectPointer`（选对象/选接收者）、`LearnableAlifRhythm`（唤醒间隔），防止同一事件被多头重复奖励或相互推诿。

#### 3.4.3 串行非空存活守卫 `ViabilityGuard`

把 Lean [BlockD_RealizationAndLifeBridge.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/BlockD_RealizationAndLifeBridge.lean) 中修复后的串行存活算子 `viabilityOp`（安全动作集合非空且后继集合 `(Post s a).Nonempty`）落为每轮调度硬守卫，彻底根治类似 `15832 → 15859` 等待队列死锁的风险：

1. **界膜调度存活**：进入 `express` / `receive` 前核查待兑现合同队列；若 `pending >= capacity` 且不存在可由世界推进的活跃外部作业（无挂起在途请求或仅有陈旧已完成事件），必须确保至少一条非空后继动作可达（先退役陈旧槽或强制 `receive` 消解阻塞），绝不允许返回空后继死局。
2. **可塑性活性下限**：监控 `BudgetedAdamW` 的 `optimizer_alive_frac` 与 `mean_gate`；若 `alive_frac` 跌破安全警戒阈值，触发可塑性恢复保护（暂停低价值盲目更新或切换至低成本保守路由），避免身体陷入学习凝固死吸引态。
3. **显存/存储边界**：每次执行大块重计算（如 `M_gdn` 多块对比）前核查可用显存余量与 SQLite 页配额；超出 `budget_ms` 或显存余量不足时，合同路由器自动降级到 `M_slow` / `M_law` 保证闭环不断流。
4. **保底安全动作**：任何时刻若高阶组合或发现路径抛出数值异常/超时，自动回退到“只读冷静听读 + `M_slow` 估计 + 界膜安全等待”，保证连续生命流的轨迹永不中断。

---

## 4. 从 `cycle=16025` 切入第三步的渐进路线与验收标准

### 4.1 三刀渐进落地计划（向后兼容、可逐步回滚）

| 切刀阶段 | 核心改造内容 | 涉及主要文件 | 参数/状态变化 |
|---|---|---|---|
| **第一刀（最小核心闭环）** | 落地 `ProcessObject` + `PastPresentField`（24 经历 + 8 规律/未知配额）+ `ContextEnvelope` 统一；落地 `RealizationRouter`（接管 `M_slow` / `M_law` / `M_gdn` / `M_world` 精度加权与因果校准方差）；落地 `ObstructionMaskLoop` 一期（跨实现/同域冲突检测 → 开放未知 + 原子修订/槽位释放） | [past_present_coevolution.py](../../scripts/ib_local/past_present_coevolution.py)、[shared_contact.py](../../scripts/ib_local/shared_contact.py)、[causal_relation_program.py](../../scripts/ib_local/causal_relation_program.py)、[event_world_runtime.py](../../scripts/ib_local/event_world_runtime.py)、[relation_discovery.py](../../scripts/ib_local/relation_discovery.py)、[shared_unknown_bindings.py](../../scripts/ib_local/shared_unknown_bindings.py) | **零新增神经网络参数**（保持 `31,574,872` 参数；`PastPresentField` 仅改变槽位内容编码与读取逻辑） |
| **第二刀（共同治理与完整成本）** | 落地 `BodyPlasticityRegistry`（收敛 `GazeObjectPointer` 与 `LearnableAlifRhythm` 更新通道至 `body_weight_update`）；落地 `FullCostLedger` 与 $G_r(n)$ 真实摊还核算；落地 `ViabilityGuard` 串行存活门控 | [body_weight_update.py](../../scripts/ib_local/body_weight_update.py)、[gaze_pointer.py](../../scripts/ib_local/gaze_pointer.py)、[learnable_alif_rhythm.py](../../scripts/ib_local/learnable_alif_rhythm.py)、[causal_archive.py](../../scripts/ib_local/causal_archive.py)、[alif_executive.py](../../scripts/ib_local/alif_executive.py) | 保留原有所有学习率与参数组，`state_dict` 对旧档向后兼容 |
| **第三刀（动态组合端口与高阶变换）** | 将 `relation_discovery` 的固定 6 切片/`MAX_PARENT_SLOTS=8` 替换为基于活跃 `ProcessObject` 的动态 DAG 端口；打通二阶机制变换对象（对应 `V1_HigherOrderCD.doTransform`）在工作集内的显式复用 | [relation_discovery.py](../../scripts/ib_local/relation_discovery.py)、[causal_relation_program.py](../../scripts/ib_local/causal_relation_program.py) | 升级 SQLite `discovered_relations` payload 版本，保留旧记录只读兼容迁移 |

### 4.2 `cycle=16025` 零丢失迁移合同

从 `F:\mengli-context-compositional-15957-20261205\body\last.pt.gz` 加载时必须满足：

1. **`state_dict` 严格兼容加载**：全部 `31,574,872` 神经网络权重、H-Net 路由状态、Fast-Table、`encoder_subspace_metric` 16 个锚点、`BudgetedAdamW` 20 个参数组（动量 `exp_avg`、二阶矩 `exp_avg_sq` 与步钟）**原样继承，零重置**；不改动原存档文件，所有实验在副本目录执行。
2. **`PastPresentField` 平滑迁移**：原有 `32` 槽中保留最近/最高效的 `24` 个 `EPISODE` 锚点；第 `24..31` 槽在首个激活周期从已有 `active` 规律（如 `disc_rel:3`、`disc_rel:11`、`disc_rel:16`）与挂起未知按 `G_r(n)` / 冲突紧迫度自动装入，支持热退回 `32` 全经历模式。
3. **SQLite 增量扩展**：在 `CausalArchive` 中仅采用 `CREATE TABLE IF NOT EXISTS` 新增 `process_cost_ledger` 与 `realization_calibration` 等增量表；对既有 `discovered_relations`（20 条记录）缺省赋予 `cost_discover=0` 与初始校准先验，保证 `SQLite quick_check = ok` 与零数据丢失。

### 4.3 第三步硬验收标准与明确证伪判据

第三步实盘检验不以单一 MSE 微降作为成功标志，必须同时满足**工程健康判据**与**整圈动力学因果判据**：

#### 工程与守恒硬门槛
- `restore_exact = true`（零更新保存–重载逐元素校验通过）；`nan_rows = 0`；`SQLite quick_check = ok`。
- `peak_vram <= 2.8 GiB`（在 `4 GiB` WDDM GPU 上稳定运行，无 OOM 或块碎片崩溃）。
- 零回归破坏：既有核心回归套件（11 套 `112` 用例及新增统一闭环单测）`100%` 通过。

#### 理论硬判据（必须出现跨环节共同变化）
1. **摊还完整成本收益**：在未见过的妈妈变条件复现语境与书页混合任务中，对比“关闭新规律/仅 `M_gdn`”对照组，在相同预测准确率/回复质量下，**总求解全成本（`wall_ms` + `gpu_chunks` + `ext_bytes`）实现净下降且代表性规律 `G_r(n) > 0` 交叉超越发现与维持费用**。
2. **多实现路由真实分工**：`RealizationRouter` 表现出随任务难度与预到达残差方差动态切换 `M_slow` / `M_law` / `M_gdn` 的可观测曲线，且各实现机的预到达预测误差与各自校准方差 $\hat\sigma_i^2(c)$ 高度对齐（非齐步虚高）。
3. **障碍→提问→修订→行动整圈联动**：实盘日志可完整追踪至少多例因果闭环链条：**发现拼接冲突/周期障碍 → 自动生成对应分隔端口 `UNKNOWN` → 经 $V(a)>0$ 过滤发声求证 → 实收妈妈回应 → 原子化修订/切割或撤销规律并同步释放 `PastPresentField` 槽位 → 改写下一拍 `forecast`、对象选择与语言表达。**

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
| **T1 / T2**：混合空间、高阶过程、递归双极限与 QBS | `V1_HybridMeasureBridge`、`V1_HigherOrderCD`、`V1_DirectedBilimit`、`V1B_QBSModel` | `ProcessObject` 统一离散分支 + `PastPresentField` 共演化工作集 + 动态 DAG 组合 | 身体端以有限 `slots=32` 与有限拓扑深度近似无限 bilimit 与任意阶 $\omega$QBS |
| **T4 / B5 / B6**：外生上下文接线与观测/干预/反事实三分 | `Core`（`CausalProcess`/`OpenProcess`）、`BlockA`（`TwoVarSCM`/`obs_eq_not_implies_do_eq`/`do_eq_not_implies_cf_eq`） | `ContextEnvelope Ξ` + `shared_contact` 同父变词/换对象 `ceteris paribus` 配对 | 在自然生活流中无法任意克隆世界历史，主要依赖共享已读前缀与潜邻域控制变量近似 |
| **T5 / B11 / B12**：结构化时间压缩与独立信息读取下界 | `BlockB`（`CanonicalAffineMod`/`fastPowMachine`/`QueryTree`/`adaptive_xor_parity_lower_bound`） | `M_law` 与 `M_gdn` 在同一查询合同下竞争，规律对独立随机噪声（如无规律字面）自动退回读取/世界查询 | 当前仿射低秩规律仍是多项式/切空间近似，非图灵完备程序合成；保持对不可压缩自由信息的多读敬畏 |
| **T6 / B3 / B7**：拼接障碍驱动掩码与非单调修订 | `BlockC`（`overlap_conflict_no_global`/`triangle_pairwise_sat_no_global`/`closedLoopRevisionStep`） | `ObstructionMaskLoop`：跨实现与局部三元循环障碍自动开端口未知 + $V(a)$ 过滤 + 原子切割/撤销/删槽 | 高阶情境性循环目前优先覆盖三元组高频子图，暂不做指数级全超图SAT求解 |
| **T3 / T7 / B8 / B10 / B13 / B16**：合同多实现与完整成本摊还 | `Core`（`ExecMachine`/`Realization`）、`BlockD`（`cheaper_realization_preserves_contract`/`reuse_amortization_crossover`/`agreement_not_implies_truth`） | `RealizationRouter` + `FullCostLedger`（含 $C_{\text{discover}}, C_{\text{maint}}$）+ 预到达世界校准 $\hat\sigma_i^2$ | 统一标量换算权重 $\lambda$ 属于资源配置策略，须同步保留原始多维向量防止单一权重掩盖瓶颈 |
| **T8 / B14 / B15**：统一可塑性与串行非空可存活核 | `BlockD`（`viabilityOp`/`viabilityKernel_invariant`/`viabilityKernel_exists_infinite_trajectory`/`empty_post_not_viable`） | `BodyPlasticityRegistry` + `ViabilityGuard`（队列、可塑性下限、显存、保底动作四重守卫） | 运行时守卫只能保证**单步至有限地平**的局部串行活性与安全退路，不能替无限未来提供全局数学完备保证 |
