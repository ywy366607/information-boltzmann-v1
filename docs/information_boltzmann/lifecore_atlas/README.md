# 梦漓 Lifecore 双层图谱与身体 CT

研究基线：GitHub 研究分支 [`c0cb53f`](https://github.com/ywy366607/information-boltzmann-v1/commit/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f)，其中 [PR #2](https://github.com/ywy366607/information-boltzmann-v1/pull/2) 已合入 V8–V13。身体基线：该提交设计和发布材料所述 `cycle=16025, schema=24`，不是本次已独立读取的存档。V14、V15 单列为后续研究证据，不作为该 Git 提交的一部分。本文是架构审计，不是改造或实盘验收。

## 00｜方法论：上层定能力，下层提供事实，中间以可执行见证验收

**自上而下决定什么值得实现，自下而上发现什么必须修正，两者在“可执行而且能继承”的见证上汇合。** 先不问当前 GDN 或 SQLite 能放下什么，而问一个有限身体至少能怎样表达、使用、修订和生成认识。再把 16025 放进来，检验哪些能力已经存在、历史如何迁移、物理预算改变了哪种实现、哪些反例会要求修改理论。下层反馈能推翻上层的错误假设，不拥有把今天的模块边界变成明天公理的否决权。

### 检索入口

- **上层 `U01–U09`：** 以能力为主索引，以 V0–V13 为时间索引。查「高阶生成」用 `U01/U09`，查「概率、失败、不归一化」用 `U02`，查「合法修改与信用」用 `U04`，查「新对象和接口」用 `U06`。
- **下层 `B01–B09`：** 带前导零，是身体编号，与 V0 的边界 `B1–B16` 不同。以行为链和状态归属为索引。查单次行动如何变成实际证据用 `B01/B05`，查经历和学习积累如何保全用 `B03/B07/B08`，查谁付了多少代价用 `B09`。
- **汇合 `X01–X09`、门槛 `G0–G4`：** 不满足的合同、最小见证、继承/迁移/重构/退役和完成条件。可以从任一侧的编号回查另一侧，不必读完整份文档。

- **16351 旧身体实盘审阅：** [改造引线、查证报告、复算证据](old_body_16351/README.md)。这是晚于上文静态基线的独立样本，不覆盖原有 U/B/X 编号或把实验记成部署。
- **单一关联质料上的语言—因果新身体总纲（2026-12-07）：** [核心推导与生成命题、闭合方程组、审阅病灶根源消解、V0–V13 工具储备图谱与闭环螺旋演化路线](LANGUAGE_CAUSAL_UNIFIED_BODY_BLUEPRINT_20261207.md)。

### 证据等级：一条结论只按它实际拥有的证据说话

| 标记 | 能说什么 | 不能替代什么 |
| --- | --- | --- |
| **P：形式证明** | 某 Lean 定义下、满足给定前提时有定理 | 有没有可执行实现、在 16025 是否走到了该路径 |
| **R：可执行参考** | 有运行过的参考算法、离线实验或小型模型 | 不等于接进现役，模拟回执不是外界观察 |
| **S：源码核对** | 某条路径存在，并能指到函数、状态及分支条件 | 开关在现役打开、真实行动已经发生 |
| **A：实盘公开记录** | 仓库的发布报告或设计记录说该版本观察到了什么 | 本次独立复验、对未观测能力的外推 |
| **?：未证实** | 缺少制品、对照、可靠的测试或证据 | 不可把“未见证据”写成“证明没有” |
| **D：设计/假设** | 接口建议、验收规则、尚未用结果检验的架构判断 | 不得与 P/R/S/A 合并计为完成 |

### 双层同步的最小单元

每个条目都要能回答：**能力是什么 → 各项前提是什么 → 证据在哪里 → 谁实际在执行 → 到底还缺什么 → 用什么反例会否决它**。稳定的编号对应合同和职责，不对应文件名；移动、融合或删除文件，无须给思想换编号。保留两种差距：**表达缺口**（现役语义尚不会）与**实现缺口**（会表达但执行不起）。两者不能用同一个平均损失消掉。

### 三组绝不能混淆的“兼容”

1. **历史兼容。** 旧经历、实收回执、身份/版本、读过的位置、待兑现约定和信用归属不能被编造或静默丢弃。原始记录不可改写。迁移需要显式的旧址到新身份映射、未迁项目清单和恢复方案。
2. **语义兼容。** 对迁移前声明保留的查询合同，在冻结可比上下文和相应随机条件下，旧执行与新执行给出相同结果或在明定误差内。拒绝、失败概率、未结算和旧版本含义也算结果；不得以旧接口调用成功来冒充语义兼容。
3. **物理兼容。** 零刀同机器、同流、同配置，必须先跑关闭对关闭的可重复性检查，再比较影子开关。重构后若张量形状、优化器或调度改变，不要求跨架构逐位相同，但要报告保留、运输和不可运输的状态，并验迁移后的延续学习。权重、动量不是历史本身，却载着学习积累；不能因为理论上可以换实现，就假定已经学过的能力免费过去了。

## 最小的原生 Lifecore：把规律当真正可运行、可变化的值

$D \cong B + D^2 + (TD)^D$ 是共同语义，不要求把整个 $D$ 编成机器对象。采用有类型的有限程序表示及预算执行器，令 $\llbracket-\rrbracket : \mathcal D_{\rm exec}\to D$；只有**经过语义桥接**的原语与程序片段才能声称有此解释。开放表示不等于任意程序都能判等、自动求导或执行完毕。

| 接口 | 最小承诺 | 专门不能偷换成什么 |
| --- | --- | --- |
| `eval(term, input, context, budget)` | 预算内求值；给出结果、效应及支出；未完成/失败有可追踪原因 | 外部行动、预测值当观察、超预算重归一化 |
| `compose(f, g, typing/effects)` | 产物仍是能存储、传入其他规律并执行的项；保留类型和效应许可 | 把两个 Python 函数 ID 塞进列表 |
| `change(term, edit, transport, witnesses)` | 版本化合法编辑；既可改值，也可改依赖与接口；给出相应的输入/输出/观察运输合同 | 只有优化器注册；或编辑后默默让旧调用改义 |
| `discover(history, unknown, candidates, budget)` | 在有限预算内生成、筛选、验证候选变化；不可辨别时保留未知；同时记录候选原语与可观测范围 | 宣称凭一段被动日志就能识别任意规律 |
| `settle(authorizedAction, observedReceipt)` | 外界实收且归属可靠时才允许实际信用，一次归因；想象可用于比较，不参与事实写入 | 让解释器、软预测、非空标志自己授权或制造证据 |

**第一版程序语法的最低要求：** 地基值、积、变量、闭包、应用、受控概率/部分性、带明确停机规则的有限递归；类型化结构编辑与版本化能力端口。至少开放一个有语义合同的外部原语注册路径。连续 GDN 可以作为候选生成器、近似实现或学习实现，但不凭现有形状定义核心语法；同样，不强迫每个语义构造进入热路径。生成语言本身先在有限预算内增长，权限、真实回执和停机边界不由学习出的程序改写。

**验证方式：** 给已证明的自动变化片段做“变化后执行 vs 从头执行”的对照；遇到结构迁移，比较表达式解释和被承诺的旧观察，而不是比较 AST 字节。连续与离散的信用可以经共同证据接口传递，但不要求同一种导数或同一个优化器。高阶见证要求真实输入另一条规律、输出可执行的新规律，再用新规律走过至少一次后继学习，只有存了类名和 ID 不算。

### 先保留能力差距，再决定怎么实现

- **保留：** 已有功能及不可替代的历史数据。默认原地不改，先记录载体。
- **迁移：** 旧能力可由新结构表达，但身份、作用域、失败或信用必须有明确运输。
- **重构：** 同一合同存在多个权威写入者，或当前表达根本缺构造子。旧实现可作为对照和回退，但不在同一启用路径上并列做决定。
- **退役候选：** 仅在确证没有独占能力、没有未迁的历史引用、替代方案完成同质或更强的测试后，才移出默认路径；不删旧证据，也不复活已经实盘退役的旧编排。
- **可更换但暂不改：** 31.6M 参数、32 槽、四锚点、固定端口是当下预算下的运行选择，不是理论限制。它们在零刀可冻结；出现更好的有限实现时，可改维度、表示乃至机制分工。

---

# 梦漓上层建筑｜Lifecore 能力与证据图谱

**使用方式：**先按 U01–U09 选要形成的能力；再凭版本号、模块名和定理名核对强度；最后到身体 CT 查询可继承的实现。不从现役组件名称反推能力。没有现役对应物的能力，保留为待设计，而不是从理论里删除。

**证据基线：**研究分支提交 [c0cb53f](https://github.com/ywy366607/information-boltzmann-v1/commit/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f)，V1C–V13 已并入该分支的 [PR #2](https://github.com/ywy366607/information-boltzmann-v1/pull/2)。对照该提交的 [V0 规格及 §9 联合集成审计][V0] 和 [变化代数规格][ChangeSpec]；所有 GitHub 源码定位固定在该提交。本文核对源码，不声称重跑 Lean 全库或 16025。历史上的库构建/审计数字是仓库报告，不是现役运行证据。本地 V14 与 V15 分列，不算入远端 V1–V13。

**证据标签沿用总图谱：**P＝形式化证明（表内「证明/定理」），R＝确实执行过的参照实现或回放（表内「实验」），S＝固定提交源码，A＝仓库运行报告，?＝未核，D＝设计提案。证明的适用域以 Lean 签名为准；P/R/S/A 都不能直接换算成现役实盘成功。实盘须另钉身体与世界版本、核实实际到达与资源计量。对实现可再记「原生、近似、缺口、未核」，避免被“有同名模块”误导。

## 按能力检索（右栏全部为 D）

| ID | 能力 / 要回答的问题 | 关键版本 | 最小现役验收（不是已经实现） |
|---|---|---|---|
| U01 | 高阶递归：规律可否作为规律的输入与产物？ | V0 T1–T2；V1/V1B/V1C；V3/V5/V6/V8/V9 | 一个规律接受两个可执行规律作为输入，产生一个能被持久化、再组合和再编辑的新规律，换输入规律会改变其后果；不是存两个 ID。 |
| U02 | 概率与部分性：未完成、随机失败、低概率事实是否被分清？ | V1C→V2–V4→V7–V8 | 执行有故障的高阶随机程序，核对成功/失败质量与真实观察，组合不悄悄重新归一化；同源噪声不套用独立交换。 |
| U03 | 因果交互：谁做了什么、哪个实际结果回来，反事实依赖什么？ | V0 T4；A；V1/V1C/V1D；V9/V12/V13 | 固定后来输入，换前史、行动或收件人进行配对；预测和虚拟分支不入事实账；实际回复带稳定原行动和版本身份。 |
| U04 | 变化与信用：学习是否改动结构，影响能否正确传播？ | V1D/V1E；V5/V6/V8/V9 | 改写有依赖的高阶程序；校验增量与同种子全量求值等价，信用指向同版本依赖；记录重算回退和真实成本。 |
| U05 | 发现与修订：经历怎样生出结构候选，何时拒绝、分裂或主动求证？ | V0 T6；C；V9/V10/V12 | 有相同表面轨迹却要求不同修订的情境，从合法且可区分的测量中发现新条件或新组合；证据不足时暂缓。 |
| U06 | 开放能力：新接口能否扩展而不改写所有老客户？ | V1E；V9→V10→V11→V12→V13 | 对陌生授权只读对象发现并持久化新类型端口；由留出调用验证；旧客户端无行为倒退；不授予未获许可的操作。 |
| U07 | 有效实现与完整成本：同一认识能否换更便宜的算法？ | V0 T3/T5/T7；B/D；V1C–V2；V9/V10/V12/V13 | 同合同与实际完成率下，比发现、维护、重开、复核、外部调用、计算和人工打扰，全链条变便宜才叫卸载。 |
| U08 | 操作闭合与持存：为了什么持续、换路后能否继续？ | V0 T8；D；本地 V14/V15 | 两段实际经历支持不同的约定；相同后来线索下做出不同的可核对行动；路断时改策略不改约定，证据撤回则允许修订。 |
| U09 | 有限原生执行：怎样把这些能力接成一个可运作的核心？ | V6/V8/V9/V10 的可执行片段；V11–V13 的行动见证 | 同一生成对象从发现、组合、执行到修订后复用；同一有限预算、类型与效应合同，不能靠 5 套胶水把各项验收分开做。 |

## V0 到 V13｜版本目录与证据边界（P、R、S、A 分列于描述）

| 阶段 | 做了什么 | 源码／证明校验点 | 不等于 |
|---|---|---|---|
| V0 / Core、A–D | 汇集统一的生成、交互与实现问题。Core 共用过程、合同、机与嵌入–投影接口；A 因果接线与反例；B 时间压缩、状态/读下界；C 拼接障碍与非单调修订；D 有效实现、摊还、持存。 | [Core][Core] `CausalProcess`、`CausalQueryContract`、`EPPair`；[A][A]、[B][B]、[C][C]、[D][D]（见下表）。 | 规格中的一般代数紧致性、任意规律有效化、生命实盘保证。 |
| V1 / V1B | 可测混合载体、较具体 QBS 模型、高阶过程变换与 Copy–Discard 接线；有向嵌入–投影极限和有序递归基础。 | [V1_HybridMeasureBridge][Hybrid] `toMeasure_isProbabilityMeasure`；[V1B_QBSModel][QBS]；[V1_HigherOrderCD][Higher] `doTransform_comp`、`higherOrder_changes_causal_behavior`；[V1_DirectedBilimit][Bilimit] `bilimitEPPair`、`causal_recursive_lfp`。 | 任意高阶模型可计算；也尚不是 V5 的混合变差类型等式。 |
| V1C | 结合 QBS 随机结构与 ω 有序结构；偏计算的有序提升，计费执行，事实条件化溯因。 | [V1C_OmegaQBSAndCertifiedExec][OQBS]；[V1C_OrderedPartiality][Partial] `liftOrdered`；[V1C_RestrictedExecution][Restrict]；[V1C_AbductiveCounterfactual][Abduct] `interventional_marginals_do_not_determine_abductive_prediction`。 | 从一般观测恢复任意干预/反事实；未终止可以当普通数值零。 |
| V1D / V1E | 连续、离散、混合、非交换、不可逆的有类型变化；精确任务损失回拉；从同类型到跨类型结构编辑；非平坦递归变化及有结构反向计算。 | [V1D][V1D] `ChangeDeriv.comp`、`pullbackCredit_comp`、`joint_change_not_sum_of_marginals`；[V1E][V1E] `TypedEditCategory`、`changePullback_exact_loss_diff`、`reversePullbackOpMachine`、`omegaQbs_lfp_change_propagation`。 | 自动找到任意编辑或任意高阶函数可求导；不能把 V1D 的梯度下降恢复定理直接当现役 AdamW 完全等价定理。 |
| V2 | 基础桥：有限概率/部分性、期望与随机期望、带假设的条件稳定性、带预算的受限执行、有序递归及变化。 | `V2_FiniteProbabilisticPartiality`、`V2_ExpectationCarrier`、`V2_RandomizedExpectation`、`V2_ConditionalStability`、`V2_DeterministicRestrictedExec`、`V2_OrderedRecursionBridge`、`V2_ChangeRecursionBridge`。[目录][Dir] | 任意原地更新都有严格加速、任意条件变化稳定。 |
| V3 | 将期望提升为保持相应结构的态射；推进统计闭包、单位、函子和语义双极限。 | `V3_ExpectationMorphism`、`V3_StatisticalClosure`、`V3_StatisticalUnit`、`V3_StatisticalFunctor`、`V3_SemanticBilimit`。[目录][Dir] | 一般 bind 与混合变差构造的完整闭环，分别由 V4、V5 完成。 |
| V4 | 一般统计和归一化概率 bind 闭合，单位/结合律、部分态射延拓与组合/ω 连续性。 | [V4_StatisticalBind][Bind] `statisticalExtend_assoc`、`normalizedExtend_assoc`、`partialToStatistical_bind`、`statisticalPartialMap_ωSup`；前置 PlotDensity / FiniteSeedTransport / StatisticalAveraging，后续 RecursiveLimitBridge。 | 普遍存在可采样编码、任意两个效应有可逆分配。 |
| V5 | 以具体逼近链和语义双极限构造混合变差解；辅助提升的底点去除后保住原三分支等式；与统计/归一化 bind、部分映射、变化兼容。 | [ApproximationTower][Tower] `stage`、`liftedLimit`；[MixedRecursiveSolution][Rec] `fold_unfold`、`unfold_fold`、`mixed_recursive_solution`；[UnifiedSemantics][Unified] `statistical_fold_bind`、`normalized_fold_bind`、`statistical_fold_partial`、`actual_xor_change_survives_fold`。 | 对所有混合变差函子已证代数紧致；或者定理提供 D 中一切对象的可运行解释器。 |
| V6 | 有限加权递归闭包、路径编辑、在 D 上的指称及具体深层非零变化。 | `V6_FiniteClosureEdit` 与 [V6_ClosureDenotation][Closure] `recursive_closure_rewrite_exact`、`concrete_deep_edit_nonzero_in_D`。 | 在无限 D 中枚举任意高阶对象，或从经历自动找该改哪条。 |
| V7 | 统计/概率张量强度，独立效应 Fubini 交换；保持相应单位与 bind。 | `V7_StatisticalStrength`、`V7_StatisticalCommutativity`、[V7_StrongProbability][Strong] `strength_bind`、`probability_strength_bind`、`statistical_tensor_commutes`、`probability_tensor_commutes`。 | 共享外生源、先后观察或有副作用动作可以任意交换。 |
| V8 | 有向 Beck 律；固定有限高阶语法中的自动变化编译，带 guard、加权分支、闭包和有界递归，接回 V6/D。 | [Beck][Beck] `distribute_natural`、`distribute_unit_L/P`、`distribute_mul_L/P`、`joint_extend_keeps_half_failure`；[GenerativeChange][Gen] `derive_correct`、`higher_order_change_correct`；[Bridge][GenBridge] `realize_compiled_change`。 | 非满射只否定这张映射的逆同构，不是否定所有反向律；`derive` 吃给定环境变化，不替系统发现应修订何物。 |
| V9 | 用事实条件化得分发现有限节点编辑，可分辨时主动探针；把编辑从环境变化推广到受类型约束的表示结构变换；与 V1E 跨类型编辑明接；证明不可计算、不可辨识和成本边界。 | [Evidence][Ev] `indistinguishable_no_universal_discovery`；[Probe][Probe] `execute_chosen_probe`；[Structural][Structural] `propagate_correct`；[V1EIntegration][JoinEdit] `structural_law_unfold_edit`、`structural_call_cross_type`；[Computability][Uncomp] `actual_D_law_with_no_computable_exact_delta`；[Cost][Cost] `changed_cells_lower_bound`、`no_strict_gain_for_flat_broadcast`。 | 有限候选、给定改写值/探针不能外推为任意开放结构发现；全量写入任务也不保证增量更快。 |
| V10 | 输入/输出/环境的可组合跨类型回缩；捕获避免迁移；用已给原语在预算内合成特征、签名与程序，身份和能力名解耦；产物回入 D。 | [TypedMigration][Migrate] `eval_rewrite`；[CompositionalInterfaces][Interfaces] `Retraction` / `migrate`；[InstitutiveSchema][Schema] 构造候选、[Budget][Budget] `inventBounded`；[CapabilityRouting][Cap] `call_disjoint_registration`；[DomainBridge][Dom] `synthesized_port_published_in_D`；[实验记载][R10]。 | 在无观测原语、无搜索空间边界下凭空发明任意接口；有限文件查询不是开放世界整体部署。 |
| V11 | 通过可控只读试验学习有限 Mealy 协议转移表，编译语义一致；受控协商生成并激活共享名称。 | [ProtocolBridge][Protocol] `compiled_table_correct`、`registered_step_unknown_mass_zero`、`same_transcript_no_universal_resolver`；[实验记载][R11]。 | 未探索分支零可信质量不是行为绝无可能；受限字母表/重置/作用域经验不可推广到任意工具或敌对对手。 |
| V12 | 只认识完成当前任务所需的分支，有限信念上的条件规划；已付费且亲见的目标证据才算成功。 | [GoalDirectedTool][Plan] `success_is_observed_scoped_and_paid`、`certificate_gives_success`、`first_action_outside_scope_never_invoked`；[实验记载][R12]。实验 432/432 在指定模板与先验下从 16,560 降为 2,436 动作/会话成本单位。 | 对任意规划问题的效率结论；这些操作数也不是完整生产延迟或人与工具同成本。 |
| V13 | 有限 read/ask/answer/defer 比价；离散程序精确编译成有限签名整数阈值提议；提议与授权独立，影子合同查版本、预算和回执。 | [ShadowContract][Shadow] `weight_unit_exact`、`accepted_scope`、`accepted_answer_has_fact`、`live_dispatch_is_disabled`；[交接与实验][R13]。 | 任意 GDN 权重与程序互换；影子有真实出站权限；离线模拟问答是实收证据。 |

### V1 系列两条线怎么并在一起

不要把 V1E 与 V2–V9 当成重复项或单线版本更替。V1D→V1E 是**变化与学习结构线**；V1C→V2→V3→V4→V5 是**偏计算、统计和高阶递归语义线**。在 V5 的 `V5_PartialEditCompatibility` / `V5_RecursiveChangeCompatibility` 两线已相接；V8/V9 再沿等价语义接入有限程序，而 V9_V1EIntegration 连接结构编辑与跨类型调用。V10+ 依赖这些并把边缘延伸到开放接口、协议、行动，不是另一套语义。

~~~text
Core → A/B/C/D → V1/V1B → V1C
                           ├─ V1D → V1E ─────────────────────┐
                           └─ V2 → V3 → V4 → V5  ←────────────┘
                                           ├→ V6 → V8变化 → V9编辑 ─┐
                                           └─────→ V7 → V8 Beck ───┤
                                                         V9+V1E 汇合 → V10 → V11 → V12 → V13
~~~

### 八组原始义务的状态（按 V0 名称）

| 义务 | 证据结论与后续 |
|---|---|
| T1 统一高阶概率域 | V1/1B/1C 的模型加 V4、V7–V8 的一般统计/归一化及其部分效应；不能据此断言概率 Kleisli 笛卡尔闭。U01/U02。 |
| T2 递归生成与展开 | V5 对明确混合变差生成式实际构造逼近链与双极限，获得互逆且与效应和变化相容。不是对所有函子的 `μF = νF`。U01。 |
| T3 局部相容与资源有效实现 | 有向 EP、局部–全局反例、受限可执行机、多实现合同与有限演示。数学存在和有效域之间仍需具体表示；U03/U05/U07/U09。 |
| T4 因果接线与保持 | 共享/独立噪声接线、组合误差界、干预与带事实的溯因反事实、反例；开放日常流不能直接做世界克隆。U03。 |
| T5 结构化时间压缩 | 特定可组合动力学可用二进制幂替代逐步展开；独立信息读取下界。不是任意 Never-Reset 轨迹的跳转器。U07/U08。 |
| T6 开放学习与修订 | 同条件冲突、局部可满足但整体不能拼接、证据候选、允许非单调修订和主动求证；未知来源/任意高阶学习方法仍开放。U04–U06/U09。 |
| T7 复用和完整成本 | 等质量合同下的摊还交叉和条件性缩放，V9 写物理单元下界、V12–V13 有限成本实例；不宣称大模型实盘普遍突破幂律。U07。 |
| T8 持存与操作闭合 | 模型化后继系统上的可存活核与反例；本地 V14 增加证据支持的历史承诺与撤回。在线无限期存活、学习活性和承诺自主形成尚无统一实盘结果。U08。 |

### 十六条负向边界必须作为设计约束

| V0 ID | 拒绝的错误推论 | 核对或验收要求 |
|---|---|---|
| B1 | 概率 Kleisli 自带笛卡尔闭性 | 高阶从底层 ωQBS 函数空间与效应组合建立，不能默认移到 Kleisli。 |
| B2 | QBS 概率范畴自动满足经典信息流所有公理 | 不把 V0 所列 `positivity` 等边界改说成这次 Lean 的普遍定理。 |
| B3 | 语义增精等于现实学习越来越正确 | [C][C] `nonmonotonic_revision_reduces_error`；保留撤销和作用域收缩。 |
| B4 | 任意递归方程有解或任意自指可全判 | [V5][Rec] 只造明确方程的解；[V9][Uncomp] 给实际 D 的计算边界。 |
| B5 | 观察一样等于干预一样 | [A][A] `obs_eq_not_implies_do_eq`。 |
| B6 | 干预边缘一样等于反事实一样，或共享噪声可随意边缘化 | [A][A] `do_eq_not_implies_cf_eq`、`marg_not_commute_shared_noise`；[V1C][Abduct] 事实溯因。 |
| B7 | 局部可拼就全局可拼；ω 链就任意有向完备 | [C][C] `triangle_pairwise_sat_no_global` 只直接证明前一有限反例；有向构造要另核其假设。 |
| B8 | 存在=可近似=有效=有预算可执行 | [D][D] `existence_not_implies_budget_realizable`；V9 计算反例。 |
| B9 | QBS 自动带光滑/距离/普遍微分 | 变化作用与有效变化语法另加；不把 GDN 梯度外推为 D 上普遍导数。 |
| B10 | 数学可组合=在固定预算内可合并执行 | [D][D] `composition_can_exceed_budget`。 |
| B11 | 可递归展开=可以便宜跳步 | [B][B] `naive_doubling_cost_exponential` / `fastPowMachine_matches_seqUnfold`：只有结构匹配才压缩。 |
| B12 | 有限系统可无损保存或少读任意独立数据 | [B][B] `finite_state_capacity_bound`、`adaptive_xor_parity_lower_bound`。 |
| B13 | 预测器互相赞同=正确 | [D][D] `agreement_not_implies_truth`；选择后采样偏差、共享误差另处理。 |
| B14 | 有反馈环=具备学习/约束闭合 | [D][D] `feedback_loop_not_implies_viable`。 |
| B15 | 非空可存活核=当前起点在核中 | [D][D] `nonempty_gfp_not_implies_start_viable`；局部后继非空也不等于全局轨迹保证。 |
| B16 | 每次复用便宜=总摊还赚、普遍逃开幂律 | [D][D] `reuse_not_automatic_gain`；纳入完整成本和达到相同质量的对照。 |

## 两个跨版本最容易混淆的接口

1. **D 的效应与高阶箭头（U01/U02）。** 先分清 `L`（有序部分提升、传播失败）、`P`（归一概率）、`S = statisticalSpace`（V4 的统计载体；不是自动归一的 P，包含由失败映来的统计零）。技术上读 V5 源码是 $D\cong B+(D\times D+(\mathcal{S}D)^D)$；早期规格写的 $T$ 要解释为 V5 实际采用的统计效应，不能随意换成 $P$ 或 $L$。V8 将 $LP$ 分配到 $PL$，一次整体偏失败映到失败 Dirac，但 $PL$ 可以保有部分成功的混合分布。高阶箭头说的是“规律可参与规律的输入输出”，不是“任何描述成函数的模块都自动能反思、生成或改写自己”。
2. **学习与行动的执行（U03–U09）。** `derive_correct` 给定变化，`propagate_correct` 给定合法程序编辑；有限实验中 `discover` 需要可识别证据与候选/原语。这三层不能合称全自动。模型、规律或有限权重都只能产生**提议**，被选择不等于获授权，更不等于执行。原生语义的验收要串起来，看“有类型高阶产物 → 可复用执行 → 受真实证据修订 → 再部署并在预算内变好”，每箭头都要留下可核证据。

## 推荐的 U09 核心骨架（D，不是新证毕定理）

`D_exec` 是可持久化的、带类型/效应的有效生成片段；`⟦−⟧: D_exec → D` 是它的共同解释。不要先定义 GDN 槽位或 Python 函数签名再倒填这个集合，也不要承诺其像覆盖全部 D。

- **值与引用：**有类型地基、积、高阶可执行规律、明确的概率/部分结构；稳定对象身份与语义版本；被引用的外部能力在主体明确许可下绑定。四锚点只有在适合时作为旧/新身体的局部投影。
- **操作：**`eval`（预算内求值，保留失败与未知）；`compose`（规律生成规律，保证类型与作用域相容）；`change`（支持部分/跨类型编辑与依赖影响，含回退和全量重算）；`discover`（从未解释事实得到候选，合法性＋因果证据＋成本过滤，可明确暂缓）。程序与 GDN 都是候选实现，不是各自维护一套认知真值。
- **物理契约：**守住外部世界动作与内部预测的区分；成本和真实性分开记录；可选择清楚的有限读取、重放与回滚策略。每次增长表征能力时保留旧引用的可解释性或失败原因、而不是静默丢弃历史。
- **架构验收：**给一条旧六通道模板或旧接口做不了的任务；从可核证据合成一个新条件端口，产生能接受/返回规律的执行对象，执行后修订并迁移旧调用，再在另一个情境中复用。报告哪些步骤靠 GDN、显式规律或人提供原语，不能把人工供应答案混成自发发现。把负责同一事实和信用的旧专用路径在这一条线上关掉，保留对照与可回滚迁移，再谈扩大。

## V14 / V15｜独立研究快照，非本次远端基线

- **V14 历史承诺**（U08）：本地 Lean `V14_HistoricalCommitment` 的 `kernel_fixed`、`continuing_trace_preserves_obligation`、`no_unbacked_commitment` 等覆盖有许可证、非空后继、真实支持、受限轨迹与撤回规则。48 个沙盒实验显示同样规则在不同事实史下选不同承诺，并在模拟路线变更时保住目标、切换策略；转移模型是实验预设，不是系统自主发现。未进入 PR #2、不是已经获得内生目的或普遍存活保证。
- **V15 同源经历回放**（U03/U08）：本地仓库小型 CPU GDN 实体运行训练、结算与档案。同存档、交换早段事实配对，随后输入相同；首次后续探针 12/12 组选取概率不同，3/12 组行动类别不同；相同经历下附加旁路记录不改变所核轨迹/状态。只证明所用身体对经历敏感及旁路没有所测扰动，既不是 16025 实盘，也没有判定形成与兑现承诺。

## 给后续维护者的检索键

推荐每次身体切换填一行：`U-ID | 语义能力 | 源码/模型版本线 | 假设与有效域 | 最小反例 | 同源运行证据 | 继承/语义迁移/重构/退役 | 下一验收`。禁止用“文档承诺”代替「现役已接通」，也禁止用目前低资源配置的表现否决高层能力本身。

[Core]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/Core.lean
[A]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/BlockA_CausalWiring.lean
[B]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/BlockB_TimeCompression.lean
[C]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/BlockC_GluingAndRevision.lean
[D]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/BlockD_RealizationAndLifeBridge.lean
[Hybrid]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1_HybridMeasureBridge.lean
[QBS]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1B_QBSModel.lean
[Higher]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1_HigherOrderCD.lean
[Bilimit]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1_DirectedBilimit.lean
[OQBS]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1C_OmegaQBSAndCertifiedExec.lean
[Partial]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1C_OrderedPartiality.lean
[Restrict]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1C_RestrictedExecution.lean
[Abduct]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1C_AbductiveCounterfactual.lean
[V1D]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1D_ChangeAlgebraAndLearning.lean
[V1E]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1E_CrossTypeAndNonFlatChange.lean
[Bind]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V4_StatisticalBind.lean
[Tower]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V5_ApproximationTower.lean
[Rec]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V5_MixedRecursiveSolution.lean
[Unified]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V5_UnifiedSemantics.lean
[Closure]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V6_ClosureDenotation.lean
[Strong]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V7_StrongProbability.lean
[Beck]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V8_PartialProbabilityBeck.lean
[Gen]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V8_GenerativeChange.lean
[GenBridge]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V8_GenerativeChangeBridge.lean
[Ev]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V9_EvidenceEdit.lean
[Probe]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V9_ActiveProbe.lean
[Structural]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V9_StructuralEdit.lean
[JoinEdit]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V9_V1EIntegration.lean
[Uncomp]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V9_SemanticComputabilityBoundary.lean
[Cost]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V9_ChangeCost.lean
[Migrate]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V10_TypedMigration.lean
[Interfaces]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V10_CompositionalInterfaces.lean
[Schema]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V10_InstitutiveSchema.lean
[Cap]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V10_CapabilityRouting.lean
[Dom]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V10_DomainBridge.lean
[Protocol]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V11_ProtocolBridge.lean
[Plan]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V12_GoalDirectedTool.lean
[Shadow]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V13_ShadowActionContract.lean
[V0]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/docs/information_boltzmann/CGB_OPEN_GENERATIVE_CAUSAL_DOMAIN_V0_20261205.md
[ChangeSpec]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/docs/information_boltzmann/CGB_CHANGE_ALGEBRA_LEARNING_DYNAMICS_V0_20261206.md
[R10]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/reviews/V10_OPEN_INTERFACE.md
[R11]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/reviews/V11_PROTOCOL_INGRESS.md
[R12]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/reviews/V12_ACTION_FROM_EVIDENCE.md
[R13]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/reviews/V13_BODY_HANDOFF.md
[Dir]: https://github.com/ywy366607/information-boltzmann-v1/tree/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain
[Budget]: https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V10_Budget.lean

---

# 02 · 梦漓现役身体 CT

**扫描基线：研究分支 `c0cb53f` 的 Git 源码 + 已发布的 `15957→16025` 报告，设计书记载 `schema=24`。** 这是可检索的下层图谱，不是新架构规格，不把源码里出现的所有模块当成正在运行。通过 Git 固定提交核对关键 Python 文件/行号；未取得 16025 原始存档、绑定 SQLite 与原世界流副本，未独立验证存档 hash、配置、逐事件回放或在线服务当前版本。

| 证据标志 | 意义 |
|---|---|
| **A** | 发布的 16025 审计或 15957→16025 实盘报告明确记录。不等于本轮复验。 |
| **S** | 固定提交中存在可读代码；注明接点、条件或默认值。不等于该配置实际启用。 |
| **D** | Step 2C 等设计承诺、实验门槛，尚无上线证据。 |
| **X** | 回退/退役路径，代码存在也不据此复活。 |
| **?** | 原存档、行为、迁移或能力尚待验证。 |

## 1. 基线与通路索引

- **A 实盘**：[发布结果](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/results/published/cgb_context_compositional_15957_20261205.json) 的起点 15957，终点 16025，SHA-256 `9ef88f533da2132c2168015644e402fcd5e38e4ac4f4cbdf0f96c6e4575b6d83`。发布命令显式开 `shared-contact act`、同伴表达示范、表达反馈、英语语料、计算器、480B 训练块；妈妈服务启新会话。**隐含配置不能从启动命令反推完毕**。68 条 cycle 行（17 表达、22 收取，其余非同类事项），另有 71 平静片、39 执行脉冲，计量层次不同不相加。外部输入 88,447 B；生命循环 1,218.696 s、整次 wall 1,301.494 s；峰值 2.4212 GiB；14 次妈妈 API、12 次已消费回复。报告记录 112 个回归通过、`restore_exact=true`、两 SQLite `quick_check=ok`，不是 Step 2C 新影子等价测试。
- **A/D 来源分离**：31,574,872 个神经网络参数见报告；32 层 H-Net `4+24+4`、共演化 `32×32`、四锚点、20 个 optimizer groups 来自[设计书的存档盘点](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/docs/information_boltzmann/CGB_UNIFIED_BODY_REFINEMENT_DESIGN_20261206.md#L23-L63)。`≤2.8 GiB` 是设计验收阈值，非普适物理常数；`4 GiB WDDM` 是该环境资源边界。该尺寸、帧宽、槽位不是 Lifecore 公理。
- **S 运行骨架**：[续跑入口与界膜挂接](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/run_unified_mengli_life.py#L509-L570) → [ALIF 决定平静片/表达/收取](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/alif_executive.py#L915-L958) → B06 发出或收取请求 → B01 界膜登记行动及真实事件 → B02/B03 连续同化、B04 获取结果模型 → B05 判断事实准入和变化 → B07 付本拍/下拍信用 → B08 保存状态。B09 目前贯穿若干局部路径，不是贯通的统一成本因果账。
- **读法**：先按 B 编号定位现役机制；只在最后用 U 编号对照其数学能力。不由现役模块反推上层定义。

## B01 · 界膜、事件、世界与回执

**A/S 活路径**。UTF-8 字节边界连接书、妈妈和显式注册的计算器。稳定身份、事件、动作、读取游标比某个 Python 函数名更值得继承。端口可注册，不等于身体能从未知对象自动发现协议。表达路径 `transport_take` 构造 `ActionPlan`，真实发出经 `adapter.dispatch`，保存 `action_id` 与发出时条件；收取路径取 `membrane_batch` 的实际内容而不派发。 `shared_contact` 用原 action ID、回应者、完整消费及非中断结尾过滤回复；`(event_id, action_id, lane, version)` 阻止对同一信用重复应用。[端口注册与界膜](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/unified_world_port.py#L366-L403) · [派发与接收](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/event_world_runtime.py#L584-L633) · [收取时正式信用](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/event_world_runtime.py#L898-L956) · [回复核对](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/shared_contact.py#L514-L553)

**CT 判读（↔ U03、U06、U09）**。条件化草稿选中只是提案，不是已经派发；`target_available`/ `committed` 是内部结算状态，单独不能当外部事实凭据。后台到达、同批多回复、落后于发出时版本的回执有独立语义；观测身份与待收行动应走既有界膜来源链。**D** Step 2C Cut 0 的只读钩子尚未接入；影子备选不得借真实行动的回执入账。**?** 重载时待收/重复/迟到/串线逐案回放。

## B02 · 连续主干：GDN、H-Net、字节快表

**A/S 现有底座**。续跑按 `native_body` 和持久化配置重建，并恢复 `engine.recurrent`；GDN 负责字节流的递归态，H-Net 负责分块位置与降采样，高频快表给字节预测/经验 credit，三者不是同一知识库。一次平静阅读或执行脉冲都走现有身体图，480B 训练块不是全部记忆时域。构造器含小 GDN 回退分支，不能拿其默认参数当现役 32 层。[身体重建](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/causal_water_body.py#L302-L365) · [H-Net 装配](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/causal_water_body.py#L251-L264) · [H-Net 动态分块](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/hnet_chunking.py#L95-L155) · [GDN 层堆叠](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/gated_deltanet.py#L421-L465) · [平静同化](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/alif_executive.py#L535-L605)

**CT 判读（↔ U01、U04、U07、U08）**。神经主干已经能持续更新、从读到的历史改变表达，但没有证据表明可将任意神经权重解释为显式高阶程序，或已与概率/变化域构成忠实语义映射。继承的是可测的状态轨迹、旧能力和已学积累，不是精确形状终身不变。改变 shape 时需给出投影/迁移证据，不把尺寸兼容冒充行为连续性。

## B03 · 经历、工作集、读参与

**S/A 载体**。热经历张量、字节快表和 SQLite 各有不同职责。 `PastPresentField.refresh_workset` 用经历身份/版本对齐旧工作态；拷贝 `source,action,successor,long_successor` 四组锚点并从经历的读信用初始化偏好。 `prepare` 克隆偏好生成 `ReadParticipation`；`settle_read_credit` 回查经历槽占用与版本，不对任意对象结算。[工作集身份与投影](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/past_present_coevolution.py#L151-L208) · [读参与采样](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/past_present_coevolution.py#L56-L82) · [读信用回填](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/navigation_read_credit.py#L68-L96)

**CT 判读（↔ U01、U04、U08）**。工作集是局部计算缓存，不是长期对象的本体。**D** 给 LAW/UNKNOWN 投影、`24+8` 调度和 `ProcessObject` 只是设计，直接混插槽可能把规律的责任付给同地址的旧经历，或被版本守卫拒绝。迁移先保留原 32 个热锚点；后续按身份+版本单独赋予信用和生命周期，不能硬把 8 个新槽当知识总量。**?** 热淘汰后能否取回依赖对象、重放时不污染同地址的新对象。

## B04 · 关系表示、预测和作用域

**A/S 已有两种相长的东西**：`RelationState` 有条件、证据、已绑定/继承端口；`mechanism` 把慢预测、档案关系与概率后验组合。发现关系存另一张表，带 `parent_ids`、局部作用域与压缩特征；`predict_discovered` 是 inference-only，并在 `mechanism` 中加到基底。现役报告 20 条、8 活跃、12 撤销，新入 12 条中 9 条有父节点；`disc_rel:3` 的 89 次累计 +1.1281 是该路径收益记录，不是 89 次独立外部验证或净物理节省。[显式端口与对象状态](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/causal_relation_program.py#L21-L154) · [后验](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/causal_relation_program.py#L248-L310) · [机制结合](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/causal_relation_program.py#L705-L839) · [对象求值与作用域](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/relation_discovery.py#L114-L238)

**CT 判读（↔ U01、U02、U05、U07）**。已有非线性父关系条件化，不是简单一元记录；但组合语义在受限特征实现内，不能证明规律可作函数实参、产出可执行的新规律或修改自己。 `observed_context`、`RelationState` 的支持集、发现器的近期有效经历是三个上下文切片，含有不可互换的信息；需要定义共享来源和持久身份，而非只统一字段名。[可观测上下文](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/shared_contact.py#L33-L86) **D** 统一 `ContextEnvelope`、`M_slow/M_law/M_gdn` 共享合同与相关残差校准均未证明接入。

## B05 · 实证、未知、发现和修订

**A/S 事实写入链**。`world_cycle_step` 将真到达从预演/自演化区分，收取时按动作关系与来源拆分，先前冻结 `begin`，后续按 C2 或其他分支 `settle`。 `question_evidence_chain` 检查证据是否属同一问题；`shared_unknown_bindings` 只有准入才推进问题版本、写支持、清依赖缓存，现有待结算用旧版快照。其 `publish_discovery` 用现役观测运行 `observe_consequence`，并在准入或惊讶条件下用最多 64 条有效经历、分块低秩收缩及有限角色切片发现候选；能切作用域、父停止则子不再激活。[前后世界边界](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/world_learning_cycle.py#L88-L145) · [实际 settle 与证据状态](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/world_learning_cycle.py#L390-L427) · [证据准入](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/question_evidence_chain.py#L169-L239) · [问题版本及发现钩子](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/shared_unknown_bindings.py#L985-L1057) · [发现](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/relation_discovery.py#L423-L519) · [修订](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/relation_discovery.py#L521-L589)

**CT 判读（↔ U03、U04、U05）**。正向改进是本身已有从真实后果修订到未来复用的链条。缺点不是「完全没发现」，而是候选语言仍受特征切片/父槽限制，修订有多套准入判据。特别是 `revoked_negative_post_gain` 可在无反向阈值分支中由累计预测增益触发：预测边际效用下降与命题证伪仍共享同一状态；且 `_body_mother_prior` 以慢预测作残差基底，未必是最适合当前查询的实现。实收 `word_diff`、`responder_diff`、潜邻域近似应保持可辨别，后者不能等同精确同源反事实。**D** 更泛的非拼接障碍、可发明特征与结构的候选语言、真实性/调用/驻留三轴。**?** 任意高阶结构发现和原生变化执行。

## B06 · 行动、对象指向与节律

**A/S 活路径**。ALIF 在平静同化与脉冲之间分配时间；有可匹配的已到达回复时可提前收取；事件世界路径一次前进一个事件，空等本身不代表对外成功。 `GazeObjectPointer` 管对象感知/候选和受众，已有表达、等待、引用以及实际后果的轨迹；`_select_contact_draft` 在一个已有条件草稿集合中选择，先后可消耗随机性。[ALIF 调度](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/alif_executive.py#L915-L958) · [草稿选择](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/navigation_joint_cycle.py#L201-L232) · [对象/受众](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/event_world_runtime.py#L451-L535) · [对象轨迹信用](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/gaze_pointer.py#L1028-L1188) · [节律信用](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/learnable_alif_rhythm.py#L235-L282)

**CT 判读（↔ U03、U06、U08、U09）**。报告的多类 target counts 说明现有对象选择路径被使用，不等于陌生协议学习或能自由接触任意对象。节律调节、提出问题、判断问题是否值得解决、长期仍选择某承诺是不同层。**D** V13 独立权闸只做影子；V14 对目标/路线分离的有限结果不是身体已有机制。**?** 旧路线不可用时，仍完成同一可核验承诺；区分等待、暂缓、失败和实际有效恢复。

## B07 · 参数、结构变化与信用

**A/S** 报告优化器 `alive_frac=0.325316`、`mean_gate=0.069257` 是测得局部活性，不是学习/稳定性证明。主身体写入已有 `protect_body_update`、`step_optimizer`、计数和位移观测； `BudgetedAdamW` 储存分组学习状态，存在局部代谢与漂移保护。读信用、经历进展、延迟 actor、对象信用、ALIF 调度信用、证据版本更改均有不同回填路径。代码中 Gaze 的若干优化与 ALIF 有单独的 `opt.step()`，不能把「主训练步经过写保护」推广为「所有写入已经统一」。[写保护/计量](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/body_weight_update.py#L19-L96) · [AdamW 身份/状态接管](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/information_boltzmann/budgeted_adamw.py#L200-L227) · [Gaze 独立写入](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/gaze_pointer.py#L1140-L1178) · [ALIF 写入](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/learnable_alif_rhythm.py#L235-L282)

**CT 判读（↔ U04、U08、U09）**。应统一一次事实的来源及归属元数据，不能假定所有梯度是同一物理量、硬把多子系统合成一个学习率或奖励。提交/回滚要覆盖 `exp_avg`、`exp_avg_sq`、步钟、可塑性状态、尚未应用的信用和检查结果。**D** `BodyPlasticityRegistry` 与共同编辑合同未见已上线；任何跨类型变化都不能由登记器自动生成。

## B08 · 存档、SQLite 与历史连续性

**A/S** 活身体不是一个权重文件。由 checkpoint 张量、世界/cursor、快表、优化器、参与记录、待回执、RNG 和绑定因果档案共同重建；大档侧车仅快路径，不能替代主档整体验证。 `mother_checkpoint.save` 先保留档案快照，再写主体；拒绝在未收尾事务中保存。 `navigation_checkpoint.restore` 不准在已有热档案对象上混着恢复，并复制优化器状态避免两分支共用矩。[存档与归档](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/mother_checkpoint.py#L51-L132) · [恢复和动态分支](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/navigation_checkpoint.py#L8-L68) · [档案快照](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/causal_archive.py#L705-L742)

**CT 判读（↔ U03、U08、U09）**。 **A** 报告仅证明那次保存审计；当前没有 Cut 0 证明。 **D** 原档只读，副本上做先 A/A 处理硬件非确定性、再 A/B 影子等价；在未结算行动、重启、重复回执同样验输出、连续状态、世界、档案、水位和不同 RNG。较大重构另设语义迁移核验：档案和依赖边计数/起源、旧任务行为与未完成关系，刻意允许字节与硬件表示在迁移后因新机制产生解释得通的差异，不把 shadow 等价直接套给行为升级。

## B09 · 路由、效用与完整成本

**A/S 局部机制**。慢预测、档案后验、GDN 重算有不同输出及成本；`shared_contact.act_gate` 用少量近期对比记录，在单接触候选的条件用途路径混入 GDN 点估计，未同样更新后验尺度/假设。另有三阶判断和可选 `root_latent_planning`（源码默认关闭，已有 checkpoint 配置可能开启，本轮无配置证据，不标作活跃）。[实况混值](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/event_world_runtime.py#L214-L237) · [点预测及门](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/shared_contact.py#L287-L340) · [三阶门](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/three_tier_gate.py#L1-L17) · [可选根规划](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/root_latent_planning.py#L23-L50)

**CT 判读（↔ U02、U05、U07）**。报告有端到端时间、峰值、API、字节和局部 discovery/后用指标，不足以给每个规律报出同质量下真实摊还收益。**D** 统一成本账需记录发现/维护/调用/退回/复验和人的打扰，旧规律迁移前发现成本 = 未知而非零；分开预测决策损失和资源。路由的相关误差校准需要同查询同结果、实际到达标签、预先冻结预测；只给获选模型记分会选择性缺样本。 **?** 对历史有共同来源和波动的模型，组合方差/排序稳定需留出验证；「理论允许选择实现」并不证明新的路由精度或速度更好。

## 2. 割裂的责任定位与迁移处置

| 同一责任目前分散于 | 要保住的历史 | 后续联合或替换的方向，不先承诺实现 |
|---|---|---|
| B01、B05、B07：发出、收取、入证、付信用有多个标志 | 事件/动作原始 ID、版本、发出条件、回应者、实际消费 | 单一来源 lineage；同一真实证据可以有多种意义，但不能被冒充成多次世界事实。保留拒收原因与既有结算，逐步撤旧推断路径。 |
| B03、B04、B05：槽、规律档、未知对象、上下文各自寻址 | 经历与规律的独立身份、父依赖、查询与事件记录 | 热槽为可替换视图；对象身份、类型、作用域和实际程序独立于视图。替换槽位结算，不在旧字段上再贴新名。 |
| B04、B05、B09：基础预测、发现基准、候选升阶和成本未共享语义 | 发出时的冻结预测、实际结果、旧方案的工作点 | 同一查询合同上竞争；可评估不同实现的质量、缺测与可替换性，验证成功后关掉一条旧专用路径。 |
| B06、B07、B08：调度活性、参数活性和承诺保存分散 | 节奏、动作后果、未完成义务、可塑性与决策延迟 | 不能用 `waiting_count=0` 或新定时器替代持存；用可核验承诺与换路完成验收。 |
| B05、B07：结构修订和连续参数更新分开 | 已学状态、作用域与更新凭据 | 将不同更新解释为同一个版本化变化过程，保留不同物理实现，不额外造多个有各自真相的账本。 |

**X 已退役边界**：[11-28 回退记录](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/docs/information_boltzmann/CGB_FIVE_PHASE_ROLLBACK_20261128.md)。Stage I–IV、模板归纳与混合、充分统计量设施、额外 VOI、证书运行时和私有回放/发现调度已撤离活跃路径。不能把历史补丁无选择翻回来，也不能因它们曾被撤回，就禁止新的语义原生实现替代旧机制。

**D 与 ? 的最后区分**：Step 2C 的 `ProcessObject`、`RealizationRouter`、`ObstructionMaskLoop`、`BodyPlasticityRegistry`、`FullCostLedger`、`ViabilityGuard` 是[提出的统一合同](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/docs/information_boltzmann/CGB_UNIFIED_BODY_REFINEMENT_DESIGN_20261206.md#L337-L358)。还没有证据表明应各做一个管理器，也没有在真实 16025 上见到 V13–V15 的部署结论。15957→16025 报告中 16KB NLL 从 1.51345 到 1.51724（+0.25%），64 锁定事实开放 MSE −3.02%，隔离 MSE +0.80%，且留出 recipient contrast 转为负；这些是同时有进有退的前后比较，不是单因素因果对照。足以定位基线和要查的机制，不足以替任何后续总体架构背书。

---

# 03｜上下层交叉索引与重构决策

本表先答「缺什么能力」，再答「哪段代码该动」。一条短期测试通过，只能覆盖该行列出的契约，不能因此把一整项理论标成已进入身体。

| ID / 上层 → 下层 | 当前差距 | 建议与证伪见证 |
| --- | --- | --- |
| **X01 · U01/U09 → B03/B04** 高阶生成 | 关系及其依赖可保存，不等于规律本身是可求值输入或输出；四锚点只能是投影 | 新增原生可执行项，不给每种规律新增固定 Python 分支。留出一个未给宿主专用函数的保留情形：原规律传入构造器，返回新闭包，在未见对象上执行，并能修订闭包的内部子项。仅注册名称或调用 ID 判失败。 |
| **X02 · U02 → B04/B05** 部分性与概率 | 现役有后验和候选分布，不能由此推断统一 bind、失败质量守恒或高阶概率进入身体 | 先实现有类型的有限效应样本，验 `eval/compose` 与语义解释一致。区别模型内失败、执行预算耗尽与观测尚未到达；其中非完成原因不可用成功归一化掩盖。至少覆盖失败分支、组合、重放。 |
| **X03 · U03 → B01/B05/B06** 因果与实收 | 真正发出与生成候选已分路径；不能把回执字段旗标或整个多事件批的标签当作某个行动的观察 | 保留界膜作为事实来源，冻结发出时的动作/上下文，关联原行动、回应事件、实际消费和发行版本；现役回执走同一归因，模拟结果只进预测诊断。用错回应者、已重播、错版本、多段、乱序、重载来反证。 |
| **X04 · U04 → B03/B05/B07** 自动变化与信用 | 连续梯度已存在；编译的离散导数、结构运输和现役信用未形成一条实际执行链；经历地址被复用 | 将信用归到对象 ID、版本及证据，物理槽作为视图；显式实现一项跨类型编辑。固定同批真实证据对比「应用变化」与「完整重算」；迁移后旧版本可重放，未知、部分失败仍可观测。 |
| **X05 · U05 → B04/B05** 发现与修订 | 现役残差发现、作用域切割有实据，但不是可生成任意前提；源码可因累计负收益把规律记为 `revoked`，真假和经济状态没有分干净 | 把旧 `revoked` 当历史标签保留，先不自动翻译为“已证伪”；新状态分真值证据、调用资格、驻留。做两条配对反例：同一规律正确但变贵只降级；外界给受控反例才收缩或撤销适用域。同轨迹不可辨识时只能给未知/合法区分行动。 |
| **X06 · U06 → B01/B04/B06** 开放接口 | 现役多对象、多个动作入口不等于从经历发明接口；V10–V12 原型各自有显式原语/协议范围 | 从受控只读信息对象开始，运行时发现新能力及类型化适配，第二个客户端复用；名称匿名化并留出组合变化，排除预注册答案。没有足够区分证据则暂缓。不得用自己的模型输出造权限。 |
| **X07 · U07 → B02/B04/B09** 实现竞争与完整成本 | 三种预测器共用历史和编码；相互一致不等于正确；预估便宜不等于端到端划算 | 以同一查询与实收合同对照 `M_slow/M_law/M_gdn`，冻结发出时预测并记关联残差，用留出场景校准。成本按发现、重编译、调用、失败重开、维持与交互分别追踪；同质量再比较。自适应路由会选择样本，保留预定校准抽样，不把只算了便宜路径的样本当完整配对。 |
| **X08 · U08 → B01/B06/B07/B08** 持存、承诺与延续 | 队列不死锁是必要条件，不是承诺；V14 是隔离模型，V15 仅证明小型身体对经历敏感 | 保护连续状态和回退线路，但单独测“同一起点、不同真实经历 → 不同可核验承诺；原路线失效 → 换路线仍履约；新证据或撤权 → 能修订”。拒绝把事后输出不同当作见证。 |
| **X09 · U09 → B02/B03/B07/B08/B09** 可运行的有限身体 | Lean 存在性、参考执行、GPU 持续运行是不同东西；编出有限权重表不代表任意程序/权重可换 | 给程序、连续实现和成本账共用执行合同，起步只选一个真实闭环和实际预算。以后替换成功要同时满足表达能力、旧行为兼容、迁移延续及同质成本；不能用扩大样本掩盖机制缺口。 |

## 当前最值得先合并的四个责任

1. **同一个真实事件，只认一条归因。** 统一的是绑定行动、事件、消费与版本的谱系；不是把所有奖励、梯度和语言反馈加成一个标量。各自可以消费同一已验证回执作不同合法更新，账上需区分分摊与重复付费。参考 [真实回复核验](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/shared_contact.py#L514-L553)。
2. **同一个认识对象，只认一个稳定身份；允许多种表达。** 经历记录、可执行规律和热槽视图分层。旧 ID 仍是历史锚；新语义程序是真正的可求值对象。参考 [热槽参与记录](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/past_present_coevolution.py#L54-L82) 与 [现役经历槽信用校验](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/navigation_read_credit.py#L69-L94)。
3. **同一个查询，只比较同一个后果。** 可以先接薄的实现接口，等完整成本与误差被测清才替代固定师徒/固定重算路径。替代后不能同一路径有两个默认裁决者。当前经验方差不直接变成逐次可靠度上界；融合若要非负最优，使用带约束的求解，不能把截断后的逆协方差权重冒充最优解。
4. **同一份数据，不混写真假、经济性、驻留。** 当前 [负收益撤销分支](https://github.com/ywy366607/information-boltzmann-v1/blob/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f/scripts/ib_local/relation_discovery.py#L545-L586) 说明这不是抽象担忧。替代该策略时应单独保留旧信息，并用反例证明新策略不会将低使用率当假；若代码只加字段、仍由旧分支做最终裁决，不算重构完成。

## G0–G4｜实施顺序：用表达能力领跑，用迁移守住连续性

| 准入 | 交付物与最低验收 | 不通过时 |
| --- | --- | --- |
| **G0 · 留下起点** | 核验 16025 原件、对应因果库与世界状态的配套与哈希；只在副本跑 A/A，再跑影子开关 A/B。采样接在原选择之后，只查真实归因，涵盖挂起回执与保存重载。 | A/A 不稳先查基线；影子不等价先修采样，禁止靠缩短窗口掩盖。 |
| **G1 · 原生见证先跑** | 与 G0 可并行设计，不看旧槽限制。最小核心能真实运行闭包输入/输出、有限概率与部分性、可执行结构编辑、带预算的候选发现。上层定义给出语义前提和不能保证的边界。 | 只做了 `ProcessObject`、路由器、字段对齐或更新注册，不能称作首个 Lifecore 路径。 |
| **G2 · 接一条闭环** | 在 16025 研究副本选已有关系和可核验的新作用域：保留旧记录，迁移关系到可执行项；新证据驱动一个合法编辑；由新项改变下一次决策。基线、无高阶组合消融、无历史/打乱证据负对照共享固定外生输入或按预注册条件配对。 | 只在合成端点成功不算身体接入；只预测改变却不发生有效行动也不算。 |
| **G3 · 证明值得替换** | 通过连续性、留出语义能力和资源三类门槛；分别看旧能力、开放新能力、错误信用和完整成本。记下原默认路径与实际退役点，隔离回退可用；不比较不同质量的成功率。 | 留着旧路径做对照，定位是迁移、采样不足、语义实现还是物理预算问题，不能统一靠调参。 |
| **G4 · 反哺与升级** | 按首个实际失败回流到最小理论假设：如同观测不可分、近似误差相关、离散编辑代价或新能力权限。该改上层合同就改，保留反例和历史版本。 | 不用现有 Python 形状限制上层；也不因理论有存在性定理就承诺这个身体能运行无限对象。 |

### 第一条应做的可核验任务

用熟悉的书页/对话中的约定，给同一个后续问题两组真正不同的前序条件；允许对象关系改写和一条新组合路径。上层要求新程序表示的是**什么时候原规律仍有效，什么时候要调用另一条规律，以及这一改变怎样被后继活动使用**。保留作用域修正和无证据暂缓；再换一个留出对象，检验复用而不增加专用模板。如果改进仅来自残差拟合、现有检索更快，引用 `X07`，不要报成 `X01` 或 `X05` 成功。若当前唯一可用的是冻结报告，先补齐 16025 制品，只执行支持的离线对照，不把推演描述成已实盘发生。
