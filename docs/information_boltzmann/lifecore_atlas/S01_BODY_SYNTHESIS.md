# 梦漓 Lifecore 身体综合设计 · S01

基准：身体 `c0cb53fdd8741eaa951aad2693b5aca3b582fb4f`，图谱 `3b6a5b38799501755ae9fe0c452a3119cc01a599`。这是身体改造设计，不是新增数学版本、实盘证明或已实施补丁。保留 U/B/X 作为检索编号，以下 S 为替代方案，不是新器官划分。现役 16025 存档未取得；源码路径存在不等于已启用。V14/V15 不计入 Git 基准。

## 1. 综合结果：身体不再由独立功能的集合构成

从“负责预测的网络、负责显式规律的库、负责发现的机制、负责问题的机制、负责优化的机制”转为一个可变化的生成过程网络。物理状态可以仍然分布在张量、持久化记录及有效程序上，但只对同一个认知对象保存一套可追溯的身份/版本与语义权威；不要求所有张量语义等同，也不要求所有学习使用一个优化器。

设身体状态 X=(h,θ,R,E,q,b)。h 为实际递归态与短期状态，θ 为连续可塑参数，R 为有限可执行生成结构及其环境，E 为证据与历史引用，q 为未完成关系/当前承诺，b 为资源与可塑性状态。这里是坐标，不是六个数据库。联合演化由以下三个相互嵌套的规律描述：

1. **生成：** `eval(r, x; ξ, b) → (outcome, continuation, trace, spent)`；`r` 可是值、闭包或带状态的受约束过程。可执行项解释到共同语义域 D 的相应片段；连续张量原语只在其自身合同内使用。
2. **变化：** `X' = X ⊕ δX`，合法变化由真实证据及内部目标产生候选，并以实际用途、误差合同与成本选择；同一变化通过依赖图传播，连续梯度、统计更新、结构编辑、跨类型迁移是不同实现。
3. **代谢：** 在有限计算、存储、交互预算下，动态决定哪些表示、求值、编辑与接触值得维持；保留可存活与未来可塑的路径。资源选择不等于命题真假。真实外界行动经过既有界膜授权与因果提交，不是内部 eval 的可交换特例。

三者不互相调用三个中央服务：生成项包含可编辑的生成项，变化本身可表示为生成项，代谢调整生成和变化的执行精度与资源。身体内实际执行的是局部过程之间的组合与反馈。不可由现有定理推出普遍有效的发现算法、统一全局势函数或稳定性保证，这些不设为实现前提。

## 2. S01：统一生成表示及求值（吸收现役三套规律执行）

### 2.1 实际被替代的东西

| 源码锚点（scripts/ib_local/） | 现役机制 | 目标处置 |
|---|---|---|
| causal_relation_program.py:21–109,842–925 | Port/Operation/Variable/Call/PortValue；execute；_compose_fixed 生成固定接线 | 保留共享变量约束及实际绑定优先；迁移接线为普通项。替代 _compose_fixed 与 execute 的专用路径，不保留第二个解释器 |
| generative_relations.py:48–87,141–194,353–576 | 两个 PROGRAMS；程序概率权重；证据数据集/组织分裂 | 两个 PROGRAMS 成为初始可执行项；概率混合与共识作为明确不同构造；组织分裂转为普通编辑候选，退役固定 PROGRAMS 分支（等价验证后） |
| relation_discovery.py:114–233,262–411,423–519 | 固定六角色切片、COMP_WIDTH/COMP_RANK、串行 residual deflation、低秩 SVD | 低秩函数成为捕获参数的生成项；固定六角色为旧项迁移编码；新发现生成实际子项与依赖，而非新槽编号；退役固定切片求值路径（旧项迁完后） |
| relation_discovery.py:593–653 | propose_unknown_binding 重新实现一次规律扫描、按 shift.norm 选问题 | 从同一求值轨迹获得未绑定端口、分歧及影响；删除重复扫描，探索不限定最大位移 |
| shared_contact.py:305–383 | GDN forecast/expression_logp | 保留实际递归计算；作为有版本状态与明确作用域的连续原语；不强行离散化权重 |
| causal_relation_program.py:248–310,705–839 | 统计后验及机制求值 | 后验作为有证据支撑的分布原语；模型输出与观测分开；同合同可替换实现，不将所有分布混为一种 |

### 2.2 身体原生表示（不是 ProcessObject 再包装一层）

最小项语法：`Value | Var | Pair | Project | Lambda | Apply | Guard | Weighted | Bind | BoundedLoop | Primitive`。类型包括地基标量、向量/张量（shape、坐标版本）、积、函数及效应；注册的连续原语持有参数和真实作用域合同。带预算的失败、未完成、模型预测失败和未到达证据分开。外部真实调用有独立效果许可，不允许学习出的闭包自行扩权。可持久化闭包 = 项 + 可序列化捕获环境 + 对象版本引用，而非 Python callable 的 ID。

V8_GenerativeChange.lean 的 Ty/Term/derive_correct 是整数、积、函数、共享 Fin4 加权情景的精确核；V9_StructuralEdit.propagate_correct 是同类型结构编辑核；V10_TypedMigration.eval_rewrite 是捕获避免的语义运输核。将 tensor/GDN 接进此语言必须新增原语合同及对应变化实现，不声称上述定理直接涵盖 PyTorch 或浮点误差。对不可增量的原语允许重算，保留代价；对递归生成对象不要求整个 D 可计算。

### 2.3 不是重新造一套规律，而是把已学规律编进去

现役发现器中每个记录 r 的实际计算是：

`z=(ψ−μ)U; c=zΘ+b; shift=guard(ψ)·cVᵀ`。

现役 `evaluate_relations` 的顺序状态为 `(comp_buf, delta_total)`，后继 ψ 依赖这个状态，而不只是 `parent_ids`。迁移必须忠实保存这一隐式依赖：旧记录按现役顺序编为 `fold` 中的一系列闭包；捕获旧 comp_slot、父存活判断、scope_cuts 和所有矩阵。旧闭包运行与旧函数比较时必须保持 exclude_id、scope 半径/余弦、半空间切割、坐标前缀、mask、COMP_RANK 及浮点顺序。不能把 parent_ids 直接当成完整 DAG 后宣布语义等价。新发现则直接使用显式依赖及有类型函数参数，不再依赖固定 comp_buf。

```
legacy_law = λ(context, carry).
  let ψ = old_features(context, carry) in
  let c = ((ψ[:dim]-μ) @ U) @ Θ + b in
  let g = old_scope(ψ) ∧ parents_available in
  (update_legacy_carry(carry, g*c, g*c @ V.T), trace)

new_law = λ(parent_law, context).
  λ(x). bind(apply(parent_law, x), λy. local_transform(context, x, y))
```

第一段是旧规律的运输，第二段才是新结构的生成路径。`parent_law` 是实际函数值，替换它会改变闭包行为；不是按名称找固定宿主函数。对旧路径使用兼容编译器而非永久 `LegacyLaw` 特殊器官；迁移完成并验旧作用域、后验与失败后，关闭旧默认 evaluator。老实验作为隔离对照。

### 2.4 GDN 与生成结构真正耦合

保留 GDN 作为高带宽连续同化实现，但不以 32 层、32 槽、四锚点为语义边界。现有 PastPresentField 的 anchors 是可替换局部读出；只要语义接口兼容，可动态改变工作区形状。采用对象局部视图 `view(r, h, ξ)` 和有版本的读参与轨迹，GDN 可以读取 r 的执行结果/局部摘要；GDN 的真实条件残差和可学习特征反向进入 r 的候选原语与结构变化。驻留梯度不能替代结构信用。新关系可在相同质量下替代部分 GDN 重算；这是真正的认知卸载而非再增加独立预测器。

## 3. S02：统一变化与发现（吸收现役学习分叉）

### 3.1 以同一个版本化变化代数为实际更新路径

`δ` 是源类型/目标类型、源版本、目标结构、前置合法性、依赖及运输的组合。运行时需要保存真实的 edit/patch，而非仅保存更新日志。连续更新可仍用 BudgetedAdamW；结构更新使用 V8/V9 的差分变换、V10 的类型运输；原语变化可通过精确差分或完整重算实现。对 `r` 及其输入同时变化，满足 `patch(eval(r,x), Δeval(r,δr,x,δx)) = eval(r',x')`（离散核精确；张量合同给误差和数值条件）。不要求每次更新都比重算便宜。

不同机制共享的是候选变化生成、实收证据、语义验证与依赖传播；不把连续梯度、统计置信度与行动收益加成一个标量。证据来源与消费归属唯一，同一证据可合法更新不同对象。真实观察本身不可被候选更新改写。未发出的影子行动不能认领已发出行动的回执。下游调用捕获旧版本时不因新编辑被静默改义。

| 旧机制 | 新变化族 / 吸收方式 | 可以撤掉什么 |
|---|---|---|
| shared_unknown_bindings.commit (917–1030)、question_evidence_chain.evaluate_evidence_admission (203–379)、causal_relation_program.revise (154–218) | 证据支持的环境绑定/约束变化，记录旧版本与实际入证 | 重复的版本裁决/回填路径；保留已有证据准入判断及参与记录语义 |
| generative_relations.organize (353–576) | 结构分裂、重组和模型候选，沿同一 edit 语义验证 | 专用重组提交器；保留统计证据分数与 SVD 候选算法 |
| relation_discovery.observe_consequence (521–589) | 作用域守卫或生成项变化、证据状态修改 | 独立的累计负增益撤销裁决，避免经济性冒充证伪；保留旧 status 和反例记录 |
| relation_discovery.propose_and_validate (423–519) 与 shared_unknown_bindings.publish_discovery (1032–1060) | 有限搜索产生新项、新条件、新端口的 edit | 固定角色模板与“问题提交后额外发现”作为唯一触发路径；已有拟合过程先成为候选产生原语 |
| navigation_read_credit.settle_read_credit (68–148)、relation_retention_use (18–245)、experience_consolidation (26–118) | 同一对象身份/版本下对不同表示的驻留更新与证据支持变化 | 对同一职责的平行生命周期裁决；梯度偏好和证据贡献不能直接等值合并 |
| body_weight_update (57–96)、gaze_pointer (1159–1178)、learnable_alif_rhythm (235–286) | 连续参数变化事务，保留各自学习率、矩、步钟及局部信用 | 裸 optimizer.step 的绕行；不要强制统一成一种 optimizer |

### 3.2 如何从一个错误产生真正的结构改变

对同一证据 e 和已有执行轨迹 τ，构造有限合法候选集合 `Cand(R,e,τ,b)`，包括：局部参数更新、捕获环境更新、guard 细化、替换子项、加入一个可观测参数、组合已有闭包、保留未知。用现役后验、留出证据、SVD 和连续残差提供提案，不把它们视为普遍发现算法。对每个候选在同一事实来源和可比条件下求值，按用途/可靠性/完整资源成本选择；不可辨识则保留不同假设并允许受约束探测。V9_EvidenceEdit.generate_exact 的有限叶编辑和选择最优性、V1E 的精确价值回拉、V10 的捕获避免迁移支持这个设计的部分环节，不证明这里的开放候选生成器完备。低阶原语可以从旧机制继承；新原语由连续特征和组合搜索提议，经类型、可观测性和后续实证接纳。

区别三个变化：事实支持改变、调用经济性改变、驻留改变。它们可以共同发生，但不自动互相推出。一次修订产生新的对象版本，并使实际依赖项失效/重新求值；不必全表重算。必须在下一次真实计算使用新版项，不把结构信用仅写入诊断。

## 4. S03：统一有限资源下的选择与持存（不是另一个中央控制器）

选择工作集、预测实现、参数可塑性、行动路径与等待节律都使用“给定合法可行集合，按风险与完整资源约束选择局部变化”的共同形式。保留它们各自的可行域、单位、局部动力学及时间尺度，拒绝把所有目标混成单一奖励。采用明确误差/成功合同、多维资源向量、局部资源价格或 Pareto 比较。真值/调用资格/驻留分开，资源紧张时优先改变实现、精度与驻留，而非抹去历史证据。

- 预测选择：`shared_contact.act_gate`、`event_world_runtime._condition_use_values`、`three_tier_gate.decide_tier`、`root_latent_planning.teacher_budget` 中同合同的重复预测选择改为局部实现选择；旧 root planner 是否活跃待存档确认。不把动作选择、观察、反事实混同成一类预测。估计相关误差时保存偏差和配对冻结预测、选择偏差与坐标版本。
- 工作集和记忆：PastPresentField.refresh_workset、experience_consolidation.replacement_slot 和 relation_retention_use 的选择逻辑共享对象资源合同，但保存各自证据、不同时间尺度与物理载体；热缓存不是认知本体。固定 24+8 只可作早期策略。
- 接触与节律：Gaze、ALIF 保留可用的连续实现与真实历史；候选生成/接触排序逐渐使用同一可执行生成结构，不永久硬编码按对象种类的认知器官。授权、作用域和实收始终走既有界膜；实际外部效果不可在纯 eval 内发生。V11 未探索零质量不等于禁探索；等待可行不等于有效存活。
- 物理资源成本与决策价值不天然同单位。按实际发生计发现、调用、维护、重编译、失败重开、复核、人类打扰；旧发现成本未知不能报零。只有在同可靠性/任务质量下比较净成本。历史不丢失并不要求跨新旧架构逐位相同，需报告不可运输状态。

## 5. 融合后的身体（职责图，而非三层管理器）

```
              原有界膜 / 实际外界事件与授权
                        ↕
    连续动态介质 h,θ ↔  有效生成项 r + 捕获环境
             ↘         ↕         ↙
        同一证据支撑的局部变化及依赖传播
                        ↕
           多尺度有限资源分配 / 状态持存
```

这是对现役实现的替换：规律从固定接线与低秩记录升级为可执行值，学习从多处各自定义的结构修订升级为共同变化语义，资源选择从多套特殊策略升级为局部合同下的可替换实现。实际计算可并行、分布、多时间尺度；不是按图新增三个模块。接口可以薄，但最终每一项被吸收的旧路径必须失去默认裁决权，不能永远双轨。

## 6. 实施不是另一个测量计划：按替代关系提交

**提交 A（生成结构替换）：** 在现役副本上扩展现有 typed execute，而非另做独立 demo 项目。实现项和闭包、明确效果与预算，编译 `_compose_fixed`、两个 PROGRAMS 与现役 `discovered_relations`。旧 evaluator 作为冻结对照。先把 `_compose_fixed` 和重复 `propose_unknown_binding` 扫描替换为共同求值/轨迹；有约束重复绑定仍保留其证据语义。最低功能验收：全部旧活跃规律和历史可用版本的旧调用相容；生成一个真正可传入另一闭包的结构值，调用并修改其内部，区别加一条宿主函数。使用原始身体实际张量而非另造任务。若实际输入缺失，先在原有测试合同跑迁移对照，不宣称实盘。

**提交 B（变化替换）：** 同一项的结构变化接入实际证据和连续残差，保留旧修订器作为候选生成器而非最终提交者；版本、证据与依赖变化原子化；移除固定结构的专用修订裁决，至少有一个真实旧机制被新变化路径替代。构造同类型及一次真实跨类型运输；实际下游调用消费新版项。对照全量重算，保留重算回退和费用。驻留更新与结构变化的因果链分别记录，不将梯度偏好当结构修改。

**提交 C（资源与连续介质共演化）：** 把生成结构接进连续计算及残差反馈，用真实比较替代固定师徒、重复选择与错误的经济性撤销；不先规定 32 槽/四锚点/参数量永远不变。只有实际关闭旧路径后仍保留能力且不丢失历史，才算一次融合完成。然后以自然信息流中失败提出下一轮身体或理论改进。

每个提交的测试应短、可重放、直接验证迁移/删除所需合同；不是新的长期影子研究。原始存档不改，先 A/A 后只读接入 A/B，检查待结算回执和真实身份。独立原语或旧状态尚无法运输时保留并说明理由，不因追求三条公式而删除独占能力。优先比较实际能力增长和独立特殊规则的减少；代码行数与参数规模不作为目标函数。无需等所有理论义务完成再开身体改造，也不允许以实盘 NLL 微降替代高阶生成能力。

## 7. 可追溯的理论索引与边界

S01: U01/U02/U06/U07/U09；V5_MixedRecursiveSolution.mixed_recursive_solution；V8_GenerativeChange.Term/derive_correct；V9_StructuralEdit.propagate_correct；V10_TypedMigration.eval_rewrite；V10_DomainBridge.synthesized_port_published_in_D。一般 D 的非可计算边界仍由 V9 限制；高阶语义不是任意张量的既成解释。

S02: U03/U04/U05/U08/U09；V1E.TypedEditCategory/changePullback_comp/omegaQbs_lfp_change_propagation；V9_EvidenceEdit.generate_exact/indistinguishable_no_universal_discovery；V9_StructuralEdit；V10 运输。反向表格优势为有限链 Lk+m<mL 条件，不是一般指数加速。没有证明现役发现器自动生成任意编辑，也不承诺普遍增量加速。

S03: U02/U03/U06/U07/U08；V9_ChangeCost；V11 协议桥；V12 目标工具；V13 影子合同；BlockD 存活核。独立概率交换不等于有因果依赖的动作交换；非空后继不等于无限实盘进展。

源路径一律以固定提交为准：https://github.com/ywy366607/information-boltzmann-v1/tree/c0cb53fdd8741eaa951aad2693b5aca3b582fb4f 。上层检索图谱：https://github.com/ywy366607/information-boltzmann-v1/tree/3b6a5b38799501755ae9fe0c452a3119cc01a599/docs/information_boltzmann/lifecore_atlas 。

**本次交付的边界：** 对上述关键源码与数学模块作了定向读取；不是 200 个模块的完整动态 CT，不含本地另一个 AI 未推送的工作。未取得 16025 checkpoint、绑定 SQLite、世界流、运行配置；未运行 Lean 或新身体，未提交或修改远端。不把设计中的 S01–S03 标记为现役能力。

---

## 8. 实施方向约束与 `cycle=16025` 本地存档实证补遗（2026-12-06 定稿）

1. **五项总方向约束（贯穿 S01–S03 每一刀）**：
   - **`S01` 原生高阶生成结构**：直接以可序列化闭包（项 + 捕获环境 + 明确版本引用）替换 `_compose_fixed`、固定 `PROGRAMS` 与 `relation_discovery` 双重矩阵扫描，不为旧解释器包壳。
   - **`S02` 统一变化生成与提交**：不仅统一 `X ⊕ δX` 提交事务，更让学习规则 `L : (X, E) → T(ΔX)` 作为高阶认知对象进入同一生成域，并支持元编辑 `L' = L ⊕ δL`；SVD、NIG 分裂、半空间切割与梯度仅作初始原语。
   - **四维生命周期分离与双模版本闭包**：彻底拆开「事实支持（`supported / scoped / falsified / unverified_legacy_revoked`）」「适用条件（显式 `Guard`）」「调用经济性（`callable / deferred_uneconomical`）」与「热冷驻留（`hot / warm / dormant`）」；区分历史/在途专用的 **`PINNED` 版本引用**与活认知依赖专用的 **`TRACKING` 版本引用**——既保住历史与在途行动不被改义，也允许上游真正证伪沿依赖传播，而不因经济退槽制造僵尸子节点。
   - **`S03` 全身体资源与接触动力学**：不只连接 GDN 与显式规律，同步收敛 Gaze、ALIF 节律、主动提问、Root Latent Planning、工作集驻留、计算路由与 `BudgetedAdamW` 的共同有限自由度/多维成本契约。
   - **双向进化验收**：每次融合同时检验**减法吸收**（旧重复裁决实际退场）与**生成性扩张**（不改宿主 Python 即可组合产生此前没有的新认知行为）。

2. **本机 `cycle=16025` 原档与 SQLite 只读核实补遗（填补远端 `?` 项，不改原件）**：
   - 源存档 `F:\mengli-context-compositional-15957-20261205\body\last.pt.gz`（`SHA-256: 9ef88f533da2132c2168015644e402fcd5e38e4ac4f4cbdf0f96c6e4575b6d83`）：实测现役隐藏开关 `joint_relation_update_schema=1`、`joint_relation_update_revision=4`、`epistemic_value_schema=5`、`root_latent_planning_schema=1`、`identity_preview_revision=1`、`relation_retention_use_schema=2`、`causal_use_arm='C2'`、`settlement_kind='finite_relation_use_v5'`、`config.encoder_subspace_metric=False`；**确认 `execute_programs` 实际运行重叠共识协调分支且旧 `root_latent_planning` 处于启用态**。
   - 实盘跨拍在途行动锚点：`event_horizon_ledger.pending['action:1192']` 绑定未决问题 `unknown:7554`（受众 `['book', 'mother', 'tool:calculator']`），作为 `G0` 与 `PINNED` 版本保持的真实检验标尺。
   - `working_7bcb1878eed744af9b26a282c832a001.sqlite` 全部 `20` 条 `discovered_relations` 实况：名义 `12` 条 `revoked` 中仅 `4` 条（`disc_rel:2/4/6/9`）达到反例阈值 `reversal_count >= 3`，其余 `8` 条均由 `revoked_negative_post_gain` 经济分支直接撤销（`disc_rel:8` 与 `disc_rel:15` 甚至 `reversal_count=0`）；名义 `8` 条 `active` 中，`disc_rel:11`（`uses=10, gain=+0.0449`）与 `disc_rel:14` 因上游父节点 `revoked` 被 `active_ids` 连坐置零而实际僵尸化，真正可执行仅剩 `6` 条（`3, 16, 17, 18, 19, 20`）。

3. **`S02` 与 `G0` 实质收口与检验边界（2026-12-06）**：
   - **严格词法作用域、Kleisli 分布单子与运输**：[lifecore_exec.py](../../../scripts/ib_local/lifecore_exec.py) 收紧为严格词法闭包（捕获自由变量快照并克隆隔离张量，禁止泄漏调用方 `work_env`），补齐 `free_vars` 与避捕获替换 `subst_term`、保留缺损质量的有限分布 `WeightedDist`（支持逐点 Kleisli `Bind` 而不丢弃存活分支）、`RetractionTransport` / `eval_incremental_patch`（`eval(r', x') = patch(eval(r, x), Δy)`），以及 `LifecoreObject.compiled_cache` 选择性依赖失效（仅清 `obj_id` 及其传递后继）、跨折叠共享 `Budget` 与根级单次 `wall_ms` 统计。
   - **可持久化变化引擎与自修改学习闭包**：[lifecore_change.py](../../../scripts/ib_local/lifecore_change.py) 以 SQLite 表 `lifecore_object_versions` 与 `lifecore_change_log`（兼容 `?mode=ro` 只读库）持久化对象历史及一等可执行学习规则闭包 `lifecore:learner:consequence` 与 `lifecore:learner:meta_consequence`；[relation_discovery.py](../../../scripts/ib_local/relation_discovery.py) 将 `strict_legacy_revocation` 默认值切换为 `False`，支持无 `mu_in` 的原生高阶 `D_exec` 规律在 `observe_consequence` 中通过 `latent_halfspace_allow` 进行局部 `Guard` 精化而不崩溃，在 `overwrite_zero_out_of_scope` 下对失活/阻断/退槽父依赖的 `comp_buf` 槽位显式清零，并把 [generative_relations.py](../../../scripts/ib_local/generative_relations.py) 与 [shared_unknown_bindings.py](../../../scripts/ib_local/shared_unknown_bindings.py) 的结构分裂/共享/吸纳变更统一记入 `lifecore_change_log`。
   - **界膜（Membrane）`G0` 加固与实测边界**：[lifecore_shadow_gate.py](../../../scripts/ib_local/lifecore_shadow_gate.py) 以显式字节预算替代候选数误读，移除到达时隐式补造兜底票据（对未登记行动明确返回 `reject:unregistered-ticket`，仅在 `_snapshot_pending_actions` 预锁定原档在途 `action:1192`）；[test_lifecore_g0_shadow_gate.py](../../../tests/test_lifecore_g0_shadow_gate.py) 通过 **4 步含真实 `save_ckpt` → 关闭 → `load_strict_engine` 重加载**的确定性 `A/A == A/B` 检验，校验全量 `31,574,872` 参数字节流与全部优化器状态张量的逐字节 `SHA-256`。**边界说明**：`G0` 检验针对离线本地环世界（Umwelt）与视界（Horizon）步进+存盘重加载零扰动等价性，不涵盖远端 LLM 实时网络往返。

4. **`S02` 语义收口与 `S03` 全身体零参数共演化（2026-12-06 收官）**：
   - **消除旁路记录与伪学习器外壳**：彻底删除 `record_external_structural_edit`、1-原语透传壳学习器、中央资源管理器式 `compute_metabolic_budget` 及 SQLite `side_effect_fn` 回调；不新增任何 `lifecore_*.py` 管理文件或 `ResourceManager`。
   - **六项 `S02` 语义缺陷闭合**：严格执行 `(obj_id, version)` 不可变语义版本与可变遥测表 `lifecore_usage_stats` 分离；将版本持久化、`lifecore_change_log` 与投影同步统一收拢于单事务 `SAVEPOINT lifecore_tx`；`WeightedDist` 显式保留 `defect_mass`、`open_mass` 与 `unexplored_mass` 并严格区分条件均值 `conditional_mean()` 与非归一化积分 `weighted_integral()`（`relation_discovery.py` 按 `weighted_integral()` 积分，不把失败分支当作满额成立）；`deferred_uneconomical` 父节点在被活跃子规律依赖时按需填充 `comp_buf` 而零独立偏移；`refine_guard` 正确累计 `reversal_count`；`Apply`/`stage_edit` 实施最小操作类型检查，未认证 `RetractionTransport` 自动校验并回退精确 `eval_term`。
   - **自主高阶发现、在线元学习与真实可执行结构闭环**：提取共享 Student-t 与精确类内杠杆（`1/n_k`）MDL 检验器 `_score_heldout_student_t`，使自主构造的 `Guard(latent_halfspace_allow, ...)` 分段机制闭环（配最大间隔超平面中点）在真实经历上与连续 SVD 同台竞争；`observe_consequence` 在真实反例分裂下自动触发 `lifecore:learner:meta_consequence` 在线修订 `lifecore:learner:consequence`（$L_{t+1}=L_t \oplus \delta L_t$）；[lifecore_exec.py](../../../scripts/ib_local/lifecore_exec.py) 新增可执行半空间守卫闭包 `build_scoped_relation_closure`（含 `split_relation_slot` 自动孵化互补子闭包）与未决前提闭包 `build_unknown_premise_closure`（随证据 `support_count` 收敛 `open_mass`）。
   - **`S03` 跨器官有限自由度共同物理学耦合**：[past_present_coevolution.py](../../../scripts/ib_local/past_present_coevolution.py) 在**零新增神经网络参数**的前提下，将高频压缩旧经历让位于工作集槽位并把 `hot` 活跃 `D_exec` 规律（`slots_id < 0`, `versions = obj.version`）提升进 32 层 GDN `PastPresentField`，[navigation_read_credit.py](../../../scripts/ib_local/navigation_read_credit.py) 将真实 `-receipt.bias.grad` 导数写回 `gdn_read_credit`；无因次压缩比 `kappa`（`1 - kappa`）与 `open_mass` 经 [causal_relation_program.py](../../../scripts/ib_local/causal_relation_program.py)（`mechanism`）自然流入视界（Horizon）接触估计 [event_world_runtime.py](../../../scripts/ib_local/event_world_runtime.py)（`_condition_use_values` 加 `open_mass * ln 2`）、[root_latent_planning.py](../../../scripts/ib_local/root_latent_planning.py)（校准步长按 `1 / max(0.25, 1 - kappa)` 伸展并在 `open_mass > 0` 时即时唤醒）与 [alif_executive.py](../../../scripts/ib_local/alif_executive.py)（抑制已压缩域的冗余海马重放）。
   - **遗留存储边界诚实说明**：为保障 `cycle=16025` 在 `G0` 下的逐字节存盘重加载等价性（`2/2`），`GenerativeBank` 张量缓冲与既有 SQLite 表（`discovered_relations`、`relation_program`、`unknown_bindings`）现阶段仍作为统一 `SAVEPOINT lifecore_tx` 下的同步存储投影保留；物理淘汰旧表结构需待 `16025` 之后实施显式归档迁移时推进。

---

## 9. S04：身体消元与原生化（单规律锚点双射、移除全局 $\kappa$ 抑制、原生张量消元、连续元学习、提交优先与有界热驻留，2026-12-06）

针对 `6a785c6` 源码审阅指出的六项结构隐患（`PastPresentField` 锚点复用叠加预测、位置负槽号与无版本号读信用、全局 $\kappa$ 压缩学习率与校准步长、`relation_discovery` 残存三枚 6-slice 宿主原语及误标阶次、`version==1` 硬编码元学习门槛、以及 `GenerativeBank` 先改内存后写 SQLite），S04 在零新增 `lifecore_*.py` 管理文件的前提下完成身体消元与原生化，并通过 `16025 -> S04` 迁移副本开展真实环世界（Umwelt）连续生长检验：

1. **单规律独立 `PastPresentField` 锚点与双射 `lifecore_uid` 身份**：
   - [lifecore_exec.py](../../../scripts/ib_local/lifecore_exec.py) 为每个持久对象分配并持久化单调递增双射 `lifecore_uid`（`LifecoreStore.ensure_uid` / `uid_by_obj` / `obj_by_uid`，经 `metadata['lifecore_uid']` 落盘，消除位置索引 `-(idx_l + 1)` 导致的身份漂移与版本混账）。
   - [relation_discovery.py](../../../scripts/ib_local/relation_discovery.py) 新增 `evaluate_single_law(..., include_deferred=False)` 与 `force_eval_id`；[past_present_coevolution.py](../../../scripts/ib_local/past_present_coevolution.py) 在 `refresh_workset` 中对每个活跃规律单独求值锚点（`slot_id = -store.ensure_uid(law_obj.obj_id)`，不再用全局求和 `predict_discovered` 填充所有槽位），并按实测单位成本净价值 `object_net_worth(store, obj_id)`（由 [lifecore_change.py](../../../scripts/ib_local/lifecore_change.py) 基于真实 `eval_steps` 与 `tensor_ops` 统计）排序晋升与淘汰。
   - [navigation_read_credit.py](../../../scripts/ib_local/navigation_read_credit.py) 结算时通过 `store.obj_by_uid[-sid]` 精确回查，核验 `cur_obj.version == l_ver` 且未证伪方予入账（`causal_archive.py` 同步保护 `slots < 0` 负槽号）；不把负槽位强塞入旧 `CausalArchive` 正整数 `relations` 槽位。

2. **彻底移除全局 $\kappa$ 抑制控制器，保留局部价值与实测净成本**：
   - 删除 [alif_executive.py](../../../scripts/ib_local/alif_executive.py) 与 [root_latent_planning.py](../../../scripts/ib_local/root_latent_planning.py) 中使用全局残差解释率 $\kappa$ 压低整体优化器学习率及拉长校准步长的机制，避免局部规律解释某一场景（如母亲对话）时压制其余域（如书页与工具）的正常可塑性。
   - 保留局部 `open_mass * ln 2` 的未知信息探索价值与单对象 `object_net_worth` 成本对比；[root_latent_planning.py](../../../scripts/ib_local/root_latent_planning.py) 的 `teacher_budget` 仅扫描 `residency == 'hot'` 未知对象。

3. **消元 `relation_discovery` 6-slice 宿主原语与二套发现器合流**：
   - 删除 `_eval_legacy_rec`、`_disc_eval_legacy`、`_disc_eval_masked` 与 `_disc_parents_ok` 等固定 6-slice 宿主原语及独立的 `_propose_higher_order_regime_law` 分叉。
   - [lifecore_exec.py](../../../scripts/ib_local/lifecore_exec.py) 补全批量感知 `Guard` 混选与一般张量代数原语（`has_key`、`ctx_field`、`zeros_like_field`、`cone_halfspace_mask`、`lowrank_bottleneck`、`linear_lift`、`even_zeta`、`tanh_vec`、`gate_mul`、`outcome_vec`），`compile_discovered_record_to_dexec` 将历史 6-slice 记录直接编译为纯 `D_exec` 张量 AST 闭包。
   - 诚实区分阶次标签与统一发现器 `_propose_from_dexec_grammar`：一阶半空间分段律实事求是标为 `'piecewise_guard'`；仅当闭包真正以 `Apply(VersionRef(parent_id), ...)` 复合既有可执行规律作为高阶输入并构造新效应时才标为 `'higher_order_combinator'`（测试与发现器不再混称一阶分裂为高阶）。

4. **连续在线、可收紧亦可放松的元学习闭环**：
   - 删除 [relation_discovery.py](../../../scripts/ib_local/relation_discovery.py) 中 `if int(learner_obj.version) == 1:` 的单次门槛；[lifecore_change.py](../../../scripts/ib_local/lifecore_change.py) 的 `_lc_should_meta_adapt` 与 `_lc_propose_meta_edit` 按累计使用窗口的实测反例数与退槽误伤悔恨（`window_reversals` / `window_false_deferrals`，`include_deferred=True` 影子反事实探针）持续驱动 `L_1 -> L_2 -> L_3 -> ...` 在有界范围内收紧与放松。

5. **提交优先（Commit-First）、`16025 -> S04` 显式迁移与有界热驻留（Bounded Hot Residency）**：
   - [generative_relations.py](../../../scripts/ib_local/generative_relations.py) 将 `GenerativeBank.commit` 改写为**先提交 `_commit_relation_edit` 与 `SAVEPOINT lifecore_tx`、后具象化内存张量槽（`_materialize_slot_from_lifecore`）**；若事务验证失败则内存中 `GenerativeBank` 张量保持零修改。
   - [lifecore_change.py](../../../scripts/ib_local/lifecore_change.py) 新增 `migrate_archive_to_s04`、`migrate_checkpoint_to_s04`、`hydrate_lifecore_object` 与 `rebuild_projections_from_lifecore`。在大规模老档（`16025` 含 `5,149` 条 `rel_prog:*` 与 `7,554` 条 `unknown:*`，合计 `12,725` 对象）迁移时，仅对 `lifecore:*`、`disc_rel:*`、当前存活 `bank` 关系及最近 `16` 条 `unknown:*` 标记 `residency='hot'`（`get_lifecore_store(include_warm=False)` 超过 `500` 条时按头节点 `residency='hot'` 有界加载），其余历史节点维持 `warm` 驻留于 SQLite，并在使用或提交时按需 `hydrate_lifecore_object`；实盘进程内存自 `7,303.7 MB` 降至 `1,301.6 MB` 量级，VRAM 维持 `2.147 GiB`。

6. **实证验收与环世界（Umwelt）连续运行边界（最终修改后全部重跑）**：
   - AST 合约核验：[audit_shared_relation_contract.py](../../../scripts/audit_shared_relation_contract.py) 的 `function_source` 解析 `7/7` 现役合约函数正常（`organization_features`、`organization_evidence`、`organization`、`prediction_features`、`revision`、`composition`、`unknown_commit`）。
   - 核心回归测试：全部 `16` 套（含 [test_lifecore_s04_elimination.py](../../../tests/test_lifecore_s04_elimination.py) 新增 5 项 S04 专项检验）共 **`140 passed, 1 warning`**（`120.02s`）。
   - 硬化界膜（Membrane）`G0`：`CUBLAS_WORKSPACE_CONFIG=':4096:8'` 下 [test_lifecore_g0_shadow_gate.py](../../../tests/test_lifecore_g0_shadow_gate.py) 含真实存盘重载 `2 passed, 1 warning`（`218.66s`）；原档 `F:\mengli-context-compositional-15957-20261205\body\last.pt.gz` 全程未动（`SHA-256: 9ef88f533da2132c2168015644e402fcd5e38e4ac4f4cbdf0f96c6e4575b6d83`）。
   - 迁移与活环世界（Umwelt）连续切片：`migrate_checkpoint_to_s04` 生成 `D:\mengli-s04-seed-16025\body\last.pt.gz`（`schema=4`、`SHA-256: 2a9121d334b5ca56d658d1b4c83f55d55eba55e020572311767a3bcd244b0504`）；随后于 `D:\mengli-s04-live-16025-20261206` 执行 90 秒预算活环世界切片（`cyc=16025 -> 16026`、`175.59s`、`+1600B`、`9.11 B/s`、`VRAM=2.147 GiB`，摘要见 [cgb_s04_nativized_live_16025_20261206.json](../../../results/published/cgb_s04_nativized_live_16025_20261206.json)）。实测 `PastPresentField` 稳定驻留 `8` 个负 `lifecore_uid` 锚点（`[-11, -14, -16, -17, -18, -19, -20, -3]`）并完成 `read_credit` 结算（`28` 条零陈旧），`shared_unknown.revision` 在真实交互下触发 `disc_rel:18/19` 反例分裂（`v2`）、`lifecore:learner:consequence` 在线元学习调紧（`v2`）与 `disc_rel:21`（`composed_parents` / `composed_even`、`rank=2`、`lifecore_uid=12726`）新规律承认；`12,726` 个 head 对象全部持有双射 `lifecore_uid`。
