# 参数化性质族草案说明（2026-12-22）

草案在 `staging/families_draft.yaml`。正式文件一个没改。

## 结果

- 5 个族，收入 10 个性质（260 个性质中占 10 个），按 check.py 的 `family_edges` 生成 5 条单调推出边。
- 2 对同义。
- 用 `D:/conda_envs/vox/python.exe` 载入核对过：所有引用的 id 都在 properties.yaml 里，成员参数与族参数一致；把成员参数临时注入内存后跑 `family_edges` 和逻辑闭包，族边与任何已验证的 `not_implies` 都不冲突。
- 没有现有关系因为这些族而变成冗余（族内成员之间原本没有登记过推出边）。同义对 1 并入后，R.L49 变成冗余。

能严格收进族的性质比预想的少。库里大多数“看起来是同一模板”的性质，其实还差一个量词、一个子句或所测的量，按标准只能进下面的近族表。

| 族 | 成员（参数） | 生成的边 | 新增推论 |
|---|---|---|---|
| F.behavior_horizon | same_next_observation (H=1)，same_behavior_all_policies (H=∞) | 后者 → 前者 | 加上 R.L05、R.L06，得到 bisimilar → same_next_observation，以及 exact_quotient → same_next_observation |
| F.readout_carrier | readout_sufficient (R=none)，readout_with_retrieval_sufficient (R=ext) | 前者 → 后者 | 与 R.L01、R.L44 合起来，内外两级载体判据连成一串 |
| F.separation_carrier | merge_respects_answers (none)，internal_plus_retrieved_separates (ext) | 前者 → 后者 | 同上 |
| F.action_by_information | single_public_action_works (I=public)，each_world_has_winning_action (I=world) | 前者 → 后者 | R.L58 是这一族的严格性见证 |
| F.viability_kernel_scope | in_viability_kernel (S=current)，viable_region_nonempty (S=any) | 前者 → 后者 | — |

## 最有价值的三个族

1. **F.behavior_horizon（视界 H）。** 一步预测与多视界预测的区别成了一个参数，“只训练一步预测不够”从此有了单调尺度。目前只有 H=1 与 H=∞ 两点。以后把多视界预测（P.multi_horizon_abstract_prediction）按状态等价改写，或补上有限 H 的性质，都能直接挂进来。严格性已有 Lean 见证（InteractionControls.lean 的 `same_first_observation` 与 `different_future`），建议补一条已验证的 not_implies：same_next_observation 不推出 same_behavior_all_policies。现有的 R.L07 只说不推出 bisimilar，比这条弱。
2. **F.readout_carrier 与 F.separation_carrier（承担者 R）。** 这是思想谱系 #101“知识不属于某一种载体”的形式版本：承担者从内部状态扩到“内部状态加外部取回”时，判据形状不变，并且越往外越容易满足。以后加入新的承担者等级，例如“加他人”“加世界中的结构”，都在这条线上，不必为每种承担者另造性质。
   - 需要人工核对的一处：取回版的定义多了“对每个查询”。我按 Lean 判为不是额外差别：把答案类型取为“查询到答案的函数”，history_readout_exists_iff 就覆盖了带查询的任务。若审核者不认可这一点，这两个族应退回近族。
3. **F.action_by_information（信息 I）。** 它把“事后每个世界都有办法”与“事前有一个办法”之间的差额，变成选择可用信息量上的单调尺度。中间级“依据可得记录”正是主动探询与提问要补的东西，是主动交互必要性的一个尺度化读法。目前中间级没有成员，原因见近族第 4 条。

## 同义

- **P.single_cut_effects_additive 与 P.zero_interaction。** 两者只差一步实数移项，R.L49 的注释自己也这样写。合并后 R.L49 冗余。
- **P.correct_on_all_worlds 与 P.correct_action_all_hidden_worlds。** 两条的 Lean 形式相同，都是“只读转录的决定规则在每个世界输出该世界要求的结果”：`correctness_requires_contact` 的 `correct` 与 `same_transcript_no_universal_resolver`。合并前请确认“考卷允许的每一个可能世界”与“每个隐藏世界”指的是同一个集合。合并后，R.L23 与 R.L55 共用同一个前提。
- **可能同义，未收：P.reuse_total_cheaper 与 P.overhead_below_avoided_work。** 两者是线性记账移项，但 R.L15 的注释说明，四个场合里“免去的工作”含义不同，所以不算定义上的同义。

## 近族（不收入族，各列差别）

1. **obs_fit / do_fit / cf_fit。** 三者问的分布不同（观察、干预、反事实），不是同一个量换参数。do 不在定义上推出 obs（观察分布还依赖产生行动的策略），所以没有单调方向。R.0001 与 R.L11 都是“弱不推出强”，与任何排序都不冲突。另外，每一条在 Lean 里都自带 ε 与预算（QueryContract 的 eps、budget）。若需要 ε 分级，可以各自建单成员族，但单成员族没有边。
2. **obs_equivalent / do_equivalent / cf_equivalent。** 理由同上：do 等价不推出观察等价，因为两模型的 P(X) 可以不同。
3. **same_behavior_all_policies、w_identical_action_laws、do_equivalent。** 主语不同（状态、世界、情境），所测的量也不同（柱集概率、各历史下的条件回应律、单次干预的结果）。
4. **correct_action_all_hidden_worlds 与 F.action_by_information。** 前者要求输出等于唯一的“所需”（Lean 中的 need 函数），本族用的是“成功”谓词。同理，same_best_action_all_hypotheses 的成功判据是“最优”，viable_in_all_hidden_worlds 的判据是“保持可存活”且读身体状态。若把这些改写成 ok 谓词的形式，它们可以作为 I=record 或 I=body_state 的成员，但成功判据要一并参数化。
5. **single_cut_no_effect / joint_cut_no_effect。** 切断集合的大小不是单调参数，R.L50 恰好说明了这一点，因此没有收。
6. **each_affordable / jointly_affordable。** “各自”与“同时”不是同一模板换参数，而且“同时推出各自”需要成本单调这个额外前提。
7. **pairwise_consistent / globally_consistent。** pairwise 的定义是“各约束各自可满足且边缘相容”，不是“任意 k 个约束联合可满足”，构不成 k 相容族。
8. **reuse_cheaper_per_use / reuse_net_gain_at_horizon / reuse_net_gain_eventually / reuse_total_cheaper。** 量词结构不同（在视界 N 时、最终恒为正），所测的量也不同（单次、累计）。
9. **per_step_cost_polynomial / polynomial_total_cost。** 一个是单步量，一个是累计量。
10. **risk_exponential_in_progress / fixed_fraction_contraction / burden_exponential_in_cost / sub_power_law_risk。** 自变量不同（进度、资源），形式也不同（总量界、每步收缩）。
11. **w_binding_budget / world_budget_scarcity。** 不等式的形状相同，范围不同（单次行动、整个课程）。范围不构成单调序，R.B07（候选等价）要先对齐口径。
12. **issue_input_retention / issued_input_retained。** body 版多了“重建签发输入并逐位复现”，已有 R.B01。
13. **addressable_recall / self_record_addressable。** 前者是付费取回原始字节，后者是按身份引用进计算，并且禁止改过去。
14. **reachability_expansion / affordable_action_set_expands。** 前者多了“扩大来自原域外状态”的子句。
15. **open_world_acceleration / meta_learning_acceleration / autocatalytic_slope / reuse_cost_reduction。** 对象层级不同（族、学法），读数形式也不同（斜率、ΔC、随数量下降）。
16. **reuse_execution / reuse_compositional / reuse_generative_transfer（R1/R3/R4）。** 目标不同。
17. **competence_self_estimate / learning_rate_self_estimate / open_class_prior。** 模板相同（对自身某量的估计，随实测更新并进入求证选择），但参数是无序的类别，没有强弱方向。
18. **full_history_safe_control / folded_safe_control。** 读的输入不同，单调性不是定义性的，R.L08 需要世界条件。
19. **math_closure / budget_closure。** “在预算 b 内对组合封闭”对 b 不单调，因为前提和结论都随 b 变，不能把 math_closure 当作 b=∞ 的成员。
20. **can_persist / persists 与 F.viability_kernel_scope。** 所测的量不同：前者是轨迹存在，后者是实际轨迹。
21. **读出与分离的关系模式。** R.L01、R.L12、R.L43、R.L44、R.L55、R.L39 都是同一个关系模式的实例：“存在只读 X 的正确读出 ⇒ X 把答案不同的情形分开”。其中 self_edit_outcome_readable 与 fold_respects_self_edit，就是 readout_sufficient 与 merge_respects_answers 在“自身修改后的受保护读出”这个任务上的实例。任务不是有序参数，所以它们不进族。若以后 check.py 支持“任务实例化”，这六条边可以由一条模式生成。

## 冲突与疑点（只报告，未修）

- **族边与已验证的 not_implies：无冲突。**
- **与族无关但跑闭包时发现的问题（已存在）。** R.N03（已验证：fixed_fraction_contraction → risk_exponential_in_progress，无世界条件）与 R.N04（已验证：在 P.w_persistent_novelty 下同一对不推出）在闭包中矛盾。check.py 只比对前提与世界条件完全相同的边，所以报不出来。实质问题是：P.fixed_fraction_contraction 的定义（每单位把剩余风险至少乘以 1−q*）与“每单位流入 η>0”的世界不相容，R.N04 的前提组合本身不可满足。inflow_floor 证的是带流入项的递推，不是这个性质。建议二选一：把 R.N03 的世界条件写成“无新未知流入”；或把 R.N04 改成针对另一个性质，例如“只对旧风险收缩、另有流入”。
- **R.c018（候选，not_implies delayed_credit → update_locality）与 P.delayed_credit 的定义冲突。** 该定义明写“同时满足 P.update_locality”。所以要么改定义，去掉这个合取，让迟到学习与修改局部分开；要么撤掉 R.c018。从 R.c018 的注释（16025 迟到表达直写全局）看，它想说的是“迟到信用生效不保证局部”，这说明定义里不该把局部性捆进去。
- **R.c054（候选，local_refutation_revision → update_locality，注释称“定义性”）范围不对。** update_locality 对一切学习更新（世界字节、迟到信用、笔记、修订）要求局部，local_refutation_revision 只对反证修订要求局部。定义上只能推出“反证修订的局部性”，推不出 update_locality。若需要这条边，应把 update_locality 的更新种类做成参数，那时两者才成为一族。
- **严格性边建议（有现成 Lean 见证，未写入）。** 一是 same_next_observation 不推出 same_behavior_all_policies（`different_future`）。二是 viable_region_nonempty 不推出 in_viability_kernel（`nonempty_gfp_not_implies_start_viable`，目前挂在 R.L75 上）。三是 readout_with_retrieval_sufficient 不推出 readout_sufficient：目前无见证，取回内容携带内部状态没有的区别即可构造。
- **注意：** 起草期间 properties.yaml 与 relations.yaml 被并行修改过（新增 P.w_persistent_novelty、R.N03/R.N04 改为已验证）。草案按 11:13 的版本核对。并入前请重跑本说明里的核对。
