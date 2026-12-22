# lean_edges.yaml 审核说明（2026-12-22）

范围：`lean/CGBAxioms/CGBAxioms/`（含 `GenerativeCausalDomain/`）与 `lean/CGBAxioms/reviews/`。未用到 `lean/纯粹数学模型/`。未运行 Lean 构建；“已证明”的依据是全库没有作为代码出现的 `sorry`、`admit`，也没有用户声明的 `axiom`（`grep` 命中的都在注释里），校验脚本对每个见证所在文件重做了这项检查，并核对 `ref` 行号处确为 `theorem <decl>`。

## 数量

80 条关系：蕴含 44，不蕴含 28，等价 8。94 个见证，152 个性质（body 100、joint 34、world 18）。唯一引用的正式库性质是 `P.do_fit`（R.L11、R.L51）。合并模拟：把 staging 并入正式库后 `check.py` 无错误；若全部提升为 verified，强连通分量只有 8 对等价式本身，没有意外的环。

## 映射时要特别核对的

1. **R.L50**（单切无效 ⊬ 联合切无效）：定理字面只说交互项可正可负，结论是我从冗余例的价值表读出的。
2. **R.L29**（主动单元素探询 + 已辨认成分 → 破幂律）：世界是固定宽度 d 的奇偶组合，复合律先天给定；把“由探询在 d 步内学到基本位”拆成前提是解读。
3. **R.L30**（被动阅读 ⊬ 破幂律）：定理给的是精确式 1/(2(t+1))，“不是破幂律”是推出的。
4. **R.L12**（自我修改的后果可读 → 折叠不合并自我修改会分开的状态）：定理对一般“用途”成立，特化为自我修改是解读。
5. **R.L15**：把四个场合（缓存更新、接触复用、共享修正、规则编译）的记账恒等式归成一条等价；四处“被免去的工作”含义不同，审核时可拆开。
6. **R.L53**、R.L43、R.L51、R.L55、R.L77–R.L80：定理是逆否形式（“若无 X 则不能 Y”），登记为“Y → X”。
7. 数学上平凡、只因记账意义收录的：R.L15、R.L22、R.L49、R.L68、R.L70、R.L71（后两条只是数值存在性）。

## 看过但没收的

- `stepping_stone_tier_separation`（LifecoreFutureUse）：只断言布尔三元组存在，没有模型，不能作为踏脚石分层的见证。
- `joint_bellman_coupled_nonadditive`、`availability_without_use`、`useful_pending_saves_search`、`irrelevant_or_noise_obs_zero_voi`：纯数值不等式。
- `abstraction_and_inquiry_from_one_refutation_domain`：内容是“抽象与追问由同一反驳集刻画”，两半都是定义层等价，映射成性质关系把握不大；值得作为统一性的旁证另记。
- `reversePullback_beats_forwardEval`（多个候选修改的批量评分更便宜）、`naive_doubling_cost_exponential`、`existence_not_implies_budget_realizable`（与正式库 R.0002 重复）、`missed_credit`（恒等式）、`learner_beats_innate`、`greedy_immediate_suboptimal`、`future_data_cannot_change_operator`、`positive_erasure_requires_positive_dissipation`：相关但偏离主线或与已收条目重复，留待需要时补。
- `*Actual2401` 系列：绑定主身体 2401 的具体实现，不是载体无关的性质关系。
