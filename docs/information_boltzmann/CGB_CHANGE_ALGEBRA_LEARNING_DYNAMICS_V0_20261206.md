# 开放高阶生成因果域补充：统一变化代数与广义学习动力学（Step 1D V0）

**日期**：2026-12-06  
**状态**：理论规格与 Lean 4 形式化内核已通过全库审计（未改动任何 Python 身体代码、测试与 `cycle=16025` 存档）  
**前置基线**：[CGB_OPEN_GENERATIVE_CAUSAL_DOMAIN_V0_20261205.md](CGB_OPEN_GENERATIVE_CAUSAL_DOMAIN_V0_20261205.md)（`Core` + `BlockA–D` + `V1` + `V1B` + `V1C`）  
**对应 Lean 模块**：[V1D_ChangeAlgebraAndLearning.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1D_ChangeAlgebraAndLearning.lean)

---

## §0 核心出发点

$\omega\text{QBS}$ 与一般高阶生成因果域并不天然带有全局光滑微分流形结构：在梦漓的认知与行动过程中，状态同时包含连续参数、布尔/离散门控、结构重写规则、可逆与不可逆状态转移以及非交换的动作组合顺序。不能因为底层数学空间没有处处光滑的梯度，就放弃统一的学习理论，也不应退回到仅对局部连续张量定义反向传播的经验主义公式。

Step 1D 的目标是在 $\omega\text{QBS}$ 与开放因果域之上直接建立**原生变化代数与广义学习动力学（Unified Change Algebra & Generalized Learning Dynamics）**：
1. 用**变化作用（`ChangeAction`）**与**变化导数（`ChangeDeriv`）**统一连续微扰、离散异或翻转、非交换仿射、不可逆覆写以及高阶学习规则自身的变更；
2. 用**逆向价值回拉（`pullbackCredit`）**与**局部变分极小化**推导出梯度下降只是连续局部二次代理的特例，在非微离散空间同样有清晰的变分选择原理；
3. 用**离散外微积分（`d0`、`d1`、$d^2=0$）**与**非交换路径和乐（`discreteHolonomy`）**区分“不自洽冲突”与“无全局势能/路径依赖环路”；
4. 用**变化压缩（`ProcessChangeAction`）**与原语计费机严格刻画“增量学习比全量重算省费用的数学理由”；
5. 一并封口 GPT 对 `V1C` 指出的三处剩余缺口，并将 `ChangeAction` 与 $\omega\text{QBS}$ 不动点接通。

---

## §1 统一变化代数：`ChangeAction` 与 `TypedChangeSystem`

在一般载体 $A$ 上，变化空间 $\Delta A$ 不必等于向量切空间，也不预设交换律或可逆性，只需要满足幺半群作用（`ChangeAction`）：
- **零变化**：$\mathbf{0} : \Delta A$，满足 $a \oplus \mathbf{0} = a$；
- **顺序变化复合**：$\odot : \Delta A \to \Delta A \to \Delta A$，满足单位元律与结合律；
- **作用相容律**：$a \oplus (\delta_1 \odot \delta_2) = (a \oplus \delta_1) \oplus \delta_2$。

`V1D` 中已显式构造并通过验证的具体模型包括：
1. **连续实加模型** `ChangeAction.continuousReal`：$(\mathbb{R}, \mathbb{R}, +, 0)$；
2. **离散布尔异或模型** `ChangeAction.discreteXor`：$(\mathsf{Bool}, \mathsf{Bool}, \oplus, \mathsf{false})$；
3. **混合乘积模型** `ChangeAction.hybridProd`：异构状态与异构变化的直积；
4. **非交换仿射模型** `ChangeAction.noncommAffine`：变化量 $\delta = (s, b) \in \mathbb{R}^2$ 作用于 $x \mapsto s x + b$，且 `noncommAffine_not_comm` 证明了一般不满足 $\delta_1 \odot \delta_2 = \delta_2 \odot \delta_1$；
5. **不可逆覆写模型** `ChangeAction.irreversibleOverwrite`：$\Delta A = \mathsf{Option}\,A$（$\mathsf{none}$ 为不动，$\mathsf{some}\,v$ 直接覆写），且 `irreversibleOverwrite_no_inverse` 证明覆写后一般不存在逆变化；
6. **函数空间逐点变更** `ChangeAction.funPointwise`：由值域变化提升至 $(X \to B, X \to \Delta B)$。

通过 `TypedChangeSystem`，每一个认知对象类别 `Obj` 统一配备 `Carrier X`、`Delta X` 与 `action X : ChangeAction (Carrier X) (Delta X)`，不将固定阶数、固定维数或可微性写进高层语义。

---

## §2 变化导数、广义链式法则与元学习变化

对任意映射 $f : A \to B$，变化导数（增量上循环，`ChangeDeriv`）是函数 $\mathrm{d}f : A \to \Delta A \to \Delta B$，满足三条定律：
1. `map_zero`：$\mathrm{d}f(a, \mathbf{0}_A) = \mathbf{0}_B$；
2. `change_law`：$f(a \oplus \delta) = f(a) \oplus \mathrm{d}f(a, \delta)$；
3. `map_comp`（离散上循环律）：$\mathrm{d}f(a, \delta_1 \odot \delta_2) = \mathrm{d}f(a, \delta_1) \odot \mathrm{d}f(a \oplus \delta_1, \delta_2)$。

在此基础上已形式化三条核心动力学定理：
- **广义链式法则（`ChangeDeriv.comp`）**：若 $f$ 与 $g$ 均有变化导数，则 $(g \circ f)$ 自动具有满足全部三条定律的变化导数，无需光滑性；
- **函数与输入耦合求值律（`eval_change_law`）**：当函数 $f$ 自身经历 $\delta f$、输入 $a$ 同时经历 $\delta a$ 时，精确满足 $(f \oplus \delta f)(a \oplus \delta a) = f(a) \oplus (\mathrm{d}f(a, \delta a) \odot \delta f(a \oplus \delta a))$；
- **元学习二阶变化（`metaChangeAction` 与 `metaChangeAction_step_compat`）**：当学习规则 $L : A \to \Delta A$ 自身受到 $\Delta^2 A$ 修正 $\delta L$ 时，修订后的学习步精确分解为原学习步与二阶修正的动作复合。

---

## §3 离散微积分与非线性耦合增量

针对离散时间步与逻辑门控耦合：
1. **前向差分与离散微积分基本定理**：定义 `finDiff f n = f (n + 1) - f n`，并证明 `discrete_ftc`：$\sum_{k < n} \mathrm{finDiff}\,f\,k = f(n) - f(0)$；
2. **布尔合取的精确联合变化**：`bool_and_exact_joint_change` 对 $\mathsf{boolAnd}(p_1, p_2) = p_1 \land p_2$ 在联合异或扰动 $(\delta_1, \delta_2)$ 下给出包含一阶交叉项与二阶交互项 $(\delta_1 \land \delta_2)$ 的精确展开 `boolAndJointDeriv`；
3. **非可加边界反例**：`joint_change_not_sum_of_marginals` 在 $(p_1, p_2) = (\mathsf{false}, \mathsf{false})$ 处证明联合变化结果（$\mathsf{true}$）**严格不等于**两条单变量边际变化的异或叠加（$\mathsf{false}$），从而说明多体耦合演化不能简化为各自边际更新的线性叠加。

---

## §4 逆向导数 / 价值回拉（Value Pullback）与变分学习

将深度学习中的梯度回传抽象为跨表示映射的价值敏度逆变拉回：
- **价值回拉与逆变复合**：对线性切映射 $J : V \to_\mathbb{R} W$ 与下游价值敏度 $g_W : W \to_\mathbb{R} \mathbb{R}$，定义 `pullbackCredit J gW := gW ∘ J`，并证明函子性组合律 `pullbackCredit_comp`；
- **从变分极小化导出梯度下降**：对局部二次变分代理 `quadraticSurrogate g d η := ⟨g, d⟩ + (1 / 2η)‖d‖²`，`variational_step_recovers_gd` 对任意 $n \in \mathbb{N}$ 与 $\eta > 0$ 严格证明 $d^* = -\eta g$ 是全局极小解。这表明工程中的 **`BudgetedAdamW` 只是连续参数载体上的局部二次变分实现**，而非学习本身的第一性公理；
- **一般离散变分选择原理**：`discrete_variational_exists_min` 证明在任意非空有限候选变化集 $S$ 上，目标函数 $\Phi : \Delta \to \mathbb{R}$ 必存在全局极小策略 $\delta^* \in S$。

---

## §5 离散外微积分与非交换路径和乐（Holonomy）

将学习环路中的“路径依赖/局部闭合失败”从“真伪矛盾”中精确剥离出来：
- **离散上链算子与正合性 $d^2 = 0$**：定义 0-上链微商 `(d0 φ)(u, v) = φ v - φ u` 与定向三角形 1-上链旋度 `(d1 ω)(u, v, w) = ω(u, v) + ω(v, w) - ω(u, w)`，并证明 `d1_d0_eq_zero`：$d_1(d_0 \varphi) = 0$；
- **上同调阻塞不可积定理**：`nonzero_d1_no_potential` 证明只要存在某个环路满足 $d_1 \omega \neq 0$，则该变化场**不可能**由任何全局标量势能 $\varphi$ 诱导；
- **一致世界中的非交换和乐**：`noncomm_world_consistent_nonzero_commutator` 证明由无矛盾、完全一致的 `ChangeAction.noncommAffine` 驱动的世界中自然出现 `discreteHolonomy`（交换操作顺序导致终态不同）。因此路径不闭合本身不意味着世界自相矛盾，而是几何曲率/非交换律的体现。

---

## §6 变化压缩与原语计费机上的代价下界

过程耦合变化导数构成 `ProcessChangeAction`（`processChangeAction_correct` 验证直接根据输入变化更新输出等价于全量重跑）。

为防止零成本神谕伪造，Step 1D 将变化压缩直接接入 `V1C` 的原语计费机 `OpStepMachine`（以离散模加法环 $\mathsf{ZMod}(m+1)$ 上对长度 $n+1$ 向量的局部变更求和为例）：
- `fullModSumOpMachine n m`：从头读取全部 $n+1$ 个元素求新和，步数与总费率为 $n + 1$；
- `incModSumOpMachine m`：仅利用旧和与单一变化 $\delta$ 步进一次，总费率为 $1$；
- `incModSum_beats_fullModSum` 借助代数恒等式 `sum_update_add_eq` 严格证明两台机器输出分布与确定值完全相同，且对一切 $n \ge 1$ 有 $1 < n + 1$。

---

## §7 $\omega\text{QBS}$ 变化相容性与对 `V1C` 三处理论缺口的封口

Step 1D 同时补齐并形式化了 GPT 审查 `V1C` 时指出的三项关键剩余缺口，并与 `OmegaQBS` 接通：

1. **`OmegaQBS.liftPart` 的完整 Kleisli 单子律（缺口 1）**：
   - 构造 Kleisli 单位 `partUnitHom` 与扩展态射 `partExtendHom : OmegaQBSHom (liftPart qX) (liftPart qY)`，通过 `partBind_mem` 在不额外引入底层可数假设的条件下证明定义域与见证轨线的可测保持性；
   - 形式化证明全部三条单子律：`partExtend_unit_left`、`partExtend_unit_right` 与 `partExtend_assoc`。
2. **输入访问受限执行机（缺口 2：封死 `initState` 免费神谕漏洞）**：
   - 在 `V1C` 的 `OpStepMachine` 中，`initState : X → State` 仍是一般函数，存在先白嫖 `x` 再零成本读出的隐患；
   - 新建 `InputRestrictedMachine`，其 `initState : State` **为不依赖于输入表 `x : Idx → Val` 的常量**，状态转移 `step` 仅能在每一步至多通过 `queryAt : State → Option Idx` 读取单个表项；
   - 证明 `inputRestricted_zero_reads_constant` 与 `inputRestricted_readout_invariant_under_zero_reads`：零次读取的执行轨线在任意输入表上完全重演，确定性机在零读取下无法区分不同输入；并把 `BlockB` 自适应查询树 `QueryTree` 忠实嵌入为 `queryTreeMachine`。
3. **事实溯因反事实合同 $P(Y_{a'} \mid Y_a = y)$（缺口 3）**：
   - 在 `CfTwinRealization`（联合孪生分布 $P(Y_a, Y_{a'})$）之上新增 `CfAbductRealization`：给定结构因果模型 `scm`、真实经历的行动 $a$ 与已观测结果 $y$（正先验概率凭证 `hpos`），核验执行机在预算 $B$ 内对溯因后反事实分布 $P(Y_{a'} \mid Y_a = y)$ 的近似误差 $\le \varepsilon$；
   - 证明分离定理 `do_realization_not_implies_abduct_cf_realization`：存在两套在一切 $\mathrm{do}(a)$ 干预下边际分布完全一致、`DoRealization` 对同一台零成本执行机均成立的模型，其事实溯因反事实 $P(Y_{a'} \mid Y_a = \mathsf{true})$ 存在严格正全变差距离，同一输出分布不能同时在较紧容差 $\varepsilon$ 下满足两者的 `CfAbductRealization`。
4. **`OmegaQBSChangeAction` 与不动点零变化不变性**：
   - `OmegaQBSChangeAction` 要求变化应用在内部积空间上就是 $\omega\text{QBS}$ 连续可测态射 `OmegaQBSHom (oA.prod oΔ) oA`；
   - 给出一般提升 `OmegaQBSChangeAction.ofQbsHom` 及两个具体可测实例 `continuousReal`、`discreteXor`，并证明任意最小不动点 `oA.omegaQbs_lfp T` 满足零变化不动性 `OmegaQBSChangeAction.lfp_zero_change_stable`。

---

## §8 向梦漓身体演化与设计书的映射（去中心官僚化原则）

为防止身体精化方案在后续 Step 3 落地时退化为六个各自掌控身体某一侧面的“中央行政管理器”，Step 1D 在设计上明确确立**去中心共演化耦合原则**：
- [CGB_UNIFIED_BODY_REFINEMENT_DESIGN_20261206.md](CGB_UNIFIED_BODY_REFINEMENT_DESIGN_20261206.md) 中的六组接口（`ProcessObject`、`RealizationRouter`、`ObstructionMaskLoop`、`BodyPlasticityRegistry`、`FullCostLedger`、`ViabilityGuard`）是**同一个因果+变化生命动力学过程的六个耦合协议切面**，而不是六个互相独立或高高在上的中控模块；
- **双向共演化而非单向调用**：新规律不是由“规律生成器”创建后只交由路由器单向调用；相反，规律一旦进入现役认识过程，就通过特征路由/阻断/预测修正真实改写 32 层 GDN 身体内部的注意力接触、残差流和更新几何，而 32 层身体的认知失败、未解释残差、阻塞环路（$d_1 \neq 0$）与物理实收代价又反过来改写规律的生成、适用域修剪、表示形态与再使用方式；
- **变化空间分层**：连续权重更新通过 `BudgetedAdamW` 承担局部连续变分更新；门控切换、结构槽位重构、因果图编辑与节律切换分别通过对应的离散/混合/不可逆 `ChangeAction` 在同一个 `TypedChangeSystem` 与 `FullCostLedger` 下核算完整代价与净收益。

---

## §9 Step 1E：跨类型结构编辑范畴、非线性价值回拉与非平坦 $\omega\text{QBS}$ 递归变化（2026-12-06）

针对 GPT 对 `V1D` 变化代数的三项评审缺口，在 [V1E_CrossTypeAndNonFlatChange.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1E_CrossTypeAndNonFlatChange.lean) 完成以下三组形式化闭环：

1. **跨类型结构编辑范畴（缺口 1）**：
   - 将仅限类型内自同态的 `TypedChangeSystem` 推广为 `TypedEditCategory`：编辑态射具备依赖目标类型 $\delta : X \to Y$、依赖当前状态的合法性谓词 `Valid`、跨类型语义传输 `apply : Valid x δ → Carrier Y`，以及与单位/复合编辑严格相容的传输律（`apply_id`、`apply_comp`）；证明每一对象处的自同态变化可自然还原出内变化作用 `TypedEditCategory.endoChangeAction`，并定义保持合法性与传输律的函子 `TypedEditFunctor`（`map_valid`、`transport_law`）。
   - 构造具体端口与签名演化实例 `portSignatureEditCat`（基于带守卫的端口态射 `GuardedPortEdit`）：支持增加因果输入端口 `addPortEdit`（严格改变对象端口数，见 `addPort_changes_type_card`）、反转端口条件 `flipPortEdit`、删除末尾端口 `dropLastPortEdit`（满足撤销还原律 `addPort_dropLastPort_transport`），以及概念分裂 `splitConceptEdit`（状态依赖合法性判别 `splitConcept_valid_iff`）。
2. **广义非线性价值回拉与分解反向表格机（缺口 2）**：
   - 定义面向任意一般变化代数（无需任何向量空间或线性切映射结构）的广义逆变价值回拉 `changePullback cA cB f df V δx := V (df.df x δx)`，并证明精确损失差分恒等式 `changePullback_exact_loss_diff`（`V(f(x ⊕ δx)) = (f_x^* V)(δx)`）、零变化恒等性 `changePullback_zero`、单位律 `changePullback_id` 与一般链式法则复合律 `changePullback_comp`；给出离散逻辑门控实例 `boolAndChangeDeriv`（`boolAnd_pullback_exact`），并直接提升至跨类型结构编辑层 `editPullback`（`editPullback_comp`）。
   - 同时为避免“仅停留在抽象定义而不解决反向高效求值”，在 `OpStepMachine` 上对深 $L$ 层有限态链上同时评价 $m$ 条结构候选变化构造严格复杂度分离：逐一前向推演 `forwardBatchOpMachine` 耗时 $m \cdot L$，而按时间反向填表 `reverseTableAt`（`reverseTableAt_eq_forwardAt`）再对每条候选做 $O(1)$ 查表的 `reversePullbackOpMachine` 总步数为 $L \cdot k + m$，在完全对齐输出的同时证明严格胜出定理 `reversePullback_beats_forwardEval`；并显式证明无分解离散编辑空间的 $2^n$ 组合上界定理 `unstructured_bool_edit_space_exp`，标定局部可分解结构与外部搜寻的边界。
3. **真正非平坦 $\omega\text{QBS}$ 与向递归最小不动点传递非零变化（缺口 3）**：
   - 将连续变化作用 `OmegaQBSChangeAction` 提升至偏计算空间 `OmegaQBSChangeAction.liftPart`（经 `partChangeAction`、`partAct`、`partCompΔ`，满足 `partAct_bot_bot`）与可数无限流积空间 `OmegaQBS.piNat` / `OmegaQBSChangeAction.piNat`；用 `piNat_part_strictly_ascending_chain` 严格证明空间 $\mathbb{N} \to \mathsf{Part}\,\mathsf{Bool}$ **存在无穷严格递增链（非 `DiscreteOrder` 平坦序）**。
   - 定义同时要求原函数与变化导数均为 $\omega$-连续可测 QBS 态射的 `OmegaQBSChangeDeriv`（及组合定理 `OmegaQBSChangeDeriv.comp`），证明一般递归不动点非零变化传递定理 `omegaQbs_lfp_change_propagation`：在 $\omega\text{QBS}$ 积空间中从 $(\bot, \bot)$ 出发迭代耦合算子，必收敛到 $(x_\infty, \delta x_\infty)$ 且同时满足 $x_\infty = \mathrm{lfp}(F(p,-))$、$x_\infty \oplus \delta x_\infty = \mathrm{lfp}(F(p \oplus \delta p,-))$ 与可测性 `(fun _ => δx_∞) ∈ CX.oΔ.M`；最后在 $(\mathsf{DiscreteOrder}\,\mathsf{Bool},\, \mathbb{N} \to \mathsf{Part}\,\mathsf{Bool})$ 上通过具体算子给出严格非零传递见证 `nonflat_recursive_nonzero_change_propagation`（$\delta x_\infty = \lambda n.\,\mathsf{Part.some}\,\mathsf{true} \neq \mathsf{zero}$）。

---

## §10 Lean 4 `V1D + V1E` 及 `V1C–V13` 全域形式化核验总表

已通过以下串行命令完成 PR #2（`04db08c`）合入后的无修改全库重编、全量公理审计与 `V10–V13` 专项复验：
- `lake build CGBAxioms`（EXIT=0，`7,508 jobs`，零 `sorry` 行）
- `lake env lean CGBAxioms\AuditAll.lean`（EXIT=0，`NON_FOUNDATIONAL_COUNT: 0`，全部定理仅依赖 `propext`、`Classical.choice`、`Quot.sound`，零 `sorry`、零自定义 `axiom`）
- `reviews/` 专项复验：`v10_open_interface_audit.lean`、`v11_protocol_audit.lean`、`v11_learned_protocol_replay.lean`（64 轨迹）、`v11_protocol/run.py`（25 系统 + 6,400 留出 + 10,224 文件词）、`v12_goal_tool_audit.lean`、`v12_compiled_policy_replay.lean`（144 组）、`v12_action/run.py`（432/432，总动作+会话 2,436 vs 16,560）、`v13_shadow_audit.lean`、`v13_body/run.py`（152 世界结果、1,680 精确权重校验）均以退出码 `0` 通过；`v10_readonly_file_ingress.lean` 在 `HEAD` 精确 LF 快照上以退出码 `0` 通过全部 250 查询（注：Windows 工作区 `README.md` 默认 `CRLF` 行尾会触发该测试脚本对 `\r` 空行的拒绝）。

| 审计范围 | 模块数 | 声明总数 | 定理总数 | 非基础公理数 |
|---|---:|---:|---:|---:|
| `V1D_ChangeAlgebraAndLearning` | 1 | `336`（`176` 定义/结构 + `160` 定理） | `160` | `0` |
| `V1E_CrossTypeAndNonFlatChange` | 1 | `425`（`175` 定义/结构 + `250` 定理） | `250` | `0` |
| 原先 `Core + BlockA–D + V1–V1E` 小计 | 12 | `1,720`（`849` 定义/结构 + `871` 定理） | `871` | `0` |
| `PR #1` 新增 `V1C–V9 + V9_V1EIntegration`（含 2 个汇合入口） | 52 | `2,330`（`1,121` 定义/结构 + `1,209` 定理） | `1,209` | `0` |
| `V10` 开放接口与跨类型迁移 | 10 | `505`（`312` 定义/结构 + `193` 定理） | `193` | `0` |
| `V11–V13` 协议、目标工具与影子合同 | 3 | `204`（`139` 定义/结构 + `65` 定理） | `65` | `0` |
| `CGBAxioms.GenerativeCausalDomain` 全体（`75` 声明模块 + `2` 汇合入口） | 77 | `4,759`（`2,421` 定义/结构 + `2,338` 定理） | `2,338` | `0` |
| 全库 `CGBAxioms`（`CGB_AUDIT_SUMMARY`） | 213 | `12,106` | `7,142` | `0` |

关键已证结构与定理索引：
- **`V1D` 核心代数、微积分、外微积分与 `V1C` 封口**：`ChangeAction`、`TypedChangeSystem`、`ChangeDeriv.comp`、`eval_change_law`、`metaChangeAction_step_compat`、`discrete_ftc`、`joint_change_not_sum_of_marginals`、`pullbackCredit_comp`、`variational_step_recovers_gd`、`discrete_variational_exists_min`、`d1_d0_eq_zero`、`nonzero_d1_no_potential`、`noncomm_world_consistent_nonzero_commutator`、`incModSum_beats_fullModSum`、`partExtend_unit_left`/`right`/`assoc`、`InputRestrictedMachine`、`inputRestricted_zero_reads_constant`、`CfAbductRealization`、`do_realization_not_implies_abduct_cf_realization`、`OmegaQBSChangeAction.lfp_zero_change_stable`；
- **`V1E` 跨类型编辑、广义回拉与非平坦递归变化**：`TypedEditCategory`、`TypedEditCategory.endoChangeAction`、`TypedEditFunctor`、`GuardedPortEdit`、`portSignatureEditCat`、`addPortEdit`、`dropLastPortEdit`、`flipPortEdit`、`splitConceptEdit`、`addPort_changes_type_card`、`addPort_dropLastPort_transport`、`splitConcept_valid_iff`、`changePullback`、`changePullback_exact_loss_diff`、`changePullback_comp`、`boolAnd_pullback_exact`、`editPullback_comp`、`forwardBatchOpMachine`、`reversePullbackOpMachine`、`reverseTableAt_eq_forwardAt`、`reversePullback_beats_forwardEval`、`unstructured_bool_edit_space_exp`、`OmegaQBSChangeAction.liftPart`、`OmegaQBS.piNat`、`OmegaQBSChangeAction.piNat`、`piNat_part_strictly_ascending_chain`、`OmegaQBSChangeDeriv`、`OmegaQBSChangeDeriv.comp`、`omegaQbs_lfp_change_propagation`、`nonflat_recursive_nonzero_change_propagation`；
- **`V1C–V13` 与 `V1E` 大汇合**：`normalizedSpace` / `probabilityJoin`、`distribute`（`distribute_unit_L`/`P`、`distribute_mul_L`/`P`、`distribute_not_surjective`、`joint_extend_agrees`）、`mixed_recursive_solution`、`semanticEditCategory`、`statisticalEditFunctor`、`recursive_fold_exact_credit`、`recursiveGround_lfp_change`、`structural_law_unfold_edit`、`structural_call_cross_type`、`Retraction` / `migrate`、`inventBounded`、`Capabilities`、`synthesized_port_published_in_D`、`compiled_table_correct` / `registered_step_unknown_mass_zero`、`success_is_observed_scoped_and_paid`、`weight_unit_exact` / `shadowAdmit` / `live_dispatch_is_disabled`。

---

## §11 `V1C–V13` 与 `V1E` 大汇合封口及精确可计算/权限边界（2026-12-06）

合入 PR #2 后，此前留存的两项 `T1/T2` 最高层义务已在一般 $\omega\text{QBS}$ 上给出机器验证解答，并与变化代数、开放接口与影子执行权限共同划定以下精确数学与工程边界：
1. **已证 $\omega$QBS 概率单子、Beck 律与混合递归域解**：已在 `V3–V5`、`V7–V8` 上完成归一化概率单子 $\mathsf P : \mathbf{\omega QBS} \to \mathbf{\omega QBS}$、偏计算与概率的分配律 `distribute : L(P X) → P(L X)`，以及取统计载体 $\mathcal S = \mathsf{statisticalSpace}$ 的混合变差递归域方程 $D \simeq B + (D \times D + (\mathcal S D)^D)$ 的构造存在性证明（`mixed_recursive_solution`），并把 `V1E` 跨类型编辑与非零递归变化完整接通（[V5_PartialEditCompatibility.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V5_PartialEditCompatibility.lean)、[V5_RecursiveChangeCompatibility.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V5_RecursiveChangeCompatibility.lean)、[V9_V1EIntegration.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V9_V1EIntegration.lean)）。
2. **精确理论不可能性与权限/可计算边界（不夸大、不掩盖）**：
   - `distribute_not_surjective` 证明 $\mathsf{L}\mathsf{P} \to \mathsf{P}\mathsf{L}$ 的 Beck 律严格不可逆（存在半失败分布不在确定性失败提升的像中）；
   - `V9_ChangeCost` 与 `V9_SemanticComputabilityBoundary` 证明单元写物理回放代价下界及 `OmegaQBS` / $D$ 中存在精确语义 $\Delta$ 但不存在图灵可计算 $\Delta$ 的态射；
   - `V11_ProtocolBridge.same_transcript_no_universal_resolver` 证明仅凭完全相同的允许观测轨迹无法唯一分辨需要不同响应的世界；
   - `V10` 与 `V13_BODY_HANDOFF.md` 明确依赖宿主显式提供的观测原语与预算/回执快照，`shadowAdmit` 仅负责提议作用域与证据门控，不将权重网络等价于通用程序或跳过实盘影子准入。
