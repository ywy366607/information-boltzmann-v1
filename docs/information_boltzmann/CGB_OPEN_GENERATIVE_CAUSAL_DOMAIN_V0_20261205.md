# 梦漓：开放高阶生成因果域理论（V0 形式化规格与证明蓝图）

> **最高研究纪律**：不得为了降低当前形式化成本、适应当前神经网络或取得短期实验收益，擅自删除理论义务、缩小认知对象的语义范围，或将一种有限实现提升为整个理论的本体。所有暂时无法实现或证明的部分，应当以明确的开放命题保留。

**文档定位**：本文档沉淀“开放高阶生成因果域理论（*Open Higher-Order Generative Causal Domain Theory*）”的 V0 正式规格与第一阶段 Lean 4 双向夹击证明蓝图。研究重心不是某一种固定网络张量形状，而是**“具有开放因果语义的高阶生成过程”**——一个持续存在于无限信息流中的有限开放生命体，如何通过真实经历学习世界的生成结构，并使这些结构能够递归组合、主动展开、跨越时间、修订自身、改变认知方式，最终参与生命体自身的持续存在。

---

## 第一部分：核心对象与三层依赖结构

整套理论围绕同一个共同对象展开，而不是将能力拆成独立的新器官：

$$\boxed{\text{具有开放因果语义的高阶生成过程}}$$

- **代数**描述它如何由有限/已有结构构造；
- **余代数**描述它如何按需展开与持续演化；
- **概率与部分性**描述它的不确定性与未终止/未定边界；
- **范畴与接线上下文**描述它如何保持外生噪声身份进行组合；
- **域论与表示空间**描述它的部分信息增精、递归不动点与有限有效操作；
- **因果理论**描述它的观测、干预与反事实三层语义分离；
- **生命动力学与完整成本**描述它如何在有限资源约束下被学习、维护并改变认知可达性。

### 三层依赖结构（非独立模块）

1. **Ⅰ. 存在与生成（认知对象的数学本体）**：统一高阶概率与部分性空间 $\mathcal D$、离散结构与连续参数余积 $\mathcal M = \coprod_{G\in\mathcal G}\Theta_G$、内部函数空间 $\mathcal R(X,Y)=(\mathsf T Y)^X$、递归域 $D \simeq B + D\times D + (\mathsf T D)^D$、初代数 $\mu F$ 与终余代数 $\nu F$、代数紧致性、有向嵌入–投影系统（有向 Bilimit）及局部相容拼接。
2. **Ⅱ. 认识与交互（认知对象如何获得因果意义并修订）**：带上下文外生变量的开放因果过程 $f_\Xi: X\times\Omega_\Xi\to Y$、干预与反事实（溯因–干预–预测）、非交换/多体/高阶组合、相容性障碍 $\to$ 因果掩码 $\to$ 价值权衡取证 $\to$ 非单调结构修订（并保留无矛盾主动探索）、结构化时间压缩（五尺度分离 + 表示同态 + 控制下的组合与读取复杂度）、高阶因果掩码与自指边界。
3. **Ⅲ. 持存与实现（无限语义的有限生命实现）**：TTE 有效表示 $(X,\delta_X)$ 与查询合同 $q=(r,x,\varepsilon,b)$ 的多实现 $\operatorname{Realize}(r,x,\varepsilon,b)$、状态容量硬上界 $2^B$、规律复用净收益 $G_r(n)$ 与完整成本/超幂律缩放、身体–世界共同开放动力学与五行五作用、余归纳可存活核 $\mathcal V = \nu X.\Phi(X)$ 及四种闭合（组合闭合、表示闭合、学习闭合、约束闭合）。

---

## 第二部分：关键理论收紧条款

### 1. 带身份上下文的外生噪声接线（`T4`）

外生随机源不是每个过程私有的孤立参数，而是带身份、作用域与联合分布 $\mu_\Xi \in \mathsf P\Omega_\Xi$ 的因果上下文 $\Xi$：

$$f_\Xi : X \times \Omega_\Xi \to Y$$

对具有上下文 $\Xi_f, \Xi_g$ 的两个过程，设公共上下文 $\Xi = \Xi_f \cup \Xi_g$，通过限制映射 $p_f:\Omega_\Xi\to\Omega_{\Xi_f}$、$p_g:\Omega_\Xi\to\Omega_{\Xi_g}$ 定义顺序与并行组合：

$$(g \circ_\Xi f)(x,\omega) = g\big(f(x, p_f \omega),\, p_g \omega\big), \qquad (f \otimes_\Xi g)(x,x',\omega) = \big(f(x, p_f\omega),\, g(x', p_g\omega)\big)$$

这同时保留了**独立乘积**、**同源共享**与**一般联合相关**三种噪声接线模式。边缘化 $\mathsf{Marg}(f_\Xi)(x) = (f_\Xi(x,-))_*\mu_\Xi$ 只是观察投影；存在共享原因时，一般有 $\mathsf{Marg}(g \circ_\Xi f) \ne \mathsf{Marg}(g) \star \mathsf{Marg}(f)$。结合溯因条件化 $\mu_\Xi(\mathrm d\omega \mid e)$ 与反事实求值，实现观测语义、干预语义与反事实语义的严格三分。

### 2. 局部拼接障碍、因果掩码与非单调修订（`T3/T6`）

明确区分两类拼接失败：
- **类型一（重叠区直接冲突）**：$s_i|_{U_i\cap U_j} \ne s_j|_{U_i\cap U_j}$；
- **类型二（局部可满足但全局不可实现 / 情境性障碍）**：所有局部二元或局部边缘约束分别可满足且彼此边缘相容（如 $X=Y,\; Y=Z,\; X\ne Z$），但不存在共同的全局模型。

障碍可以在结构中自然开放未知对象 $q_t = \operatorname{Open}(\mathcal H_t, s_i, s_j,\dots)$（隐藏变量、作用域、中间机制、干预区别或更高阶生成结构），并通过现有用途风险与费用口径衡量取证价值：

$$V(a) = J(\mathcal H_t) - \mathbb E_{e\mid a}\big[J(\operatorname{Revise}(\mathcal H_t, e))\big] - C(a)$$

矛盾既不直接等价于最高行动优先级（费用过高时仍应放弃），也不是未知的全部来源（必须保留无矛盾前提下的边界探索）。实际学习轨迹 $K_t \to K_{t+1}$ 在真实证据下可发生整条撤销、作用域收缩或概念分裂，必须与域论中的部分信息增精偏序 $r_0 \sqsubseteq r_1 \sqsubseteq \cdots$ 严格区分。

### 3. 结构化时间压缩（`T5`）与多实现、完整成本（`T3/T7`）

必须严格分离五种尺度：$W_{\rm work}$（单次工作集）、$T_{\rm history}$（可重触历史跨度）、$T_{\rm law}$（规律适用时间跨度）、$N_{\rm scope}$（覆盖实例数）、$D_{\rm structure}$（结构组合与递归深度）。

仅当同时满足**语义保真、表示闭合、组合复杂度受控、读取/输出与精度费用受控**四个条件时，表示同态 $\rho \circ \Phi_n = \widehat\Phi_n \circ \rho$ 才能实现真实时间压缩（模 $m$ 仿射动力学 $T_{a,b}(x)=ax+b\pmod m$ 通过重复平方给出非交换、固定表示大小、$O(\log n)$ 组合次数的构造性正例）。同时必须保留独立异或比特 $\bigoplus_{i=1}^n b_i$ 下界，证明**计算代数压缩 $\ne$ 独立信息获取压缩**。

在有限实现层面，32 层 GDN 展开、直接潜预测、代数捷径、规则组合、历史重激活及外部工具统一视为同一过程 $r$ 针对查询合同 $q=(r,x,\varepsilon,b)$ 的不同实现 $\operatorname{Eval}_i(r,q)$。发现更廉价的等价实现并通过规律复用获得净收益：

$$G_r(n) = \sum_{j=1}^n \left(C_j^{\rm independent} - C_j^{\rm reuse}\right) - C_{\rm discover}(r) - C_{\rm maintenance}(r,n) > 0$$

在读覆盖速率 $r_j \ge r_{\min}$ 与累积覆盖增强条件下，共同推动有效风险呈现超幂律收缩：

$$\mathbb E[E(C)] \le D\exp\!\big[-\kappa(C/A)^{1/P}\big]$$

### 4. 四处身体割裂的统一理论指导原则（非机械映射）

理论不机械对应成“一对一新增神经网络模块”（不强设 HyperNetwork / 独立冲突检测器 / 独立反事实头 / 强行合并优化器），而是要求身体动力学做到：同一因果对象在保持身份与外生上下文语义的前提下，共同参与理解、生成、预演、多实现切换、真实经验修订与共同资源预算。

---

## 第三部分：八组核心证明义务（`T1–T8`）与十六条负向边界（`B1–B16`）

### 核心证明义务（`T1–T8`）

| 编号 | 证明义务 | 核心内容 | 第一阶段 Lean 落点 |
|---|---|---|---|
| **T1** | 统一高阶概率域存在性 | 连续、离散、余积、内部函数空间、概率 $\mathsf P$ 与部分性 $\mathsf T$ 分离 | 上层模型研究（已核查 Mathlib `OmegaCompletePartialOrder` / `CopyDiscardCategory` / `Kernel` 基础，见第四部分） |
| **T2** | 递归生成与展开定理 | 初代数 $\mu F$、终余代数 $\nu F$、代数紧致性、递归域存在性 | `Core.lean` 提供 `EPPair` 嵌入–投影接口与平坦 ωCPO 落点；完整高阶递归域存在性保持为开放证明义务 |
| **T3** | 局部相容与资源化有效实现 | 有向 Bilimit、局部粘合与障碍、TTE 有效表示、查询合同与预算内多实现 | `Core.lean`、`BlockC_GluingAndRevision.lean`、`BlockD_RealizationAndLifeBridge.lean` |
| **T4** | 结构化因果语义保持 | 带外生上下文接线 $\circ_\Xi / \otimes_\Xi$、边缘化、溯因–干预–反事实、TV 组合误差界 | `Core.lean`、`BlockA_CausalWiring.lean` |
| **T5** | 结构化时间压缩 | 五尺度分离、表示同态、非交换仿射动力学重复平方 $O(\log n)$ 组合 | `BlockB_TimeCompression.lean` |
| **T6** | 高阶开放学习与自反修订 | 局部/全局冲突触发因果掩码、成本敏感取证价值、非单调信念修订 | `BlockC_GluingAndRevision.lean` |
| **T7** | 规律复用与完整成本缩放 | $2^B$ 与独立读取下界、摊还交叉 $G_r(n)>0$、复用增益推动超幂律指数收缩 | `BlockB_TimeCompression.lean`、`BlockD_RealizationAndLifeBridge.lean` |
| **T8** | 持存与操作闭合 | 余归纳可存活核 $\mathcal V = \nu X.\Phi(X)$、`CausalLearning.Memory` 容量桥接、四种闭合边界 | `BlockD_RealizationAndLifeBridge.lean` |

### 十六条负向边界（`B1–B16`）

| 编号 | 负向边界 | 第一阶段状态 |
|---|---|---|
| **B1** | 概率 Kleisli 范畴不自动笛卡尔闭 | 保持为上层 `T1` 语义约束（开放边界） |
| **B2** | QBS 概率范畴不满足所有经典信息流公理（如 Fritz `positivity`） | 保持为上层 `T1` 语义约束（开放边界） |
| **B3** | 语义定义度递增（$\sqsubseteq$）不等于现实学习单调变好 | **已在 Lean 证明**（`BlockC`：`nonmonotonic_revision_reduces_error`） |
| **B4** | 递归域方程不自动存在解；自指不能普遍完成完整、必停、正确的自判 | 保持为上层 `T1/T2` 理论边界（不强加全函子不动点公理） |
| **B5** | 观测等价不等于干预等价 | **已在 Lean 证明**（`BlockA`：`obs_eq_not_implies_do_eq`） |
| **B6** | 干预边缘等价不等于反事实等价（且边缘化不总与共享噪声组合交换） | **已在 Lean 证明**（`BlockA`：`do_eq_not_implies_cf_eq`、`marg_not_commute_shared_noise`） |
| **B7** | $\omega$-链完备不等于任意有向完备；局部可满足/相容不自动保证全局存在模型 | **已在 Lean 证明（有限局部–全局反例）**（`BlockC`：`triangle_pairwise_sat_no_global`） |
| **B8** | 语义存在、可逼近、可有效逼近、预算内可计算彼此不能直接等同 | **已在 Lean 证明（存在 vs 预算不可行）**（`BlockD`：`existence_not_implies_budget_realizable`） |
| **B9** | QBS 不自动具有光滑结构、度量或微分结构 | 保持为上层 `T1` 模型边界 |
| **B10** | 数学组合闭合不等于固定预算下的执行闭合 | **已在 Lean 证明**（`BlockD`：`composition_can_exceed_budget`） |
| **B11** | 能够无限/递归展开不意味着能够低成本跳跃推演 | **已在 Lean 证明**（`BlockB`：`naive_doubling_cost_exponential`） |
| **B12** | 有限生成不能无损表示任意无限/独立信息（读下界 $\Omega(n)$ 与 $2^B$ 鸽巢下界） | **已在 Lean 证明**（`BlockB`：`xor_parity_read_lower_bound`、`finite_state_capacity_bound`） |
| **B13** | 多个预测器之间高度一致不等于对真实世界正确 | **已在 Lean 证明**（`BlockD`：`agreement_not_implies_truth`） |
| **B14** | 存在反馈环路不等于学习闭合或约束闭合 | **已在 Lean 证明**（`BlockD`：`feedback_loop_not_implies_viable`） |
| **B15** | 最大不动点可存活核非空不自动保证真实起点能够存活 | **已在 Lean 证明**（`BlockD`：`nonempty_gfp_not_implies_start_viable`） |
| **B16** | 规律存在且单次复用省费不自动保证净摊还收益与突破幂律 | **已在 Lean 证明**（`BlockD`：`reuse_not_automatic_gain`） |

---

## 第四部分：双向夹击 Lean 4 架构、Mathlib 现状核查与已验证审计清单

### 1. Mathlib `v4.36.0-rc1` 本地库核查（实测存在路径）

仓库工具链为 `leanprover/lean4:v4.36.0-rc1` 与 Mathlib `v4.36.0-rc1`（[lakefile.toml](../../lean/CGBAxioms/lakefile.toml)）。实测本地 `.lake/packages/mathlib/Mathlib` 已具备以下上层关键基础设施：
- `Mathlib/Order/OmegaCompletePartialOrder.lean`：`OmegaCompletePartialOrder`、`Chain`、`ωSup`、`ContinuousHom`（`α →𝒄 β`）、`Part` 与 `CompleteLattice` 实例及 `fixedPoints` 不动点构造；
- `Mathlib/Order/FixedPoints.lean`：`OrderHom.gfp`、`le_gfp`、`map_gfp`；
- `Mathlib/CategoryTheory/CopyDiscardCategory/{Basic,Cartesian,Determinism,Widesub}.lean`：CD-范畴（copy–discard）抽象基础设施；
- `Mathlib/Probability/Kernel/{Defs,Basic}.lean` 与 `Mathlib/Probability/ProbabilityMassFunction/Basic.lean`：Markov 核与离散概率测度基础设施。

**开放上层工作**：当前本地 Mathlib 尚未内置 ωQBS（`YellPika/quasi-borel-spaces` 或 Vákár–Kammar–Staton 递归 ωQBS 域模型）与 Pauly 可计算表示空间的形式化；这部分按最高研究纪律明确保留为 `T1/T2` 上层开放证明义务，不通过自设公理绕过。

### 2. 防止 Lean 割裂的单一共享内核

所有四个证明块均导入同一个语义内核 [Core.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/Core.lean)，共享同一套 `NoiseDist`、`CausalProcess`、`OpenProcess`、`CausalProcess.seqComp`、`CausalProcess.parComp`、`marg`、`tvDist`、`QueryContract`、`Realization` 与 `EPPair` 定义，严禁各块私自重造互斥类型。

### 3. 本阶段已编译与公理审计结果

在 `D:\information-boltzmann-v1\lean\CGBAxioms` 下完成完整 `lake build CGBAxioms`（`5102 jobs` 全过，退出码 `0`）与 `lake env lean CGBAxioms\AuditAll.lean` 全库审计（退出码 `0`）：

- **全库审计汇总（`CGB_AUDIT_SUMMARY`）**：`141` 个受审模块（含新增 5 个 `CGBAxioms.GenerativeCausalDomain.*` 模块），共 **`7,590` 条声明、`4,938` 条定理**；零 `sorryAx`、零未登记 `axiom`、零非基础公理（全部定理仅使用 Lean 基础公理 `propext`、`Classical.choice`、`Quot.sound`）。
- **新增共享内核与四证明块明细（共 `245` 条导出/派生审计声明，非基础公理数 = `0`）**：

| 模块 | 链接 | 核心定义与已证定理（零 `sorry`） |
|---|---|---|
| `Core` | [Core.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/Core.lean) | `NoiseDist`（`dirac` / `uniformBool` / `prod` / `eventProb` / `abduct`）、`CausalProcess`（`seqComp` / `parComp` / `toPartMap`）、`OpenProcess`、`marg_nonneg`、`marg_sum_one`、`kernelComp`、`tvDist_nonneg` / `tvDist_self` / `tvDist_triangle` / `tvDist_kernel_contraction`、`QueryContract`、`Realization`、`EPPair`（`id` / `comp`） |
| `BlockA_CausalWiring` | [BlockA_CausalWiring.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/BlockA_CausalWiring.lean) | `seqComp_assoc`、`marg_seqComp_indep`、`tv_comp_error_bound`、`obs_eq_not_implies_do_eq`（`B5`）、`do_eq_not_implies_cf_eq`（`B6`，含孪生干预联合与 `abduct` 溯因反事实）、`marg_not_commute_shared_noise`（`B6`） |
| `BlockB_TimeCompression` | [BlockB_TimeCompression.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/BlockB_TimeCompression.lean) | `AffineMod`（`eval_id` / `eval_comp` / `affine_noncomm`）、`monoidPow_act`、`powCost_le_log`、`homomorphism_time_collapse`、`affinePow_sound`（`O(log n)` 重复平方）、`naive_doubling_cost_exponential`（`B11`）、`xor_parity_read_lower_bound`（`B12`）、`finite_state_capacity_bound`（`B12`） |
| `BlockC_GluingAndRevision` | [BlockC_GluingAndRevision.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/BlockC_GluingAndRevision.lean) | `overlap_conflict_no_global`（类型一重叠冲突）、`triangle_pairwise_sat_no_global`（`B7` 局部两两可满足且边缘相容但无全局模型）、`contradiction_not_implies_positive_value`（代价否决取证）、`nonmonotonic_revision_reduces_error`（`B3` 违反信息偏序 `⊑` 却降低预测损失） |
| `BlockD_RealizationAndLifeBridge` | [BlockD_RealizationAndLifeBridge.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/BlockD_RealizationAndLifeBridge.lean) | `cheaper_realization_preserves_contract`、`agreement_not_implies_truth`（`B13`）、`existence_not_implies_budget_realizable`（`B8`）、`composition_can_exceed_budget`（`B10`）、`reuse_amortization_crossover`（`T7`）、`reuse_not_automatic_gain`（`B16`）、`reuse_amplifies_sub_power_law_escape`（`T7` 指数收缩）、`viabilityKernel_invariant`（`T8` `OrderHom.gfp`）、`feedback_loop_not_implies_viable`（`B14`）、`nonempty_gfp_not_implies_start_viable`（`B15`）、`causal_memory_capacity_bridge`（直接桥接 `CGBAxioms.CausalLearning.memory_cardinality`） |

### 4. V1 上下汇合阶段已编译与公理审计结果（2026-12-06）

继续在不改动任何 Python 身体代码的前提下，将 `V1` 上层测度核、离散–连续余积、一等高阶过程与 CD-范畴共享接线、以及有向 Bilimit 与 Kleene 递归不动点接入同一个 `Core.lean` 语义，并完成 `lake build CGBAxioms`（`5328 jobs` 退出码 `0`）与 `lake env lean CGBAxioms\AuditAll.lean`（退出码 `0`）：

- **更新后全库审计汇总（`CGB_AUDIT_SUMMARY`）**：**`144` 个受审模块**（含 `Core`、`BlockA–D` 与新增 `V1_*` 三模块），共 **`7,687` 条声明、`4,987` 条定理**；零 `sorryAx`、零未登记 `axiom`、零非基础公理。
- **`V1` 新增三模块明细（共 `97` 条审计声明，非基础公理数 = `0`）**：

| 模块 | 链接 | 核心定义与已证定理（零 `sorry`） |
|---|---|---|
| `V1_HybridMeasureBridge` | [V1_HybridMeasureBridge.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1_HybridMeasureBridge.lean) | `HybridSpace`（离散结构 $\mathcal G$ 上的连续参数余积 `Sigma Θ`）、`measurable_injectBranch`、`measurable_hybrid_elim`、`hybridDiscreteContinuousMeasurable`、`NoiseDist.toMeasure` / `toMeasure_isProbabilityMeasure`、`CausalProcess.toKernel` / `toKernel_isMarkovKernel`、`toKernel_singleton_eq_marg`、`toKernel_seqComp_indep` |
| `V1_HigherOrderCD` | [V1_HigherOrderCD.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1_HigherOrderCD.lean) | `HigherOrderProcess`、`processCurryEquiv`、`contextCurryEquiv`、二阶干预算子 `doTransform` / `doTransform_comp`、`higherOrder_changes_causal_behavior`、对称幺半 copy–discard 抽象接线 `cdShareSeq` / `cdSharePar`（任意 `CategoryTheory.CopyDiscardCategory C`）及与 `Core.seqComp` 一致性定理 `cd_shared_wiring_eq_seqComp` / `cd_indep_wiring_eq_seqComp` |
| `V1_DirectedBilimit` | [V1_DirectedBilimit.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1_DirectedBilimit.lean) | 任意有向偏序系统 `DirectedEPSystem`、双极限对象 `BilimitObj`（`instOmegaCPO`、`projInf`、`embInf`、`bilimitEPPair`）、共尾链恢复定理 `bilimit_cofinal_chain_recovery`（$\mathrm{id}_{D_\infty}=\bigsqcup_n (e_n^\infty\circ p_n^\infty)$）、Kleene 递归最小不动点 `causal_recursive_lfp` 与有限过程全定义嵌入 `toPartMap_total` |
| `V1B_QBSModel` | [V1B_QBSModel.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1B_QBSModel.lean) | 具体零 `sorry` 笛卡尔闭 Quasi-Borel 空间（`QBS`、`QBSHom`、`QBS.ofMeasurable`、`QBS.real`、`QBS.hybrid`、`QBS.prod`、`qbsFst`、`qbsSnd`、`qbsPair`、`QBS.exp`、`qbsEval`、`qbsCurryEquiv`），并将 `CausalProcess` 嵌入 `QBS` 态射与随机函数（`CausalProcess.toQBSHom`、`CausalProcess.toQBSRandomFun`） |
| `V1C_OmegaQBSAndCertifiedExec` | [V1C_OmegaQBSAndCertifiedExec.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1C_OmegaQBSAndCertifiedExec.lean) | 融合 `OmegaQBS` 范畴（`ωSup_closed`、`OmegaQBSHom`、`prod`/`exp`/`omegaQbsEval`/`omegaQbsCurryEquiv`、`liftPart` 偏计算 Monad 与 `omegaQbs_lfp_sound`）、原语轨迹计费执行机（`LegalTrace`、`LegalTrace.cost_unit`、`OpStepMachine`、`seqAffineOpMachine`、`fastAffineOpMachine_matches_seq`、`queryTreeOpMachine_sound`），以及分层因果实现隔离定理（`ObsRealization`/`DoRealization`/`CfTwinRealization`、`obs_realization_not_implies_do_realization`、`do_realization_not_implies_cf_realization`） |

## 5. Step 1B 真实性封口与具体 QBS 模型审计结果（2026-12-06）

针对 `f012fcf` 评审指出的五处深层真实性缺口（空泛预算实现、双套函数定义观测与干预、非规范表示/固定深度下界、非闭环修订以及非串行存活算子），已完成 Step 1B 阶段性闭环并通过全库编译与基础公理审计：

1. **去空泛预算实现与独立执行机（[Core.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/Core.lean)、[BlockD_RealizationAndLifeBridge.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/BlockD_RealizationAndLifeBridge.lean)）**：引入 `CausalQueryContract`、`ExecOutcome`、`ExecMachine` 与 `ExecMachine.costOn`，将 `Realization` 升级为由独立执行机实际运行产生规范分布 `outDist : NoiseDist Y`、满足 `completed`、`fidelity` 与 `within_budget`（以及 `Realization.paidCost` / `paidCost_nonneg`）。据此证明非循环分离定理 `existence_not_implies_budget_realizable` 与基于实际机器执行开销的 `cheaper_realization_preserves_contract`、`agreement_not_implies_truth`。
2. **统一结构因果模型与干预导出（[BlockA_CausalWiring.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/BlockA_CausalWiring.lean)）**：构造 `TwoVarSCM`，将观测过程 `obsProcess` 与干预算子 `interveneX` / `doYProcess` 统一导出自同一个结构因果模型，`obs_eq_not_implies_do_eq` 不再并列手写两套函数。
3. **规范 `Fin m` 模幂加速机器与自适应决策树下界（[BlockB_TimeCompression.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/BlockB_TimeCompression.lean)、[BlockD_RealizationAndLifeBridge.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/BlockD_RealizationAndLifeBridge.lean)）**：建立规范类型 `Fin m` 上的 `CanonicalAffineMod`（`card_eq`、`pow_sound`）、逐步展开机器 `seqUnfoldMachine` 与倍增加速机器 `fastPowMachine`（`fastPowMachine_matches_seqUnfold`），桥接至 `BlockD` 证明 `canonicalFastPowRealization` 与 `affine_fast_machine_beats_sequential`；同时用任意深度自适应决策树 `QueryTree`（`card_queried_le_depth`、`eval_eq_of_agree_queried`）证明 `adaptive_xor_parity_lower_bound`。
4. **冲突检测 → 开放未知与代价下降闭环（[BlockC_GluingAndRevision.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/BlockC_GluingAndRevision.lean)）**：以 `BeliefLoopState`、`detectConflict` 与 `closedLoopRevisionStep` 串联局部拼接冲突检测、开放未知标记与主动求证后修订，证明 `obstruction_loop_strictly_reduces_loss`。
5. **串行非空后继存活核（[BlockD_RealizationAndLifeBridge.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/BlockD_RealizationAndLifeBridge.lean)）**：在 `viabilityOp` 中要求安全动作存在且后继集合非空 `(Post s a).Nonempty`，证明 `viabilityKernel_invariant`、存在无限安全轨迹 `viabilityKernel_exists_infinite_trajectory` 与反例 `empty_post_not_viable`。
6. **具体笛卡尔闭 QBS 模型（[V1B_QBSModel.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1B_QBSModel.lean)）**：完整构造并零 `sorry` 证明 `QBS`、`QBSHom`、积与指数对象（`qbsCurryEquiv`、`qbsEval`）、离散-连续混合空间 `QBS.hybrid`，及 `CausalProcess.toQBSHom` / `CausalProcess.toQBSRandomFun`。
7. **审计结论**：`lake build CGBAxioms`（`5330 jobs`）与 `lake env lean CGBAxioms\AuditAll.lean` 均以退出码 `0` 通过；`GenerativeCausalDomain` 9 个模块共计 `602` 条声明，`CGB_AUDIT_SUMMARY` 升至 **`145` 个模块、`7,949` 条声明、`5,091` 条定理**，`Non-foundational count: 0`。

## 6. V1C 补强（融合 ωQBS、原语计费机与多层因果合同）与开放边界修正（2026-12-06）

采纳 `605b690` 审查意见，**明确收回“彻底封口 Lean 语义核”的过强表述**，并新增 [V1C_OmegaQBSAndCertifiedExec.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1C_OmegaQBSAndCertifiedExec.lean) 在以下三处实质补强：

1. **从并立构造推进至融合 `OmegaQBS` 范畴**：定义同时携带 `QBS X` 与 `OmegaCompletePartialOrder X` 且满足递增链 pointwise `ωSup_closed` 的 `OmegaQBS`，给出 `DiscreteOrder` / `OmegaQBS.ofDiscrete`、`OmegaQBS.prod`、`OmegaQBS.exp`、精确笛卡尔闭等价 `omegaQbsCurryEquiv`、偏计算 Monad `OmegaQBS.liftPart`（经由可测首达指标 `firstHit` 粘合 witnesses 与 `Part.eq_of_chain`），以及 pointed `OmegaQBS` 上的 `omegaQbs_lfp_sound`。
2. **结构化操作轨迹计费执行机 `OpStepMachine`**：定义归纳合法轨迹 `LegalTrace` 与由允许原语逐步累算的 `LegalTrace.cost` / `LegalTrace.cost_unit`，消除任意填写零费用神谕轨迹的漏洞；具体实例化 `seqAffineOpMachine`、`fastAffineOpMachine`（`fastAffineOpMachine_matches_seq`）与 `queryTreeOpMachine`（`queryTreeOpMachine_sound`）。
3. **分层因果实现语义隔离**：基于 `TwoVarSCM` 与孪生并行组合区分 `ObsRealization`、`DoRealization`、`CfTwinRealization`，证明单次观测零 TV 不推出干预实现达标（`obs_realization_not_implies_do_realization`），且遍历全单行动干预零 TV 仍不推出反事实实现达标（`do_realization_not_implies_cf_realization`）。
4. **开放证明义务显式保留**：直接在 `OmegaQBS` 上构造归一化概率 Monad `P` 以及求解混合变差递归域方程 $D \simeq B + D \times D + (\mathsf T D)^D$ 仍保留为开放 `T1/T2` 义务。
5. **最新全库审计结论**：`lake build CGBAxioms` 与 `lake env lean CGBAxioms\AuditAll.lean` 均以退出码 `0` 通过；`GenerativeCausalDomain` 现含 `10` 个模块共计 `959` 条声明（`V1C` 新增 `357` 条声明，其中定理 `174` 条），`CGB_AUDIT_SUMMARY` 升至 **`146` 个模块、`8,306` 条声明、`5,265` 条定理**，`Non-foundational count: 0`。

## 7. Step 1D：统一变化代数、广义学习动力学与 V1C 缺口封口（2026-12-06）

在启动实际身体修改前插入 **Step 1D**，完整规格见 [CGB_CHANGE_ALGEBRA_LEARNING_DYNAMICS_V0_20261206.md](CGB_CHANGE_ALGEBRA_LEARNING_DYNAMICS_V0_20261206.md)，Lean 4 形式化落于 [V1D_ChangeAlgebraAndLearning.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1D_ChangeAlgebraAndLearning.lean)：

1. **统一变化代数与广义学习动力学**：定义非交换/不可逆一般 `ChangeAction`、多态 `TypedChangeSystem`、增量链式法则 `ChangeDeriv.comp`、元规则变化 `metaChangeAction`、离散微积分 `discrete_ftc`、布尔合取精确联合变化与边际非可加反例（`joint_change_not_sum_of_marginals`）、逆变价值回拉 `pullbackCredit_comp`、二次变分导出梯度下降 `variational_step_recovers_gd` 与离散极小存在定理 `discrete_variational_exists_min`、离散外微积分 $d_1 \circ d_0 = 0$ 与非交换世界和乐存在性（`noncomm_world_consistent_nonzero_commutator`），以及基于 `OpStepMachine` 的 $O(1)$ 增量变化压缩严格胜过 $O(n+1)$ 全量重算定理 `incModSum_beats_fullModSum`。
2. **`V1C` 三处理论缺口封口与 `OmegaQBS` 相容性**：
   - `OmegaQBS.liftPart` Kleisli 三元组 `partUnitHom` / `partExtendHom` 及全部三条单子律（`partExtend_unit_left`、`partExtend_unit_right`、`partExtend_assoc`）；
   - `InputRestrictedMachine`（常量 `initState` + 单点 `queryAt` 封死免费神谕漏洞、`inputRestricted_zero_reads_constant` 与 `queryTreeMachine`）；
   - 事实溯因反事实合同 `CfAbductRealization`（$P(Y_{a'} \mid Y_a = y)$）及 `do_realization_not_implies_abduct_cf_realization`；
   - `OmegaQBSChangeAction` 与不动点零变化不变性 `lfp_zero_change_stable`。
3. **显式保留开放边界**：$\mathsf P : \mathbf{\omega QBS} \to \mathbf{\omega QBS}$ 与 $D \simeq B + D \times D + (\mathsf T D)^D$ 仍显式保留为开放 `T1/T2` 证明义务。
4. **阶段审计结论**：`lake build CGBAxioms`（`5334 jobs`）与 `lake env lean CGBAxioms\AuditAll.lean` 均以退出码 `0` 通过；`GenerativeCausalDomain` 现含 `11` 个模块共计 **`1,295` 条声明（`674` 定义/结构 + `621` 定理）**，其中 `V1D` 含 **`336` 条声明（`176` 定义/结构 + `160` 定理）**；全库 `CGB_AUDIT_SUMMARY` 升至 **`147` 个模块、`8,642` 条声明、`5,425` 条定理**，`Non-foundational count: 0`。

## 8. Step 1E：跨类型编辑范畴、非线性价值回拉与非平坦 ωQBS 递归变化（2026-12-06）

围绕 GPT 对 `V1D` 变化代数的三项评审缺口，在 [V1E_CrossTypeAndNonFlatChange.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1E_CrossTypeAndNonFlatChange.lean) 完成补充形式化，详细展开见 [CGB_CHANGE_ALGEBRA_LEARNING_DYNAMICS_V0_20261206.md §9](CGB_CHANGE_ALGEBRA_LEARNING_DYNAMICS_V0_20261206.md)：

1. **跨类型结构编辑范畴**：建立 `TypedEditCategory` 与 `TypedEditFunctor`（状态依赖合法性 `Valid` 与语义传输 `apply_id` / `apply_comp`），实例化覆盖加端口 `addPortEdit`、删端口 `dropLastPortEdit`（`addPort_dropLastPort_transport`、`addPort_changes_type_card`）、翻条件 `flipPortEdit` 与概念分裂 `splitConceptEdit`（`splitConcept_valid_iff`）的具体范畴 `portSignatureEditCat`，自然诱导出类型内变化作用 `TypedEditCategory.endoChangeAction`。
2. **广义非线性价值回拉与反向表格执行机**：定义不依赖向量空间线性切映射的 `changePullback`（`changePullback_exact_loss_diff`、`changePullback_comp`、`boolAnd_pullback_exact`）与结构编辑回拉 `editPullback_comp`；并在 `OpStepMachine` 上构造逐候选前向机 `forwardBatchOpMachine`（$mL$ 步）与反向填表查表机 `reversePullbackOpMachine`（$Lk + m$ 步、`reverseTableAt_eq_forwardAt`），证明严格胜出定理 `reversePullback_beats_forwardEval` 及无分解编辑空间的 $2^n$ 下界 `unstructured_bool_edit_space_exp`。
3. **非平坦 $\omega\text{QBS}$ 与递归不动点非零变化传播**：构造 `OmegaQBSChangeAction.liftPart`、`OmegaQBS.piNat` 与 `OmegaQBSChangeAction.piNat`，证明 `piNat_part_strictly_ascending_chain`（严格非平坦无限链）；基于 `OmegaQBSChangeDeriv` 证明一般不动点变化传播定理 `omegaQbs_lfp_change_propagation`，并在 $\mathbb{N} \to \mathsf{Part}\,\mathsf{Bool}$ 上给出严格非零传递见证 `nonflat_recursive_nonzero_change_propagation`。
4. **显式保留开放边界**：归一化概率 Monad 函子 $\mathsf P : \mathbf{\omega QBS} \to \mathbf{\omega QBS}$ 与混合变差递归域方程 $D \simeq B + D \times D + (\mathsf T D)^D$ 仍**显式作为开放 `T1/T2` 证明义务保留**。
5. **最新全库审计结论**：`lake build CGBAxioms` 与 `lake env lean CGBAxioms\AuditAll.lean` 均以退出码 `0` 通过；`GenerativeCausalDomain` 现含 `12` 个模块共计 **`1,720` 条声明（`849` 定义/结构 + `871` 定理）**，其中 `V1E` 含 **`425` 条声明（`175` 定义/结构 + `250` 定理）**；全库 `CGB_AUDIT_SUMMARY` 升至 **`148` 个模块、`9,067` 条声明、`5,675` 条定理**，`NON_FOUNDATIONAL_COUNT: 0`。

## 9. PR #2 大汇合：V1C–V13 完整闭环（$\omega$QBS 统计/概率单子、Beck 律、混合递归域解、开放接口与影子行动合同，2026-12-06）

合并远端 PR #2（`codex/mengli-gcd-v13-review`，提交 `a14da28..04db08c`）后，此前保留的最高层 `T1/T2` 证明义务已与 `V1E` 跨类型变化代数正式汇合，并向开放能力接口、陌生工具协议学习、目标驱动行动规划与影子执行合同打通全链路：

1. **有序 `WithBot` 偏计算与一般 $\omega$QBS 统计/概率单子（`V1C_*`、`V2_*`、`V3_*`、`V4_*`、[V7_StrongProbability.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V7_StrongProbability.lean)）**：
   - 在 [V1C_OrderedPartiality.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1C_OrderedPartiality.lean) 构造一般 `OmegaQBS` 的提升有序偏计算 `liftOrdered`（`pureHom`、`bindHom` 与全部 Kleisli 律 `omegaKleisli_left`/`right`/`assoc`），配合 [V1C_RestrictedExecution.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1C_RestrictedExecution.lean) 与 [V1C_AbductiveCounterfactual.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V1C_AbductiveCounterfactual.lean) 对齐输入受限计算与事实后验预测边界。
   - 在 `V3_*`、`V4_*`（含 [V4_StatisticalBind.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V4_StatisticalBind.lean)）与 `V7_*` 中直接在一般 `OmegaQBS` 上构造统计期望单子 $\mathcal{S}$（`statisticalSpace`）与归一化概率单子 $\mathsf{P}$（`normalizedSpace`）：证明单位、Kleisli 扩展 `statisticalExtend` / `normalizedExtend`（三条单子律 `left` / `right` / `assoc`）、张量强度 `statisticalStrength` / `normalizedStrength`、Fubini 交换律 `statistical_tensor_commutes` / `probability_tensor_commutes`，以及保单子嵌入 `partialToStatistical` / `partialToStatistical_bind`（将失败 `⊥` 映为零测度质量 `statisticalZero`）。
2. **非平坦偏计算与归一化概率的 Beck 分配律（[V8_PartialProbabilityBeck.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V8_PartialProbabilityBeck.lean)）**：
   - 证明 `failureDirac_le`（失败 Dirac 在提升空间质量 1 载体中为最小元），构造真实 `OmegaQBS` 态射 `distribute : OmegaQBSHom (L (P oX)) (P (L oX))`，完整证明自然性与全部四条单位/乘法相容律（`distribute_unit_L`、`distribute_unit_P`、`distribute_mul_L`、`distribute_mul_P`），并用 `distribute_not_surjective` 严格证否逆向分配同构，最后证明复合乘法 `jointJoin` 与 `joint_extend_agrees` / `joint_extend_keeps_half_failure`（不偷做隐式重归一化）。
3. **混合变差递归域方程解与 `V1E` 递归变化融合（[V5_MixedGenerator.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V5_MixedGenerator.lean)、[V5_MixedRecursiveSolution.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V5_MixedRecursiveSolution.lean)、[V5_UnifiedSemantics.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V5_UnifiedSemantics.lean)）**：
   - 经 `V3_SemanticBilimit` 与 `PartialSemanticEP` 构造混合变差生成算子 `generatedSpace B.space D.space`（$= B \oplus (D \times D \oplus \mathrm{OmegaQBSHom}(D, \mathcal{S} D))$），在 `V5_MixedRecursiveSolution` 给出任意基对象 $B$ 上的严格存在性证明 `mixed_recursive_solution`（含严格提升同构 `foldLift`/`unfoldLift` 与非提升三项直和同构 `fold`/`unfoldDomain`、`fold_unfold`、`unfold_fold`）。
   - 在 [V5_PartialEditCompatibility.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V5_PartialEditCompatibility.lean)、[V5_RecursiveChangeCompatibility.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V5_RecursiveChangeCompatibility.lean) 与 [V5_ConcreteRecursiveChange.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V5_ConcreteRecursiveChange.lean) 中将 `V1E` 的 `TypedEditCategory`、`changePullback` 与 `omegaQbs_lfp_change_propagation` 实例化到同一 $D$ 上（`semanticEditCategory`、`statisticalEditFunctor`、`recursive_fold_exact_credit`、`recursiveGround_lfp_change`）。
4. **有限闭包编码、增量编译、证据编辑、可计算性边界与 `V9_V1EIntegration`（`V6_*`、[V8_GenerativeChange.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V8_GenerativeChange.lean)、[V8_GenerativeChangeBridge.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V8_GenerativeChangeBridge.lean)、`V9_*`、[V9_V1EIntegration.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V9_V1EIntegration.lean)）**：
   - 经 `V6_ClosureDenotation` / `V6_FiniteClosureEdit` 将有限加权闭包精确嵌入 $D$ 的指数分支；`V8_GenerativeChange` / `V8_GenerativeChangeBridge` 与 `V9_StructuralEdit` / `V9_StructuralEditBridge` 证明环境与带闭包/循环语法树联合传播编译的正确性（`realize_compiled_change`、`realize_structural_law`）；`V9_V1EIntegration` 用 `V1E` 展开态射与交叉类型传输证明 `structural_law_unfold_edit` 与 `structural_call_cross_type`。
   - `V9_EvidenceEdit`（`select_spec`、`zero_mass_defers`）与 `V9_ActiveProbe`（`execute_chosen_probe`）刻画有限后验选编辑与主动破平局探针；`V9_ChangeCost`（`changed_cells_lower_bound`、`no_strict_gain_for_flat_broadcast`）与 `V9_SemanticComputabilityBoundary`（`omegaQBS_map_without_computable_exact_delta`）分别给出物理单元写代价下界及对角化不可计算变化见证。
5. **开放能力接口、陌生协议学习、目标驱动行动与影子执行合同（`V10_*`、[V11_ProtocolBridge.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V11_ProtocolBridge.lean)、[V12_GoalDirectedTool.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V12_GoalDirectedTool.lean)、[V13_ShadowActionContract.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V13_ShadowActionContract.lean)）**：
   - **`V10` 开放接口与跨类型语法迁移**：实现捕获避免代换（`V10_TypedMigration`）、跨积/逆变-协变箭头/加权效应/扩字段的可组合回缩适配器 `Retraction` 与程序迁移 `migrate` / `legacyPort`（`V10_CompositionalInterfaces`）、碰撞证据驱动且带预算完备剪枝的字段合成 `inventBounded`（`V10_InstitutiveSchema`、`V10_Grammar`、`V10_Budget`）、未知键零权重编译器（`V10_EvidenceCompiler`）、身份与能力名解耦注册表 `Capabilities`（`V10_OpenRegistry`、`V10_CapabilityRouting`），并经 [V10_DomainBridge.lean](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V10_DomainBridge.lean) 发布回同一 $D$（`synthesized_port_published_in_D`、`induced_call_expectation`）。
   - **`V11` 协议学习与协商**：`V11_ProtocolBridge` 证明从只读观察学出的有限协议转移表编译与调用一致且未探索动作权重恒为零（`compiled_table_correct`、`registered_step_unknown_mass_zero`），同时证明全允许轨迹同观测下不可分辨世界的理论极限（`same_transcript_no_universal_resolver`）；配套沙盒与故障注入协商验证通过。
   - **`V12` 目标驱动有限证据规划**：`V12_GoalDirectedTool` 形式化带作用域守卫与预算递减的条件规划 `Plan` / `ScopedTool`（`success_is_observed_scoped_and_paid`、`certificate_gives_success`、`first_action_outside_scope_never_invoked`）；沙盒 432 组实验在同等 432/432 完成率下将总动作/会话开销从 16,560 降至 2,436。
   - **`V13` 权衡决策、精确权重编译与身体影子合同**：`V13_ShadowActionContract` 证明整数阈值匹配单元与有限签名全等（`weight_unit_exact`），并用独立于提议实现的 `shadowAdmit` 门控强约束快照版本、能力目录、预算与回答事实回执（`accepted_scope`、`accepted_answer_has_fact`、`live_dispatch_is_disabled`），其[身体接入合同](../../lean/CGBAxioms/reviews/V13_BODY_HANDOFF.md)明确抽象层到此收口，转入 `cycle=16025` 副本只读影子准入。
6. **精确边界与全库审计结论（2026-12-06 实测）**：
   - **已闭环与保留边界**：`OmegaQBS` 上的概率单子 $\mathsf{P}$、Beck 律 $L\mathsf{P} \to \mathsf{P}L$ 及取部分统计载体 $\mathcal{S} = \mathsf{statisticalSpace}$ 的混合变差递归域方程 $D \simeq B + (D \times D + (\mathcal{S} D)^D)$ 均已机器证毕；同时诚实标定非满射方向（`distribute_not_surjective`）、非可计算语义变化存在性（`V9_SemanticComputabilityBoundary`）、同轨迹不可辨别界（`V11.same_transcript_no_universal_resolver`）、`V10` 只读文件测试假设 LF 行尾与显式原语（已在提交精确 LF 快照上 250 查询全过），以及实盘身体端有限槽位/有限深度的工程近似边界。
   - **全库审计与复验结果**：`lake build CGBAxioms`（`7,508 jobs`）与 `lake env lean CGBAxioms\AuditAll.lean` 均退出码 `0`；`GenerativeCausalDomain` 现含 **`77` 个模块**（`75` 个声明模块 + `V8_Unified` / `V9_Unified` 两个汇合入口），共计 **`4,759` 条声明（`2,421` 定义/结构 + `2,338` 定理）**；全库 `CGB_AUDIT_SUMMARY` 升至 **`213` 个模块、`12,106` 条声明、`7,142` 条定理**，`NON_FOUNDATIONAL_COUNT: 0`；`reviews/` 下 V10–V13 审计、回放与沙盒脚本均在各自限定口径内实测通过。
