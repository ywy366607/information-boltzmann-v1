# 梦漓生成学习：谱隙、结构识别与资源闭环的 Lean 合同及接入指南

> 历史资料：本工程路线已于 2026-11-28 撤回，相关实现和审计设施已归档。当前身体接线见 [五行闭环回退记录](CGB_FIVE_PHASE_ROLLBACK_20261128.md)。本文保留原研究过程，代码位置不作为当前入口。

> 2026-11-28 运行时接入修订：生产预测现已在反馈前冻结，分布重叠、执行步与资源率的实际语义及验证结果见 [运行时语义修复与接续](CGB_GENERATIVE_CONTRACT_RUNTIME_REPAIR_20261128.md)。该记录说明哪些是观测、哪些是数值界，以及各定理前提如何由真实调用提供。

> 同日后续：已接通 [原生 CPD 学习事务与后续功能检验](CGB_NATIVE_LEARNING_TRANSFER_20261128.md)，把指定共享程序的直接学习贡献、真实优化器历史、分组裁剪、记忆保护和后续未见事件连起来；同时补齐通用存档恢复中模型侧 Stage I–III 运行设置。

日期：2026-11-28。上级路线：[统一理论总稿](CGB_SCALING_CLOSED_LOOP_UNIFIED_20261126.md)。

本次交付补上总稿中从「有限预算与统计尾项」到「共享生成结构、有效谱隙、后续发现成本」的数学连接。证明对象是任意维实矩阵、可数误差模态、任意可测观测空间上的积分，以及任意有限候选程序的实数似然。对应梦漓已有 `S_xx`、版本化程序、共同事件预序评分和真实更新收据；没有用合成任务的胜负代替身体能力，也没有改训练中的 Python 机制。

## 1. 交付与复现

新增三份证明：

1. [GenerativeLearningSpectral.lean](../../lean/CGBAxioms/reviews/GenerativeLearningSpectral.lean)：目标支撑谱隙的必要与充分方向、完整矩阵预算界、共享证据、实际有限步更新及连续时间收缩。
2. [GenerativeLearningStatistics.lean](../../lean/CGBAxioms/reviews/GenerativeLearningStatistics.lean)：一般 score 协方差界、正则估计的连续噪声下界、实数多候选 MAP 错误界、独立观测乘积界、连续潜目标的密度版本、错误合并的向量风险地板及联合风险分解。
3. [GenerativeLearningResource.lean](../../lean/CGBAxioms/reviews/GenerativeLearningResource.lean)：真实发现收据的资源归一化压缩、未完成工作成本、有限费用下的发现次数、正成本与有限增益的下界。

检查入口：

```powershell
D:\conda_envs\vox\python.exe scripts/check_generative_learning_formal_contracts.py
```

运行器串行调用仓库锁定版本的 Lean，检查每个新增定理的依赖公理，复用仓库现有源码信任扫描器，记录证明和对应生产源码的 SHA-256。输出目录：`scratch/cgb_generative_learning_formal_20261128/`；汇总为 `verification.json`，逐文件编译及公理依赖为同目录 `.log`。允许依赖仅为 `propext`、`Classical.choice`、`Quot.sound`，不接受 `sorryAx`、新增公理或跳过内核检查。

若本机只保留了 mathlib 源码与压缩缓存，可在 `lean/CGBAxioms` 下恢复所需依赖：

```powershell
lake exe cache get Mathlib.Analysis.ODE.Gronwall Mathlib.LinearAlgebra.Matrix.PosDef Mathlib.Topology.Algebra.InfiniteSum.ENNReal Mathlib.Algebra.Order.Star.Real Mathlib.MeasureTheory.Integral.Bochner.Basic Mathlib.Analysis.SpecialFunctions.Pow.Real Mathlib.Analysis.SpecialFunctions.Log.Basic
```

这些文件保留在 `reviews/` 研究证明目录；自动生成的生产定理索引不手工改写。完成运行时实例化之后，再走现有生产审计和索引生成流程。

本次统一核验：50 个定理全部编译成功，50 项公理依赖检查通过；依赖仅为上述三个标准基础公理。可复现摘要见 [cgb_generative_learning_formal_contracts_20261128.json](../../results/published/cgb_generative_learning_formal_contracts_20261128.json)。

## 2. 数学路线与已经补上的必要性

### 2.1 目标支撑上的谱隙，等价于固定模态模型的统一指数界

令

\[
E(C)=\sum_i w_i e^{-\lambda_i C},\quad w_i\ge0,\quad\sum_i w_i<\infty,\quad\lambda_i\ge0.
\]

`target_gap_iff_exponential_envelope` 证明，对于给定速率 \(g\)：

\[
[\forall i,\ w_i>0\Rightarrow\lambda_i\ge g]
\iff
[\exists A\ge0,\ \forall C\ge0,\ E(C)\le A e^{-gC}].
\]

必要性由 `atom_rate_ge_envelope_rate` 给出：任意一个正权目标模态，权重再小，只要速率小于 \(g\)，都能在足够大的资源时间上击穿该指数上界。`gapless_target_has_no_positive_exponential_envelope` 则把它提升到可数个越来越慢的目标模态。

这个结论的目标是**固定正权模态模型的统一指数收敛**。更广义的「超越某一幂律」还包括伸展指数等形式，需要另述目标。随学习发生结构跳变时，应按固定结构段使用本定理，并显式记录段间的表示、目标和结构变更。

### 2.2 固定预算限制独立未知维数

对实矩阵 \(A\) 定义 \(\operatorname{Coercive}(A,g)\)：

\[
\forall x,\quad g\|x\|^2\le x^\top A x.
\]

`coercivity_trace_budget` 对任意有限维矩阵证明：

\[
\operatorname{Coercive}(A,g),\ \operatorname{tr}A\le B
\Rightarrow Ng\le B.
\]

`no_uniform_gap_for_unbounded_independent_directions` 进一步证明：如果维数可以无界增加、总迹预算固定，则无法在全部独立方向上保持同一个正 \(g\)。这里已经使用真实矩阵和单位基方向；旧文件中的自然数求和引理继续保留作历史基础。

工程含义：要在有限身体上持续成长，需要重组独立未知、限制当前有效目标范围，或改变证据获得和预算分配。层级生成程序是本路线用来共享结构与证据的构造，不能仅靠增加模板数宣称已降低未知维数。

### 2.3 共享证据怎样改善谱隙

\[
M=X^\top\operatorname{diag}(w)X,\qquad
x^\top Mx=\sum_k w_k\langle X_k,x\rangle^2.
\]

`gram_quadratic`、`gram_posSemidef` 对应 `PrimalSufficientStats.from_design()` 的 `s_xx`。

`shared_evidence_preserves_coercivity` 证明增加 PSD 证据不会破坏已有强制性；`shared_evidence_adds_target_gap` 证明，在目标子空间上分别提供 \(g\) 和 \(h\) 的两组证据相加后提供 \(g+h\)。共享之所以有用，必须落到新增证据实际约束了目标方向。

反方向由 `unseen_target_direction_blocks_gap` 给出：若某个非零目标方向仍处在设计矩阵的零空间，任何正目标谱隙证书都会失败。

`ridge_gap_without_evidence` 证明了一个必须区分的事实：即使数据矩阵为零，`ridge * I` 仍能使求解矩阵具有正下界。因此要分别登记：

- 数据证据矩阵 `S_xx` 的覆盖和未覆盖方向；
- 加先验后的 `precision = S_xx + ridge * I` 的数值条件；
- 真实学习更新映射在目标方向上的收缩。

后两项的正数不能自动当成第一项新增了证据。

### 2.4 连续统计尾项与结构识别的两种风险

`score_covariance_mse_bound` 对任意可测观测空间和满足积分条件的误差 \(e\)、统计 score \(s\) 证明：

\[
\bigl(\mathbb E[es]\bigr)^2\le\mathbb E[s^2]\mathbb E[e^2].
\]

它允许有偏估计及不同目标泛函；需要明确目标的 score 灵敏度。对于有 \(\mathbb E[es]=1\) 正则证书的估计，`score_information_mse_bound`、`continuous_unknown_risk_lower_bound` 与 `sigma_sq_over_n_lower_bound` 给出：

\[
\mathbb E[e^2]\ge1/I_n,\qquad
I_n\le n/\sigma^2\Rightarrow\mathbb E[e^2]\ge\sigma^2/n.
\]

`RegularScoreCertificate` 把可积性和 score 恒等式写在定理前提中。正则性、无偏关系及具体观测模型的信息量，要从所选统计实验推导；不能由神经预测器低损失或经验 Fisher 的一个读数代替。新增证明没有把 \(\sigma^2/n\) 普遍强加给所有有偏神经预测器。

结构侧，`finite_program_map_error_bound` 对任意有限候选集、非均匀先验和实数似然证明：

\[
P_{F_*}(\widehat F\ne F_*)
\le\sum_{F\ne F_*}\sqrt{\pi_F/\pi_{F_*}}\,\operatorname{BC}(P_{F_*},P_F).
\]

有限观测使用实数概率质量；连续潜目标使用 `ProgramDensityExperiment` 和 `density_program_map_error_bound`，其观测空间可以是完整的回应向量或回应—决定联合轨迹。这一版明确要求共同支配测度和归一化密度，适合现有 Student-t 程序核。

`independent_likelihood_normalized`、`independent_overlap_factorizes` 证明独立、可异质通道的归一化与重叠乘积：

\[
\operatorname{BC}(P^{\rm path},Q^{\rm path})=\prod_t\operatorname{BC}(P_t,Q_t).
\]

若每个通道满足按真实资源计的分离界，`independent_overlap_exponential_bound` 导出指数上界。一般完整路径密度则由 `density_program_exponential_error_bound` 接受对应的路径重叠证书；对话内各字节不能默认独立。

这补成了**正则连续未知的统计下界—可分离程序假设的指数识别—最终目标风险**之间的连接。它给离散结构路线以明确的统计用途；显式 AST 是该路线的实现形式，定理不排除连续网络在内部实现等价的结构选择。

### 2.5 共享程序必须保留行动相关的区别

`merged_targets_error_floor` 对任意有限维目标向量证明：

\[
\frac{\|y_1-y_2\|^2}{4}
\le\frac{\|p-y_1\|^2+\|p-y_2\|^2}{2}.
\]

`representation_collision_risk` 把它连接到任意历史编码与读出：若两个历史被绑定成同一个码，其不同目标就会产生上述地板。`target_collision_forbids_small_risk` 给出风险门槛版本。

在梦漓中，目标可以选成竞争行动的后果差、共同回应端点或后续决定；应在问题登记时确定。若目标绑定不同且在留出经历上无法共用，同模板必须分裂适用域或增加有依据的绑定变量。不能通过丢弃冲突样本、降低目标维度或只保留正特征值使合并看起来成功。

### 2.6 联合风险与真实资源

`structural_continuous_risk_bound` 与 `combined_resource_risk_bound` 保留三个来源：

\[
R(C)\le R_{\rm approximation}(C)+R_{\rm continuous}(C)
  +L_{\rm wrong}\,P_{\rm structure-error}(C).
\]

结构识别可以让第三项快速消退；连续噪声和程序残差各有自己的证据需求。报告哪一项改善、哪一项当前主导，才能判断下一笔计算应该投入结构发现、参数精化还是证据获取。

`lossBound` 必须有来源。对于无界的连续潜目标平方损失，接入时可采用登记好的有界功能损失，或显式截断并另记尾部风险；也可以为错结构风险提供可积矩界。Student-t 小自由度阶段尤其需要核对所用矩是否存在。当前定理不会自动给任意 NLL 或平方损失填入有限常数。

资源侧令每次**已验证发现**的剩余负担比例为 \(r_k\)，所有实际付费成本为 \(c_k\)：

\[
K_n=K_0\prod_{k<n}r_k,\qquad C_n=\sum_{k<n}c_k.
\]

`resource_normalized_compression_bound` 证明：若每张收据都满足 \(0\le r_k\le e^{-g c_k}\)，则 \(K_n\le K_0e^{-gC_n}\)。`bounded_cost_verified_discoveries` 给出每次对数压缩至少 \(\kappa\)、总成本至多 \(c_{\max}\) 的实例，速率为 \(\kappa/c_{\max}\)。

`unfinished_work_paid_in_resource_bound` 把尚未完成的发现成本也带入墙钟观察：若 \(C\le C_n+c_{\rm pending}\)，上界多出明确的 \(e^{g c_{\rm pending}}\) 前因子。没有等待成本界时，不能只看成功发现序列外推任意时刻的成长速度。

`discovery_count_le_paid_budget` 与 `positive_cost_and_bounded_gain_lower_envelope` 同时保留正成本地板和单次增益上限。`exponential_index_cost_power_law_identity` 给出按发现次数指数改善、但按发现成本指数变贵时返回幂律的变量消去关系；它本身不证明实际发现成本必然具有某一种分布。

## 3. 完整更新与身体接入：不能只接一个特征值

### 3.1 建立固定功能参照

每个证书先保存以下身份，建议复用现有 `ScoreQuantity`、快照和事件外键，而不是在体外另建奖励头：

```text
functional_reference:
  target_signature, target_ports, target_dim, target_metric
  participant_scope, concern_id, concern_version
  mapping_version, coordinate_version, structure_signature
  template_id/version, belief_snapshot_key
  evidence_event_ids/weights, evaluation_event_ids
  exposure_unit, resource_unit, resource_clock_interval
```

目标与评价事件必须在反馈到来前冻结；其中 participant 是对象身份/作用域，不增加“妈妈、爸爸、老师”的专属网络端口。连续值的测度和坐标改变时，要做已有协变输运或开启新的比较段。

### 3.2 从已有 `S_xx` 导出数据证据证书

接入位置：[primal_sufficient_stats.py](../../scripts/ib_local/primal_sufficient_stats.py) 的 `from_design`、`merge`、`primal_posterior`。使用去重、版本匹配后的真实事件权重，输出未经 ridge 加项的 `s_xx`。

目标子空间由一个有来源的矩阵 \(B\) 指定，证书检查：

\[
z^\top B^\top S_{xx} Bz\ge g\,z^\top B^\top Bz.
\]

这是 `CoerciveOn` 和 `target_coercivity_from_pullback` 的对象。对正交目标基可用目标限制矩阵的最小特征值；对一般 \(B\) 要用广义 Rayleigh 商。`B` 必须覆盖登记目标，不可由“哪些方向现在学得快”反向挑选。

数值计算输出估计值和数值误差余量；没有误差证书的浮点特征值标作估计。零空间覆盖、未到达目标方向与条件数分别展示。现有 `scaling_order_metrics._matrix_spectral_metrics()` 的最小非零特征值可保留作支撑内部描述，不能直接充当全目标谱隙。

### 3.3 从真实学习事务导出执行证书

固定功能坐标下，局部误差更新写为 \(e^+=e-\eta Ae+d\)。`A` 应来自实际 JVP/VJP 或等价线性化，包含 CPD 门控、结构支持限制、编码器保护投影和程序使用后的更新，而非只取原始 Gram。

`exact_update_energy` 对完整矩阵给出精确等式：

\[
\|e-\eta Ae\|^2=\|e\|^2-2\eta e^\top Ae+\eta^2\|Ae\|^2.
\]

若 \(e^\top Ae\ge g\|e\|^2\)、\(\|Ae\|^2\le L^2\|e\|^2\)，则 `executed_step_contraction` 给出：

\[
q=1-2\eta g+\eta^2L^2,
\qquad \|e^+\|^2\le q\|e\|^2\quad(d=0).
\]

需同时检查 \(0\le q<1\)，再用 `varying_step_product_bound` 合成多事务证书。非交换的逐步算子可以使用这条结果。对于 \(d\ne0\) 的真实事务，显式记录二阶余项、采样噪声、表示漂移和世界漂移；不要把零扰动结论直接套到有扰动更新。

连续版本 `normSq_hasDerivAt` 从整个目标向量推导能量导数；`matrix_flow_exponential_bound` 将任意时变矩阵的统一强制性接到 Grönwall 指数界。`continuous_dissipation_bound` 保留外部噪声/漂移项，得到包含风险地板的界。

### 3.4 程序识别证书与信用收据分开

接入位置：[stage2_generative_templates.py](../../scripts/ib_local/stage2_generative_templates.py) 的 `program_joint_log_likelihood`、`update_frame_with_evidence` 和 `measure_template_counterfactual_contributions`。

- 程序假设：锁定候选模板版本、同一事件与目标端口、同一条件绑定及共同概率测度。
- 预测评分：记录吸收该事件之前的归一化预测密度；当前 `compositional_contracts.prequential_combination_log_weights` 是共同事件预序组合的接口。
- 结构贡献：`composed_vs_parent`、`atomic_vs_without` 继续作为有参照的信用差值，决定试用、晋升和保留。
- MDL：模型描述成本、边际证据和结构选择保留自己的统计定义，不改名为 MAP 似然。
- 指数判别证书：给出候选间重叠的估计/解析界及取证条件。候选库扩容时，显式计入候选数、先验比和出生后的新比较段；不能拿固定候选集的界覆盖无限增长而忽略前因子。

连续 Student-t 核应使用一般密度版本。只有满足独立实验前提的取证块才使用独立乘积版本；日常对话更适合完整条件路径模型。策略选择改变证据分布时，将行动条件放入实验定义，并继承真实事件来源和延迟信用。

### 3.5 生成程序确实改变学习算子

一条模板成为可复用结构之后，至少记录它在后续真实事务中改变了什么：

1. 哪些原本独立的参数/绑定现在共享，哪些局部残差仍独立；
2. 哪些新证据通过共享统计约束了未直接观察的相关情境；
3. 哪些行动相关区别得到保留，哪些冲突触发了分裂；
4. 更新算子及执行收缩发生了什么变化；
5. 这些变化是否降低了后续未见情境的达标资源成本。

对应 [stage3_autocatalytic_loop.py](../../scripts/ib_local/stage3_autocatalytic_loop.py) 的提议、重激活和预算分配路径。共享证据在数学上能增加约束，真实参数更新可能出现局部负迁移；继续使用已有同目标反事实结算定位作用。新增证明不自动授权修改生产学习率、奖励或门槛。

## 4. 训练与验收：按功能族检验整条理论链

继承[阶段 V](CGB_STAGE5_TRAINING_EVALUATION_AND_COEVOLUTION_20261127.md)的真实自然语言、跨人物/主题/反例留出、同源完整检查点及全成本预算。不另造位记忆或提示规则微世界作能力结论。

实现顺序由依赖决定：固定功能参照 → 数据证据证书 → 实际事务证书 → 程序识别与来源信用 → 资源收据。各接口的数值和身份检查齐全后进入完整生活比较，不把每个字段拆成一个新架构试验。

正式比较至少保存：

| 裁决对象 | 观察内容 | 有意义的正向结果 |
|---|---|---|
| 结构识别 | 同关切竞争模板的预序评分、候选重叠和后续选用 | 新证据减少真实结构歧义，并改善后续预测/行动 |
| 共享谱隙 | 固定目标覆盖、Gram、实际更新收缩、二阶余项 | 相关新证据约束旧目标，且未覆盖方向减少 |
| 共享边界 | 冲突反例、对立行动后果差、适用域版本 | 能共享共性，也能保留必须分开的区别 |
| 连续精化 | 固定结构内的误差、噪声、有效独立证据量 | 区分缺证据与参数学习受阻，合理分配精化预算 |
| 复用生产力 | 后续未见功能族的 `C_epsilon`、失败/右删失、待完成发现成本 | 相同质量下，全成本降低，等待长尾没有被漏算 |
| 语言与记忆底座 | 固定双语验证、跨期旧经历、来源及恢复 | 新程序的收益与原有功能共同保持 |

主比较保持妈妈策略和费用口径一致；若另测妈妈共同适应，按阶段 V 的独立比较安排。实际策略分歧后的世界回应照常发生，不强行让两臂收到相同回复；匹配起点、环境机制、语料来源和预算，记录实际曝光与更新数。

不能仅由宏观 NLL 曲线反推谱隙、再用谱隙解释同一条曲线。谱隙和结构使用记录来自独立的算子/事件收据；跨期学习成本用于检验新结构是否使后来更容易学习。强能力结论仍需要足量真实训练、独立验证及跨数据流确认。

## 5. 本次范围与后续落实

本次增加数学证明、编译/信任审计入口与身体接入合同。运行中的身体、优化器、世界服务和训练入口均未修改，未启动新训练、未调用付费妈妈。

后续 Gemini 接入时，应把每个定理前提变成上述真实对象的可追溯收据，先完整接好同一条学习事务，再开展阶段 V 的整圈比较。证明提供的是何时成立、何处受阻以及应该检查什么；身体要兑现的是共享结构确实降低后续未知的学习成本。
