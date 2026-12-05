# 阶段 III 细分设计：二阶自催化闭环与停滞长尾控制

> 历史资料：本工程路线已于 2026-11-28 撤回，相关实现和审计设施已归档。当前身体接线见 [五行闭环回退记录](CGB_FIVE_PHASE_ROLLBACK_20261128.md)。本文保留原研究过程，代码位置不作为当前入口。

> 上级总装：[CGB_SCALING_CLOSED_LOOP_UNIFIED_20261126.md](./CGB_SCALING_CLOSED_LOOP_UNIFIED_20261126.md) · 前置阶段：[阶段 II](./CGB_STAGE2_HIERARCHICAL_GENERATIVE_PROGRAMS_20261127.md)

仅仅拥有生成模板库只是一阶世界模型；当这些模板通过改善假设提议概率、选出最有信息辨识度的提问与关注、定向重激活旧经历并指导局部可塑性分配，从而系统性压低发现下一条规律的成本与等待长尾时，才真正形成内生的**二阶自催化闭环**。

---

## 1. 数学模型与核心定理

### 1.1 可演化学习算子与线化误差控制

以累计资源 $C$ 为时间，令生成结构库 $\mathcal{K}$ 与学习策略 $\pi_\chi$ 直接进入参数与结构更新算子：

$$
\frac{d\vartheta}{dC}=\mathcal{U}(\vartheta,\mathcal{K},u,b),\qquad
\mathcal{K}^+=\mathcal{D}(\mathcal{K},\text{经历与未解残差}),\qquad
u\sim\pi_\chi(\cdot\mid H,\mathcal{K}).
$$

局部线化后目标误差向量 $e$ 遵循 $\dot e=-A(\mathcal{K},\pi_\chi,P)e+d$。二阶成长的核心在于：$\mathcal{K}$ 与 $\pi_\chi$ 通过共同改善更新矩阵 $A$，同时加速有效特征方向的消退并避免无效算力耗散。

### 1.2 主动辨识与信息价值（VOI）

记包含世界、自我、他者及未知关系的隐藏变量为 $\Xi$，当前信念为 $b$。行动 $u$（表达、发问、翻书检索或自言整理）在完整风险目标下的价值为：

$$
V(b)=\inf_\pi\mathbb{E}_\pi\left[\sum_{k\ge 0}\gamma^{\tau_k}\bigl\{\ell_{\text{func}}(b_k,a_k,Y_k)+\lambda^\top c_k\bigr\}\right].
$$

当行动 $u$ 的观察生成近似线性高斯模型 $Y=G_u\Xi+\epsilon\ (\epsilon\sim\mathcal{N}(0,R_u))$，给定当前信念协方差 $\Sigma\succ 0$ 与未来目标敏感矩阵 $M_*=J_*^\top W_*J_*$，行动带来的一步目标期望风险下降有精确解析式：

$$
\Sigma_u^+=\bigl(\Sigma^{-1}+G_u^\top R_u^{-1}G_u\bigr)^{-1},\qquad
\operatorname{VOI}(u)=\operatorname{tr}\bigl[M_*(\Sigma-\Sigma_u^+)\bigr].
$$

只有对齐了未来敏感方向 $M_*$ 的辨识信号才获得高信息价值；与当前关切及未来功能无关的冗余细节（或阶段 I 中已完全熟悉、$\Sigma G_u^\top\approx 0$ 的套话回复）不会制造虚高评分。

### 1.3 发现成本微观分解与纯出生停滞长尾定理

令已有知识引导出的结构提议分布为 $q_n(F\mid H,\mathcal{K})$，满足预设跨情境质量条件的合格集合为 $\mathcal{A}_n$，命中率 $p_n=\Pr_{F\sim q_n}(F\in\mathcal{A}_n)$。把单次机制发现的完整资源拆开记账：

$$
c_n\approx\frac{c_{\text{提议},n}+c_{\text{检验},n}}{p_n}+c_{\text{迁移},n}+c_{\text{维护},n}.
$$

已有结构同时作用于分子与分母：好的抽象库直接抬高 $p_n$、设计出高 VOI 辨识实验压低验证试错次数、借可执行先验省去重新拟合。将命中率增长写入未饱和速率 $a(1+gN_C)$（$a=p_0/c$）的纯出生随机过程，对比“平均发现数量”与“平均剩余结构负担”两条轨迹：

$$
\mathbb{E}N_C=\frac{e^{agC}-1}{g},\qquad
\Pr(N_C=0)=e^{-aC},
$$

$$
\mathbb{E}\bigl[K_0e^{-\kappa N_C}\bigr]
=K_0\left[\frac{e^{-agC}}{1-(1-e^{-agC})e^{-\kappa}}\right]^{1/g}
\sim K_0(1-e^{-\kappa})^{-1/g}e^{-aC}.
$$

这一对比揭示出一条决定系统可靠性的关键规律：**即使平均发现次数呈 $e^{agC}$ 指数爆发，整体平均剩余负担依然受限于迟迟未能发生首次突破的长尾路径，渐近停留在单指数速率 $e^{-aC}$。** 因此，系统必须显式监测自身搜索停滞并主动切换辨识实验、假设族或检索来源，才能把单次偶然突破变成可持续成长。

### 1.4 学习过程后果模型与连续/离散混合元梯度

让“如何学习”本身成为可控、可预测的对象：

$$
\widehat{\mathcal{T}}_\chi:(\mathscr{S}_t,u)\mapsto\operatorname{Law}\bigl(\text{未来功能变化},\ \text{结构变化},\ \text{资源消耗}\bigr),
$$

训练控制参数 $\chi$ 最小化有限预序窗口内的未来功能损失与完整资源开销，约束已有能力不退化：

$$
\min_\chi\mathbb{E}\left[L_{\text{future}}(\vartheta_m,\mathcal{H}_m)+\lambda^\top\sum_{k<m}c_k\right],\qquad
(\vartheta_{k+1},\mathcal{H}_{k+1})=\mathcal{U}_\chi(\vartheta_k,\mathcal{H}_k,b_k,u_k).
$$

连续更新参数依赖采用组级 JVP 或低秩截断灵敏度递推 $E_{k+1}=(\partial_\vartheta\mathcal{U}_\chi)E_k+\partial_\chi\mathcal{U}_\chi$；离散的注意选取、提问目标、停顿抉择与模板提议则严格沿行为概率的 score-function 信用配以决策前冻结基线回归，保证期望无偏。

---

## 2. 具体工程实现细节（模板反哺木、水、土与停滞切换）

仅向经过阶段 II 跨留出集检验并获正迁移记录的 `ProgramTemplate` 开放以下四条二阶闭环通路：

### 2.1 木：基于假设分歧与 VOI 的注意和表达规划（[gaze_pointer.py](../../scripts/ib_local/gaze_pointer.py)）

- 在 `select_attention_sequence` 与 `select_action_recipients` 中接入 `compute_template_disagreement_voi(templates, belief, cues)`：若两个高后验竞争模板对同一候选对象（如母亲 vs 书本）给出显著分歧的预测后果，则按未来关切敏感度 $M_*$ 计算 $\operatorname{VOI}$ 并注入 `causal_values` 先验。
- 将表达长度停止门（`stop_logit`）接入“当前未解关切、已吐出字节覆盖度、接收方已知线索与预期新增 $\operatorname{VOI}$”四维上下文特征：未获澄清前维持适度表达完整度，已澄清后允许干脆停下并转为 `receive` 听取。

### 2.2 水：适用域与冲突驱动的定向重激活（[question_evidence_chain.py](../../scripts/ib_local/question_evidence_chain.py)）

- 扩充记忆召回接口 `recall_for_disambiguation(archive, active_templates, open_concern)`：不再单纯按编码余弦相似度拉取最近邻，而是优先按当前模板 `scope_axes` 检索满足边界前提、却与最新证据发生残差冲突的旧事件。
- 在阶段 I 建立的 `use_ledger` 中如实登记检索条数、重放字节（`replay_bytes`）与 `altered_decision`，确保重激活收益跑赢读取与传输耗时。

### 2.3 土：局部参加度与相干性驱动的可塑性分配（[cgb_cpd_optimizer.py](../../information_boltzmann/cgb_cpd_optimizer.py)）

- 借助已有的 `ClosedLoopPlasticityAdamW.set_param_budget(param, budget)`：当阶段 I/II 定位出某组新证据主要修订局部生成器坐标或特定层级模块时，按迁移核与参与比例抬高对应组 `group_budget`，同时压低未参与且高度稳态组的无效扰动预算。
- 将优化器内部计算出的瓦片方向相干门控 $k=\operatorname{clip}((S-N)/S,0,1)$ 与残差能量 $\hat E$ 回传给学习后果模型 $\widehat{\mathcal{T}}_\chi$，使策略能实时感知某块权重“正在顺畅吸收规律”还是“陷入高方差原地震荡”。

### 2.4 提议网络 $q_\chi$ 与停滞检测切换器

- **提议网络与摊还推断**：利用 `use_ledger` 中成功和失败的双向求解轨迹训练轻量级条件提议分布 $q_\chi(F\mid\mathcal{K},H)$，把多步反向搜索逐渐摊还为前向提议，直接抬高命中率 $p_n$。
- **停滞识别与切换控制器**：统计连续未实现正迁移的搜索窗口数、局部提议失效率 $1-p_n$ 与等待分位数。一旦触发连续停滞阈值，自动将控制权切离原地微调：优先执行跨模板对比实验、向母亲发出针对性澄清问句、或切换书本主题域，避免落入纯出生过程的零发现长尾陷阱。

---

## 3. 对应的 Lean 4 形式化任务（L4 / L5 / L7）

| 定理组 | 形式化证明目标 | 绑定接口与反例护栏 |
|---|---|---|
| **L4：主动辨识 VOI** | 证明线性高斯模型下 $\Sigma-\Sigma_u^+\succeq 0$ 与 $\operatorname{VOI}(u)\ge 0$ 单调性；构造目标无关观测不降低指定风险 $M_*$ 的精确反例 | 绑定观测矩阵校准、$M_*$ 权重定义与合法行动掩码 |
| **L5：发现成本与停滞长尾** | 形式化 $c_n$ 摊还收支边界与成本三区规律；证明纯出生过程中 $\mathbb{E}N_C\sim e^{agC}/g$ 与 $\mathbb{E}[K_0e^{-\kappa N_C}]\sim e^{-aC}$ 的渐近分离 | 绑定等待时间分位数记录、维护费用全口径与命中饱和上限 |
| **L7：学习策略与延迟信用** | 证明连续策略灵敏度递推 $E_{k+1}=(\partial_\vartheta\mathcal{U}_\chi)E_k+\partial_\chi\mathcal{U}_\chi$ 的有界性，及带决策前基线的 score-function 无偏恒等式 | 绑定真实行为概率 `behavior_logp`、折扣 $\gamma^{\tau_k}$ 与跨周期未结算尾部 |

---

## 4. 测试、训练与阶段验收标准

1. **阶段 III 核心单测**：
   - 给定一对对称竞争模板，验证 `gaze_pointer` 的 $\operatorname{VOI}$ 先验确实优先选择能区分两者后果的询问对象，而对零辨识度噪声源给出零先验；
   - 构造模拟长尾停滞样本，验证停滞切换器在连续空窗后能打破单一采样策略并缩短到达目标的中位与 90 分位成本；
   - 检验 `ClosedLoopPlasticityAdamW` 分组预算调整后局部梯度更新准确反映权重，且连续/离散混合元梯度通过有限差分数值校验。
2. **阶段 C 单卡同源对照实验**：两臂均配备阶段 II 验证通过的 `ProgramTemplate` 库与相同学习算力预算；基准臂锁定固定检索、固定注意先验与固定参数预算，候选臂启用模板驱动的木/水/土联动与停滞切换器。
3. **关键裁决指标**：在同等难度且此前未见的平行陌生情境队列上，比较候选臂是否显著缩短**发现等待时间（p50 / p90 分位与未解决比例）**、压低单次发现总成本 $c_n$，并在扣除提议、检索与元学习全部计算开销后保持净收益 $\Delta C_{\text{net}}>0$。
