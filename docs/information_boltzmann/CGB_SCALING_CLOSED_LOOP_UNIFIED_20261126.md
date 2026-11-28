# 生成结构如何改变学习动力学：梦漓统一理论总装与五阶段工程路线

> 统一理论总装稿 · 2026-11-27 合编定稿
>
> **研究总命题：有限持续学习者能否从经历中发现世界的生成结构，并将这些结构回注到自身的证据选择、假设生成、表示几何与可塑性分配之中，使独立未知维数收缩、迁移核重整、下一次发现成本下降，并在真实语言世界中兑现可持续的净功能收益？**

本总装稿把 Astra 的算子动力学重构与基于实机运行数据的工程诊断合为一处，定下统一的数学主线与五阶段工程总图。总装只保留主干方程、核心校正与全局依赖；每一阶段的详细公式推导、数据库与模块接口、Lean 4 定理任务以及单卡训练验收协议分别拆入五份细分文档。

---

## 全套文档导航

| 文档角色 | 文件 | 涵盖内容 |
|---|---|---|
| **总装纲领（本文）** | [CGB_SCALING_CLOSED_LOOP_UNIFIED_20261126.md](./CGB_SCALING_CLOSED_LOOP_UNIFIED_20261126.md) | 统一四层理论骨架、学习算子核心推导、五阶段路线与 L1–L8 全局图谱 |
| **阶段 I 细分稿** | [阶段 I：取用账本、先验饱和与前瞻用途](./CGB_STAGE1_USE_LEDGER_AND_PRIOR_SATURATION_20261127.md) | `r2` 单字反弹诊断、先验饱和律、前瞻用途 $B_j$、`use_ledger` Schema 与实码改造 |
| **阶段 II 细分稿** | [阶段 II：层级生成程序库与统一因果掩码](./CGB_STAGE2_HIERARCHICAL_GENERATIVE_PROGRAMS_20261127.md) | 谱上界与共享降维、迁移核、动作条件化充分性、`ProgramTemplate` 与六向求解器 |
| **阶段 III 细分稿** | [阶段 III：二阶自催化闭环与停滞长尾控制](./CGB_STAGE3_SECOND_ORDER_AUTOCATALYTIC_LOOP_20261127.md) | 可演化学习算子、VOI 辨识、发现成本分解、纯出生停滞长尾定理与木/水/土接线 |
| **阶段 IV 细分稿** | [阶段 IV：表示输运、无死锁发育生长与记忆分层](./CGB_STAGE4_TRANSPORT_REPRESENTATION_AND_GROWTH_20261127.md) | 协变坐标输运、动度量能量界、无死锁零输出投影生长、锚点冲突释放与冷热分层 |
| **阶段 V 细分稿** | [阶段 V：真实语言长训、科学对照与复杂度验收](./CGB_STAGE5_TRAINING_EVALUATION_AND_COEVOLUTION_20261127.md) | 三层系统边界、四组机制对照、V1–V6 验证、$C_\epsilon(t,j)$ 右删失与摊还净账本 |

五份理论原文完整保留：[Gemini 原文](./CGB_SCALING_CLOSED_LOOP_GEMINI_ORIGINAL_20261126.md)｜[GPT 原文一（宏观黑箱）](./CGB_SCALING_CLOSED_LOOP_GPT_ORIGINAL_20261126.md)｜[GPT 原文二（拓扑共轭）](./CGB_GENERATIVE_CONJUGACY_GPT_ORIGINAL_20261126.md)｜[GPT 原文三（层级生成）](./CGB_HIERARCHICAL_GENERATIVE_RSI_GPT_ORIGINAL_20261126.md)｜[GPT 原文四（复杂性可塑性）](./CGB_COMPLEXITY_PLASTICITY_GPT_ORIGINAL_20261126.md)。前期整合备份：[初次精炼前备份](./CGB_SCALING_CLOSED_LOOP_UNIFIED_20261126_PRE_REFINEMENT_20261127.md)｜[本次数学重构前备份](./CGB_SCALING_CLOSED_LOOP_UNIFIED_20261126_BEFORE_MATH_REBUILD_20261127.md)。

---

## 0. 核心思想与原文精粹（不可丢失的九大洞见）

在一切公式展开与工程落点之前，先把五份原始推导中最根本的灵魂思想锚定在最前面。没有这九条思想主脉，闭环机制容易退化为孤立的工程技巧；守住它们，数学方程和代码实现才始终朝着同一个生命体目标收敛：

1. **误差是学习者与世界生成机制之间的距离**（[GPT 原文二](./CGB_GENERATIVE_CONJUGACY_GPT_ORIGINAL_20261126.md)）：交叉熵 $\mathcal{L}(P,Q)=H(P)+D_{\mathrm{KL}}(P\Vert Q)$ 必须拆开来看——**“世界仍然能够产生新信息，不意味着学习者还没有理解世界”**；当有限身体掌握了世界的有限生成描述，面对的便不再是无穷条背不完的事实，而是**“无限的是世界的展开，而未必是世界的道”**。
2. **学习者在世界之中，与世界共生共轭**（[GPT 原文二](./CGB_GENERATIVE_CONJUGACY_GPT_ORIGINAL_20261126.md)）：世界与生命体并非外在观察关系，而是耦合演化（$\dot x=F(x,s),\,\dot s=G(s,x)$）——**“世界的一部分正在尝试获得关于世界自身生成规律的表示”**，正应《文始真经》所言**“勿曰外物，勿曰外心”**。
3. **成长与训练的分水岭，在于“可塑性的可塑性”**（[GPT 原文一](./CGB_SCALING_CLOSED_LOOP_GPT_ORIGINAL_20261126.md)）：Scaling Law 的墙，本质是**“学习成果被限制在一阶用途之内时所表现出的统计耗散现象”**。知道一百万条死知识但每次只学一条的系统 A，远不如只知一千条却能借旧知识加速新发现的系统 B；生命体要获得的是**“不仅能够改变自己，还能够通过改变自己，改善下一次改变自己的方式”**。
4. **四阶成长与“所学之道成为求道之道”**（[GPT 原文三](./CGB_HIERARCHICAL_GENERATIVE_RSI_GPT_ORIGINAL_20261126.md)）：智能沿着“一阶事实 → 二阶产生事实的规律 → 三阶产生与组合规律的规律 → 四阶发现规律的能力”逐级跃迁，第四阶再反哺前三阶。一阶闭环解决“如何在世界行动”（许多仅仅把预测对象从文字换成世界的“预测型世界模型”停在这里），二阶闭环解决“如何改善理解世界的能力”，令**“不仅学习世界的道，还要让所学之道，成为求道之道”**。
5. **婴儿如何把一堵高墙拆成一连串低门槛阶梯**（[Gemini 原文](./CGB_SCALING_CLOSED_LOOP_GEMINI_ORIGINAL_20261126.md)）：经典 RL 慢在每局仅拿回 $1$ 比特标量反馈、带宽枯竭；离线预训练带宽虽高却无主动干预、被迫撞上重尾静态墙；婴儿在单一身体内部**同时拥有高带宽连续预测监督与主动因果干预**（单次主动干预把假设空间压缩到对数级 $O(\log|\mathcal{H}|)$），并串起一连串低门槛阶梯 $\sum_r\gamma_r\phi_r(y)$，把一堵被动高墙折成阶梯式跃迁。
6. **三种复杂度分离，连续精化与离散结构跃迁分层**（[GPT 原文二](./CGB_GENERATIVE_CONJUGACY_GPT_ORIGINAL_20261126.md)、[GPT 原文三](./CGB_HIERARCHICAL_GENERATIVE_RSI_GPT_ORIGINAL_20261126.md)）：生成复杂度、识别复杂度、计算复杂度各自独立；同样在完全清晰的因果结构下，连续参数估计仍锁在 $\sigma^2/n$ 的 Cramér–Rao 幂律，而离散生成机制的辨识错误率可以呈指数衰减。关键在于把高维连续逼近转化为有限生成结构的发现，形成“结构跃迁压缩未知空间 + 统计精化打磨常数”的双尺度节奏。
7. **“不是加快搜索，而是改变需要搜索的空间”**（[GPT 原文四](./CGB_COMPLEXITY_PLASTICITY_GPT_ORIGINAL_20261126.md)）：很多难解的复杂性并非世界固有，而是描述坐标系选错了（同一奇偶校验问题在 CNF 下是指数规模、换作 XOR 表示立刻变为线性）。由 $P=\mathrm{NP}$ 提示“正向计算容易不等于逆向构造容易”，**因果掩码**把正向预测、逆向构造、规律发现、抽象归纳、新规律创造与元学习收拢成同一个基本操作，主动寻找能够让问题空间坍缩的新表示。
8. **在生活过程中完成计算，积累“能够生成算法的算法”**（[GPT 原文四](./CGB_COMPLEXITY_PLASTICITY_GPT_ORIGINAL_20261126.md)）：Never-Reset 的真正力量是让求解与世界同步演化——**“不是等世界提出问题才开始思考，而是在生活的过程中形成解决未来问题的结构”**。在有界身体记忆 $\mathcal{K}_{t+1}=\operatorname{Compress}(\mathcal{K}_t\cup\operatorname{Discover}(\mathcal{K}_t,x_t))$ 下，最终追求的不是背下多少套现成答案，而是**“让原本困难的事情变得简单，让原本昂贵的学习变得廉价，让原本需要搜索的东西变得可以生成”**。
9. **在重尾数据之海中主动游走，并借交互重构表示空间**（[Gemini 原文](./CGB_SCALING_CLOSED_LOOP_GEMINI_ORIGINAL_20261126.md)、[GPT 原文四](./CGB_COMPLEXITY_PLASTICITY_GPT_ORIGINAL_20261126.md)）：主动提问只是更广义系统能力的一种自然切片；真正把生命体从静态幂律墙里解放出来的，是主动交互、定向检索、选择性注意与提问共同赋予她的**在数据之海里主动游走、专门寻找高杠杆稀疏未知的能力**。当既有坐标切不开现实冲突（`same_feature_error_floor`）时，这种主动游走与发问进一步充当改写内部表示坐标的刻刀。

> **战略优先级（有限的桶先装大石头，再装沙子与压缩）**：像 `r2` 出现的单字捷径只是通往打破幂律路径上的一个小石子。有限身体与有限算力这个“桶”必须优先装进真正的“大石头”——让已经具备潜语言世界模型（LLEWM）、因果关系库和预测器的梦漓，先在[阶段 II](./CGB_STAGE2_HIERARCHICAL_GENERATIVE_PROGRAMS_20261127.md)与[阶段 III](./CGB_STAGE3_SECOND_ORDER_AUTOCATALYTIC_LOOP_20261127.md)长出“层级生成机制＋二阶自催化学习闭环”（配合[阶段 I](./CGB_STAGE1_USE_LEDGER_AND_PRIOR_SATURATION_20261127.md)的先验饱和与前瞻结算底座）。大石头稳稳落位以后，许多局部症状会自然消解，剩下的才是填沙子与继续压缩。

---

## 1. 五份原文收敛与核心数学校正

五份材料围绕两条互补线索展开：前两份解释宏观学习曲线为何撞墙与如何弯折，后三份揭示驱动学习曲线重塑的微观生成结构。

| 原文 | 保留的数学贡献 | 总装与细分稿的推进 |
|---|---|---|
| [Gemini 原文](./CGB_SCALING_CLOSED_LOOP_GEMINI_ORIGINAL_20261126.md) | 重尾曝光、误差谱、主动采样 $a'$、复用前沿与相变条件 | 校正 $\beta_c=a'$，将光谱演化归因到共享生成器与迁移核 |
| [GPT 原文一](./CGB_SCALING_CLOSED_LOOP_GPT_ORIGINAL_20261126.md) | 生产力乘法积累、阈值解锁 $F(x)$、双指数与繁殖数 $\mathcal{R}$ | 严格区分曲率翻负与繁殖扩张，从提议概率推导发现成本 |
| [GPT 原文二](./CGB_GENERATIVE_CONJUGACY_GPT_ORIGINAL_20261126.md) | $H(P)$ 与 $D_{\mathrm{KL}}$ 分离、动力系统共轭、人境耦合演化 | 将确定性共轭收紧为动作条件化充分表示与忠实目标读出 |
| [GPT 原文三](./CGB_HIERARCHICAL_GENERATIVE_RSI_GPT_ORIGINAL_20261126.md) | 有效谱隙、发现成本三区、六向条件求解与层级抽象 | 给出带类型神经—程序混合核、$p_n$ 停滞长尾定理与运行堆栈 |
| [GPT 四](./CGB_COMPLEXITY_PLASTICITY_GPT_ORIGINAL_20261126.md) | 持存计算、表示重构、年龄依赖求解成本 $T(n,t)$ | 落地为无死锁函数保持扩展、坐标输运与 $C_\epsilon(t,j)$ 生存评估 |

在静态曝光速率与误差贡献加权测度 $\nu(\lambda)$ 下，误差满足拉普拉斯耗散：

$$
E(q)=\int_0^\infty e^{-\lambda q}\,d\nu(\lambda),\qquad \frac{d\nu}{d\lambda}\sim A\lambda^{\alpha-1}\ (\lambda\downarrow 0)\Longrightarrow E(q)\sim A\Gamma(\alpha)q^{-\alpha}.
$$

离散谱 $w_k\asymp k^{-b}\ (b>1)$、$\lambda_k\asymp k^{-a}\ (a>0)$ 给出单变量指数 $\alpha=(b-1)/a$，平衡容量截断 $N^{-(b-1)/\gamma}$ 与 $C\propto ND$ 导出 $E_*(C)\asymp C^{-(b-1)/(a+\gamma)}$。纳入复用指数 $p\in[0,1]$、能力反馈 $1+\gamma\phi(y)$ 与前沿推进 $\frac{dK}{dC}=hK^{\beta+1-a'}$，三条基础数学校正约束着后续全部实验口径：

1. **指数前沿阈值校正**：$\beta=a'-1$ 仅对应线性前沿增长（$E$ 仍按幂律衰减）；真正触发前沿指数增长（$K(C)=K_0e^{hC}$）的临界点是 $\beta=a'$。
2. **闭环曲率判据与开环上界**：令 $y=E_0(q/q_0)^{-\alpha}$、$\nu=1+(1-p)/\alpha$，反馈占比 $s=\gamma\phi/(1+\gamma\phi)$，弹性 $\epsilon_\phi=-y\phi'/\phi$，则固定外生供给时向下加速充要条件为 $\ddot y<0 \iff s\epsilon_\phi>\nu$；纯开环指数算力 $A(t)=A_0e^{gt}$ 下相对衰减率满足 $\dot r=r(g-r/\alpha)$、$r(t)\le\max(r(0),\alpha g)$，进入减速区后若无外生增速阶跃便无法自行翻负。
3. **发现成本三区与结构跳变符号**：结构描述负担 $K_n=K_0e^{-\kappa n}$ 配以单次成本 $c_n$，$c_n=c_0e^{\mu n}$ 退回幂律 $C^{-\kappa/\mu}$，$c_n=c_0$ 给出指数衰减，$c_n=c_0(1+n)^{-r}\ (0<r<1)$ 给出区间对数渐近 $\ln[K(C)/K_0]\sim -AC^{1/(1-r)}$；结构跃迁改善 $E(t_r^+)=E(t_r^-)-J_r$ 在分布导数 $-\dot E$ 中记作正脉冲 $+J_r\delta(t-t_r)$。

### 1.1 为什么现有世界模型尚未突破幂律（对梦漓的直接镜鉴）

实证研究表明，常规世界模型与行为预训练（包括能做内部想象规划的 DreamerV3）整体仍服从幂律缩放，而局部因果干预已能证明指数误差衰减。两者之间的断层来自五层障碍（[GPT 原文三](./CGB_HIERARCHICAL_GENERATIVE_RSI_GPT_ORIGINAL_20261126.md)）：
1. **停留在预测型而非生成型**：仅仅把预测对象从文字换成环境状态 $P(s_{t+1}\mid s_t,a_t)$，换一个常数或组合两套规律便无法直接推导适应；
2. **因果边不等于生成机制，更不等于规律生成规律**：只识别局部因果边，尚未抽象出可跨领域组合的共享算子 $f_j=\mathcal{G}_\psi(z_j)$；
3. **无约束连续参数受 Cramér–Rao 约束，受约束可辨识离散假设可获指数判别**：对模型 $Y_i=\theta+\epsilon_i\ (\epsilon_i\sim\mathcal N(0,\sigma^2))$，若估计无约束实参 $\theta\in\mathbb R$，均方误差率为 $\sigma^2/n$（幂律）；若机制受约束于可区分离散假设 $\theta\in\{-1,+1\}$，符号判别错误率 $P_{\mathrm{error}}(n)=\Phi(-\sqrt n/\sigma)$（同口径 MSE 为 $4P_{\mathrm{error}}(n)$）具有指数衰减主导项。关键在于“结构发现压缩未知空间、连续动力学（如正谱隙下的 $\dot\delta=-PM\delta$）与参数估计精化剩余常数”；
4. **缺少共享谱隙的局部指数叠加仍加回幂律**：大量独立机制只要堆积在低速区且受固定预算 $\lambda_{\min}(F)\le B/N$ 约束，整体求和 $\sum_i w_ie^{-\lambda_i C}$ 依然回到幂律；
5. **拥有一阶行动闭环，缺少二阶学习闭环**：学到的世界模型不反过来改写自身的游走采样、假设提议、记忆压缩、慢可塑性释放与表示坐标。

这五层直接点明梦漓当前的真实处境：身体已经具备潜语言世界模型（LLEWM）、因果关系库与多步推演，却尚未突破幂律，核心断层就在于因果库尚未升格为“规律生成规律”的可增长共享核，且一阶预测推演尚未闭环反哺自身的学习算子。

### 1.2 核心无量纲序参量与成长指标速查

| 量纲类型 | 核心无量纲量 / 指标 | 定义或判据 | 物理与裁决含义 |
|---|---|---|---|
| **宏观闭环相变** | 闭环增益 $\mathcal{G}(x)$ | $\frac{gf(x)}{\alpha[b+gF(x)]}$ | $\mathcal{G}<1$ 减速撞墙，$\mathcal{G}>1$ 自催化加速（$p=1$） |
| **反馈弹性判据** | 占比 $s(y)$、弹性 $\epsilon_\phi(y)$、刚度 $\nu$ | $s\epsilon_\phi > \nu = 1+\frac{1-p}{\alpha}$ | 物理时间曲线翻负加速（$\ddot y<0$）精确充要条件 |
| **传播与存活** | 因果繁殖数 $\mathcal{R}$、串联载荷 $my$ | $\mathbb{E}N_k=N_0\mathcal{R}^k$；存活律 $e^{-my}$ | $\mathcal{R}>1$ 成果扩张；$my\sim O(1)$ 触发串联生存陡升 |
| **缩放与复杂度** | $\alpha,\ a',\ \beta,\ p,\ \zeta,\ r,\ k_{\mathrm{eff}}(n,t)$ | $\beta_c=a'$；$k_{\mathrm{eff}}=\frac{\partial\ln T(n,t)}{\partial\ln n}$ | 区分线性前沿、指数击穿、超指数区间与求解复杂度阶数 |
| **算子与实机状态** | 命中率 $p_n$、谱隙 $\lambda_{\min}$、相干度 $k$ | $\Pr(N_C=0)=e^{-aC}$；$k=\operatorname{clip}(\frac{S-N}{S},0,1)$ | $p_n$ 控制发现停滞尾；$\lambda_{\min}>0$ 消长尾；$k$ 控慢可塑性 |
| **智能三阶测度** | 能力 $x$、速度 $\dot x$、**自催化系数 $\frac{\partial\dot x}{\partial x}$** | $\frac{\partial\dot x}{\partial x}=gf(x)$（解锁区） | 区分“静态百万死知识”与“用已有能力加速下一次学习” |
| **可塑性三方向** | $\partial_t E<0,\ \partial_t C_{\mathrm{learn}}<0,\ \partial_t k_{\mathrm{eff}}<0$ | 落为 $C_\epsilon(t,j)$、$\Delta C_{\mathrm{net}}>0$、等待分位数 | 在真实陌生情境上验证“学得更快、更省且不丢旧能” |

---

## 2. 知识如何改变学习算子（核心数学枢纽）

本节把“知识改变下一次学习”写成统一的算子方程，既容纳 Astra 的全部核心推导，也补入从近期实机诊断提炼的先验饱和与无死锁生长约束。

### 2.1 可演化学习算子与固定预算谱上限

记可复用结构库与生成器为 $\mathcal{K}$，连续参数为 $\vartheta$，学习行动 $u$ 包含注意读取、表达求证、经验重激活与参数更新，则学习动力学本身成为演化系统：

$$
\frac{d\vartheta}{dC}=\mathcal{U}(\vartheta,\mathcal{K},u,b),\qquad \mathcal{K}^+=\mathcal{D}(\mathcal{K},\text{经历与未解残差}),\qquad u\sim\pi_\chi(\cdot\mid H,\mathcal{K}).
$$

在固定目标坐标与局部线性区域内，误差向量遵循 $\dot e = -A(\mathcal{K},\pi_\chi,P)e+d$。若固定单位资源仅能提供有限信息/更新矩阵 $F\succeq 0$ 且 $\operatorname{tr}F\le B$，对 $N$ 个独立等尺度未知方向立即出现谱上限：

$$
\lambda_{\min}(F)\le\frac{\operatorname{tr}F}{N}\le\frac{B}{N},\qquad \lambda_{\min}(P^{1/2}FP^{1/2})\le\frac{p_{\max}B}{N}.
$$

这说明在有限资源预算下，靠“提高单步步长或均匀加宽参数”无法克服大量独立未知方向带来的极慢模态长尾；突破口在于发现共享生成器 $y=G\xi^*+r^*$，将 $N$ 个独立问题收拢到 $d\ll N$ 个共享参数 $\xi\in\mathbb{R}^d$ 与受控实例残差。令 $M=G^\top WG$，则 $\dot{\mathcal{E}}=-\delta^\top MPM\delta\le -2\lambda_{\min}(M^{1/2}PM^{1/2})\mathcal{E}$，多实例证据通过共同的 $G^\top WG$ 汇合，从而打开原本不存在的有效谱隙。

### 2.2 迁移核、主动辨识 VOI 与先验饱和律

一次对情境 $i$ 残差 $e_i=f_i-y_i$ 的局部更新 $\Delta\vartheta=-\eta PJ_i^\top e_i$，在保持二阶项可界定的局部，对任意其他情境 $j$ 产生的即时变化由**迁移核** $\mathsf{T}_{ji}=J_jPJ_i^\top$ 决定：

$$
\Delta f_j=-\eta\,\mathsf{T}_{ji}e_i+O(\eta^2),\qquad \Delta\ell_j=-\eta\,e_j^\top\mathsf{T}_{ji}e_i+O(\eta^2).
$$

有益迁移取决于传播方向 $\mathsf{T}_{ji}e_i$ 是否与目标残差 $e_j$ 同向；全局半正定的核同样允许局部负迁移，不能用嵌入余弦相似度替代实际残差符号校验。

当系统选择能降低目标敏感不确定性的行动 $u$（观察模型 $Y=G_u\Xi+\epsilon$，噪声协方差 $R_u$，未来敏感度矩阵 $M_*=J_*^\top W_*J_*$），信息价值为

$$
\Sigma_u^+=(\Sigma^{-1}+G_u^\top R_u^{-1}G_u)^{-1},\qquad \operatorname{VOI}(u)=\operatorname{tr}\bigl[M_*(\Sigma-\Sigma_u^+)\bigr].
$$

对照 `mengli-v21-live-20261127-r2` 实机运行第 11706–12653 轮的真实账本，这组方程立即解释并给出了**先验饱和推论**：当新语境开出局部 `unknown` 时，若不继承共享生成器的跨情境后验 $\Sigma_{\text{shared}}$ 而退回空先验 $\Sigma_0$ 做留一法评分，高度熟悉、信息熵近零的惯常回复（如 1 字节 `"I"` 或 `"\""` 触发母亲固定回应）会在空口袋里制造出虚高增益（实测 `#12291` `text_gain=-0.0051` 却计出 `metal_g=+0.2207`）；一旦局部基线从共享先验继承 $\Sigma_{\text{shared}}$，彻底熟悉的回应对应的 $\Sigma-\Sigma_u^+\to 0$，边际营养自然归零，真正把行动推向能带来未知区分度 $G_u$ 的主动提问与探索。详见[阶段 I 细分稿](./CGB_STAGE1_USE_LEDGER_AND_PRIOR_SATURATION_20261127.md)。

### 2.3 发现成本、停滞长尾定理与协调输运

已有机制通过提升有效假设提议概率 $p_n=\Pr_{F\sim q_n}(F\in\mathcal{A}_n)$ 来降低单次发现成本 $c_n\approx (c_{\text{提议},n}+c_{\text{检验},n})/p_n+c_{\text{迁移},n}+c_{\text{维护},n}$。但在未饱和速率 $a(1+gN_C)$ 驱动的纯出生过程中，平均发现次数与平均剩余负担遵循两种截然不同的渐近规律：

$$
\mathbb{E}N_C=\frac{e^{agC}-1}{g},\qquad
\mathbb{E}[K_0e^{-\kappa N_C}]=K_0\left[\frac{e^{-agC}}{1-(1-e^{-agC})e^{-\kappa}}\right]^{1/g}\sim K_0(1-e^{-\kappa})^{-1/g}e^{-aC}.
$$

**平均发现次数按 $e^{agC}$ 指数增长时，平均剩余负担仍可能被迟迟未发生首次发现的路径（$\Pr(N_C=0)=e^{-aC}$）拖在单指数速率 $e^{-aC}$ 上。** 因此，二阶闭环不能只靠提议网络偶然加快一次突破，还必须内建停滞识别与搜索策略切换，压低发现等待时间的尾部。

在跨结构重构与容量扩容中，可微坐标变换 $z'=T(z)$ 须满足函数保持 $F'\circ T=T\circ F$、$O'\circ T=O$ 与协变梯度/预条件输运：

$$
E'=J_TE,\qquad g'=J_T^{-\top}g,\qquad P'=J_TPJ_T^\top,
$$

并注意在移动度量 $M(C)$ 下能量变化包含度量漂移项 $\dot{\mathcal{E}}=-\delta^\top MPM\delta+\frac{1}{2}\delta^\top\dot M\delta$（禁止靠压缩潜空间范数制造虚假进步）。分段演变全过程满足统一增长界：

$$
\mathcal{E}(C)\le U(C,0)\mathcal{E}(0)+\int_0^C U(C,s)\zeta(s)\,ds+\sum_{0<C_j\le C}U(C,C_j)\epsilon_j,\quad U(C,s)=e^{-2\int_s^C\lambda(u)\,du}\prod_{s<C_j\le C}r_j.
$$

新增计算支路必须保证接入瞬间函数不变且双侧梯度无死锁：采用 $h'=h+W_{\text{out}}\phi(Vh)$ 时仅将输出投影 $W_{\text{out}}$ 置零、保持内部层 $V$ 非零正交初始化，避免整支路标量门 $\alpha=0$ 与 $W_{\text{out}}=0$ 同时置零造成的相互梯度阻塞。

---

## 3. 梦漓五阶段总路线与五行分工

| 阶段 | 核心使命与主线接点 | 主导数学机制 | 核心代码模块 | Lean 合同 | 出口门禁 |
|---|---|---|---|---|---|
| **阶段 I** | [取用账本、先验饱和与前瞻用途](./CGB_STAGE1_USE_LEDGER_AND_PRIOR_SATURATION_20261127.md) | `use_ledger`、先验饱和、前瞻 $B_j$、防饿死 | `finite_use_value.py`、`event_world_runtime.py`、`gaze_pointer.py` | L8（信用/恢复） | 回放验证 `"I"`/`"\""` 饱和归零且无漏算、无活锁 |
| **阶段 II** | [层级生成程序库与统一因果掩码](./CGB_STAGE2_HIERARCHICAL_GENERATIVE_PROGRAMS_20261127.md) | $y=G\xi^*+r^*$、$\mathsf{T}_{ji}$、$\Delta\operatorname{DL}$、六向条件求解 | `generative_relations.py`、`causal_relation_program.py` | L1、L2、L3 | 模板库在跨人物/主题/反例留出集胜出冻结程序 |
| **阶段 III** | [二阶自催化闭环与停滞长尾控制](./CGB_STAGE3_SECOND_ORDER_AUTOCATALYTIC_LOOP_20261127.md) | VOI 辨识、纯出生停滞切换、$\widehat{\mathcal{T}}_\chi$、JVP 灵敏度 | `gaze_pointer.py`、`question_evidence_chain.py`、`cgb_cpd_optimizer.py` | L4、L5、L7 | 等难度新机制发现等待时间分位数与总成本下降 |
| **阶段 IV** | [表示输运、无死锁发育生长与记忆分层](./CGB_STAGE4_TRANSPORT_REPRESENTATION_AND_GROWTH_20261127.md) | 协变输运、动度量界、无死锁 $W_{\text{out}}=0$ 扩展、锚点重构 | `encoder_subspace_metric.py`、`cgb_cpd_optimizer.py`、`hnet_chunking.py` | L6、L8（扩展/输运） | 接入零偏差 `<1e-6`、首步梯度直通、重构不丢旧能 |
| **阶段 V** | [真实语言长训、科学对照与复杂度验收](./CGB_STAGE5_TRAINING_EVALUATION_AND_COEVOLUTION_20261127.md) | 三边界归因、$C_\epsilon(t,j)$ 生存分析、$\Delta C_{\text{net}}$、$k_{\text{eff}}(n,t)$ | 全系统实机管线、四组对照、V1–V6 评估套件 | L1–L8 跨定理联合检验 | 四主命题至少在跨随机流、全口径净账本上获证实或证伪 |

五行在全闭环中各司其职并接受整圈后果回流：**木**（`gaze_pointer.py`）提出与辨识关键缺失假设；**火**（`hnet_chunking.py` / `alif_executive.py`）执行表达、六向条件推断与暂停续行；**水**（`causal_relation_program.py` / SQLite 归档）保存可修订结构、实例残差与外键历史；**金**（`finite_use_value.py` / `causal_use_value.py`）结算跨期前瞻用途与局部迁移真实效用；**土**（`cgb_cpd_optimizer.py` / `encoder_subspace_metric.py`）承担坐标输运、可塑性预算与无死锁成长。

---

## 4. 现有源码底座、Lean 合同与 L1–L8 依赖总图

**2026-11-28 形式化补全入口：** [生成学习的谱隙、结构识别与资源合同](CGB_GENERATIVE_LEARNING_FORMAL_CONTRACTS_20261128.md)新增三份 `reviews/GenerativeLearning*.lean`，共 50 个已编译并通过逐定理公理依赖审计的定理。覆盖任意维实矩阵预算与有限步收缩、目标支撑谱隙与固定模态统一指数界的充要关系、连续估计的 score 信息下界、实数多候选及连续潜目标的结构识别界、错误合并的向量风险地板和付费资源下的发现复用。接入时分别绑定目标覆盖、原始证据 Gram、完整执行算子、同事件预测密度及真实成本；该指南给出逐项映射与训练验收方式。

| 模块或证明文件 | 当前已具备的实码/证明基础 |
|---|---|
| [event_world_runtime.py](../../scripts/ib_local/event_world_runtime.py) / [gaze_pointer.py](../../scripts/ib_local/gaze_pointer.py) | 异步事件队列、顺序多选注意、`stop_logit` 未读防饿死 cap、行动级延迟信用 |
| [question_evidence_chain.py](../../scripts/ib_local/question_evidence_chain.py) / [identified_event_credit.py](../../scripts/ib_local/identified_event_credit.py) | 关切版本、证据准入契约与真实来源边界绑定 |
| [causal_relation_program.py](../../scripts/ib_local/causal_relation_program.py) / [generative_relations.py](../../scripts/ib_local/generative_relations.py) | 强类型 `Variable`/`Call`/`execute`/`revise`、共享/分裂与两固定 `PROGRAMS` 入口 |
| [finite_use_value.py](../../scripts/ib_local/finite_use_value.py) / [causal_use_value.py](../../scripts/ib_local/causal_use_value.py) | 同一有限修订事务的木预演/金实收/水提交、保留事实 `score_scope` |
| [cgb_cpd_optimizer.py](../../information_boltzmann/cgb_cpd_optimizer.py) / [encoder_subspace_metric.py](../../scripts/ib_local/encoder_subspace_metric.py) | 同权方向相干门控 `ClosedLoopPlasticityAdamW` 与闭式 256×256 子空间信任域投影 |
| 已有 Lean 合同（`reviews/`） | [NativeTargetClosureAndStopping.lean](../../lean/CGBAxioms/reviews/NativeTargetClosureAndStopping.lean)、[NativeEventCreditTransition.lean](../../lean/CGBAxioms/reviews/NativeEventCreditTransition.lean)、[NativeValueLearningContract.lean](../../lean/CGBAxioms/reviews/NativeValueLearningContract.lean)、[CounterfactualActiveInference.lean](../../lean/CGBAxioms/reviews/CounterfactualActiveInference.lean)、[EventDrivenSocialWorldV21.lean](../../lean/CGBAxioms/reviews/EventDrivenSocialWorldV21.lean)、[EncoderSubspaceMetric.lean](../../lean/CGBAxioms/reviews/EncoderSubspaceMetric.lean) |

后续八组形式化目标 L1–L8 的逻辑耦合贯穿五个阶段：L3（目标充分与组合）判定哪些经历可以合并而不丢区别；L1–L2（预算谱上限、共享降维与迁移核）给出合并何时加速学习；L4–L5（主动 VOI、发现成本与纯出生停滞长尾）解释为何已有规律降低后续发现成本；L6（协变输运与非可逆商）保证表示演化保持旧关切连续；L7–L8（策略灵敏度、延迟未来用途、无死锁残差与恢复确定性）把实际后果精确送回结构选择。设计必须显式纳入六个反例护栏：常量退化表示、无谱隙无限独立方向、半正定核下的局部负迁移、短描述却难辨识的规则、$\alpha=0 \land W_{\text{out}}=0$ 梯度死锁、以及非协变对角二阶矩统计。

---

## 5. 四项主命题与关联文献

全部实验最终裁决四个命题（完整训练队列、隔离纪律与 V1–V6 指标口径见[阶段 V 细分稿](./CGB_STAGE5_TRAINING_EVALUATION_AND_COEVOLUTION_20261127.md)）：
1. **结构重塑耦合**：同一更新对未见情境的迁移方向可由共享生成器与迁移核解释，且保住反例差异；
2. **经验降低发现成本**：在同难度、同质量门槛和全口径资源下，新机制的提议、辨识或适应成本随经验下降；
3. **全口径净摊还为正**：后续节约覆盖提议、校验、输运与维护开销；
4. **真实生活功能跃迁**：独立中英语言预测、主动澄清与提问、长期记忆修订及自我/他者预测同步改善。

- **项目基石文档**：[公理 V0](./CGB_AXIOMS_V0_20261022.md)｜[语言生命体模型 V1](./CGB_LANGUAGE_LIFE_MODEL_V1_20261025.md)｜[学习率与缩放审计](./CGB_LEARNING_RATE_SCALING_AUDIT_20261115.md)｜[v21 社会世界设计](./CGB_EVENT_DRIVEN_SOCIAL_WORLD_V21_20261126.md)｜[v21 观察修复记录](./CGB_EVENT_WORLD_V21_OBSERVATION_REPAIR_20261126.md)｜[CPD 优化器指南](./CGB_OPTIMIZER_UPGRADE_GUIDE_20261126.md)｜[已证索引](./CGB_PROVEN_INDEX.md)
- **先行研究文献**：[Explaining Neural Scaling Laws](https://arxiv.org/abs/2102.06701)｜[Scaling Laws for Pre-training Agents and World Models](https://proceedings.mlr.press/v267/pearce25a.html)｜[Learning Independent Causal Mechanisms](https://proceedings.mlr.press/v80/parascandolo18a.html)｜[Causal Meta-Transfer](https://arxiv.org/abs/1901.10912)｜[DreamCoder](https://arxiv.org/abs/2006.08381)
