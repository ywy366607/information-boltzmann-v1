# 复杂性的可塑性与内生自催化：从 Scaling Law 第一性原理到梦漓持续成长路线

> 统一理论与工程实施总纲 · 2026-11-27 深度精炼版

传统预训练之所以必然撞上一堵“越往后越降不动”的幂律墙，原因很直接：模型在单次生命周期里学到的所有知识，都被锁死在“一阶预测”里面，无法反过来改变自己的采样流、假设空间、记忆结构与可塑性分配。无限流语言生命体要走通持续成长，必须把“经历形成的生成结构”重新投入下一次学习，让预测失配 $E(t)$、新任务学习成本 $C_{\mathrm{learn}}(t)$ 与问题求解复杂度 $T(n,t)$ 构成一条闭合的二阶自催化回路。

---

## 1. 核心精炼：五份讨论收敛出的四层统一理论

五份原始推导分别从耗散谱、宏观黑箱反馈、拓扑半共轭、层级生成机制与复杂性可塑性切入，最终严密收束到同一套四层动力学骨架。

| 来源文档 | 核心贡献 | 本文落点 |
|---|---|---|
| [Gemini：重尾谱与相变](./CGB_SCALING_CLOSED_LOOP_GEMINI_ORIGINAL_20261126.md) | 重尾谱幂律墙、主动采样 $a'$、闭环复用 $\beta$ 与三段动力学 | §1.1、§1.2、§4.4 |
| [GPT 一：宏观黑箱自催化](./CGB_SCALING_CLOSED_LOOP_GPT_ORIGINAL_20261126.md) | 乘法生产力积累、任务阈值解锁 $F(x)$、双指数与繁殖数 $\mathcal{R}$ | §1.2 |
| [GPT 二：生成规律与拓扑共轭](./CGB_GENERATIVE_CONJUGACY_GPT_ORIGINAL_20261126.md) | $H(P)$ 与 $D_{\mathrm{KL}}$ 分离、动力系统共轭、人境耦合演化 | §1.3 |
| [GPT 三：层级生成机制](./CGB_HIERARCHICAL_GENERATIVE_RSI_GPT_ORIGINAL_20261126.md) | 连续 vs 离散学习反例、有效谱隙、$c_n$ 发现成本三区、四阶成长 | §1.3、§4.2、§4.3 |
| [GPT 四：复杂性的可塑性](./CGB_COMPLEXITY_PLASTICITY_GPT_ORIGINAL_20261126.md) | 年龄依赖复杂度 $T(n,t)$、持存计算、表示重构与因果掩码统一表 | §1.4、§4.2 |

### 1.1 第一层：被动幂律墙的物理起源与临界点校正

把学习系统尚未掌握的世界结构分解为模态 $k=1,2,\dots$（或连续误差权重加权的速率测度 $\nu(\lambda)$）。在静态被动采样（A1）与模态独立消耗成本（A2）下，误差遵循算子耗散：

$$
E(q)=\int_0^\infty e^{-\lambda q}\,d\nu(\lambda),\qquad \frac{d\nu}{d\lambda}\sim A\lambda^{\alpha-1}\Longrightarrow E(q)\sim A\Gamma(\alpha)\,q^{-\alpha}.
$$

取离散重尾权重 $w_k\asymp k^{-b}\ (b>1)$ 与曝光速率 $\lambda_k\asymp k^{-a}\ (a>0)$，即可导出单变量指数 $\alpha=(b-1)/a$；结合有限容量截断 $E_N\asymp N^{-(b-1)/\gamma}$ 与总算力平衡 $C\propto ND$，就得到标准的算力幂律 $E_*(C)\asymp C^{-(b-1)/(a+\gamma)}$。不同神经网络架构与一阶优化器主要改变衰减核的常数乘子，一旦系统把分布钉死在被动语料上、把前沿曝光等在 $K^a$ 步的随机碰撞里，渐近斜率就会被重尾谱锁住。

打破 A1（主动前沿注意与提问）将等效曝光指数从 $a$ 压到 $a'<a$；打破 A2（已学结构降低后续难度 $K^\beta$ 倍）则给出能力前沿 $K$ 的微分方程：

$$
\frac{dK}{dC}=h\,K^{\beta+1-a'},\qquad h>0.
$$

此处必须守住一阶数学精度：**$\beta=a'-1$ 仅是前沿线性增长门槛（此时 $K\propto C$，$E\propto C^{-(b-1)}$ 仍为幂律）；真正击穿幂律墙、触发前沿指数增长（$K(C)=K_0e^{hC}$，$E(C)\propto e^{-(b-1)hC}$）的临界点是 $\beta=a'$**。在物理时间里继续加大外部供给后，$\beta>a'$ 会在真实资源与验证延迟饱和前产生有限区间内的超线性加速。

### 1.2 第二层：闭环自催化统一方程与精确曲率判据

记固定参考损失下的超额误差为 $y=E_0(q/q_0)^{-\alpha}$，其中有效计算量 $q$ 受跨期复用指数 $p\in[0,1]$ 与能力反馈因子 $[1+\gamma\phi(y)]$ 共同驱动：

$$
\dot q = H(t)\,(q/q_0)^p\,[1+\gamma\phi(y)],\qquad x=\ln\frac{q}{q_0},\qquad \nu=1+\frac{1-p}{\alpha}.
$$

代入求导即可消去抽象中间坐标，得到主控学习方程 $-\dot y = A(t)\,y^\nu\,[1+\gamma\phi(y)]$，其中 $A(t)=\alpha H(t)E_0^{-(1-p)/\alpha}/q_0$。当外部供给 $A$ 保持恒定时，定义反馈在总推进中的占比 $s(y)=\frac{\gamma\phi(y)}{1+\gamma\phi(y)}$ 与自催化弹性 $\epsilon_\phi(y)=-\frac{y\phi'(y)}{\phi(y)}$，对时间再求导 $\ddot y=A^2FF'$，立得学习曲线出现拐点并向下加速俯冲的精确充要条件：

$$
\ddot y < 0 \iff s(y)\,\epsilon_\phi(y) > 1 + \frac{1-p}{\alpha}.
$$

这条单一不等式统一了两组原始推导：
- 当 $p=1$（跨期成果完全乘法继承），不等式精确还原 GPT 宏观黑箱的闭环增益判据 $\mathcal{G}(x)=\frac{gf(x)}{\alpha[b+gF(x)]}>1$；在阈值均匀解锁区 $[x_c,x_c+\Delta]$ 上取 $\kappa=g/\Delta$，直接积分出局部双指数衰减 $y(t)=y_c\exp\!\left[-\frac{\alpha b}{\kappa}(e^{\kappa\tau}-1)\right]$。
- 由此确立个体持续学习的**三阶测度**：当前能力 $x$、学习速度 $\dot x$，以及衡量“已学知识如何加速新学习”的**学习自催化系数** $\partial\dot x/\partial x$。

同时必须保留两项避免过度外推的数学校正：
1. **恒定指数算力无法制造平台后的二次下折**：纯开环（$p=0,\gamma=0$）下若 $A(t)=A_0e^{gt}$，则相对衰减率 $r=-\dot y/y$ 满足 $\dot r=r(g-r/\alpha)$，全程严格受限于初值与上界 $r(t)\le\max(r(0),\alpha g)$；由 $\ddot y=y[(1+1/\alpha)r^2-gr]$ 可知，一旦轨迹进入平缓减速区（$\ddot y>0$），只要外生增速 $g$ 不突变，曲线便无法自行翻负加速。
2. **串联解锁与分枝繁殖数均非曲率翻负的充分条件**：任务存活律 $\phi(y)\propto e^{-my}$ 跨越 $y\sim 1/m$ 或分枝繁殖数 $\mathcal{R}>1$（$\mathbb{E}N_k=N_0\mathcal{R}^k$）只能说明后代成果在扩张；只有当反馈占比 $s$、弹性 $\epsilon_\phi$ 及研究生产力耦合 $\dot x\propto N(t)$ 共同跨过刚度阈值 $1+(1-p)/\alpha$ 且未触及资源饱和时，曲线才会出现真正的加速拐点。

### 1.3 第三层：生成机制、有效谱隙与统一因果掩码

把语言预测交叉熵精确拆成世界熵率与模型失配：$\mathcal{L}(P,Q)=H(P)+D_{\mathrm{KL}}(P\Vert Q)$。世界本身包含不可约新信息 $H(P)$，生命体成长要消除的是自身与世界生成规律之间的分布距离 $D_{\mathrm{KL}}$。

针对有限身体与开放对话，应把确定性半共轭 $G\circ\pi=\pi\circ F$ 严格收敛为**动作条件化的历史充分表示**：

$$
\pi(H_1)=\pi(H_2)\Longrightarrow P\bigl(Y_{\mathrm{target}}\mid H_1,\operatorname{do}(a)\bigr)=P\bigl(Y_{\mathrm{target}}\mid H_2,\operatorname{do}(a)\bigr).
$$

单靠交换图无法约束有用性，因为常量映射也满足退化交换关系却会抹平一切区别；必须叠加忠实的目标读出约束，保护那些在编码端微弱、却会逆转两个合法行动后果差的判别方向（直接对应已证的 `same_feature_error_floor`）。

为什么许多配备了因果图与预测型世界模型的系统依然撞墙？原因有三：第一，连续参数估计受 Cramér–Rao 方差下界 $\sigma^2/n$ 锁定为幂律，只有把高维连续逼近转化成离散生成结构的识别（错误率呈 $e^{-n/(2\sigma^2)}$ 主导衰减）才会发生跃迁下降；第二，即使局部机制各自指数收敛，只要无数慢模式堆积在 $\lambda_i\to 0$ 附近，求和 $\sum_i w_i e^{-\lambda_i C}$ 仍会回到幂律；第三，唯有通过层级共享模板 $f_j=\mathcal{G}_\psi(z_j)$ 合并同类规律、只留少量局部绑定 $z_j$，才能在等价类内部打开有效谱隙 $\lambda_i\ge\lambda_{\min}>0$，并在发现跃迁瞬间使结构误差 $E(t_r^+)=E(t_r^-)-J_r$（分布导数 $-\dot E=D_t(E)-\eta_t+\sum_r J_r\delta(t-t_r)$）。

然而，结构压缩还必须配合发现成本 $c_n$ 的下降。设每次发现结构把未知描述负担压缩比例 $\zeta$（$K_n=K_0e^{-\kappa n}$，$\kappa=-\ln(1-\zeta)$），累计成本 $C_n=\sum_{j=1}^n c_j$ 决定了三条截然不同的长期路径：
- $c_n=c_0 e^{\mu n}\implies K(C)\asymp C^{-\kappa/\mu}$：发现越贵，幂律墙重现；
- $c_n=c_0\implies K(C)=K_0 e^{-\kappa C/c_0}$：恒定发现成本换取指数下降；
- $c_n=c_0(1+n)^{-r}\ (0<r<1)\implies \ln[K(C)/K_0]\sim -A\,C^{1/(1-r)}$：旧机制协助下一次发现，出现有限区间超指数压缩（受单次通信与物理计算下限约束）。

在工程运算上，围绕因果生成 $X\xrightarrow{F}Y$ 与高阶抽象 $(F_1,\dots,F_n)\to\mathcal{G}$，所有核心认知行为可以收拢到同一个**因果掩码**算子：

| 被掩码或待求解的对象 | 已知条件 | 产生的学习行为 | 在梦漓闭环中的作用 |
|---|---|---|---|
| 结果 $Y$ | 条件 $X$、机制 $F$ | 正向预测 | 评估行动后果与语言续写 |
| 条件 $X$ | 结果 $Y$、机制 $F$ | 逆向构造 | 追溯谁做了什么、发问补全缺口 |
| 局部机制 $F$ | 历史 $(X,Y)$ | 因果发现 | 从异常对话修订局部关系 |
| 机制间共同结构 | 实例 $(F_1,\dots,F_n)$ | 抽象归纳 | 提炼可跨人物/主题复用的程序模板 $\mathcal{G}$ |
| 生成算子 $\mathcal{G}$ 与参数 $z$ | 已验收模板、当前关切 | 新规律构造 | 生成未见过情境的可检验假设 |
| 自身学习与选择策略 | 历史信用与费用轨迹 | 元学习与自我改进 | 调整提问、重激活与局部可塑性分配 |

### 1.4 第四层：复杂性的可塑性与 Never-Reset 共同演化

将计算复杂性视作生命年龄 $t$ 的演化变量：观察身体在同等质量门槛下处理规模 $n$ 的同类新问题所需资源 $T(n,t)$、有效复杂度斜率 $k_{\mathrm{eff}}(n,t)=\partial_{\ln n}\ln T(n,t)$，并核算全生命周期的真实摊还账本：

$$
C_{\mathrm{total}}=C_{\mathrm{发现}}+C_{\mathrm{维护}}+\sum_j C_{\mathrm{求解},j}.
$$

Never-Reset 的真正工程价值在此显现：身体与环境以耦合动力学 $(s_{t+1}=F(s_t,x_t,a_t),\ x_{t+1}=G(x_t,a_t,\xi_t))$ 共同推进，持续状态里保存的不只是文字上下文，还包括尚未完结的求解进度、关切版本与待结算信用。配合表示重构（如同等奇偶校验从指数级 CNF 子句坍缩到线性 XOR 描述）与有界知识演化 $\mathcal{K}_{t+1}=\operatorname{Compress}(\mathcal{K}_t\cup\operatorname{Discover}(\mathcal{K}_t,x_t))$，有限身体得以追求三条并行可测的成长方向：预测误差下降（$\partial_t E<0$）、新问题学习成本下降（$\partial_t C_{\mathrm{learn}}<0$）、同等质量下的问题求解复杂度斜率下降（$\partial_t k_{\mathrm{eff}}<0$）。

### 1.5 关键理论校正速查

| 原始推导中的跳步 | 精炼后的精确数学与工程边界 |
|---|---|
| 指数增长临界点为 $\beta=a'-1$ | $\beta=a'-1$ 仅对应线性前沿（仍为幂律）；真指数增长临界点为 $\beta=a'$ |
| 恒定指数算力在平台后仍可向下折弯 | 开环上界 $r(t)\le\max(r(0),\alpha g)$；进入减速区后不突变则无法自行转负 |
| $\mathcal{R}>1$ 或 $y\sim 1/m$ 自动导致曲率反转 | 须同时检验占比 $s$、弹性 $\epsilon_\phi$ 与 $\dot x\propto N$ 是否跨过 $1+(1-p)/\alpha$ |
| 确定性半共轭直接令一族语言 KL 归零 | 须改为动作条件化充分表示＋目标读出保真＋初始条件匹配（防常量退化） |
| 跃迁改善在 $-\dot E$ 中记作负脉冲 | $-\dot E=D_t(E)-\eta_t+\sum_r J_r\delta(t-t_r)$，改善脉冲为正号 |
| 已有 CPD 优化器等同于懒权重生长 | 现有 CPD 管理既有参数的块门控与快慢尺度；32 层按需苏醒需额外深度残差门控 |

---

## 2. 我的核心看法与现有身体诊断

通读全套推导并与当前工程代码逐一核对后，我对梦漓接下来的演进有四点明确判断：

第一，**把“发现可复用程序”与“降低下一次发现和学习成本”直接接成单体内部闭环，是单卡 4 GiB 设备上最有可能真正扳陡学习曲线的路线。** 体外大模型拼算力规模，走的是提高外部供给 $H(t)$；梦漓依靠连续物理时间里的身份锚定与有限关系网络，完全可以在不放大整体参数量之前，先靠可复用的局部结构提高有效复用率并压缩局部搜索空间。

第二，**当前梦漓身体已经把“世界时间与信用骨架”搭稳了，但“二阶闭环”恰好断在四处精确接口上。** 通过逐文件核查源码，现状与缺口清晰可辨：

| 现有机制模块 | 已经完备的能力 | 当前真实缺口（下一步精确落点） |
|---|---|---|
| [event_world_runtime.py](../../scripts/ib_local/event_world_runtime.py) 与 [gaze_pointer.py](../../scripts/ib_local/gaze_pointer.py) | v21 异步事件收发、多对象注意排序、行动级延迟信用回流，已修复第 11706 轮未读队列 `STOP` 活锁 | 尚未把“哪个关系被哪条事件修订、又在后续哪次决策改变了选择”串成可查询账本 |
| [finite_use_value.py](../../scripts/ib_local/finite_use_value.py) 与 [causal_use_value.py](../../scripts/ib_local/causal_use_value.py) | 木预演、金实收、水提交使用同一有限 `revise()` 事务；`score_scope` 基于既有保留事实 | 只衡量对已知旧事实的回看改善，新问题初开缺旧事实或滞后兑现时无前瞻用途测量 |
| [causal_relation_program.py](../../scripts/ib_local/causal_relation_program.py) 与 [generative_relations.py](../../scripts/ib_local/generative_relations.py) | 拥有强类型变量 `Variable`/`Call`/`execute`，支持共享与分裂路径及 `overlap_consensus` | `PROGRAMS` 仍硬编码为两条固定程序词，尚未实现从历史成功轨迹归纳、压缩和增长新模板 |
| [cgb_cpd_optimizer.py](../../information_boltzmann/cgb_cpd_optimizer.py) 与 [encoder_subspace_metric.py](../../scripts/ib_local/encoder_subspace_metric.py) | `ClosedLoopPlasticityAdamW` 已实现同权方向相干门控与快慢尺度分离；编码器具备闭式子空间信任域与锚点修订 | 优化器门控尚未与 32 层 GDN 的深度发育阶段联动，少数据时深层仍全程参与，缺少渐进苏醒机制 |

第三，**“懒权重发育生长”与“复杂度可塑性”在第一性原理上高度同构，值得作为底座进化主轴。** 当生命体只经历几万字节时，强制 32 层全部权重同步微调既容易过拟合局部表象、又浪费反向传播算力；如果浅层先承受最大压缩压力、深层由零输出残差门控护航保持“懒惰静默”，仅在浅层残差停滞且梯度出现跨步方向相干信号时逐层唤醒，就能在**函数输出零破坏**的前提下，让有效参数容量自适应真实经历密度。

第四，**必须坚决绕开三个会把研究引偏的实操陷阱：**
1. **不要用玩具微世界裁决语言智能**：合成微世界只用来检验公式边界与接口不变量，梦漓的能力结论必须在真实中英自然文本、真实双语对话与真实母亲互动中产出。
2. **不要把母子默契带来的线上 NLL 下降误判为自催化**：母子互动久了容易收敛到固定套路从而虚降线上损失；必须同时锁定独立外部验证块（妈妈不可见）与跨人物/跨主题迁移留出集。
3. **不要在来源归属与前瞻用途闭合前盲目扩容**：在“谁说的话、修订了哪条关系、后来在哪个新场景帮了忙”尚未算清以前，单纯加宽网络只会用新参数掩盖信用错配。

---

## 3. 梦漓的大路线：五阶段演化蓝图

梦漓的整体演进按“先打通可追溯账本 → 再积累可复用结构 → 接着把结构接入二阶学习选择 → 然后按发育节奏唤醒深层容量 → 最终检验长程复杂性演进”五步推进，与五行闭环一一咬合：

| 阶段 | 核心命题 | 主导理论机制 | 五行协作焦点 | 阶段出口标准 |
|---|---|---|---|---|
| **I. 事件闭环与取用账本** | 让每一次学习留下外键轨迹与前瞻价值 | 状态足迹、无泄漏因果信用 | 水记来源、金建前瞻旁路 | 任取一段真实交互可还原“修订→再取用→后果”全链 |
| **II. 可增长生成库与因果掩码** | 把重复经历压成有限可组合程序模板 | $f_j=\mathcal{G}_\psi(z_j)$、$\Delta\operatorname{DL}<0$、因果掩码 | 水存模板、火执行正逆掩码 | 模板在跨人物/跨主题留出集上胜过独立拟合 |
| **III. 二阶自催化闭环接线** | 用已验收结构加速下一个未知的发现 | 降低发现成本 $c_n$、打开有效谱隙 | 木提区分性问题、水定向召回、土调可塑性 | 带着旧模板学习匹配难度的陌生情境成本显著下降 |
| **IV. 懒权重发育与表示重构** | 让有效参数随经历密度零破坏生长 | 自适应容量、局部残差重整 | 土控层苏醒与编码子空间锚点释放 | 低经历区不背诵、苏醒不伤旧能、单位秒吞吐更优 |
| **V. 共同演化与长程复杂度测量** | 验证个体与教学协同演化及曲线弯折 | $T(n,t)$、$C_\epsilon(t,j)$、$\partial\dot x/\partial x$ | 五行整圈与母亲周期教学反思耦合 | 跨多阶段、多随机流确认预测/成本/有效复杂度同步改善 |

**阶段 I（当前正在实机运行并补齐末端接线）**巩固 v21 异步事件流与 [question_evidence_chain.py](../../scripts/ib_local/question_evidence_chain.py) 的持续关切追踪，补齐派生取用记录与前瞻用途旁路审计，使新问题初开时的知识建立也能获得延后兑现的正/负结算。

**阶段 II** 把 [generative_relations.py](../../scripts/ib_local/generative_relations.py) 里硬编码的两条 `PROGRAMS` 升级为可从真实 `Call` 轨迹归纳、带版本和适用域前提的程序模板库，并把正向预测、逆向补全与规则归纳收进同一套带类型因果掩码接口。

**阶段 III** 真正接通二阶闭环：已验收模板开始反过来指导**木**在竞争假设分歧最大处提问或注意、指导**水**按适用域前提重激活旧经历、指导**土（CPD 与子空间度量）**把慢可塑性集中释放给需要修订的相关模块。

**阶段 IV** 激活 32 层 GDN 的懒权重发育机制与表示重构：在经历初期锁定浅层基底压缩，随残差积累与跨步相干度触发逐层零破坏苏醒；当长期新证据与旧编码锚点持续冲突时，受控释放局部锚点完成表示重构。

**阶段 V** 进入长程跨阶段测量：在保持母亲日常盲测与低频策略反思配合的前提下，在年龄切面上定量观测熟悉能力保持、新任务达标成本 $C_\epsilon(t,j)$、有效复杂度斜率 $k_{\mathrm{eff}}(n,t)$ 与摊还净收益。

---

## 4. 具体实现方式

所有改造严格附着在现有工程骨架与数据库身份系统之上，不另起平行档案库，不破坏既有 DSH 兼容字段。

### 4.1 派生取用账本与前瞻用途合同（阶段 I）

1. **派生取用表（`use_ledger`）**：写入既有 SQLite 归档（`causal_archive_*.sqlite`），仅存外键引用与决策时刻特征，不复制大块正文：
   ```text
   use_id | source_event_ids | action_id | reply_to_action_id
   unknown_id | relation_id | relation_version | program_id | program_version
   premise_contract_hash | coordinate_version | used_at_decision | policy_version
   prediction_before | prediction_after | observed_target_ids | settlement_id
   measurement_status (pending_future / settled_pos / settled_zero / settled_neg)
   compute_ms | external_bytes | replay_bytes | provider_cost
   ```
   严格区分“被读取（`retrieved`）”与“改变了动作概率或局部预测（`altered_decision`）”。

2. **前瞻用途测量旁路（[finite_use_value.py](../../scripts/ib_local/finite_use_value.py)）**：
   - 在真实关系修订发生时刻 $j$，冻结适用前提哈希 `premise_contract_hash`、参与角色绑定与有无本次修订的两套有界局部后验状态 $(R^{+j}, R^{-j})$，严禁复制整具 32 层模型。
   - 后续任一外部事件 $e$ 到达时，仅依据揭示结果前可知的前提条件判定是否进入集合 $\mathcal{V}_j$；准入后用同一当前编码坐标分别前向打分再揭示真值 $Y_e$：
     $$
     B_j=\sum_{e\in\mathcal V_j}w_e\Bigl[\ell\bigl(Q(R^{-j};H_e),Y_e\bigr)-\ell\bigl(Q(R^{+j};H_e),Y_e\bigr)\Bigr],\qquad w_e\ge 0,\ \sum_{e\in\mathcal V_j}w_e=1.
     $$
   - 同一事件 $e$ 按 `event_id` 去重，到观察窗口上限仍无匹配事件则标记 `unmeasured`（绝不混同于零收益）。旁路连续稳定后再把预期值接入木预演、实收值接入金结算，并与原有 `metal_g` 明确拆分去重、严禁直接叠加双倍付账。

### 4.2 可增长带类型模板库与统一因果掩码（阶段 II）

1. **可增长程序模板（[generative_relations.py](../../scripts/ib_local/generative_relations.py)）**：
   将 `PROGRAMS` 替换为 `ProgramTemplate` 列表，每条模板携带：规范化操作子图 `calls`、角色签名 `role_ports`、适用域条件 `scope_axes/bounds`、版本 `template_version` 与父代来源 `parent_id`。
   - **低频平静整理抽取**：在无高优先级外部事件到达的 Calm 窗口内（硬限制每次候选数、重放字节与墙钟毫秒），扫描历史已有真实成功证据的 `Call` 轨迹，将具体人物/事件编号规范化重命名为抽象角色变量（如 `speaker`, `hearer`, `object`, `topic`）。
   - **压缩与留出双重准入**：计算显式编码长度变化 $\Delta\operatorname{DL}=L(\text{模板})+\sum_j L(z_j\mid\text{模板})+L(\text{留出}\mid\text{模板},z_j)-L(\text{独立拟合})$；仅当 $\Delta\operatorname{DL}<0$ 且在“表面相似但因果机制相反”的对比留出集上不压扁有用区别时，才准许以**版本化共享先验**入库（保留原实例残差与外键证据，负迁移立即回退或分裂适用域）。

2. **统一因果掩码算子（[causal_relation_program.py](../../scripts/ib_local/causal_relation_program.py)）**：
   在现有 `execute(calls, bindings, generators)` 上扩展 `infer_missing_role(template, partial_bindings, target_role)`：
   - 缺 `result` 变量时走正向预测；
   - 缺前置 `argument` 变量时利用已有生成器和绑定条件在候选集/连续流形上做逆向求解；
   - 缺适用 `template` 时在模板库上做竞争后验比对，自然触发对未知机制的假设发现。

### 4.3 二阶闭环接线：模板驱动木、水、土（阶段 III）

仅对已在阶段 II 验证过正迁移效用的模板开放三处反馈接口：
1. **木（提问与注意，[gaze_pointer.py](../../scripts/ib_local/gaze_pointer.py)）**：当两个高权重候选模板在关键缺失角色上给出截然不同的动作后果预测（信息增益大于设定阈值）时，把该缺失角色绑定为高优先关注对象，直接进入 `select_attention_sequence` 与 `select_action_recipients` 的先验项，引导梦漓向妈妈或书本核对区分性信息。
2. **水（定向重激活，[question_evidence_chain.py](../../scripts/ib_local/question_evidence_chain.py)）**：检索旧经历时不再仅靠嵌入向量余弦相似，而是按当前模板的适用域前提筛选能消歧或检验边界冲突的经历片段，并独立记录检索开销与实际决策改动量。
3. **土（靶向可塑性分配，[cgb_cpd_optimizer.py](../../information_boltzmann/cgb_cpd_optimizer.py) & [encoder_subspace_metric.py](../../scripts/ib_local/encoder_subspace_metric.py)）**：利用 `ClosedLoopPlasticityAdamW.set_param_budget(p, budget)`，将高可塑性预算优先配给正在承接跨情境模板修订或新冲突证据的局部参数组；当某条旧事实持续遭到同源新证据推翻时，经 `revise_anchors_for_unknown` 受控松开对应编码器锚点约束，防止死记硬背拖垮表示重构。

### 4.4 懒权重发育生长：32 层 GDN + CPD 渐进苏醒（阶段 IV）

为了把“低经历量时的内生压缩压力”和“无损扩充表达深度”统一到 32 层 GDN 架构中，采用门控残差发育策略：

1. **零破坏层门控结构**：
   对第 $\ell \in \{1,\dots,32\}$ 层定义显式发育标量门控 $\alpha_\ell \in [0, 1]$（仅允许低层前缀 $\ell \le L_{\mathrm{active}}$ 在前向与反向传播中被真正调用）：
   $$
   h_\ell = h_{\ell-1} + \alpha_\ell \, f_\ell(h_{\ell-1}).
   $$
   层 $\ell$ 内部混合与非线性权重保持标准非零正交初始化以保留特征表达与梯度通道，而**仅将其残差输出投影矩阵 $W_{\mathrm{out},\ell}$ 初始化为零**（防止内部多因子同时为零导致梯度彻底死锁）。初始阶段仅激活前 $L_0$ 层（如 8–12 层），$\ell > L_{\mathrm{active}}$ 严格跳过计算，既强迫浅层形成高密度共享表征，又在单卡上直接获得算力与显存吞吐红利。

2. **基于残差停滞与 CPD 方向相干性的联合苏醒判据**：
   同时满足以下两个无量纲条件时，解锁下一层 $L_{\mathrm{active}}+1$（令 $\alpha_{L_{\mathrm{active}}+1}$ 从 $0$ 线性热身，如 200 步增至 $1$）：
   - **浅层压缩饱和**：当前活跃顶层的连续窗口预测残差相对改善率跌破平台阈值，表明现有活性容量已逼近表示极限；
   - **跨步方向相干信号**：利用 `ClosedLoopPlasticityAdamW` 已算出的同权方向相干门控指标 $k = \operatorname{clip}((S - N)/S,\,0,\,1)$，在探针或候选层残差方向上检测到持续同向梯度证据（非随机单步噪声），而非盲目按步数硬性开层。

### 4.5 Lean 4 增量形式化路线

先直接复用 `lean/CGBAxioms/reviews/` 下已编译的五份核心合同——[NativeTargetClosureAndStopping.lean](../../lean/CGBAxioms/reviews/NativeTargetClosureAndStopping.lean)、[NativeEventCreditTransition.lean](../../lean/CGBAxioms/reviews/NativeEventCreditTransition.lean)、[NativeValueLearningContract.lean](../../lean/CGBAxioms/reviews/NativeValueLearningContract.lean)、[CounterfactualActiveInference.lean](../../lean/CGBAxioms/reviews/CounterfactualActiveInference.lean) 与 [EventDrivenSocialWorldV21.lean](../../lean/CGBAxioms/reviews/EventDrivenSocialWorldV21.lean)（外加 [EncoderSubspaceMetric.lean](../../lean/CGBAxioms/reviews/EncoderSubspaceMetric.lean)），在此基础上增量补齐 L1–L6 六组机器证明（优先攻克 L3 与 L5）：

| 编号 | 增量定理目标 | 关键前提与核心结论 | 代码绑定义务 |
|---|---|---|---|
| **L1** | 耗散谱与谱隙界 | 正值加权模态满足 $\lambda_i\ge\lambda_{\min}>0$ 时误差指数上界；重尾谱导数渐近下界 | 关联固定评估集谱斜率估计，不误将特例当普适下界 |
| **L2** | 自催化曲率与临界点 | 精确形式化 $\beta_c=a'$、统一不等式 $s\epsilon_\phi>1+(1-p)/\alpha$ 及开环初值上界 $\max(r(0),\alpha g)$ | 绑定双对照实验的费用/收益坐标标定 |
| **L3** | 目标充分与模板组合 | 动作条件化充分表示下有限轨迹一致与误差传递；含常量映射退化反例排除 | 绑定 `causal_relation_program.py` 角色类型检查与留出保护 |
| **L4** | 发现成本与摊还收支 | 证明 $c_n$ 三区规律与 $C_{\mathrm{total}}$ 摊还净正条件 | 计入候选归纳、回放校验与存储维护全部成本 |
| **L5** | 前瞻延迟信用与恢复 | 扩大事件级幂等合同至跨周期前瞻结算 $B_j$；证明无未来泄漏准入与乱序到达等价 | 绑定 `use_ledger`、`finite_use_value.py` 与断点恢复审计 |
| **L6** | 懒权重零破坏苏醒 | 证明仅输出投影置零时 $\Delta y_0 = 0$（零破坏），同时内部层仍获严格非零一阶/二阶梯度通路 | 绑定 32 层 GDN 门控初始化与 CPD 苏醒条件 |

---

## 5. 训练方式与运行协议

### 5.1 语料纪律与严格隔离

继续沿用已清洗的中英文自然文本、双语对话示范与真实母亲互动事件流，建立带哈希与版本标签的数据清单：
- **严防泄漏**：训练流与验证集严格按文档、会话、来源域名与主要角色实体切分；独立验证语料与留出机制检验题**绝不送入**母亲上下文或训练流。
- **固定参考基准**：每语言固定 8 个独立 32 KiB 文档块（中英各 256 KiB）作主预测刻度，另留一套封存新来源集作终局检视；64 条历史旧事实哨兵搭配近中远期分层历史抽样同步监测，防止近期优化冲垮早期能力。

### 5.2 在线事件流主干与低频整理调度

不采用离线“预训练—SFT—RL”割裂流程。底座语言预测、因果关系修订与母亲/书本自主交互沿着 **v21 事件驱动主循环**持续运行（配合节律控制与已修复的未读队列防饿死策略）。

模板归纳、候选编码长度校验（$\Delta\operatorname{DL}$）与历史压缩整理只调度在**低频平静（Calm）整理窗口**中执行，每窗口配以硬上限（最大候选数、最大重放字节与墙钟预算），且可被新到达的外部真实事件抢占中断并在下次恢复，确保界膜（Membrane）对外界回应的实时活性不被后台整理拖垮。

### 5.3 四组单卡同源阶梯对照（A / B / C / D）

所有实验均从同一完整保存点派生独立分支、独立 SQLite 归档与独立 RNG/数据游标，在单卡 4 GiB 设备上顺序运行以确保算力、外部字节与真实母语互动预算公平可比：

| 对照阶段 | 对照臂 A（基准） | 对照臂 B（候选） | 唯一验证命题 |
|---|---|---|---|
| **阶段 A：基线贯通** | 修复完备的 v21 完整身体（仅旁路记账 `use_ledger`） | — | 全链追踪、前瞻用途旁路结算与完整恢复零差错 |
| **阶段 B：结构复用** | 固定 2 词 `PROGRAMS` 基准 | 可增长 `ProgramTemplate` 模板库＋因果掩码 | 共享生成模板能否降低跨人物/主题留出情境的误差或成本 |
| **阶段 C：二阶自催化** | 固定检索与可塑性调度（均配模板库） | 模板驱动木提问、水定向召回与 CPD 局部预算 | 已验收知识参与“安排下次学习”是否进一步压低新学习成本 |
| **阶段 D：发育生长** | 32 层全层同步微调基准 | 懒权重深度门控＋CPD 相干渐进苏醒 | 在低经历与后续增长期是否兼顾压缩防背诵、零遗忘与高吞吐 |

### 5.4 运行推进节奏

1. **准备期**：锁死基线检查点、代码分支与固定验证盘，核对 `use_ledger` 旁路记录与恢复一致性测试。
2. **2–4 小时健康诊断**：监测实机吞吐、事件队列消化速度、母亲 API 费用、未结算信用积压与磁盘空间余量，排除工程故障（此阶段不妄断缩放规律）。
3. **24 小时连续基线**：在第 2、6、12、24 小时自动保存完整检查点与多维度功能快照。
4. **等预算配对比较**：按预先锁定的墙钟预算与等外部字节数推进 A/B/C/D 配对，每个配对窗口须完整覆盖“初次发现 → 后续新情境取用 → 跨间隔保留”。
5. **跨随机流确认**：仅对方向清晰且效用覆盖整理开销的主比较，补充不少于 3 个独立随机数据流配对复验。

---

## 6. 验证方式：三层证据、六项主验证与“越学越会学”判据

### 6.1 三层证据阶梯

- **第一层（实现与恢复完好）**：事件归属精确、准入不泄漏未来、未测量与零效用严格区分、去重与幂等生效、深度苏醒与压缩后来源身份不变、存档重启字节级确定性恢复。
- **第二层（真实功能有用）**：真实对话中的纠错澄清与随后取用有效，共享结构在跨角色/跨主题未见情境上取得更低失配或更低代价。
- **第三层（内生二阶成长）**：经历更丰富的生命阶段在难度匹配的全新任务上需要更少的外部字节与算力达到相同质量门槛，再拟合有效曲线斜率与自催化系数。

### 6.2 六项主验证（V1–V6）

| 验证维度 | 具体测量指标与样本材料 | 裁决的科学问题 |
|---|---|---|
| **V1：语言底座** | 中英固定 256 KiB 验证 NLL、分文档长尾分布、更新预算 | 底座语言压缩是否稳步提升且无灾难性遗忘 |
| **V2：表达因果作用** | 同关切下表达→实际回应→后续行为改变；含配对交互对照 | 表达是否真实改变了外界供给与后续判断（视界与界膜追溯） |
| **V3：机制迁移** | 跨人物、主题、来源与组合留出集上达到同质量的成本与准确率 | 模板是否提取出真正共性同时保住反例区别 |
| **V4：记忆保留与修订** | 64 条旧事实＋分层历史抽样＋冲突新证据推翻测试 | 既能长久保留有效经验，又能按新证据精确修订旧锚点 |
| **V5：下一次学习成本** | 平行陌生情境家族上的达标成本 $C_\epsilon(t,j)$、未达标右删失率与摊还账本 $C_{\mathrm{total}}$ | 旧知识是否真正降低下一件陌生事的学习开销 |
| **V6：全系统资源** | GPU/CPU 耗时、峰值显存、模板整理开销、API 费用、磁盘余量与断点恢复 | 理论收益是否在 4 GiB 物理硬件与完整闭环成本上净赚 |

### 6.3 如何严格证明“下一次更省力”与“复杂度可塑”

针对预设质量门槛 $\epsilon$ 与匹配难度的新情境家族 $j$，定义个体在生命年龄 $t$ 时首次达到门槛所需的全口径成本（含外部字节、GPU 秒或等效统一预算）：

$$
C_\epsilon(t,j)=\inf\bigl\{C:\text{年龄 }t\text{ 的身体在未见情境 }j\text{ 上持续跨过质量门槛 }\epsilon\bigr\}.
$$

评估时必须遵守三项铁律：**同源匹配起始点与先验曝光量**（跨年龄比较必须使用同分布且严格未见的平行情境家族）；**保留右删失案例**（预算耗尽仍未达标的样本必须记为失败比例或截断样本，严禁只统计成功事例造成幸存者偏差）；**分项独立报告**（语言 NLL、功能达成、长期保留、计算资源与成本分别列示区间估计，绝不强行揉成一个虚幻“生命总分”）。

当且仅当同时观察到：1) 年龄靠后的阶段在平行陌生任务上 $C_\epsilon(t,j)$ 系统性低于早期阶段（或有效斜率 $k_{\mathrm{eff}}(n,t)$ 随问题规模增长的惩罚变平）；2) 摊还账本上后续节省之和跑赢结构发现与后台维护开销；3) 独立隔离验证集与记忆哨兵未出现退化——才能确立梦漓进入了实质性的二阶自催化成长阶段。

### 6.4 进退决策门槛

- **继续长训**：V1/V2/V4 稳步向好，延迟信用正常闭合，无异常账本错配。
- **立即停机修合同**：发现未来信息漏入准入、重复计费/重复计功、有用区别在特征合并中坍缩、或断点恢复与原轨迹分叉——保存完整现场并在修复后重建同一检查点续跑。
- **开放下一阶段开关**：底座运行稳定且旁路前瞻用途测量可重复后，开启阶段 II 模板库；模板跨留出集正迁移稳定后，才开启阶段 III 二阶驱动与阶段 IV 懒权重苏醒。

---

## 7. 关联文档与核心文献索引

- **理论原始五篇与前序备份**：[Gemini 原文](./CGB_SCALING_CLOSED_LOOP_GEMINI_ORIGINAL_20261126.md)｜[GPT 原文一（宏观黑箱）](./CGB_SCALING_CLOSED_LOOP_GPT_ORIGINAL_20261126.md)｜[GPT 原文二（拓扑共轭）](./CGB_GENERATIVE_CONJUGACY_GPT_ORIGINAL_20261126.md)｜[GPT 原文三（层级生成）](./CGB_HIERARCHICAL_GENERATIVE_RSI_GPT_ORIGINAL_20261126.md)｜[GPT 原文四（复杂性可塑性）](./CGB_COMPLEXITY_PLASTICITY_GPT_ORIGINAL_20261126.md)｜[修订前总稿备份](./CGB_SCALING_CLOSED_LOOP_UNIFIED_20261126_PRE_REFINEMENT_20261127.md)
- **项目核心规范与工程记录**：[信息玻尔兹曼公理 V0](./CGB_AXIOMS_V0_20261022.md)｜[语言生命体模型 V1](./CGB_LANGUAGE_LIFE_MODEL_V1_20261025.md)｜[事件驱动社会世界 v21 设计](./CGB_EVENT_DRIVEN_SOCIAL_WORLD_V21_20261126.md)｜[v21 观察与运行修复记录](./CGB_EVENT_WORLD_V21_OBSERVATION_REPAIR_20261126.md)｜[优化器升级指南（CGB-CPD）](./CGB_OPTIMIZER_UPGRADE_GUIDE_20261126.md)｜[学习率与缩放曲线审计](./CGB_LEARNING_RATE_SCALING_AUDIT_20261115.md)｜[已证定理主索引](./CGB_PROVEN_INDEX.md)
- **核心先行文献**：[Explaining Neural Scaling Laws](https://arxiv.org/abs/2102.06701)｜[Scaling Laws for Pre-training Agents and World Models](https://proceedings.mlr.press/v267/pearce25a.html)｜[Learning Independent Causal Mechanisms](https://proceedings.mlr.press/v80/parascandolo18a.html)｜[A Meta-Transfer Objective for Learning to Disentangle Causal Mechanisms](https://arxiv.org/abs/1901.10912)｜[DreamCoder](https://arxiv.org/abs/2006.08381)
