# Lifecore 统一理论总纲：单原语生成动力学与最小结构边界

> **定位**：本文不是 `V0–V21.35`、`GOB-1–15` 与 `V-GOB` 的成果汇编，而是在正式建造 Lifecore 前对全部历史原型实施**最小公理约化（逆向组装）**的数学定本。若某一旧假设能从更少原语严格导出，即降格为定理或推论；凡删除即击穿历史反例者，则作为不可约边界明文保留。

---

## 一、最小共同质料与结构边界（唯一底座）

### 1.1 共同载体：受限可执行递归域 $D_{\mathrm{exec}} \hookrightarrow D$
沿 `V0–V13`（`V1C` / `V5` / `V6` / `V9Boundary`）与 `V_GOB`（`ResidualRoute` / `ConditionDiscovery`），携带状态、历史证据、条件程序与生成关系本身统一落入如下递归域的有限可执行嵌入：
$$D_{\mathrm{exec}} \hookrightarrow D \simeq B + (D \times D) + (S\,D)^D$$
- **$B$**：原始有界值域与物理存量/字节前缀；
- **$D \times D$**：非因子化配对状态与（组织、证据）复合体；
- **$(S\,D)^D$**：接受处境/证据并返回偏质量与后继结果的生成关系及可脱离原求解器独立执行的条件程序（`CompiledContinuation`）。
- **严格区分**：无限数学域 $D$ 保证自指与高阶生成关系合法存在；现实身体运行在有界资源、有穷表达与可计费执行的子代数 $D_{\mathrm{exec}}$ 中（见 `LifecoreUnifiedReduction.v0_v13_vgob_cross_line_compiled_bridge`）。

### 1.2 唯一动力学原语：带类型、身份、公开条件与资源标记的生成关系 $\mathsf G$
在主体状态/认识 $x \in X$、公开可及动作 $a \in A$ 下，唯一基础关系定义为一个非负实值偏转移核：
$$\mathsf G_a(x; de, dy) \ge 0$$
其中：
- $e \in E$ 为合法界膜端口返回的**外部可观测回执（含事件身份与因果版本票据）**；
- $y \in Y$ 为伴随真实状态、存量与可复用组织的后继结果；
- $\mathsf G_a(x; de, dy)$ 在离散载体上为带标记原子权重的非归一化关系族（Lean `GenRel X E Y := X → E → Y → ℝ`；Python `DiscreteGenKernel`），在连续 GDN 主干上投影为带版本参数的仿射宏算子 `AffineMacroKernel` $(A, B, U_\beta, V_\alpha, W_\beta, \lambda_\alpha)$。

### 1.3 六项不可约结构边界（经逆向消去检验保留）
任何物理身体不能只凭抽象方程 $\mathsf G_a$ 空转；[独立性与反例审计](file:///d:/information-boltzmann-v1/docs/information_boltzmann/lifecore_reduction/INDEPENDENCE_AND_COUNTEREXAMPLES.md)证实以下六项必须作为外接边界或类型约束保留，删去任何一项均会导致对应历史反例复活：
1. **`L1.1` 未归一化偏质量**：允许 $\sum_{e,y} \mathsf G_a(x; e, y) \neq 1$，拒绝掩盖未观测、空支与失效的分母强行归一化；
2. **`L1.2` 公开可及投影 $\mathcal I$ 与非前瞻约束**：同纤维兼容世界集合 $U \subseteq H$ 必须共享单一公开行动 $a$（$\exists a\,\forall h\in U$，而非 $\forall h\,\exists a$）；
3. **`L1.3` 非因子化联合耦合与多元反例超图**：保留联合输入—输出支撑与多元互斥细胞，禁止用边缘乘积或单坐标微扰替代；
4. **`L1.4` 因果身份、发起冻结账本 $\Pi$ 与首读切口**：所有外部接触携带单调发起版本、`theta_at_issue`、不可重复累加的 `provenance` 对称差及首次生效读出边界；
5. **`L1.5a` 状态耦合存量 $(B, r)$ 与 `Phase(guard, debit)` + `cap`**：行动前提检查当前余额/存量 `guard`，成功后再扣 `debit`，并受发放上限 `cap` 与竞争分支约束；
6. **`L1.5b` 外部规范性存续—安全关系 $\mathcal R(B, W)$**：独立于物理转移给出保护目标、安全底线与反复恢复职责。

---

## 二、从同一 $\mathsf G_a$ 严格导出的四大基本运算家族

本节证明：我们此前在不同阶段分别命名的“预测、回拉、学习、信用、推理、组合、求证、抽象”，全部只是**对同一个生成关系 $\mathsf G$ 施以四种正交读法/变换**的结果。

### 2.1 正向生成与序列复合（Forward Transport & Sequential Composition）
给定初始质量分布/状态测度 $\mu$，执行公开动作 $a$ 并按回执 $e$ 条件接续 $\mathsf B_{e}$：
$$\mu' = \mu \mathsf G_a, \qquad (\mathsf G_a \triangleright \mathsf B)(x; (e_1, e_2), z) = \sum_{y} \mathsf G_a(x; e_1, y)\,\mathsf B_{e_1}(y; e_2, z)$$
- **形式证明**：`LifecoreUnifiedReduction.forward_comp`（$\mu(\mathsf G_a \triangleright \mathsf B) = (\mu \mathsf G_a)\mathsf B$）与 `comp_assoc`（三维张量复合满足严格结合律），确保任意长步长执行（或“凝结”为单一宏步后执行）语义完全等价。

### 2.2 反向回拉：严格区分为四类不可互换的反演模态（`P1`–`P4`）
工程上最大的概念混乱来源于把四种“从未来倒推现在”统称为“反求/推理”。由 $\mathsf G_a$ 的支撑与量词结构，它们被严格分化为：

| 模态 | 数学定义 | 语义含义 | Lean 证明与不可混用性质 |
|---|---|---|---|
| **(P1) 线性期望回拉 $\mathsf G_a^*$** | $(\mathsf G_a^* f)(x) = \sum_{e,y} \mathsf G_a(x; e, y)\,f(e, y)$ | 线性期待价值或软损益的精确伴随输运。 | `forward_pullExpect_adjoint`：$\langle \mu\mathsf G_a, f\rangle = \langle \mu, \mathsf G_a^* f\rangle$；`pullExpect_comp` 实现多步倒算。 |
| **(P2) 全称责任回拉 $\mathsf G_a^\forall(Q)$** | $\exists a\;\text{sup}(x,a)\neq\varnothing \land \forall(e,y),\ \mathsf G_a(x;e,y)>0 \implies y \in Q$ | **保证安全**：存在某个动作使**全部**物理可能后继无一越界（即 `CPre(Q)`）。 | `pullAll_eq_compl_blocked`（等于反例堵死集的补）；`stock_pullAll_iff_covers_pull`（与 `Stock.pull` 等价）；`arbitrarily_small_hazard_breaks_pullAll`（P1 小期望险象照样击穿 P2）。 |
| **(P3) 存在可达回拉 $\mathsf G_a^\exists(Q)$** | $\exists a,e,y,\ \mathsf G_a(x;e,y)>0 \land y \in Q$ | **存在希望**：至少有一条轨迹能摸到目标。 | `pullAll_subset_pullSome` 与 `pullSome_not_implies_pullAll`（可达不代表保证合法）。 |
| **(P4) 公开策略 Galois 对偶** | $A \subseteq B^\downarrow \iff B \subseteq A^\uparrow,\quad \mathrm{Common}(U) \iff U^\uparrow \neq \varnothing$ | **受公开信息约束的同纤维共同策略可行性**。 | `galois_continuation`、`common_iff_upCont_nonempty`、`pointwise_feasible_not_implies_public_common`（点态 $\forall h\,\exists a$ 绝不蕴涵公开策略 $\exists a\,\forall h$）。 |

### 2.3 变化、切线与因果编辑切口（Exact Bilinear Variation & Causal Cuts）
当主体状态变化 $\Delta \mu$ 与生成规则变化 $\Delta \mathsf G$ 同时发生时，**精确有限变分律**无任何二阶截断误差地展开为双线性恒等式：
$$\Delta(\mu \mathsf G) = \Delta\mu\,\mathsf G + \mu\,\Delta\mathsf G + \Delta\mu\,\Delta\mathsf G$$
从这一条精确恒等式，按不同载体与参数光滑度分出三项推论：
1. **连续可微流形与高阶余项**：在 GDN 仿射宏算子 $S \mapsto SA+B$ 上，一阶切向 Jet $J' = JA + S\,dA + dB$ 与二阶交叉余项之和严格等于有限扰动真值（Lean `affine_jet_with_exact_remainder`；Python `AffineMacroKernel.exact_finite_delta`）；
2. **非交换矩阵下的标量导数闭合**：虽然两步宏矩阵 $A_1 A_2 \neq A_2 A_1$ 严格不交换，但当每步导数呈现比例形式 $dA_i = \lambda_i A_i$ 时，复合宏导数无需存储或传递稠密张量 $dA$，只需直接标量相加 $\lambda_{12} = \lambda_1 + \lambda_2$ 即可精确还原（Lean `scalar_derivative_closure_noncomm`；Oracle 1 与稠密对照误差仅 `3.47e-17`）；
3. **离散编辑与首次写读生效切口**：在 `CausalTicketJournal`（`L1.4`）约束下，一次合法参数更新 $\Delta\theta$ 在真正参与状态写入并被下游合法读出之前，对未改写路径上紧接预测的影响严格为零（Lean `edit_cut_zero_before_first_write`；Oracle 1 实证 `136` 对紧接预测最大改变严格 `0.0`，真实生效后首次读出才释放 `+0.52636 nats`）。

### 2.4 高阶条件编译与抽象—求证对偶（Same Refutation Domain Duality）
将 $\mathsf G_a$ 内部与竞争动作之间的“被超越/失效反例集合”提取为同一反例域：
$$\mathrm{losing}(q, a) := \{h \mid \exists a' \neq a,\ a'\text{ 在公开处境 }(q,h)\text{ 严格击败或阻断 }a\}$$
Lean 定理 `abstraction_and_inquiry_from_one_refutation_domain` 严格证明：看似截然相反的两种智能活动——**向内抽象压缩**与**向外主动求证**——竟是同一个 `losing(q, a)` 集合的正反两面操作：
- **抽象与守卫放宽（Internal Abstraction / Condition Broadening）**：对历史执行提取的窄守卫 $U$，寻找包含于 $\mathrm{losing}(q, a)^c$ 的更大超矩形条件与最小横断集 $S^*$（删除那些对任何反例均无关的偶然线索）；只要不触碰 $\mathrm{losing}(q, a)$，规则在一切未见同类组合上保持严格一致（Oracle 3 将脱壳全流完成数从 `113/360` 推进到 `153/360`，`wide_wrong = 0`）；
- **主动求证与区分试探（External Active Inquiry）**：当当前公共纤维 $U$ 与所有候选动作的 $\mathrm{losing}(q, a)$ 皆相交（$U^\uparrow = \varnothing$，无单一共同安全策略）时，身体必须选择能够分裂 $U$、消去最多最坏竞争反例的外部提问动作（`probe`，如 Oracle 3 中的 1 单位成本分叉试探净省 `-2` 总代价）。

---

## 三、十三项历史现象的严格约化对照表（对应任务 §4）

下表兑现任务核心目标：证明记忆、学习、推理、预测、主动性等 13 项现象并非 13 个并列器官，而是**基础核 $\mathsf G_a$ 在 `L1.1–L1.5b` 不同截面上的必然投影**。

| 待约化现象 | 在共同质料中的精确导出形式 | 主要历史起源 | 推导前提 / 依赖边界 | 形式证明 / 实证见证 | 仍未消去的独立假设 |
|---|---|---|---|---|---|
| **1. 记忆** | 在满足当前核责任 $\mathcal R$ 下，使**不同后续之间仍需区分的等价类最小商** $q_t(B)$（与待用历史读出指针）。 | `V21.9`、`EditableObservation`、`GOB-12/13` | `P4`、`L1.2`（公开可及）、`L1.4`（真伪归属） | `galois_continuation`、`gob13_hidden_states 384 → quotient 368` | 若世界突变为新规律，商等价类需重新打开（`reopen` 需外部失配信号触发）。 |
| **2. 学习** | 基于独立真实外部回执对 $\mathsf G_a$ 与内部相容假设划分实施**带版本守卫的变分修订** $\Delta(\mu \mathsf G)$，仅吸收首读实效。 | `V1D`、`V20.1–2`、`V21.30–35`、`V_GOB_EDIT_CUT` | `op_var`、`L1.3`、`L1.4`（`stale` 拒写+去重） | `delta_forward_exact`、`edit_cut_zero_before_first_write`、Oracle 1 | 长周期延迟信用在有限显存下的无偏低成本在线估计器（第 4 节开放假设）。 |
| **3. 推理** | 沿复合关系 $\mathsf G_a \triangleright \mathsf B$ 在全称责任回拉 $\mathsf G^\forall$、存在可达 $\mathsf G^\exists$ 与已编译程序树 `CompiledContinuation` 之间做路径搜索与组合。 | `V2`、`GOB-2/9/13`、`GeneratedContinuation` | `forward_comp`、`P2/P3/P4`、`L1.5a`（余额检查） | `pullExpect_comp`、`stock_pullAll_iff_covers_pull`、Oracle 2 `2424` 个程序误差 `9.77e-15` | 尚无通用连续隐空间下的“自动零代价组合算子”，离散编译覆盖晚期仍有限。 |
| **4. 预测** | $\mu' = \mu \mathsf G_a$ 正向推演与期望价值伴随 $\mathsf G_a^* f$ 映射（包括在稳态版本冻结窗口给出 logits）。 | `Core`、`V4`、`V20.5`、`V21.29` | `forward_comp`、`P1`、`L1.1`（保留缺失质量） | `forward_pullExpect_adjoint`、Oracle 1 预测误差 `3.33e-16` | 多时间尺度 JEPA 潜预测与语言头/字节头的连续共同损失配比（待实证校准）。 |
| **5. 主动性** | 在公共纤维 $U^\uparrow = \varnothing$ 时反求**能消除最多联合反对的外部动作**，或跨拍预付资源使未来落入恢复核。 | `V20.10`、`ActionDomains`、`ConditionDiscovery` | `P4`、`RefutationDomain`、`L1.2`、`L1.5a` | `abstraction_and_inquiry_from_one_refutation_domain`、Oracle 3 `net_cost=-2` | 无“永远该不该开口”的独立内驱力，主动性与沉默在同一 $\mathsf G_a$ 净效用下竞争。 |
| **6. 抽象** | 对共同可证成立区间求关于同一反例域 $\mathrm{losing}(q,a)^c$ 的安全放宽与最小横断集 $S^*$，把偶发读数从守卫中剥离。 | `V18.14`、`V_GOB_CONDITION_DISCOVERY` | `RefutationDomain`、`L1.3`（联合反例） | `abstraction_and_inquiry_from_one_refutation_domain`、Oracle 3 `153/360`（`wide_wrong=0`） | 多重隐条件分支进入同一入口（`67` 例多分裂残留）尚未实现统一连续不变量压缩。 |
| **7. 凝结** | 把多步动态求解轨迹 $(\mathsf G_{a_1} \triangleright \dots \triangleright \mathsf G_{a_k})$ 编译为**单宏步算子**或**可脱壳执行条件树 `CompiledContinuation`**。 | `V19.5`、`V20.2`、`V21.35`、`V_GOB_RESIDUAL` | `comp_assoc`、`scalar_derivative_closure_noncomm` | `v0_v13_vgob_cross_line_compiled_bridge`、Oracle 3 完全独立复现 `153/360` 条留出流 | 编译阈值何时从“暂存轨迹”晋升为“慢权重内化”的在线统计判据。 |
| **8. 遗忘** | 从显式维持库释放组织 $z$，当且仅当剩余基底仍在有限资源下覆盖其**安全再生**（`safe_to_release`）且**释放净收益 > 0**（`profitable`）。 | `V21.32`、`V21.33`、`V_GOB_RESIDUAL` `read_cut`、`BlockC` | `StockEconomy`、`P2`、`L1.5a` | `safe_forgetting_iff_covers_regeneration`、`regenerable_not_implies_profitable_release`、Oracle 4 | 若释放时误隐去再生前提知识，退化为“盲目遗忘”（Oracle 4 `read_cut` 第 7 拍即选错留存导致失单）。 |
| **9. 再生** | 经 `Producer(uses, Phase, makes)` 消耗可行前提与物理费用，沿 $\nu Z.\,\mathrm{Attr}_Z(T \cap Z \cap \mathrm{CPre}(Z))$ 从受损或低库存重启目标组织。 | `V21.5/18/27`、`BlockD`、`V_GOB_MAKERS` | `P2`（`CPre`）、`L1.5a`（钱包）、`L1.5b`（目标 $T$） | Oracle 2 V21.27 `8` 图全核匹配（`14976` 态 `8753` 秩校验、`683` 反复态） | 若世界同时篡改生成原料规律而身体未重新辩识，旧再生配方可能失效（`#10`）。 |
| **10. 自催化** | 已持有组织/产物 $c$ 作为前置催化条件，使新目标跨入有偿闭包 $\mathcal C^{\le K}$ 且**经去重及保留一切合法替代路径切断对照后仍具净节省**。 | `V19.7`、`GOB-6`、`V_GOB_PRODUCTION`、`V_GOB_RECEIPT_PATH` | `StockEconomy`、`L1.4`（XOR去重）、`L1.5a` | Oracle 5 切捷径仍维持现金 `5`（有直接替代），双切方不可达；`V21.27` `667→683` | 连续神经参数下的“原生功能自催化”尚未在真语言体上跑通（Iter 6 尚仅见弱迹象）。 |
| **11. 时间尺度** | 非独立先验公设，而由**状态更新耗散率 $\alpha$、保护租约与重开费比值、外部证据抵达延迟与变化频率**共同决定的代谢分频。 | `CGB-CPD`、`V21.29/32`、`R5`、[`时间与代谢`](./THEORY_DEPENDENCY_GRAPH.md) | `L1.4`（冻结窗口）、`L1.5a`（租约 vs 重开成本） | Oracle 4 `rank1 2686 < full 3550 < interval 5088` 显式证明时间尺度选错致损 | 连续生命体中与局部梯度相干性耦合的动态退火节律需从旧 `CGB-CPD` 统一重接入。 |
| **12. 生长** | 递归域中 $\mathsf G_a$ 自身作为输入/输出被扩展与编译：形成的新条件程序/工具反过来改写物理可选动作菜单与生成闭包上界。 | `V5–V13`、`V21.34/35`、`V_GOB_AUTONOMY`、`V_GOB_RESIDUAL` | $D_{\mathrm{exec}} \hookrightarrow D$、前述 1–11 全部规律闭合 | `v0_v13_vgob_cross_line_compiled_bridge`、Oracle 3 中复现产物当拍再次参与下轮制造 | 从有限符号程序生成生长向连续可读写的潜空间结构自塑过渡尚未完成。 |
| **13. 生存** | 身体在允许世界独立变化下，通过连续学习、降反对求证、有偿释放与再生，反复恢复并维持身体—世界规范适配关系 $\mathcal R(B, W)$。 | 全部研究主线（公理、`V21.9/27`、`GOB-14/15`、`BlockD`） | `L1.1–L1.5b` 联合闭环 | 全部 5 组跨线 Oracle 与 11 项负面结果同源通过 | 无永久保证存活的绝对法则；若世界漂移速度长期超越有限预算再学习速度，仍可灭失。 |

---

## 四、统一适配关系与有偿生成闭包（对应任务 §5–§6）

### 4.1 为什么不能只把 $\mathcal C_{\mathsf G}^{\le K}(B)$ 当作“可达数量集合”？
表面上可以写成：
$$\mathcal C_{\mathsf G}^{\le K}(B) = \{x \mid B \xRightarrow[\mathsf G]{\le K} x\}$$
但如果仅仅计算这个集合里包含多少个元素，立刻在四个已证明定理上报错：
1. **对并集不封闭（竞争互斥）**：在预算 $K=5$ 下，$x_0 \in \mathcal C^{\le 5}(B)$ 且 $x_1 \in \mathcal C^{\le 5}(B)$，不代表 $\{x_0, x_1\}$ 可同时生成（Lean `paid_closure_not_union_closed`）；
2. **安全可再生 $\neq$ 净经济可释放**：$z$ 留在 $\mathcal C^{\le K}(B \setminus \{z\})$ 内只保证“不失去物理可达性”（`safe_forgetting_iff_covers_regeneration`），但当再生启动与扣费大于省下的维持租金时，保留依然优于遗忘（`regenerable_not_implies_profitable_release`）；
3. **发放上限可抹杀历史节余**：若定期补给只补到 `cap`，前期节省若未能跨期转换为不可磨灭的新组织或结构优势，在上限截断处净差异直接归零（`grant_cap_erases_saving`）；
4. **高阶非可加协同（$R_{CC}$ 与条件互作）**：在真实连续或组合结构中，两个经历 $A, B$ 共同参与后的交互收益 $\Gamma_{AB} = L_A + L_B - L_{AB} - L_\varnothing$ 可正可负，正如联合反例域 `arity-2` 不能用两条 `arity-1` 边际相加代替。

### 4.2 高阶可组合性从何而来？
高阶组织（例如宏算子、`Gamma_AB > 0`、`V_GOB_RESIDUAL` 留出集中 74 次未见过的 $A \to B \to C$ 自动拼接）**不需要额外增加“独立组合器官”**，它来自同一结构的三层自然闭合：
1. 载体本身在 $D_{\mathrm{exec}}$ 内允许函数/程序/延续作为一级值被返回与接续（`forward_comp` 与 `CompiledContinuation` 树拼接）；
2. 反例域天然是高阶多因子联合条件集合（`L1.3`），迫使成功条件保留到恰当粒度（不过度绑定偶然线索，也不塌缩为孤立单因子）；
3. 共同存量边界 `(B, r)` 与事件身份去重（`S △ T`）保证多段接续时共用前提、真消耗且不重复记功。

---

## 五、对任务书 §11 六大终局问题的直接回答

1. **Lifecore 的最小共同质料是什么？最小原生动力学方程是什么？**
   - 最小质料是“带未归一化偏质量、公开动作标签与外部身份回执的生成关系 $\mathsf G_a(x; de, dy) \ge 0$ + 可脱离求解器执行的有限递归载体 $D_{\mathrm{exec}}$”，配齐六项不可约结构边界 `L1.1–L1.5b`；
   - 原生动力学只有四条紧致规则：正向输运与序列复合 $\mu' = \mu \mathsf G_a$、四类不可混用的反向回拉（期望 $\mathsf G_a^*$、全称 $\mathsf G_a^\forall$、存在 $\mathsf G_a^\exists$、公开 Galois $(U^\uparrow, A^\downarrow)$）、精确双线性有限变分 $\Delta(\mu \mathsf G) = \Delta\mu\,\mathsf G + \mu\,\Delta\mathsf G + \Delta\mu\,\Delta\mathsf G$（伴随版本冻结与首次写读切口）、以及受反例域支配的向内抽象 / 向外消歧对偶。
2. **哪些既有理论已被彻底约化为推论？哪些仍保留独立假设？**
   - 记忆最小商、推理组合、预测伴随、主动求证 `probe`、反例抽象 `discover`、条件程序凝结 `Compile`、可再生释放合法性判据、复发恢复核、时间尺度成本权衡与自催化净判据，**均已严格约化为上述核心与边界的推论**（详见 [REDUCTION_LEDGER.csv](file:///d:/information-boltzmann-v1/docs/information_boltzmann/lifecore_reduction/REDUCTION_LEDGER.csv) 中 `derived` 与 `reducible_with_boundary` 行）；
   - **真正不可约的独立边界**仅有六项：`L1.1` 未归一化偏质量、`L1.2` 公开投影与非前瞻量词顺序、`L1.3` 非因子化联合耦合与多元反例、`L1.4` 因果事件身份与发起冻结账本、`L1.5a` 状态耦合存量 `Phase + cap`、`L1.5b` 外部规范性适配—安全关系 $\mathcal R$。
3. **哪些历史上被当成统一对象的概念，经反例证实其实不可混淆？**
   - `pullExpect` vs `pullAll` vs `pullSome` vs `public_common`（点态 $\forall h\,\exists a$ 绝不等价于 $\exists a\,\forall h$）；
   - `tangent Jet` vs `causal evidence` vs `first-read effect`（未写入前变化恒 `0`，前缀重估符号可完全倒置）；
   - `safe_to_release`（仍留在可再生闭包）vs `profitable_release`（净成本真正更省）；
   - `internal deduction`（内部组合复用）vs `external independent evidence`（必须经身份对称差去重）；
   - `pointwise/marginal match` vs `joint feasibility`。
4. **为什么这套理论能导出一个统一的生命体，而不是新的“多器官拼装体”？**
   - 因为后续建造不再设立独立的“记忆模块”“主动提问模块”“抽象发现模块”“遗忘控制器”或“组合引擎”：整个生命体只有一条连续运行着的**状态—生成关系转移流**（物理上是 `GDN` 共享参数+状态 $S$ + 有限受保护存量/热温冷轨迹账本），“读与写、求证与沉默、保留与释放、凝结与重开”全部在同一个由 $\mathsf G_a$ 衍生出的净效用与安全可行域判据下竞争资源，共享同一套可微/有限变分律与冻结信用边界。
5. **目前仍然没有真正解决、禁止伪装成已知定论的数学缺口有哪些？**
   - **缺口一（晚期复杂抽象壁垒）**：[Oracle 3](file:///d:/information-boltzmann-v1/results/published/lifecore_unified_reduction_20261213.json) 与负面结果 `#11` 清楚显示，虽然联合反例放宽把脱壳全流完成数推进到 `153/360`（晚期有偿闭环 `17/112`），仍有 `67` 条案例卡在“多分裂复合入口需要跨越局部实例提取共享深层不变量”，现有 `RefutationDomain` 尚未解决自动发现高阶不变量的通用规律；
   - **缺口二（连续主干低成本长程内化信用）**：如何在有限算力（GPU < 3 GB）且不每次都做全影子身体重放的前提下，把“已进入慢权重但不再依赖历史槽直接读取”的长程内化贡献（`g_persistent`）低成本、无偏地校准回行动求证势，仍是开放实验问题；
   - **缺口三（持续可塑性优化器同源融合）**：旧身体 `CGB-CPD / BudgetedAdamW` 与新身体双线性切线+保护零空间的严格统一数值更新律，目前仅在概念上同属受约束二阶度量步，尚未完成跨主干联调实证。
6. **建造 Lifecore（不开启 V22）之前第一条垂直切片应当做什么，以及验收标准？**
   - 第一条垂直切片不是“另起炉灶重写一套大系统”，而是按照 [建造合同](file:///d:/information-boltzmann-v1/docs/information_boltzmann/lifecore_reduction/BUILD_CONTRACT.md) 在既有统一主干与 `DshMother / Horizon / Membrane` 接口上，只注入**共同基底（`GDN + M_t + 冻结票据账本`）+ 原生统一演算律（四模态回拉界分 + 严格 `copy/gen` 配分函数倾斜 + 删失感知延迟价值 + 单反例域驱动的试探/抽象闭环）**，并以 **6 项一票否决硬门槛**（冻结误差 `0` 泄露、首读前禁算增益、`safe` 与 `profitable` 严格分账、同源三态反事实校准、`stale` 拒写、资源峰值及全预算真实计价）检验真语言交流与持续生长，绝不造假绿灯。
