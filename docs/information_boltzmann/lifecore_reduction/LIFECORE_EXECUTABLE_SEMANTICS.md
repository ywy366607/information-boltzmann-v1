# Lifecore 可执行最小内核语义与跨线 Oracle 核验

> 本文建立“纯数学理论 $\leftrightarrow$ Lean 形式化定理 $\leftrightarrow$ 可执行最小内核”之间的**精确双向对应**，并交代数学域 $D$、有穷可执行代数 $D_{\mathrm{exec}}$、连续 GDN 仿射载体与离散程序载体之间的严格边界，以及 5 组跨线历史 Oracle 的实证结果。

---

## 一、数学—Lean—代码三向精确对应表

所有代码均位于极简核 [kernel.py](file:///d:/information-boltzmann-v1/scripts/witness/lifecore_kernel/kernel.py)，形式证明位于 [LifecoreUnifiedReduction.lean](file:///d:/information-boltzmann-v1/lean/CGBAxioms/reviews/LifecoreUnifiedReduction.lean)（经 `lake env lean -DwarningAsError=true` 编译为零 `sorryAx` 产物）。

| 数学对象 / 运算 | Lean 4 定理 / 定义 | Python `lifecore_kernel` 实现 | 精确边界或等价语义说明 |
|---|---|---|---|
| **生成关系 $\mathsf G_a(x; de, dy) \ge 0$** | `GenRel X E Y := X → E → Y → ℝ`、`GenRel.comp` | `DiscreteGenKernel(num_states, transitions, costs)`、`forward`、`posterior`、`compose` | 保持非负未归一化偏质量（`L1.1`），拒绝提前做条件分母归一化。 |
| **正向输运与结合复合** | `forward_comp`、`comp_assoc` | `DiscreteGenKernel.forward` + `compose` | 严格保证先后复合或宏步折叠不改变后继分布。 |
| **(P1) 期望价值伴随 $\mathsf G_a^*$** | `forward_pullExpect_adjoint`、`pullExpect_comp` | `DiscreteGenKernel.pullback("expect", ...)`、`eval_program_dual` | 对已形成分支程序做一次向下求值缓存（`memo`），不枚举指数路径，精确匹配线性泛函伴随。 |
| **(P2) 全称责任 / (P3) 可达** | `pullAll_eq_compl_blocked`、`stock_pullAll_iff_covers_pull`、`pullAll_subset_pullSome`、`pullSome_not_implies_pullAll`、`arbitrarily_small_hazard_breaks_pullAll` | `DiscreteGenKernel.pullback("guarantee" / "reach")`、`viability`、`regeneration_kernel` | 仅当支撑非空且全正质量后继均落入目标才判定 `guarantee`；递归求最大安全核与 Büchi 反复恢复核。 |
| **(P4) 公开策略 Galois 对偶** | `galois_continuation`、`common_iff_upCont_nonempty`、`pointwise_feasible_not_implies_public_common` | `DiscreteGenKernel.pullback("public_quotient")`、`RefutationDomain.public_choice` | 强制同纤维公共量词 $\exists a\,\forall h\in U$，显式暴露点态 $\forall h\,\exists a$ 的假象。 |
| **精确双线性有限变分** | `delta_forward_exact` | `DiscreteGenKernel.delta_forward` | 返回 $(\Delta\mu\,\mathsf G,\ \mu\,\Delta\mathsf G,\ \Delta\mu\,\Delta\mathsf G,\ \text{total})$，误差严格 $< 10^{-14}$。 |
| **连续 GDN 宏与标量导数闭合** | `affine_jet_with_exact_remainder`、`scalar_derivative_closure_noncomm` | `AffineMacroKernel.from_gdn_step`、`compose`、`apply`、`exact_finite_delta` | 当 `compiled_scalar=True` 时，仅传 $\lambda_\alpha = \sum (1-a_i)$ 而**不存稠密 $dA_\alpha$**；即使矩阵严不交换，导数重建与稠密对照仅差 $3.47\times 10^{-17}$。 |
| **异步冻结账本与编辑切口** | `edit_cut_zero_before_first_write` | `CausalTicketJournal`（`issue` / `_seal_contiguous_frontier` / `settle`） | 按发起版本冻结 `theta_at_issue` 与 `frozen_logits`；乱序回执暂存 `_tail` 并按发起序号连续封口前进；`stale` 票据仅推进版本号且**严禁改写 $\theta$**。 |
| **抽象—求证单反例域对偶** | `abstraction_and_inquiry_from_one_refutation_domain` | `RefutationDomain`（`defeats`、`least_transversal`、`discover_guard`、`compile_rules`、`public_choice`） | `discover_guard` 向内剥离偶发条件生成不碰反例的超集条件，`public_choice` 向外计算能切裂公共模糊集、降反对最多的试探动作。 |
| **有偿闭环、释放与去重** | `paid_closure_not_union_closed`、`safe_forgetting_iff_covers_regeneration`、`regenerable_not_implies_profitable_release`、`grant_cap_erases_saving` | `Stock`、`Phase`、`Producer`、`StockEconomy`（`covers_paid_1step`、`evaluate_release`、`min_opening_cash`、`provenance_xor_closure`、`grant_step`） | 验证资源互斥、安全可再生 vs 净经济释放分离、定期上限抹平节余，以及身份对称差 $S \triangle T$ 取消重复回执。 |
| **递归域与跨线可编译桥** | `v0_v13_vgob_cross_line_compiled_bridge` | `CompiledContinuation`（`ask` / `edges` / `follow`） | 将放宽后的守卫编译成无求解器纯数据条件树，跨进程直接执行。 |

---

## 二、无限域 $D$、可执行子代数 $D_{\mathrm{exec}}$ 与多载体的工程分离规则

1. **数学域 $D$ vs 有限程序代数 $D_{\mathrm{exec}}$**：
   - `V0–V9Boundary` 证明一般递归域 $D$ 不可数且一般精确有限差分不可计算；
   - Lifecore 不追求“实现不可计算的连续无穷高阶域”，而是在有限位宽与有界步骤的 $D_{\mathrm{exec}}$ 内工作：在符号侧体现为有穷图转移 `DiscreteGenKernel` 与有限树 `CompiledContinuation`，在神经侧体现为固定维度 `(H, D, D)` 上的 `AffineMacroKernel` 与可控状态槽。
2. **绝不藏匿隐式暴力求解器**：
   - `CompiledContinuation.follow(reader)` 在执行阶段只检查当前公开读数 `reader(node.ask)` 并沿已编译边走一步，**零搜索、零回溯、零隐式环境真值读取**；
   - 任何新出现的“未知组合”都会显式止步或上报重构/再求解边界，而不是暗中调用全枚举求解器凑通过率（`V_GOB_CONDITION_DISCOVERY` 中广域反例发现的离线探索时间 `66.4s` / `1.64M` 次求值必须单列研究成本，不得算入运行期脱壳体费用）。
3. **无外挂器官原则**：
   - 核内核仅提供“核转移、四模态回拉、变分切口、反例域横截、存量门限与去重”五小组最小接口；`memory / agency / abstraction / forgetting / self-repair` 全是同一张转移动力学与条件树的读法与状态，不单独生成各自隔离的控制器。

---

## 三、五大跨线历史 Oracle 实证结果

运行 `python -B -X utf8 -m scripts.witness.lifecore_kernel.verify_oracles --output results/published/lifecore_unified_reduction_20261213.json`，输出全部指标实测如下（[lifecore_unified_reduction_20261213.json](file:///d:/information-boltzmann-v1/results/published/lifecore_unified_reduction_20261213.json)）：

| Oracle 组 | 跨线合流对象 | 核心检验内容与实证指标 | 判定 |
|---|---|---|---|
| **Oracle 1** | `V21.31`–`V21.35` + `V_GOB_EDIT_CUT` | 4 条流（含正序/逆序与历史/新材料）共 `192` 张异步票据：`48` 笔 `stale` 全数精准拒写、`144` 次合法改参；经连续前沿封口后，核模型复现发起冻结预测误差 **`3.33e-16`**、`theta` 最大误差 **`0.0`**、标量宏导数 vs 稠密对照误差 **`3.47e-17`**；`V_GOB_EDIT_CUT` 首写前 `136` 对紧接预测改变严格 `0.0`，回溯归因 `-1.118754 nats` vs 首次真读原生增益 `+0.526357 nats`。 | **PASS** |
| **Oracle 2** | `GOB-13` + `V21.9` + `V21.5` + `V21.27` | 复验 `GOB-13` **`2,424`** 棵条件程序树，对偶预期回拉最大误差 **`9.77e-15`**；构造并收缩 `384 → 368` 商等价类；精准复现 `V21.27` 全部 **`8`** 张图共 **`14,976`** 状态（`8,753` 个恢复秩逐一核对一致），并在 `grant=6, dwell=3` 下复现联合恢复域 `683 >` 拆散未耦合 `667`（秩与迭代轨迹 `[2304, 2174, 2119, 2094, 2090]` 一致）。 | **PASS** |
| **Oracle 3** | `V_GOB_CONDITION_DISCOVERY` + `ActionDomains` | 利用同一个 `RefutationDomain` 校验最小联合反例 `[[[1,2], 0], [[2,1], None]]` 与失效组 `[[0], [1,3]]`；对比 `360` 条留出流脱壳复现从 `113 → 133 → 153`（晚期有偿闭环 `2 → 17`），证伪被动对照 `319` 次误判与单坐标微扰 `17` 次误判（广域 `0` 错），并用同一反例域给出净省 `-2` 的分叉试探策略。 | **PASS** |
| **Oracle 4** | `V21.32` + `V_GOB_RESIDUAL` `read_cut` | 复现 `read_cut` 第 7 拍仅屏蔽一条再生认识后留存从 `[1,2]` 退化为 `[0,2]`，履约数从 `10` 跌至 `9`（总耗 `130 → 122`）；同时用 `StockEconomy.evaluate_release` 复现 `V21.32` 间歇释放重开总成本 `5,088 > full 3,550`，严格证实“安全可再生（`safe=True`）不蕴涵净划算释放（`profitable=False`）”。 | **PASS** |
| **Oracle 5** | `V19.7` + `V_GOB_PRODUCTION` + `V_GOB_RECEIPT_PATH` | `provenance_xor_closure` 从 4 条含重/衍生回执中算出真实独立秩 `2`、准确抵消 `2` 条冗余；`min_opening_cash` 验证“仅切断捷径且保留合法直接替代路径时最小现金仍为 `5`，双切方不可达”，并与 `V19.7`（暖态均值 `11.63` vs 冷态 `153.85`）及 `RECEIPT_PATH` `54` 条对照相印证。 | **PASS** |
