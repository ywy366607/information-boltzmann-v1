# 独立性与反例审计（逆向消去与最小性检验）

> 任何宣称的“最小共同质料”，都必须接受**逆向消去测试**：依次尝试删除每一条结构边界，检查哪个已被 Lean 形式化或实验复现的反例立刻坍塌。凡在剩余假设中仍无法推导的反例，即证明该边界属于**不可约原子约束（Irreducible Boundary）**，不可被口号式“统一”抹去。

---

## 一、六项不可约结构边界的逆向消去检验

在[统一理论总纲](file:///d:/information-boltzmann-v1/docs/information_boltzmann/lifecore_reduction/LIFECORE_UNIFIED_THEORY.md)中，全部动力学运算均可由单一生成关系 $\mathsf G_a(x; de, dy)\ge 0$ 与受限可执行递归域 $D_{\mathrm{exec}} \hookrightarrow D \simeq B + D^2 + (SD)^D$ 导出，但以下 **6 项结构边界（`L1.1`–`L1.5b`）**经逆向消去检验，**缺一即导致历史定理与反例失效**：

### `L1.1` 未归一化偏质量（拒绝强制概率归一化分母）
- **若强行删去（假定任意分支自动补齐或强制重归一化）**：
  1. 缺失分支、未观测部分与局部失效会被分母归一化掩盖，重新引入 `Core`/`V1C` 中被明确证明失败的“条件归一化破坏合并满射性”；
  2. `GenerativeRequirement` 与 `DiscreteGenKernel` 中的“无可行动作 / 零正质量后继”会伪装成合法后继，`pullAll` 与 `pullSome` 在空支上失去严格区分；
  3. 回执语义将回退为“观测必满、不区分缺失与零”的单标量近似。
- **支撑定理与源码见证**：
  - `CGBAxioms.GenerativeCausalDomain.V8.distribute_not_surjective`（已编码 Lean 证明）；
  - `CGBAxioms.GenerativeCausalDomain.ConditionalEffectMemory` 局部质量分离性质；
  - `LifecoreUnifiedReduction.lean` 中基于实数权重 `GenRel X E Y` 的 `pullAll_eq_compl_blocked`（仅对严格正质量后继全称校验，空支撑不可直接判胜）。
- **为何其余五项无法推导它**：即使保留公开信息、联合耦合、事件身份、物理预算与规范关系，只要把 $\mathsf G_a$ 的质量强制按单步局部求和除以分母，就会立刻抹除全局分支存活比与未定义部分，使期望回拉不再对组合保持线性加权齐次性。

### `L1.2` 公开可及投影 $\mathcal I$ 与非前瞻性（$\exists a\,\forall h$ 量词顺序）
- **若强行删去（直接以内部真状态 $x$ 或点态可行性 $\forall h\,\exists a$ 替代公开策略 $\exists a\,\forall h$）**：
  1. 身体把“只要在每个兼容世界分别存在一个事后动作就行”当成“存在单一当前公开动作能在所有兼容历史上同时成立”，直接违反非前瞻物理边界；
  2. `PaidContinuation` 与 `PublicContinuationCover` 中的 Galois 对偶退化为无隐私信息的全知控制；
  3. 外部主动试探 `probe` 失去存在的数学依据——若不需要单一公开决策去分辨同纤维历史，就不必付费消歧。
- **支撑定理与源码见证**：
  - `LifecoreUnifiedReduction.pointwise_feasible_not_implies_public_common`（构造显式反例：$\forall h\in U,\,\exists a$ 成立，但 $\forall a,\,\exists h\in U$ 失败）；
  - `LifecoreUnifiedReduction.galois_continuation` 与 `common_iff_upCont_nonempty`；
  - `tests/test_lifecore_unified_reduction.py::test_stock_economy_and_pointwise_vs_public_quantifier`（`RefutationDomain.public_choice` 实测 `common == False`）。
- **为何其余五项无法推导它**：即使保留未归一化质量与高阶联合耦合，若无显式公开等价类投影 $\mathcal I$ 强迫“同一公开行动作用在整条纤维 $U$ 上”，多世界并发时就会合法却不物理地“看答案选动作”。

### `L1.3` 非因子化联合耦合与多元反例超图（拒绝点态边缘与单维扰动）
- **若强行删去（用独立边缘分布近似联合核，或仅用单坐标扰动发现条件）**：
  1. 单步边缘分布完全相同的两个生成核，在两步复合后会产生截然不同的后果分布；
  2. 两两局部相容但全局无解的联合约束（三角形反例）被错判为可行；
  3. 高阶守卫发现中，单独微调一个坐标完全无法发现需要联合多个特征才能避开的反例。
- **支撑定理与源码见证**：
  - 负面结果 `#4`：Oracle/Unit 检查两条 1 步边缘同为 `(0.5, 0.5)` 的 `DiscreteGenKernel` 经 `compose` 后生成不同 2 步核；`BlockC` 三角形相容性反例；
  - `ConditionDiscovery.necessary`（arity-2 联合反例证明）与 Oracle 3：`weak_single_wrong = 17`（入口 14 + 尾段 3）、`weak_passive_wrong = 319`（仅静态观测归纳错误），联合广域反例发现后 `wide_wrong = 0`。
- **为何其余五项无法推导它**：未归一化质量、公开投影、版本账本与资源预算本身均不阻止使用者“偷懒把联合对象拆成独立边缘”；必须把**非因子化联合支撑与最小横截反例集**保留为结构原语约束。

### `L1.4` 因果事件身份、发起冻结账本 $\Pi$ 与首读编辑切口
- **若强行删去（用当前参数重算历史预测、允许过期票据写入新参数、或用历史前缀重估冒充首次生效增益）**：
  1. 异步或乱序回执携带旧参数版本梯度污染新参数，直接破坏因果可追踪性；
  2. 同一内部推导回执重复进入证据累加，把内部逻辑循环伪装成多次独立外部观察；
  3. 混淆“同化入状态、参数被修改、首次读出可见”三个时刻，在紧接修改后的未写入窗口测出虚假零改善，或对修改前前缀做回溯重估得到完全相反符号的假信用。
- **支撑定理与源码见证**：
  - `LifecoreUnifiedReduction.edit_cut_zero_before_first_write`（参数改动但尚未实际写入状态时，下一观测变化恒为 `0`）；
  - Oracle 1（V21.31–V21.35）：`192` 笔票据中 `48` 笔 `stale` 被准确拒写而版本号继续严谨推进，`max_frozen_pred_error = 3.33e-16`、`max_theta_error = 0.0`、`v2135_archive_max_diff = 1.67e-16`；
  - Oracle 1 / 负面结果 `#3`（`V_GOB_EDIT_CUT`）：`edit_cut_immediate_next_pairs = 136` 且 `edit_cut_immediate_max_change = 0.0`；回溯前缀指标为 `-1.118754 nats`，真实首次生效读出增益为 `+0.526357 nats`；
  - Oracle 5 / 负面结果 `#6`（V19.7）：`StockEconomy.provenance_xor_closure` 通过身份集合对称差 `S △ T` 抵消 `2` 条重复/推导回执，防止虚增统计独立性。
- **为何其余五项无法推导它**：前向转移 $\mathsf G_a$ 本身只定义状态迁移而不自带“历史事件主键与参数冻结快照”；跨事件异步归属必须由冻结—提交—首次生效账本 $\Pi$ 作为不可约接口守门。

### `L1.5a` 状态耦合资源存量 `(B, r)`、`Phase(guard, debit)` 前置门槛与发放上限 `cap`
- **若强行删去（把费用折算成独立标量线性罚项、或假定有偿可达集对并集封闭、或取消绝对安全底线与 `cap` 上界）**：
  1. 把“需要当前现金至少 4 才能启动，虽只净扣 4”的 `Phase(guard=4, debit=4)` 错算成只要允许分期或允许可叠加即可同时完成两分支，违反有限预算互斥；
  2. 把“节省下来的钱在次日发放补齐后能继续保留”当成真，忽略 `cap` 上限对历史节余的抹除；
  3. 只要“释放某组织后它仍可再生（安全）”，就推论“释放比留着更划算”，忽略高额再生启动费对净收益的反超。
- **支撑定理与源码见证**：
  - `LifecoreUnifiedReduction.paid_closure_not_union_closed`（预算 `5` 下分别可达 `{0}` 或 `{1}`，不可达 `{0, 1}`）；
  - `LifecoreUnifiedReduction.grant_cap_erases_saving`（实测 V21.28 累计闭幕节省 `459,426` ticks，但 `both_refilled = 1410/1410` 次触发封顶后 `different_next_cash = 0`）；
  - `LifecoreUnifiedReduction.safe_forgetting_iff_covers_regeneration` 与 `regenerable_not_implies_profitable_release`（Oracle 4 中 V21.32 间歇释放重开成本 `5088 > full` 留存成本 `3550`；`StockEconomy.evaluate_release` 实证 `safe_to_release = True` 且 `profitable = False`、`net_cash_delta = -4`）。
- **为何其余五项无法推导它**：即使保留公开信息与因果账本，标量线性折扣代价依然无法表达 `guard > debit`、`guard`-门槛阻断、与多路径对同一种有限存量竞争互斥；必须将状态耦合存量 `(B, r)` 与门槛—扣费 `Phase` 作为最小边界保留。

### `L1.5b` 外部规范性存续—安全关系 $\mathcal R$
- **若强行删去（试图从物理转移动力学 $\mathsf G_a$ 本身推导出“什么算存活/好/必须保住”）**：
  1. 物理转移核本身对“崩毁”与“完好”无价值区分，任何极微小的危险分支都不会主动暴露；
  2. 当世界存在非零极小灾变概率时，期望价值或单步近似可能看起来近乎无害，但无穷期或长周期内的全称安全前提已彻底破裂。
- **支撑定理与源码见证**：
  - `LifecoreUnifiedReduction.arbitrarily_small_hazard_breaks_pullAll`（对任意 $\varepsilon > 0$，只要进入危险态质量为 $\varepsilon$，即破坏 `pullAll` 全称保护，对应 `V21.9 FINAL_CONTRACT.zh.md` 中近似商定理的 $\varepsilon = 10^{-6}$ 反例）；
  - Oracle 2（V21.27）：仅在给定安全集合 `safe` 与反复目标 `target` 下，才定义出 `regeneration_kernel`（如 `grant=6, dwell=3` 下 `joint` 达到 `683` 反复恢复态，高于未耦合 `667`）。
- **为何其余五项无法推导它**：存在什么状态转移（物理规律 $\mathsf G_a$）与应当维持什么交互关系（规范 $\mathcal R(B, W)$）在逻辑上正交（“是”不能导出“应当”）。

---

## 二、全部 11 项强制保留历史负面结果核验总表

下表全部数据均取自本轮实跑产出的 [lifecore_unified_reduction_20261213.json](file:///d:/information-boltzmann-v1/results/published/lifecore_unified_reduction_20261213.json) 与已编译零 `sorryAx` 的 [LifecoreUnifiedReduction.lean](file:///d:/information-boltzmann-v1/lean/CGBAxioms/reviews/LifecoreUnifiedReduction.lean)。

| 编号 | 负面结果名称（与对应英文标识） | 历史来源 | 实证核心数值与反例见证 | 在统一理论中由哪条结构保证不重蹈覆辙 |
|---:|---|---|---|---|
| **#1** | 局部省费却致长程多花钱<br>(`local_gain_vs_long_term_loss`) | `V20.10` `sham/fleeting`、`V_GOB_LIVING_DOMAINS` `27200 cut` | `rich` 世界第 1 拍切断读取立即省 `+2`（`wallet 10 > 8`），但全流总花费反而上升为 `224 > 221`。 | `pullAll` / 完整有偿闭包必须跨完整评价域结算，禁止把单步省费当局部赢。 |
| **#2** | 准入变化但下游无任何读者<br>(`belief_change_with_no_reader`) | `V21.28` 容量 `22` vs `28` | `cap=22` 下 `can_protect_update = 337`，但 `shadow_with_later_reader = 0`；放宽到 `cap=28` 后下游真实读者达到 `1388`。 | 以 `Later-Use`（实际首次合法读出与前缀读者存在性）区分“可改”与“有用”，`L1.4` + `L1.5a` 禁止虚功入账。 |
| **#3** | 首次写读生效前误算信用<br>(`premature_credit_before_first_read`) | `V21.31`、`V_GOB_EDIT_CUT` | 改参后未写入前相邻观测差恒 `0.0`（`136` 对）；前缀回溯归因 `-1.11875 nats`，而真实首次写读原生增益为 `+0.52636 nats`（符号完全相反）。 | `edit_cut_zero_before_first_write` 与 `CausalTicketJournal` 把发起—结算—改参—首次写读严格隔离（`L1.4`）。 |
| **#4** | 边缘分布全同但联合不可行<br>(`marginal_match_joint_infeasible`) | `V18.8/18.9`、`BlockC`、`DiscreteGenKernel` | 两个核在单步均给出完全一致的 `(0.5, 0.5)` 边缘分布，但 `compose` 后 2 步联合分布立即分叉；另有两两相容三角形全局无解反例。 | 保留未因子化联合转移核 $\mathsf G_a(x; de, dy)$（`L1.3`），禁止擅自拆解为独立边缘乘积。 |
| **#5** | 单坐标试探遗漏联合反例<br>(`singleton_misses_joint_counterexample`) | `V_GOB_CONDITION_DISCOVERY` | 仅用被动观测与单坐标扰动在留出验证中出现 `weak_single_wrong = 17`（14 入口 + 3 尾段）与 `weak_passive_wrong = 319`；引入联合 `arity-2` 反例域后 `wide_wrong = 0`。 | `RefutationDomain` 的 `losing(q, a)` 天然以高阶交集细胞为元素，单维投影只能做快速候选而不能终审（`L1.3`）。 |
| **#6** | 内部推导循环冒充独立证据<br>(`internal_cycle_mistaken_for_external_evidence`) | `V19.7` 去重审计 | 对含同源重复观测与导出命题的 4 条记录做 `provenance_xor_closure`：识别出真实独立秩仅 `2`，自动抵消 `2` 条重复/衍生项，避免重复计账。 | 回执必须携带发起身份集合 `provenance`，经对称差与版本检查隔离内部演绎与外部证据（`L1.4`）。 |
| **#7** | 定期补贴 `cap` 抹除历史节余<br>(`grant_cap_erases_historical_savings`) | `V21.28` 活体经济闭幕账本 | 配对路径虽累计节省高达 `459,426` ticks，但因周期补给触发封顶 `both_refilled = 1410/1410`，导致次日可用现金差 `different_next_cash = 0`。 | `grant_cap_erases_saving` 将资源上限 `cap` 与发放规则正式纳入长期价值评价方程（`L1.5a`）。 |
| **#8** | 虽可安全再生但释放并不划算<br>(`regenerable_not_net_profitable_release`) | `V21.32` 租约对比、`V_GOB_RESIDUAL` `read_cut` | `V21.32` 间歇释放重开总成本 `5088 > full` 留存成本 `3550`；`StockEconomy.evaluate_release` 实证 `safe_to_release = True` 且 `profitable = False`（`net_cash_delta = -4`）。 | `safe_forgetting_iff_covers_regeneration` 仅判定合法性，必须叠加 `regenerable_not_implies_profitable_release` 的净经济判断（`L1.5a`）。 |
| **#9** | 伪协同切断忽视合法替代路线<br>(`autocatalytic_cut_blocks_alternatives`) | `V_GOB_PRODUCTION`、`V_GOB_RECEIPT_PATH` 463 | 仅切断捷径 `lemma_shortcut` 后，存在 `direct_formula` 时最小开局现金仍为 `5` 不变；直到同时切断全部替代路径才上升或不可达。 | 判定真自催化/协同增益必须在同证据与保留全部合法替代重求路径的前提下测量 `min_opening_cash`（`L1.5a`）。 |
| **#10** | 世界切换使旧最优组织反而有害<br>(`world_shift_invalidates_optimal_organization`) | `GOB-14`、`V_GOB_LIVING_DOMAINS` 5/9 边界 | `switch` 世界跨越 `5/9` 边界时第 0 拍表现看似一致，跨越后旧固定最优组织反而致损；`GOB-14` 验证“静态稳态在切换环境受损，而反复可恢复体获益”。 | 以“身体—世界动态适配关系 $\mathcal R(B, W)$ 的可持续重建能力”取代固定身体形态最优性假设（`L1.5b`）。 |
| **#11** | 脱壳后早期复现极佳而后期陡降<br>(`solver_free_early_good_late_coverage_low`) | `V_GOB_RESIDUAL`、`V_GOB_CONDITION_DISCOVERY` | 脱掉原始求解器后，全量复现从原 `113/360`（晚期有偿闭环 `2/112`）提升至联合反例放宽 `153/360`（`17/112`），但仍有 `67` 例残留在多分裂复合入口。 | **主动暴露未完成研究边界**：条件守卫向真实因果不变量的泛化抽象尚未封顶，列入建造禁区与开路研究清单。 |
