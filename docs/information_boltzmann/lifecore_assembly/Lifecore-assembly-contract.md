# Lifecore 总装进度与跨载体准入合同
更新：2026-12-14；状态：稳定 ID 账本，已记录在线后用接合。V21.35 封卷，不开启 V22。

## 0. 总装核心（不得丢失）
总装不是证明旧机制可以共存，而是消去它们独立的生成假设。原型是回归考题，不是器官清单。先继承，后约化，再替换实际计算；不把统一表、统一接口、万能解释器当共同质料。不锁定 GDN，也不排斥它。保持身体与世界的可再生适配 R(B,W)，而非固定身体形态。G/I/R 是不能偷换的责任（生成、可及信息、规范及再生），不是三个器官。共享收缩不意味着正概率和有符号变化的语义相同。

## 1. 账本维护协议
- `Lifecore-assembly-progress.csv` 是机器可读的主账本；xlsx 是人工查看与筛选视图。更改 CSV 后同步工作簿；不得维护两份独立真值。
- ID 永久稳定，不因版本、文件名或载体变化重编号。新增条目仅用于原合同无法表达的真实区别；旧条目失效时保留原证据并记录新反例，不覆盖失败。
- 五类状态互斥，表示目前最高已验层级，不是完成百分比。历史已有解法：旧合同或局部原型有依据，但不代表一般问题已解决。旧体接入已验：旧连续执行链通过，尚未迁入当前共同内核。共同计算已验：有限约化见证通过。实际接入已验：最新共同代数替换过指定旧真实事务计算；并不意味所有子问题已闭合。待闭合：仍欠完整目标验收。
- 每次开工先查 ID、依赖、原源码/证明、原负结果和已有执行入口；写明本轮只需接上的边。原合同覆盖时直接继承，不新立理论。
- 每次交付必须附 `ID | 原状态→新状态 | 实际替换 | 原件/哈希 | 通过/失败 | 尚缺 | 重开反例`。归档报告、独立复验、共同计算替换、完整在线闭环分别标记。未实际复跑不得升级状态。缺原件标缺，不以摘要补造。
- 载体或保护合同变化后，只重验受影响的依赖子图；数学推导适用域未变时不重造理论。新的控制方式允许回退及合法冷重建。
- 当前证据为既有归档检查，不是本轮重跑全部实验；不宣称跨载体通用性已证明。原账本与历史包只读。

## 2. 当前进度与下一次接合
| 状态 | 条目数 |
|---|---:|
| 历史已有解法 | 3 |
| 旧体接入已验 | 0 |
| 共同计算已验 | 8 |
| 实际接入已验 | 9 |
| 待闭合 | 4 |

（账本另设`当前运行体累计覆盖`列区分单项接合见证与单一当前运行体累计成立：`单一运行体联合已验` 9、`单运行体内核调用（抽象层已验）` 8、`单运行体局部见证（待完整闭合）` 5、`待跨载体/历史补全` 2。）

LC21 是当前主线，直接用 V20.6/9、V21.7/32、V21.33 的旧解法，沿真实 submit/fulfill 建立有偿首用读数、守卫修订与高阶生成同一闭环。候选生成、求解、分离、验证、存储、替换与再生都要计费，旧政策与合法替代路径保留。随后迁入 LC13–18 的旧体已验能力，不能再次把它们当新理论。LC04/10/11 的联合残留程序迁移应复用 Astra 原360留出流及原失败切口，不能只做另一批小守卫赋值。LC20 的一般高阶概率部分性精化与 LC24 的历史补齐按真实需要推进；LC22/23 不是已完成的生命。

## 3. 跨载体的共同合同（候选）
对候选载体 P，令 X_P 为其可达实现状态，q_P:X_P→D 为到共同语义状态的解释映射。D 此处表示已声明语义对象，不假定一般递归域的计算实现已经完成。K^P_a 为载体实现的有标记作用，K_a 为共同语义；Q_P 为 q_P 的概率推前。对受保护的合法作用（含自身编辑）要求：

    K^P_{a,m} Q'_P = Q_P K_{a,m}

此式是可变类型的标记联合输运交换条件（按实际源/目标类型解释）。若有限精确且合法菜单、保护标签、公共观测、费用与时间一致，已知精确商及公开策略提升定理可迁移有限后继质量、指定价值和支持安全/恢复。若使用近似，必须单独证明误差界及硬支持/风险保护；小均值误差不保证安全。若载体需要多个内部步骤实现一个语义作用，另核验实际时间、在途身份、失败分支、成本与终止/进展，不能用免费或无限内部循环冒充一次语义步。

可迁移的是语义与条件定理，不是某个固定网络结构、状态维度或学习规则。q_P 不得把隐藏世界真值提供给策略。相同预测不保证相同编辑行为。高阶生成还须检验产物自身能成为后续作用及修订的合法输入；可表示程序不等于能够在有限预算中生成它。

| ID | 准入责任 | 条件 | 回归考题 |
|---|---|---|---|
| C1 | 生成精化 | 同类型入口、公开标记与真实后继可组合；局部执行与语义一致 | 同入口联合标记、后继与组合差；允许声明近似界 |
| C2 | 可及性与联合认识 | 策略只读实际可及历史；保留联合支撑、未知与证据身份 | 同边缘异联合、零质量、旧回执重绑 |
| C3 | 可变生成与真实信用 | 合法编辑路径；实际生效后评价；有限联合变化；连续或离散均可 | 同值异导数；未生效；非加性；真实后用 |
| C4 | 高阶生成与条件闭合 | 生成产物作为后续输入；公开分支、有效域、实际身份与组合 | 残留脱壳、联合反证、跨任务组合、合法失败 |
| C5 | 有偿代谢与再生 | 形成/验证/保存/调用/释放/再生进入共同账本；允许替代路径 | 少1单位拒绝；冷/热再生；资源竞争；补给截断 |
| C6 | 动态适配与持续执行 | 明确世界扰动、目标、安全、风险与恢复期限；策略实际兑现 | 变化界面、断供、重开、恢复秩；真实语言纵切 |
| C7 | 跨载体实证 | 至少两种不同表示通过同一合同与关键反例；计量真实成本 | 同入口同任务同预算；可核验精化映射与物理开销 |

## 4. 成立与生长必须分开
如果一个实现对完整声明的 G/I/R 合同及动态编辑提供足够强的精化，并且实现真实可执行的适配/恢复策略，则合同中已证明的性质可以迁移；不需要再为每种载体重造相同理论。若仅满足表达能力、导数或有限回归，则只有候选资格。自主学习、抽象、自催化与生长需要生成规则、可取得证据、真实资源、世界条件和可达性共同成立；不能从“能表示”推出“自然发生”。下一步通过两个实质不同载体的共同考题来区分结构依赖和载体不变量。优先利用已有有限作用代数与原生仿射体作语义参照，而不是宣称已比较两个完整生命体。

## 5. 来源
本账本实际核对总装 I、时间总装、三路总装的 REDUCTION_LEDGER / DELTA / README / CORE_COMPACT；原继承账本；V21.35 变化界面、fit、规划再生、有效域、共同组织的归档 README。CSV 逐行列证据定位。未全量读 V0–V21、未重跑全部测试、未编译 Lean。未修改原归档、现役身体、远端仓库。

### 已核对总装包指纹
- `Lifecore-theory-assembly.zip` SHA-256 `4b2afde127be945d9e6bf7cb7e57eea98b1a87b21339aca347966176285af9f1`
- `Lifecore-temporal-assembly.zip` SHA-256 `d1280ca5aec58da01bf0bc2d0a8b0c32c3acdebb1a5b9afcbaf64562dfdbb50b`
- `Lifecore-threeway-assembly.zip` SHA-256 `7125fff9b676d8c49509f1f194c88ae196f3826e8a9b305728f26fb75650c675`
- `研究继承与合流账本.md` SHA-256 `8bff825fc4a3f1a348db047a2197c7b6869d35f9e7620972f2345b656fba00d8`
- `MengLi-V21.35-body-world-fit-confluence.zip` SHA-256 `bd5bf7933dd407b0b5b094612bb65e3ea448af75ca4c0d7f30769375afb24ebb`（[V2135_CONFLUENCE.sha256](../../../research/lifecore_assembly/V2135_CONFLUENCE.sha256)）
- `MengLi-V21.35-changing-interface-confluence.zip` SHA-256 `bfeee49b6799a3cbbb50cc4364c54f22bccb8eb56ed1251fc798b7e6d64ab27a`
- `MengLi-V21.35-common-organization-material-confluence.zip` SHA-256 `6127933cd7d9803216c4580ede834ae64e9907578246256ad6c74ba53d80af9b`
- `MengLi-V21.35-paid-plan-regeneration-confluence.zip` SHA-256 `4167d3bb1f404a9bc8a4884263ad307f38ac8e4b6c82949f7c290956bf062e41`
- `MengLi-V21.35-policy-validity-region-confluence.zip` SHA-256 `b62396ef5d8bd9fb54122fd134d3c983a7cc78f2fd1e8970682bd4316c0d96eb`
- `MengLi-V21.35-adaptive-life-confluence.zip` SHA-256 `58a9d036edab6bfab09435ed8330dc76dcc67367f7f669924437a089e762fbad`（[V2135_UPSTREAM.sha256](../../../research/lifecore_assembly/V2135_UPSTREAM.sha256)）
- `MengLi-V21.35-life-continuation-audit.zip` SHA-256 `0896197d32da80557dd3ba2d93bca3fdd4a1dfe1b233b196bafdba30c7d88811`
- `MengLi-V21.35-public-long-use-confluence.zip` SHA-256 `6ca9b8b9d7339ee6d3698f796edcac666c7fef2f68783abfcfa17292de9bf2e3`
- `MengLi-V21.35-relational-compiler-delta.zip` SHA-256 `16ab1844c7dfc17d64af066bbac63c3b0b9de8c4d0ab35bde694c9e17356b7b8`
- `MengLi-V21.34-shared-source-growth-delta.zip` SHA-256 `ff98803db8197c73ce3421448bd3c6467aebfc48509cf3f5672c8d14b3e90737`
- `MengLi-V20.10-world-affordance-part1.zip` SHA-256 `fca7022903f940146bfcb85bcb42449c070da4b6f3d8d6305340cc1bba5f2b5f`（[V21.35 全包原装复验](../../../results/published/lifecore_v2135_full_rerun_20261213.json)：9 包 115/115 依赖指纹、16/16 V21.35 原装测试与审计全通过）

## 6. 本轮增量与远端基线（2026-12-13）
基于编码 AI 的 `21c830d224c21b8cdd895114e910750005b9f93f` 建立独立分支 `research/lifecore-assembly-ledger-20261213`，不改原研究分支。LC09 共同计算已验→实际接入已验：57次有偿后用在实际回执事务中读出；反馈改变34次修订选择，顺序流预测损失恶化，拒绝替换原政策。LC08增加事务验收，LC10/11保持原状态，LC19/21保持原状态。完整结果见 `Lifecore-online-assembly.zip`。后续直接继承LC12/13/14的检查点、规划凝结与有偿有效域，避免反事实冷复算；LC04/10/11的一般联合支撑与跨事务高阶对象仍需接合。每轮保留原反例及费用，CSV为主账本，Excel同步。

## 7. 本地接合与重开条件（2026-12-13）

三方提交已快进到同一条历史，并已完成条件在线形成与有偿维护接合。按 [总装实测及合同记录](README.md#一次求解留下什么) 接续。LC04、10、11 共同计算已验，LC12 实际接入已验，LC21 保持待闭合。向前保留所有相容解释的共同选项（并在零离线预计算下实现全生活流 92.53% 在线命中与租期淘汰）；向后凭 `DUTY_RESERVE=560` 保护低补给下的 4/5 原义务准时兑现，并以 `cond-birth`/`cond-maint` 实现多回执低费独立复核，查明逾半数单字节首用信号会被后续独立回执反转。逆序低补给多等、全冷启动罕见余额淘汰导致单步闭口下降、以及逾半数首用符号反转，均作为重开条件原样保留。LC23 两种数值实现通过同源核验，跨架构验收仍保留。

Phase 3 进一步消除审阅指出的三处结构裂缝：五份 V21.35 合流原件逐字节归档核验；**LC15 升至 `实际接入已验`**（`UnifiedMaterialBody` 以 V21.35 共同 `organization` 表统一 `'counterfactual'` 与 `'revision_scope'`，让 `first_common` 按 `prefix_digest`、`discover` 守卫与 `Step.pull` 动态预留真实筛域，消除硬编码 `560/24/3`）；上下文条件化证据 $\Delta_e(c)$ 自主识别 `init` 与 `history∧utf8` 负作用域并控制真实编辑轨迹，使顺序 `512/256` 全流损失首次优于 `base`（`5.413746 -> 5.412264`）并在 `512` 维持 `5/5` 原义务；V-GOB 求解与条件维护直接进入 `Sites.play` 真钱包（`2,512 -> 1,884 / 1,868 / 1,870`，`17,280` 拍零违约），并保留低补给 `256` `4/5` 义务、逆序全流均值微升（`5.450085`）与单步 `solve_fee == MAINT_FEE` 时 `1,870 < cold_billed 1,884` 作为 `LC18/19/21` 重开反例。

Phase 4 完成六份上游原件归档与全依赖原装运行核验、全操作事前预算精化，以及单一 `continuation` 生成质料合流（**LC13、LC14 升至 `实际接入已验`**）：
1. **历史原件恢复与原装运行分离（LC24 / LC13–17）**：`V2135_UPSTREAM.sha256` 补齐 `adaptive_life`、`long_use`、`life_cut`、`relational_compiler`、`V21.34`、`V20.10` 六份原件 ZIP，9 个 V21.35 包共 `115/115` 依赖指纹零缺失，16 条 V21.35 原装单测与审计命令（46 项 unittest）100% 原样通过，并原样保留 `v2134` 跨平台 BLAS `<=4 ULP` 浮点断言差异与 `v2133/dependencies.sha256` 未随包清单文本。
2. **全操作事前预算约束（LC19 / LC18）**：`StrictBudgetPartition` 以 `ComputeMeter` 在索引、BDD 支撑拆分、叶片求值、条件编译、守卫验证、留存与 `O(1)` 保守回退发生前强制扣减配额，消除事后 `min(escrow, fee)` 截断；中断已做功必入账、未覆盖支撑保持 `unknown` 并跨拍恢复（360 流 `121` 次部分树恢复），在全部 5 世界超越 `strict_org_cut`（`573 > 506`），并在紧资源 `scarce`（`37 > 6`）与 `expensive`（`70 > 56`）世界显著扩域（66 条流超越冷求解），同时保留丰裕世界维护开销使总计 `573 < strict_cold 622` 的重开边界。
3. **消去三器官分化与独立学习控制器（LC13 / LC14 / LC15 / LC09 / LC10 / LC21）**：`GenerativeClosureBody` 将反事实续算、义务规划与修订准入统一为单一 `Organization(kind='continuation')` 及真实 `Material.produce` 生产事务（消除 `lambda: True` 空门控、`MIN_FLOOR_MARGIN=200`、`34`、`ORG_SLOTS=4`、`MAX_OBS=3` 及 `eligible % (2*LAG)` 盲探针）；学习准入化归为仅依赖 $H_t$ 可测信念 $b_t$ 的 `LC13/14` 公开条件树规划与严格内点 `(0, 1000)` 凸区间合并，`discover` 严格保护未知单元（`G ∩ Unknown = ∅`），四掩码 Shapley 归因消除重叠编辑双算，被阻断编辑通过非侵入影子反事实打破自我确认闭锁。20 条闭环流中新闭合臂在 `512` 与 `256` 顺序/逆序下均达成 `wait=0` 与 `5/5` 原义务，`sequential 512/256` NLL 降至 `5.413067 / 5.411047 < base 5.413746`，`reverse` 消除此前微退（`5.449470 == base`；`180` 紧补给最低余额 `26 >= P.SAFE=16`、`wait_grants=2`）。外部固定 `DEMANDS` 与真实连续语言生活仍保持 `LC21/22` 待闭合。

Phase 5 修复三项运行时前提合同并完成 `LC16`、`LC17` 迁入合流（**LC16、LC17 升至 `实际接入已验`**，至此旧体接入已验层清零）：
1. **`ComputeMeter` 并入 `Material.produce` 与 `menu_sig` 价值版本安全（LC19 / LC14）**：`MeteredMaterial.produce_metered` 在 `emit_fn` 内部计量一切规划与 `discover` 搜索（零自由预求解，中断必入账）；`menu_sig` 绑定 `evidence_version` 与全分支有理奖励，[LifecoreRuntimePremise.lean](../../../lean/CGBAxioms/reviews/LifecoreRuntimePremise.lean) 形式化并单测验证 $Q_{\mathrm{old}}=-1 \to Q_{\mathrm{new}}=3b-2$ 反例，阻断跨价值函数误合并并重验作废 $b=750$。
2. **真产物继承、可变读切换与连续双语 UTF-8 切片（LC17 / LC16 / LC15 / LC22）**：取消手工编码折扣；`LC17` 经 `sympy` 多项式证明驻留 `rel:native` 使总矩阵乘法下降 28%（`4,280 -> 3,081`）、载荷下降 15.8%（第 10 轮切除后自然再生）；`AdaptivePort` + `interface_plan` 在 `cap: 3 -> 1 -> 3` 下 2 轮适应紧缩、3 轮恢复 3 块读取；48 轮不重置英汉双语 UTF-8 纵切完成 `832 B`、`6/6` 义务（耗时 `10.6544 s`、峰值 `272.2 KiB`），诚实保留首字节 NLL 与绝对费用高于固定 `8B` 及开放对话尚缺边界。

Phase 6 完成**单一当前运行体累计合流**（[unified_body.py](../../../scripts/witness/lifecore_kernel/unified_body.py)，不改 Phase 1–5 冻结文件、不增设 LC 编号）：
1. **单运行体同厂通过 Phase 4 + Phase 5 + Phase 6 合同**：`UnifiedLifecoreBody` 同时保留 Phase 4 多轮 `U.LEASE` `duty_plan`、`alt_state` 续算（13/10/3 次 `org` 命中）、四掩码 Shapley $\Gamma_{12}\neq 0$（6/5 次）与 `dense` parity（`<1.8e-15`），并在同一运行体上跑通 `LC16` 世界切换、`LC17` 原生减算与 `LC22` 双语流；账本新增`当前运行体累计覆盖`列（`[9, 8, 5, 2]`），`当前最高验收层`保持 `[3, 0, 8, 9, 4]`。
2. **`LC17` 原生替换与 `LC19/14/16` 运行时闭合**：取消 `_record_relational_work` 丢弃旁路，使认证规则直接进入原生 `refine()`（`retain`: `4280 -> 3081`，`slot.op` `147,552 B -> 124,184 B`）与 `recover_alpha()`（`4875 -> 2440`，`-49.95%`）；逐步计量嵌入包回放/域编译/`discover`，`IrreversibleBurnJournal`（`*.burn.sqlite`）在 SQLite 回滚与重开后仍据实扣回 `wallet=498`；`admit_edit` 调用时阻断过时 `evidence_version`（记入 `stale_policy_audit`）并按守卫覆盖全部单元求公共区间；`condition_interface_belief_v6` 修复 $n_{\mathrm{recv}}=\min(n_{\mathrm{req}},n_{\mathrm{cap}})$ 并隔离 `eof`/`changed`/`unavailable`。
3. **`LC22` 公平全字节前向 NLL 与诚实边界**：`byte_losses` 逐字节记录在线前向损失并取消 `len(data)%2` 人工源重映射（实测仅 `en_reader`/`zh_prose`）；48 轮 `832 B` 与等字节 `384 B` 对照下，`unified_full` 虽将原生矩阵乘法从 `4,080` 降至 `2,825`（`-30.8%`），但因宽块读入期间编辑更新更稀疏且叠加审计成本，全字节 NLL（`5.298039` / `5.309642`）与每字节费用（`17.375` / `17.909`）仍劣于 `fixed_8b`（`5.257992` / `9.276`），`LC22` 保持`待闭合`。
4. **形式化与全量回归**：[LifecoreCumulativeContract.lean](../../../lean/CGBAxioms/reviews/LifecoreCumulativeContract.lean) 证明 5 条累计合同定理（7 份 Lean 零 `sorryAx` `-DwarningAsError=true` 全通过），[test_lifecore_phase6_cumulative.py](../../../tests/test_lifecore_phase6_cumulative.py) 与既有单测合计 **96 项全部通过**，14 份已发布 JSON 内哈希全一致。

2026-12-14 进一步完成**未来用途联合决定求证、接触与修订合流**（[future_use.py](../../../scripts/witness/lifecore_kernel/future_use.py)、[future_use_study.py](../../../scripts/witness/lifecore_kernel/future_use_study.py)、[unified_body.py](../../../scripts/witness/lifecore_kernel/unified_body.py)，不改 Phase 1–6 冻结 JSON、不增设 LC 编号、保持 `[3, 0, 8, 9, 4]` 最高验收层）：
1. **统一未来用途公开菜单（LC02 / LC04 / LC09 / LC13 / LC16 / LC21）**：在同一受预算约束公开后续菜单下协同决定向内重查历史、向外提前接触/等待以及是否采纳参数修订，接入 V21.35 迟揭晓需求先验（`0.065` 切换率）与 `LC16` `cap: 3 -> 1 -> 3`；目标区间逐字节 `score_curve` 先求和后截断消去首字节评价 10/25 次异号翻转，`envelope` 与 [LifecoreFutureUse.lean](../../../lean/CGBAxioms/reviews/LifecoreFutureUse.lean) `public_stop` 在共享未知效应抵消时立即停算并保证单步菜单选择一致。
2. **原子身份对账与全路径冻结报价（LC06 / LC08 / LC19）**：`lease` 通过 `step_id` 与 wallet 同事务提交并按 `due_after` 补扣未清差额，消除 `commit-after` 强杀重开双扣（`commit-before: 3979 -> 3973 -> 3973`，`commit-after: 4018 -> 4018 -> 4018`）；同步修复空规则误报权利资格、2 维常驻 Jet 历史重读双预留及 `choose_read_blocks` 与 `contact_fees` 选宽/发单报价一致性（`lifecore_phase6_cumulative_20261214.json` 保留作 `01e0168b` 历史对照记录）。
3. **双补给对照与诚实开放边界（LC12 / LC18 / LC22 / LC24）**：标准补给（`360`）将历史重算由 `225` 次降至 `92` 次（`-59.1%`，`173` 次区间命中，`29` 次重查改选，流哈希与 `<4e-15` 复算一致）；紧补给（`430 / 190`）将省下计算转化为 `+4` 项额外履约（`retain 91 > cut 87`，均守住 `18/18` 原读出义务），同时诚实保留 `never`（`94` / `268.46 > 254.24`）及第 3 条日程局部负编辑增益（`-0.0915` / 紧补给 `-0.42485`）作为 `LC15/18/19/21` 开放边界；全 8 份 Lean 零 `sorryAx` `-DwarningAsError=true` 编译通过，[test_lifecore_future_use.py](../../../tests/test_lifecore_future_use.py) 与既有回归合计 **106 项全部通过**。

2026-12-14 进一步完成**合法前缀取商、三选一有偿形成与共同覆盖见证元形成**（[lifecore_future_leases_20261214.json](../../../results/published/lifecore_future_leases_20261214.json)、[lifecore_formation_20261214.json](../../../results/published/lifecore_formation_20261214.json)、[lifecore_coverage_20261214.json](../../../results/published/lifecore_coverage_20261214.json) 及其紧预算对照，保持 `[3, 0, 8, 9, 4]` 最高验收层与 `[9, 8, 5, 2]` 运行体覆盖）：
1. **前缀取商默认替换与三选一形成（LC03 / LC11 / LC12 / LC15 / LC18）**：`prefix_scores` 与 `omission_bound` 将已求证曲线零损失压缩为至多 3 个有理前缀读数（已解载荷降 `76.21% / 75.42%`）；`_formation` 将 `skip / later / now` 三选一（\(V_{\rm now}-V_{\rm later}=L[pmk-(1-p)hR]\)）提前至首次付费前执行并修复显式 `prior` 双计费及全退路无偏 `scope_counts`，同时记录“仅缓存获胜答案域（`grow` `1,075` / `1,107`）因答案切换反贵于无状态直解（`903` / `663`）”的关键负结果。
2. **共同覆盖见证与元形成门控（LC04 / LC06 / LC14 / LC19 / LC20 / LC21）**：`compile_coverage_witness` 与 `verify_coverage_witness` 按初等标记位掩码包含自动凝结最小门槛共同支配元（`[need_slack, ceiling_slack)`；无单支配元时保留精确 Pareto 前沿而不造幽灵行动），并由 `meta_check_worthwhile`（上界停算）与 `meta_should_condense`（体制寿命净收益）约束判断自身；标准档 `cover` 仅编译 `3` 次即命中 `135` 次（含 `65` 次相邻结果翻转与 `124` 次跨选复用，跨越全部 `3` 类选择），形成总费降至 **`534`**（优于 `grow` `1,107`、切断 `1,116` 与域无关直解 `cover_direct` `663`，生活总费 `32,893 < 33,022 / 33,466`）；紧预算形成费降至 **`477`**（`< 542 / 798 / 909`）且完成 `91 > 90 / 89`，同时诚实保留 `never`（`94` / `268.46`）与第 3 种子负编辑增益。
3. **Lean 与回归核验（LC24）**：[LifecoreFutureUse.lean](../../../lean/CGBAxioms/reviews/LifecoreFutureUse.lean) 累计 14 条定理（含 `dominating_witness_iff`、`tier_validity_sound`、`phantom_union_strict_gap`、`meta_rule_amortization`）连同全部 8 份 Lean 零 `sorryAx` `-DwarningAsError=true` 编译通过，[test_lifecore_future_use.py](../../../tests/test_lifecore_future_use.py) 与既有单测合计 **115 项全部通过**。

2026-12-14 进一步完成**统一组织生命律（剩余继续价值与事件止损折叠）及预注册留出/三世界适应核验**（[lifecore_renewal_20261214.json](../../../results/published/lifecore_renewal_20261214.json)、[lifecore_renewal_tight_20261214.json](../../../results/published/lifecore_renewal_tight_20261214.json)、[lifecore_renewal_heldout_20261214.json](../../../results/published/lifecore_renewal_heldout_20261214.json)，保留 [GEMINI_RENEWAL_HANDOFF_20261214.md](GEMINI_RENEWAL_HANDOFF_20261214.md) 只读与历史 JSON 逐字节不变，保持 `[3, 0, 8, 9, 4]` 最高验收层与 `[9, 8, 5, 2]` 运行体覆盖）：
1. **统一残余继续价值与 V21.9 精确 DP 等价（LC04 / LC05 / LC06 / LC12 / LC15）**：`solve_renewal_cut`、`scope_residual_value` 与 `folded_wait_value` 以单一 \(D_h(m)=Q_h^m-Q_h^0\) 同时支配新生 `use_case` 三选一、既有组织多读存留/释放以及 `future:renewal_method` 自身凝结存废，`audit_v219_dp_oracle` 20 项对比精确差为 `0`；`empirical_postuse_distribution` 严格仅读已结算有偿 `_use_replay` 回执且受 `Step.pull` 基线与有界冷探索约束。
2. **七臂对照、非加性审计、留出适应与诚实边界（LC09 / LC16 / LC18 / LC19 / LC21 / LC22 / LC24）**：标准档 `renewal` 将 `future-rent` 由 `cover 784` 降至 `128`（`-83.7%`）、零边际读用由 `135/178` 降至 `6/20`（`-95.6%`）、总费 `32,536 < 32,893`，紧预算保持正编辑增益 `+0.3639` 并通过 `w0=476` 切断及 3 次自然分叉验证跨组织因果踏脚石；同切口两组织删除实测非加性 \(\Gamma_{12}=-1255261/7812500000\neq 0\)。预注册未见 UTF-8 切片（种子 `335/435/535`）与 `dense_return` / `sparse_return` / `bursty_tight` 均通过（`sparse_return` `+0.0251 > cover -0.0790`）；同时诚实保留 `never` 在固定 `price=1/256` 下总分领先（`290.95 > 285.92`、紧 `268.46 > 230.53`）及紧预算为保护基线触发 `bstop=11`（完成 `85 < 91/94`）作为重开边界。全 8 份 Lean（[LifecoreFutureUse.lean](../../../lean/CGBAxioms/reviews/LifecoreFutureUse.lean) **18 条**定理零 `sorryAx`）`-DwarningAsError=true` 与 **123 项**回归单测全部通过。

2026-12-14 进一步完成 **Stage A（[CONTINUATION_STAGE_A_20261214.md](CONTINUATION_STAGE_A_20261214.md) · [lifecore_continuation_stage_a_20261214.json](../../../results/published/lifecore_continuation_stage_a_20261214.json) `39b1be76697b`）**：以 `_sign_program` 统一签约、`p0_reserve` 仅保基线、扣费下界 `wallet - escrow` 求解、`avail_exec` 无挤压公开分支直行与 `IrreversibleBurnJournal` `authorized/escrow` 事前预授权，消除精化失败取消已支付晚读及求解/执行不一致。非续存 `never`/`cover` 逐字段零改动；开发紧 `renewal` `85/230.53 -> 92/258.46`、留出紧 `90/250.55 -> 93/263.30`（`late_refused_wallet=0`、`p1_rejected_after_fee=0`、`6/6` 原义务全保）；[LifecoreFutureUse.lean](../../../lean/CGBAxioms/reviews/LifecoreFutureUse.lean) **22 条**零 `sorryAx` 与 **130 项**单测全过（`never` 总分领先与 Stage B/C 待闭合边界保留）。

2026-12-14 进一步完成 **Stage B/C（[CONTINUATION_STAGE_BC_20261214.md](CONTINUATION_STAGE_BC_20261214.md) · [lifecore_continuation_stage_bc_20261214.json](../../../results/published/lifecore_continuation_stage_bc_20261214.json) `1b2c1d9f88f7`）**：新增独立精确 `Fraction` 两阶段联合神谕 [joint_public_oracle.py](../../../scripts/witness/lifecore_kernel/joint_public_oracle.py)，在 `H ∈ {1,2,3} × revoke ∈ {False,True}` 上与上游 V21.9 `contract.py` 及 `solve_renewal_cut(exact_joint=True)` 实现 `6/6` 零误差对齐；移除先贪心选 `p_br` 再算未来（B2 活体执行 `branch_policy` 选 `en_reader/later` 而非贪心 `zh_prose/skip`）与新生/幸存残值相加（B3 合并单一后继状态 + 跨作用域耦合重估，通过冗余/互补/资源竞争/跨作用域成本协同/替换冲突 5 类反例），明确区分四类剪枝（`infeasible/dominated/upper_bound/budget_unexplored`）并在中途耗尽时保 `best_plan ≥ P0`；拆分生存证书 `structure_digest` 与 `value_digest`，命中编译结构时按当前后验精确重算 Bellman 价值，三随机种子（`35/135/235`）五轴审计 `32` 次命中五轴失真全为 `0`。全 8 份 Lean（`LifecoreFutureUse.lean` **27 条**零 `sorryAx`）与 **135 项**单测全过；诚实保留 `renewal < renewal_once < never` 与标准档全行动联合评估总费增加（`32,536 -> 33,501`，租金降 `128 -> 113`），长视窗明确标出拓扑编译+小规模耦合边界，不冒充全局精确枚举。

2026-12-14 进一步完成 **Stage D/E/F（[CONTINUATION_STAGE_DEF_20261214.md](CONTINUATION_STAGE_DEF_20261214.md) · [lifecore_continuation_stage_def_20261214.json](../../../results/published/lifecore_continuation_stage_def_20261214.json) `8f3a4f9d2578`）**：Layer 1/2 构造性模拟证明 $\Pi_{\mathrm{once}}\subseteq\Pi_{\mathrm{repeat}}$（10 组精确配置 `10/10` `sim_diff=0`、`20` 次显式释放、`6/10` 组严格优势 `V*_repeat > V*_once`），Layer 3 全 27 条续存流 `1,296/1,296` 拍全保底线（`late_refused_wallet=0`、`p1_rejected_after_fee=0`、`late_after_exhausted=9`），Layer 4 净值代数分解与五类使用事件确认实盘 `renewal < renewal_once` 源于治理求解现金开销（`Δgov = +585 ~ +868`）及紧预算余额停算而非模型缺策略或执行失配；Stage E 在 `w=490` 同 `reuse='renewal'` 纯调用权切断闭合 Tier 1（`body:16` 形成资格）并如实记录 41 拍续跑 Tier 2/3 未闭合及既有分叉重归类为 `cross_birth_policy_trajectory_divergence`；Stage F 核实 63 条 7 臂配对流中 `never`/`cover` `12/12` 逐字段零回归、紧预算 `renewal` 改善（开发 `85/230.53 -> 88/242.68`、留出 `90/250.55 -> 91/254.60` `bstop=0`），诚实保留 `never` 领先与全部原 LC 验收层级。全 8 份 Lean（`LifecoreFutureUse.lean` **33 条**零 `sorryAx`）与 **138 项**全量单测通过，`10/10` 内部哈希与 `11/11` 历史发布 JSON 零改动。

2026-12-14 进一步完成 **Stage 1–3 历史合流与统一求值收口（[HISTORICAL_CONFLUENCE_20261214.md](HISTORICAL_CONFLUENCE_20261214.md) · [lifecore_historical_confluence_20261214.json](../../../results/published/lifecore_historical_confluence_20261214.json) `28cf92c7cb8f6bbd`，基线 `58c33a7c`）**：在唯一 [UnifiedLifecoreBody](../../../scripts/witness/lifecore_kernel/unified_body.py) 上以单一 `_post_reveal_step`、`_compile_scope_structure`、`_build_exact_lattice_options` 与 `_eval_scope_lattice(exact/interval)` 消解重复求值链并补全精确经济界与全局 `w_min` 停算（`180` 冻结切口：`127` exact 全等价、`10/10` 独立无停算稠密 DP 核验经济停算、`41` funded、`2` `pre_frontier_exhausted` `upper_bound_known=False`）；落实 `verify_partition_guard` 付费分区守卫、`safe_fallback` 与严格计时隔离的 `_shadow_audit_inputs`（`19+7` 零偷窥审计：`same_terms=true` `12` 命中 / `5` 未命中 -> `3` 再认证成功 / `2` 预算耗尽安全回退、5 轴影子 `15/17` 与 `post_class_eq 17/17`；`same_terms=false` `0` 假命中 / `6/6` 再认证全轴通过），同步保留 `38/38` GOB-12 `real_path_equivalence_witness`（`13,419==13,419`）、`20/20` V21.9 oracle 零误差、两作用域神谕（次可加 `-126` / 超可加 `+2`）与全额计费 V21.32 休眠租约（`2` 命中 / `105` 唤醒 / `0` 误跳）。27 流 `6/6` 全保且 `never 9/9` 与 `58c33a7c` 全同，9 流合计 `renewal 790.5633`（较 `58c33a7c +1.08173`，$\Delta V$ 精确分解零误差），诚实分级标注各原型处于 L3–L5 且保留 `never`（`834.8398`）领先与 `w=490` Tier 3 未闭合；全部 **8 份 Lean**（[LifecoreFutureUse.lean](../../../lean/CGBAxioms/reviews/LifecoreFutureUse.lean) **51 条**零 `sorryAx`）与 **154 项**全量 pytest（`667.05s`）及 **31 份**既有 JSON SHA-256 校验通过。


## 2026-12-16 当前接合面：已有合同不再重立
用户指出自催化、高阶生成、持存/代谢、生成闭包反复被提为新缺口。纠正：理论职责、有限共同计算、实际接入、同体全量验收必须分别裁决。旧CSV保留最高验收层（及历史证据）直到累计门槛通过，本节是原合同的当前执行入口，不另立LC、不重编号、不替代原账本、不把等级分布当真实完成百分比。当前有完整联合局部原生证据的参照体为7f00a4008efae72ae4016c3b5d7f48fb0c221693，终止影子候选0fb98d4a未整体采纳。原研究不再因换窗口或尚未达到一般性目标而重开。
| 已有职责 | 直接继承的实际计算/证据 | 只剩哪条接口或反例 |
|---|---|---|
| LC06/11/12/15，生成闭包与持存/代谢 | 原GOB付费Step.pull、V21.33实际后用、V21.35共同Material；现役checkpoint_material.py: fulfill/condense/regenerate、future_use.py: solve_renewal_cut / scope_residual_value / folded_wait_value；五代真实收据链。V21.9 DP和V21.32原释放/再生oracle CI49697104755已复验，保留stock_economy_profitable=false | 现役 ordinary postuse_credit 的可选出生/释放还局部使用obs_index与租期；不能重造另一套价值函数。自主再生入口仍显式触发，需在已存在真实世界用途与义务保护下接入原已证价值比较；物理存储成本与未见世界验证另列，不等同基础机制未成立。 |
| LC18/19，自催化与有偿资源 | CI49714008214/49714499865同一现役体中，53轮钱包3226/268跨真实324门槛出生alt:101:0，实际后用独立省192，独立净出版省1667（同外部经历/损失/信用/履约），混合种子41/67等质净省2204/2649；原网络密度与负世界已记录 | 第三代独占资源促生与多代净值、世界关系适配待证；1667被补给全吸收。不是再次证明第一次复用或第二代出生。保留顺序负结果、物理费率未证。 |
| LC20，高阶生成 | 原GOB Program.word与条件生成、V20.8/9、现役共用证书、实际父代/后代收据；联合原生已有方法出生、后代消费及实际参数行为对照 | 一般高阶概率部分性精化另列；当前精确因果边要区分真实输入与宽泛consumes。不能把谱系或同一方法在冷路径也能产生，当作该组织必需的证明。 |
| LC21，在线学习闭合 | 旧38+48连续同DB原生192/193回执记录、真实后继修订，现役六臂同出生链 | 只处理实际新出现的质量/费用反转、以及如何用旧价值合同决定生成方法的采用与再证；自然语言原件、主动与普通全继承仍有阻塞，不重新设计学习器。 |
CI49715200963 reverse68 已完成：同一资源出生链方法切断在body:110准确匹配前缀，真实参数-0.4757170293584133不变 vs -0.5691718453334952修订；完整体省1但NLL5.535628劣于切断5.534305。获取切断同真实机会前缀，完整体费用少1506、字节1344/1312、共1312字节预顺序NLL5.536423214/5.536684384，历史不同，仅为实际开放生活结果，不是等质净费或留出泛化。body:108根方法在完整与仅后用切断的digest完全相同，而出版切断没有该次方法出生；不能因此断言后继方法独占依赖于该次复用。83轮当时仍在运行。旧“方法有用”的语义合法性不可替代长期净质量。
CI49715766246终止影子候选四对均执行完成，320局部条件全等，120终止条件；顺序83净省42、批正序83省205，所有语义轨迹一致；逆序68/2048省489、外部回执/信用/损失/履约一致但内部证据不同；逆序83/4096反亏275且NLL5.528084->5.523366、历史不同，故保留候选分支而不将其直接升为累计基线。出生数22/25/9分别归零，不能用出生减少代替全局经济。明确剩余一个原生入口：org后缀更新即便终止仍发布后继，实际是否还被其他合法消费者使用需按已有Material/Step.pull验证，不重造持存理论。
实际累计验收调整 fe33bb6b55f13082dfb315b4008ad8a552d671fb：directed/inherited两组从过时c04a8c76转到已联合验过的7f00a4008，保留旧历史经济试验的原pin与恢复资产校验，不改原测试断言。未验的终止影子候选不提前成为累计基线。当前原双语语料和V19.7远端审计资产仍缺；未声称新全量通过。旧CSV/XLSX不改层级或数据，当前进度按本节明确的证据与剩余接合面解释；后续通过累计门槛再同步正式账本两视图。
执行纪律：开工必须指出具体旧合同、原生函数或消费边、未满足的反例及完成标准。已经实际接入且无重开反例的部分从待办剔除；历史理论不重复推导。新世界依W1–W7（见LC18_19_21_WORLD_TRAINING_PROTOCOL_20261215.md）。一次只证明相应因果边，不叠加非独立边际费用；不以持续重复的小实验冒充合流。下一接合重点为旧共同继续价值在实际学习方法的持存/撤销上的复用，与普通/主动入口共享；先定位代码和历史证据，不另造调度器。V21封卷不启V22。


### LC06/12/18/19/20/21：共同首用价值进入真实结算（2026-12-16）
本轮只接上一节剩余的一个实际入口，不再推导生成闭包或寿命价值。原 V21.33 实际后用与 V20.9 首用比较，已在 checkpoint_material.first_use_projection/observed_first_use 中实现。显式 regenerate_checkpoint 已消费此价值，真实 fulfill 在同一恢复产物上却仍直接走 condense，两个入口独立决定出版。其共同的单次后继合同（固定未来接触历史，无中间出生，仅费用对照）中，若工作 w 已在当前真实义务读出支付，恢复费用2w为两臂共同沉没成本。原三类质量 b=新旧均有效、n=仅新有效、m=均不有效或无首用，M=b+n+m，冷工作W。原主动再生价值 D=2[(W-w)n-wm]/M-archive；已支付恢复的出版价值为同一D+2w。公共质量、旧种子真实性、有效租期及所有费率不变，历史Gap仅为历史策略下已履约间隔经验分布，不冒充潜在未来需求。不能将此单次费用值直接当作一般scope_residual_value或多代净收益。
实际源码 eab5036622e14c33af79f317ee22cfd7561e1ae0 将原 paid compare 提取为唯一 paid_first_use（原已付冷前缀、估计、计费、Step.pull、跳过/出版判断），first_use_projection 加 recovery_paid 参数，仅增沉没成本差；原再生合同/default 仍保留。9f8a8fe70b4a7ec4d2d4d166600ce1d3319383d7 将真实 fulfill(..., first_use='history'或原公开分布) 接入同一入口，已有checkpoint policy、rank1、非cut才启用；已经认证同front的产物不再出版。先实际履约并取得恢复结果；可选比较和出版保护同一tail，不够预算或无支持不阻断原履约；仍按原有偿计算、archive费和burn核销。显式旧默认保留作回归臂，不新设组织或预测模型，不称全自动价值策略已启用；候选继承0fb98d4a终止影子候选，尚非已验累计基线。普通alt_state/edit_policy全部持存入口未统一，本轮不宣称已接通。1bc19ffcdf969640fe92d25c27bba4f44557c6ab 扩展原5000组费用代数检查（不是新增独立样本）及真实fulfilled skip/duplicate/birth/authentic/ledger测试。验收1e6da6083d59ba108824bf9a3e1d1cf6ee37f407/2ddca0cffcbfaaf45f2b2aa485a56b954ebc0a97，CI49716954951 queued：原first-use定向全组及四世界成对生活，同pin两臂，唯一不同是实际履约是否消费旧history首用合同。计全费用、预测、信用、真实外部义务、出版和quote；不凭代数宣布经济改善。新事务强杀重开尚需独立验收。无新增器官、无新LC、无等级提升。
CI49715200963 六臂两个嵌套horizon均完成。83轮方法切断确实修订，完整体节省1但NLL5.518549劣于切断5.516999；同一真实机会前缀切断一次获取，完整体全费少1508，字节1736/1704，1704共同offset前序NLL5.519028568/5.520463526；68轮差1506，两者都是同一出生链的开放经历结果，非匹配等质估计，不可叠加。根方法在单次后用切断臂与完整臂digest相同，出生切断无该次根方法；明确区分直接生成依赖与历史资源作用。继续保留W1–W7世界合同与负例。此前六臂验证的第二代净出版1667不是新第三代。全继承原资产阻塞未解除；本轮无全量通过声明。

### LC06/12/19/21 共同后继保留现有合法做法

沿用 V21.33 已结算用途、V20.9 实际后用收益、GOB 的 `Step.pull` 与已有生产收据。`LifecoreFutureUse.formed_best` 比较具有同一个后续收益的候选做法，`form_region` 需要有效上下界才可裁掉候选。当前首用估价只用已履约间隔。样本空缺时没有用于裁决的价值区间，同一个已恢复产物仍可能供下一次履约和普通反事实使用。

本地以 `8b6c7528` 为基线继承 CI49716954951 的原文件流、供给、义务、公开选项和调用顺序。每对在 `use:3` 首用报价已扣 2 单位、发布前核对同一事务及 burn 账本，两边只改变是否调用原有已授权出版。原生修订在 `paid_first_use` 保留缺证状态。对已完成的外部义务，无首用证据时沿用原 checkpoint 出版选择，仍用原 `Material`、父产品和尾部资源保护结算。仅为估价而发起的显式主动再生，在无证时仍返回原公开 `skip`，沿原路径结算已耗计价。证据支持的负值、预算不足及已有同前沿产品仍走原判断。这项改动保护的是已可执行的共同后继，联合消费者的完整净值还需用现有继续价值进行核对。

四组单次发布消融中，顺序 4096 多付 71，批次正序 4096 少付 851，逆序 2048 和逆序 4096 各少付 1,141。每组外部接触、逐字节损失、信用和按期履约数相同，内部证据及读出数值的浮点轨迹按原断言核验，保留分歧。四组的 `use:9` 均用收据明确指向 `use:3`，恢复含读出费从 614 降至 410；普通反事实还直接从同一可用版本前沿起算。与更早的显式 checkpoint 默认臂相比，保留发布仍多付 20 至 38 计价单位，说明现有比较的治理成本仍要进入同一后继评价。接续使用 V21.35 有效域和 GOB 已付后继的证明复用，使一次已经取得的共同适用结论能继续决定值不值得买下一次证明。完整后继先共享真实消费与资源义务，再求联合净值，保留顺序世界的反例。

本地原生修订在四条完整文件流中逐项复现单次保留臂的接触、损失、信用、证据和义务轨迹，以及全账本费用。10 项定向、18 项继承合同、4 项原有进程退出检查通过。沿用原政策默认与原 LC 等级。 [配对结果与收据定位](../../../results/published/lifecore_shared_continuation_publication_20261215.json)

### LC06/12/19/21 共同后继的资源反求与净值

继承 V21.35 `paid-plan-regeneration/regenerate.py` 的整条后继反求，`policy-validity-region/region.py` 的同形适用条件，以及 GOB-8 `paid_organization.plan` 的先授权、实际计费和 GOB-13 `effects.py` 的共同后缀。从原生 `paid_first_use` 扩展公开合同 `CheckpointContinuation`。每项质量对应同一组公开目标，分别给出保留当前产品和发布新产品的后继词。原生义务读出、普通反事实的构建费和主动再生复用 `checkpoint_effect`，发布、恢复、扣费和收据仍经现有 Material。整条后继在同一笔预算中反推，跨分支取共同可承担需求，义务保护作为词末端。联合净值计算同一公开分布下两条完整词的费用差，扣除生产和比较费。已履约的恢复费在两边都已付。无偿混用不同目标、同词重复目标、过期的绑定和只看期望值的破产尾部均有明确拒绝条件。

一次交易内，守卫、扣费和后继现金需求相同的证明只反求一次，仍付每次绑定成本。存量 Material 的报价收据写入前沿、父发布收据、词签名、联合价值和两个入口需求。两个完整后继的可承担性分别核对，仅出版能履行声明后继时按可行性选出版，两者均可承担时按净值选取。本次合同精确到固定公共目标、有限有序的现金效果与相同目标收益。词由公开调用者提供，时间上的新授予、适用域检查和实际义务仍由各原生事务执行。当前证明跨此次公开分支共享，跨事务持存仍沿已有机制逐项接合。经验 `history` 入口仍按原合同运行，顺序流不同费用结果保留。

原生验收在同一数据库走真实 `fulfill` 和 `regenerate_checkpoint`。三类后继各自的费用差均低于出版费，合起来得到毛净值 9，付比较费 3 后实际发布。复测联合值为 101 但末端资源不足的分支会拒绝出版，反向情况则保留唯一可履约的分支。11 项定向和 18 项继承测试通过。四条原文件流以 `history` 入口复跑，逐条匹配上一轮的单次保留臂，顺序 4096 多付 71 的对照继续保留。 [联合估价及真实出版收据](../../../results/published/lifecore_joint_checkpoint_continuation_20261215.json)

### LC06/12/18/20/21 从已结算消费生成后继词

继承 V21.33 读取真实持存种子、LC12/18/20 的实际生产收据绑定和 GOB `first_use` 的有序依赖。普通反事实通过原 `starts` 菜单携带获证的归档产品，实际选择和读取该前缀后把同一 `parent_product` 写入原 post-build 收据。重叠租期选择较早产物时携带实际选中的旧绑定。履约和再生沿用原生收据。反事实仍由原有适用域和共同前缀选择约束，记录依据是实际产品身份和执行结果。

`settled_checkpoint_successors` 沿有界的已结算账本前缀生成已兑现后继词，调用者只给出版收据和可观察截止点。履约需要已完成的义务，反事实需要同读者、编辑和前沿的 observed 证据，再生需要相联的出版收据。中止、仅扣费及暂缺出版的计算无完成后继资格。扫描和逐项核验通过原 Material 的 post-proof 收费，截断明确标记不完整。这里生成的是已执行的直接后继和首次真正使用，作用域为已关闭的真实收据区间。它提供下一轮生成候选的证据入口，前瞻公共支持和候选替换的语义等价仍须由现有合同验证。

两对 36 轮原文件流，同源、每轮补给 2048，外部考卷在各臂第九轮履约后都请求一次原生再生，并对首次出版单独做保留/切断。保留臂在逆序、顺序分别观察到 6 和 2 次前缀反事实、1 次履约、1 次再生，均指向 `use:3` 的确切收据。在各自相同的外部接触、逐字节损失、信用、5/5 按期义务下，完整生命费用分别节省 1,345 和 133。重开后分别另付 9 单位核验并组成实际后继词，单侧计入这笔核验后差额为 1,336 和 124。原顺序流 −71 的合同对照保留，新增条件含受控再生。12 项定向及 18 项历史继承回归通过，无 LC 等级变动。 [实际后继与费用](../../../results/published/lifecore_settled_successor_word_20261215.json)

### LC06/12/18/20/21 已兑现后继参与下一次有偿生成

复核前项：`share_joint_words=True, overlap_checkpoint_leases=True`，只切 `use:3` 的 condense，逆序 42674/44019，顺序 50938/51071。票据、逐字节损失、信用相等；两组各两笔履约导数有浮点差，最大 8.33e−17。反事实按实际 cut（可能不同于 lease.version）、编辑是否施行及联合证据核对，恢复与再生核实费用及父收据。

`first_use='settled'` 可选接入履约及主动再生。沿当前认证种子的父发布到该种子出版的有界区间取样，按同一后缀工作量、惰性前缀、双侧有效租期和载体再绑定。按原计量付扫描、验证、重绑定和联合反求费；旧目标只标识一个条件工作量情景，不授予新义务或未来收入。沿 V21.35 的提议与适用域分离原则，反事实实际执行与报价共用 build_cash，分开原四路准入守卫与共享重放实付。截断、无绑定及域外不当成零需求。无新持久库。

[六臂原生结果](../../../results/published/lifecore_settled_checkpoint_study_20261215.json)：`python -m scripts.witness.lifecore_kernel.settled_checkpoint_study`。各 36 轮，补给 2048。统一在 use:9 后请求再生，use:10 已履约未出版，提供 regen:20 机会。旧 history 和同价只计义务收益均跳过；同价臂保留扫描、证明、两侧支付资格，只切最终价值中的非义务贡献。联合臂实际生成，逆序/顺序估计净值 +244/+112，后续 30/5 次反事实取用。逆序费用 42758 对 history 44020、同价切断 44033；顺序 51018 对 50151、50160。同日程三臂票据、信用、逐字节损失、义务行完全相等，各 5/5、无等待补给。

顺序负例：body:45 已用新前缀，1224 对 1261；到 body:53，起点 20 的联合守卫 3264 可达，冷起点守卫 5304 超过上限 4096，实际联合 1499 对单路 884。最终联合观察 21 对 20。下一接点是共同后继中随资格变化的菜单和真实后用；固定后缀估价不能裁决新获得的联合证据是否值得。保留候选，不改默认及 LC 等级。`tests/test_lifecore_phase6_cumulative.py` 全 33 项通过，`lean lean/CGBAxioms/reviews/LifecoreSettledCheckpoint.lean` 验证共享费用界、单用与多用反转及守卫反例。

### LC06/12/14/18/19/20/21 可达菜单与三类原生组织（2026-12-16，基线 66177b1f）

`unified_body_type(..., native_renewal=True)` 是研究候选。`NativeCut` 把当前钱包、资格、保护尾和带公开回复的实际 Step 词编入 `solve_renewal_cut → _compile_scope_structure → _eval_scope_lattice → _visit_layers`。各侧按实际付费后的存量独立生成可达菜单，每种回复都要有可行续行；相消势保留必付负值。共享访问递推，原 proposal 的专用搜索及停止证书仍独立。`joint_public_oracle.native_menu_oracle` 仅离线穷举。六项测试覆盖固定词退化、菜单扩张、共同钱包挤占、无收益、资格及多回复。Lean `LifecoreReachableRenewal.lean` 通过。

- 检查点：已闭合的最近一段有偿消费仍只是一条条件工作量，不是校准需求分布。重绑后在原联合构建旁开放单路，已恢复出版及主动再生使用各侧可付菜单。实际构建用同格历史成功配对、去重经验质量及后续采用/跳过的条件菜单替换有钱就联合；无配对支持沿用首次探测。公开估值价格 1/256，估值不入实收。租期、认证、重叠种子和未决保护继续由原域控制。
- alt_state：已关闭租期内的同类观察频次提出一次复访，比较付费出生、重证与续用；现有 first_common、实际后缀、摘要和到期释放保留。edit_policy：原证书先验合格后，再按各来源最近一笔绑定 credit 的实际证据裁决续用或撤销，编译结束统一替换，调用仍核证据版本。三类共用有偿菜单；物理容量逐出、硬失效、首次无支持回退仍属各自入口，未实施全体组织任意子集共同重排。

[五臂与逆序核验](../../../results/published/lifecore_reachable_renewal_20261216.json) `python -m scripts.witness.lifecore_kernel.reachable_renewal_study`。36 轮顺序 A 旧历史 50151；B 仅 body:53 单路 49815；C 旧联合 51018；D 同付费保留四路原读数、仅下游改用单路 gain 51018；E 仅该拍开放共同求值 49818。B–E 事实前缀相同；A–E 终点 ticket、credit、byte_losses、obligation、medium 相同，5/5。884→544 节约340；544→1499 多955；E 支付3，支持1，选择单路。C/D 策略及采用无差。逆序30、顺序5笔构建均经已结算收据查到 observed；离线核验不计入身体费用。

[83轮六臂](../../../results/published/lifecore_renewal_life_20261216.json) `python -m scripts.witness.lifecore_kernel.renewal_life_study`。W1–W7 沿用世界协议，顺逆两日程、每轮4096、53轮起每轮两次公开机会、14/14 无等待。逆序原体→候选 194725→193129，逐字节 NLL 5.518549→5.518483，1736 B；顺序 201777→194576，5.468448→5.466621，1936 B。两组历史均改变，为组合效应；末钱包逆序497/497、顺序583/582，节余未形成新增购买力。逆序 body:107 出生 alt:101:1 收据633，108按相同摘要消费639。无独占多代净再生产或独立未见迁移结论。

逆序原体 body:110 同前缀只切跳过决定，NLL 5.516999，旧负例保留。候选在 body:50 用 body:47 与50 两份实收撤销跳过策略（293），实际编辑第49版；随后乱序 body:49 新证据使策略再生（297），body:52 再采用新编译版本。仅把47在该次续用中的取样换回上一实收，同前缀转为跳过，第49版参数不变。两侧 body:56 均为第49版付10再生产；当前取样较对照多91，NLL 高0.000446。功能生效、选择有害，保留反例。

本地五文件 113 通过、1 失败：`test_stageE_same_cut_stepping_stone_and_three_tier_tracking` 的 w490 期待 hit；单独以 66177b1f 原始四模块复验同处失败。原历史两级见证和断言保留，未上调 LC 等级。


### LC14/18/19/20/21 共同已结算证据与实际跨事务证明消费（2026-12-16，继承 a14fb2a0）

沿原合同直接接两类实际重复，不另立价值管理器。f1fa7d58/4f4c0b7e 将方法最新单样本、联合反事实改用既有 empirical_postuse_distribution 的唯一实际编辑来源投影。单位经验权重只是当前历史策略样本，无已知选择概率，不能声称无偏因果推断。缺证不否定已经合格的原证书；仍保留全局 evidence_version 调用守卫和有偿求值。f649d56d/de079738 进一步共享实际 credit 绑定，区分 applied edit 与 postgate shadow，同一来源的最新适用观测并按来源去重，alt_state 出生的复访分布只取指定观察序号及实际租期内后继，未结算的较早票据使区间仍被删失，域外/未见不当成命中。按现有逻辑费率逐项收取，未建立跨源独立性或潜在需求校准。

f45b53fd/d77b0e8c/a7e06c70/2ad01a12 把 V21.35 已支付的有效域证明接入下一次实际编译。仅单 cell 原生终端 apply/skip，严格绑定原编译成功付费收据及实际 publication digest；完整菜单值、标记、守卫、扣费、源概率定律、保护尾、目标端点与原锚点必须一致。只在新版本重新绑定已证端点；不能迁移已改变的价值或未知点，不放行 stale policy，不把已编译多 cell 代表证书误作各 cell 完整证明。成功消费加入现有 consumes_refs 和原 cond-compile 收据，冷求解仍合法；未新建 Organization 类别或数据库。定向测试0b1d1b15对比原冷证书、改变价格/值/保护尾/端点/支撑的拒绝，经验来源去重。两轮 CI directed 均8+8通过（phase6选择性8，非全量）。

完整83轮八臂验收 CI49748323027，body pin0b1d1b15：
- 逆序全体195063、同价最新193330、冷证195071、旧体194725；NLL5.519965/5.524927/5.519965/5.518549，字节1712/1736/1712/1736。实际跨事务证明消费8，对照12次候选拒用；冷臂与完整臂逐表 ticket/credit/medium/byte_losses/obligation 全等，净省8。
- 顺序全体194625、同价最新194626、冷证194637、旧体201777；NLL5.467239/5.466838/5.467239/5.468448，四臂1936字节。实际跨事务证明消费45，对照60次候选拒用；冷臂完整轨迹全等，净省12。拒用控制仍执行同一 paid bind 再购买冷证明；不是一般性总装经济收益。
- body:50 完整样本法维持postgate而最新法仍实际edit，参数由-0.032449830864427695改变为-0.021482690419016875；后续生活改变，不能只据此宣告多样本法总优。四臂两日程均14/14，无等待。完整候选逆序相对原体多338、顺序省7152，保留正负。
- 增加真实信用绑定及租期删失后的 CI49748698675，pin de079738：逆序全体201930、最新201850、冷201932、原194725，NLL5.519406/5.513505/5.519406/5.518549，字节1728/1728/1728/1736；完整2份实际证明消费（冷臂4次拒用），全表等价净省2；逆序整体反亏7205。顺序194623/194624/194635/201777，NLL5.467239/5.466838/5.467239/5.468448，1936字节；证明消费45、冷臂60次拒用，全表等价净省12，整体省7154。所有14/14，无等待。不能将前后两个候选变化单独归因于删失；内部治理/付费动作改变，尤其编译预算耗尽（逆序完整14、同价最新54，顺序完整15）。这恰是 V21 已知治理成本反例，下一次要继承有偿精化与停止证书，避免为附加统计/绑定耗尽本应留给已有生成的费用。未提高正式层级。

45ab8ff1 原生局部接合：原先被初次经济裁决拒绝但仍有已认证身份、尚未消费的 resident alt_state，保留到原本已付的共同域证明之后，与当前实际单路和合法联合路一起进入 _choose_observation_route / NativeCut 的同一钱包、同一保护尾及现有经验回复法。不额外买域证明；复用原有实际维护/后缀/证据结算函数。无配对支持时仅同语义单路比较，不免费给联合证据收益。已经成功早期消费的组织仍直接返回，不重新买证明；三类全体任意子集选择、跨阶段资源/证明机会成本仍未完全接通，待实际分支覆盖与共同后继支持，不能将这一有条件入口夸大为整体代谢。最新联合验收 workflow e46cb4cd，CI49749301687 已启动，未取结果。

w490 历史：确认报告基线 af105f1e 原总装合同载154项全量通过并保留 Stage E，旧 58c33a7c 有138项报告；66177b1f 本地报告同一原断言失败。列出其后 future_use.py 主要变更（55a38cd/dfd9e3bf/3a4a7c72/ebce9612/21b2e495/66bcda53/e145cf60/768234ba/5f1984c4/90cc54a0/a2b557e6/7f1bbc91/a972c28b）只是静态候选，绝非已定位首个失败。远端原 data 两文件 contents API 404，旧 CI49716954828 inherited future_use 因原英文文件缺失29失败37通过；本轮容器原包亦未包含这两个语料，不能伪复验。保留 w490 原断言；接受分支9ada9824提供原历史逐提交复现脚本 audit_w490_history.py，需原始语料，核对已知留出片段及完整输入哈希、重现报告好锚点、逐提交按原考题并保存失败局部变量；非w490失败不当成归因。无完整原件或本地成功结果，首个回归及根因仍未闭合。全体三类组织共同选择、连续语言、跨载体、持续净再生产及历史资产阻塞未宣布完成。原默认策略与 LC 等级不变，保持 a14fb2a0 及各候选的独立可追溯实验 pin。


### 2026-12-16 收口：有限 NativeCut 的共同递推投影与明确剩余验收

上一轮 CI49749301687 两组通过，16项选择性定向测试、四臂各两日程83轮全部完成。相对于 de079738 的 CI49748698675，各费、NLL、表等价、证明消费等结果相同；未取得45ab8ff1新增resident竞争入口的自然覆盖，不能将该局部接口升级为已验的整体共同代谢。保留逆序反亏7205、顺序节省7154及两个候选的完整原证据。

本轮源码5186696a将 _visit_layers 内原有边收缩提取为 _choice_with_continuation；普通生活 NativeCut 既有公共树编译产生严格后继先于父代的节点，p=1、rent=0、每个subset只有本节点、h>=最长合法路径深度，故 _eval_scope_lattice 可按拓扑顺序一次收缩同一个Bellman边值。编译、Step.pull、所有正质量分支全可支付、势函数抵消、动作次序、负强制后继、真实信用与生产入口不变。一般可回访/等待/租期递推仍走原 _visit_layers；allow_fold=False 保留原层递推作为独立归约对照，非另立价值函数或管理器。每节点仍实际计费 visit_native_fold；不凭数学等价推断整生费用与选择等价，因为计费改变可达资源。1b3916fc 增加256个固定种子有限树（包括负收益、可复用权利、无解、非确定分支），同时比较折叠、原层递推与原独立 native_menu_oracle；同一身体两日程原83轮全配对（c368aa9a/aa383e13，CI49757582293）。当前提交时尚未取回执行结果，未采纳为已验基线。

收口标准（不新增 LC，不重新研究历史已证理论）：
A. LC04/05/06/11/12/13/14/15/18/19/20/21 实际共同生成选择：三类组织使用同一已结算证据合同、生成词、预算、收据和后继值；全体组织的互补/冗余/竞争需在真实共享资源及真实消费者下进入同一可达菜单。已验证跨事务旧证明消费，不再另立高阶生成器；当前仍有局部提前返回及不同阶段独立预算，且新经验候选经济反亏，须用既有停止/有偿精化合同而非调参消除重复治理；保留不能预测的情况。
B. LC18/19/20/21 闭环联合验收：同体完整资源、真实回执、学习和后继出生；第二代净出版1667、实际后用192、方法复用与方法撤销证据已取得，不再重复证明。第三代独占资源促生及持续净再生产未证，非普适必然；W1–W7 按原负世界验收。合法但无收益的计算保留为负例，不能通过人为注资或强制出生取得正结果。
C. LC22/23 真正连续语言与不同载体：旧双语有限流和同构dense/factored核不等于原生开放交互或实质不同载体。允许先固定共同合同，后在新载体精化，不能把这两项当作每次重写当前数学内核的理由。
D. LC24 与所有条目联合回归：原语料、V19.7审计原件、w490首次回归、Lean复编译及正式CSV/XLSX同步。报告层级仍17/24至少共同计算、9/24实际接入、3历史已有解法、4待闭合。不是实际完成工时百分比，也不声称可以定时结束。优先固定A的明确边界，B按世界关系验收，C按载体精化，D按原件恢复；旧合同无反例不重开。全组完成不要求在所有世界获得正经济，更不允许局部证据代替联合验收。


### 2026-12-16 实际收口：驻留观察的独立提前经济裁决

CI49757582293 已核实 directed/life 均 success；原83轮逆序/顺序折叠与层递推分别 1943/2461、1503/1739 单位，共同求值节省 53/18 实际费用，NLL、byte_losses、credit、medium、obligation、ticket 同一，正式保存有限无环投影通过证据，不再重开该子问题。

147c8e81 / c188c41d 源码候选在 renewal 原生路径消去驻留 alt_state 先用虚拟 rebuild 同后缀报价作经济选择的入口。认证后用 Step.pull 保护驻留单路、原义务尾和既有共同求值8单位 escrow；仅在不存在待求联合观察且已知驻留价格不高于实际证明费用下界，或进一步证明无法在保住该合法路径时支付，才直接执行驻留。共享行证明的入场上界与物理费用下界明确分离（后者32+variants*(16+cut-inert)）；其余情况购买原有域证明，携带驻留候选到真实 single/reuse/joint 菜单。证明购买失败不等于反证，保留实际驻留回退；证明返回不合法域则维持原 invalid。无另立价值函数或资源账。停止条件仅适用于当前观察，不断言证明副产物和长期价值全局支配；保护式精化可能排除冒险路径，也可能增加证明成本，必须保留负经济结果。

定向测试 d1c41129 / 0b2133ac 增加7个案例：资源临界、权利缺失、联合潜力、真实三路菜单与独立神谕、上界/下界分离。验收工作流累积分支76a10051固定0b2133ac，复用原两日程83轮并记真实 resident_refinement / resident_menu 覆盖。提交时尚未取回新 CI 结果，不晋级LC账本，不默认新候选已取代旧验收基线。旧非renewal对照保持。剩余核心仍含策略编译逐单元的独立预算/选择、三类组织完整集合菜单及跨阶段共同后继；不把这次局部入口删除冒充A整体闭合。


### 2026-12-16 共同裁决收口：证据、净价值、条件证书、物理报价

上一驻留候选 CI49766043764 directed/life 均 success。自然生活 reverse 2 次、sequential 42 次真实 resident_refinement 与共同菜单 reuse 覆盖；均选择 reuse。与前验折叠基线费用分别 201877→202128 (+251)、194605→206588 (+11983)，NLL 不变。因此结构接通与经济占优明确分开；不把额外证明采购说成自催化收益。累计 CI49766043787 中全部18个 active-catalytic-edge 作业通过，历史 future_use 29失败37通过（原英语语料缺失及相关 subprocess 失败）、phase6_cumulative 1失败29通过（语料缺失）、phase5_runtime 1失败4通过（LC22 bilingual smoke）、unified_reduction 1失败3通过（StopIteration）。后两项不得擅自归因于缺语料；w490仍未定位。

本轮 d968f54e/0a116b30：现役 renewal 策略编译以 _settled_edit_samples / _method_distribution 的去重已结算编辑源为证书值向量，原聚合仅作为候选支持筛选，支持不足保护 unknown。r_net = E[shapley_gain] - P.EDIT/256，仍沿用已有1/256兑换率；证书的 guard/debit 与 LC14 版本、锚点、保护条件原样存在。消去独立 renew_cell 的第二份 withdraw/retain 求值及编译时钱包快照，未来互斥处境的条件最优与实际调用时资源准入分离；不把不同假设处境的消费错误相加。旧非renewal路径保留。此改变不是旧双门的全域行为等价，原始生活可能发生不同修订与成本，须完整对照。

e084a396/b9e30fec/779bd507：既有 continuation.py 提取 contract_expected；公共条件树 eval_tree 与 native 访问递推共用同一个有理边收缩算子，不新增管理器。dc4e7c55：renewal 域证明用已经公开的 exposure shape 报价，m 个编辑时每行 2^m+2^k（k为已暴露位数），与原有新原子2单位、绑定1单位严格相符；非共享为2*2^m。共同准入、驻留停止边界与实际 debit 不再使用三种估计；发射器实际 meter.spent 差值必须等于报价。不能据此保证消除所有额外采购，特别是可能的联合观察及证明后继价值。

测试 17d1cb36 累计新增20个 belief×gain 条件净价值/NativeCut/独立神谕对照、1个强制负后继边测试、1个独立 mask 枚举报价测试；累积验收分支 c8d9fe1b 工作流固定该源码，复用原83轮两日程及折叠/层递推，记录自然 policy_net/驻留菜单覆盖。提交时未获得新运行结果，不晋级LC账本，不声称已完成三类组织任意集合共同选择。后续核心只剩跨阶段实际资源与生成集合的共同裁决；不要把条件证书本身误称为真实全体组织预算组合。
