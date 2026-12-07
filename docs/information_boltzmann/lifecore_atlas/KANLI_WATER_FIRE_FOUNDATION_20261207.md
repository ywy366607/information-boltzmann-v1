# 坎离立极：水火地基第一拍（2026-12-07）

本拍按河图天地互成循环的前两对展开：**天一生水 → 地六成之** 与 **地二生火 → 天七成之** 同时施工。数学先给出水（共同因果海）的不变量，身体实现水与火，两场试炼的结果再回写为天七的定理，并导出天三木种。

新身体包 `mengli_kanli/` 不导入旧 `scripts/ib_local/` 的任何代码。16351 存档只作只读考题，不作张量兼容约束。

## 1. 天一：水的数学（Lean）

文件：`lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/KanLi_Heaven1_CausalOcean.lean`

| 组 | 主要定理 | 含义 |
|---|---|---|
| 海的本体 | `insert_preserves_lineageClosed`、`demote_preserves_lineageClosed`、`mergeObligation_preserves_all_sources`、`three_axis_orthogonality` | 版本 DAG 只追加、谱系闭合；认识/代价/驻留三轴互不改写；合并待解问题时所有来源都保留 |
| 光滑作用域 | `smoothRatio_lipschitz`、`hardCut_eps_cliff_discontinuous`、`openSinkMass_bounds` | 软作用域 Lipschitz 连续；硬截断必然出现悬崖；开放汇质量有界 |
| 规范不变与共享槽障碍 | `ocean_eval_perm_invariant`、`ocean_eval_residency_invariant`、`blocked_or_falsified_node_zero_perturbation`、`shared_slot_zero_write_obstruction` | 存储顺序、冷热驻留不改变预测；被阻断或被证伪的节点对预测零扰动；共享槽写入无法同时满足零扰动——旧身体错投的结构根因 |
| 表示运输—修订桥 | `transport_revision_commutes_upto_defect`、`exact_sufficient_bridge_commutes_identically`、`exact_conjugate_transport_revision_commutes`、`orthogonal_basin_revision_isolation` | 研究纲要第六节的交换条件：充分统计桥上“先运输后修订”与“先修订后运输”恒等 |
| 高阶与身体自指 | `higherOrder_morphism_embed_recover`、`higherOrder_combinator_closed_in_D`、`body_self_shares_semantic_edit_category` | 态射是一等公民；组合子在 D 内闭合；身体自身策略与世界规律同属一个编辑范畴 |

## 2. 天七：火的闭合与木种（Lean）

文件：`.../KanLi_Heaven7_FireClosureAndWoodSeed.lean`

- 依赖接收者：`dependent_fire_zero_recipient_drift`、`imagined_proposal_never_dispatched`；反面 `decoupled_draft_dispatch_admits_mismatch` 证明草稿与派发解耦必然允许错投。
- 界膜异步：`bounded_shared_fifo_zombie_starvation`（有界共享队列会被僵尸饿死）对 `ocean_isolated_lanes_zero_starvation`（分道零饥饿）；`multispan_demux_ambient_invariance`、`partial_receipt_monotone`。
- 迭代闭环：`iterated_transport_revision_bound`、`iterated_exact_bridge_zero_drift`。
- 木种：`first_order_inquiry_lower_bound`、`composeStatisticalMorphs`、`woodComposeNode`、`higher_order_wood_collapses_inquiry_cost`。

**审计**（`CGBAxioms.lean` 导入的全部模块 + `AuditAll.lean`）：`guards 10`、`modules 215`、`declarations 12608`、`theorems 7337`；两份 KanLi 模块共 `502` 个声明、`195` 条定理；`non_foundational_axioms 0`。

## 3. 地六 + 地二：身体实现（Python）

| 文件 | 职责 |
|---|---|
| `mengli_kanli/schema.py` | 因果身份 `CausalId`/`VersionId`、依赖、三轴状态、证据来源、开放待解问题 |
| `mengli_kanli/carriers.py` | 双载体：局部图（精度-均值 `(G,W)`）与线性态射（自然参数 `(G,B)`），float64 内部求解；高阶组合子；`BodySelfPolicyOp` |
| `mengli_kanli/ocean_store.py` | 无上限 SQLite WAL 版本 DAG；冷热驻留；反证驱动的局部开孔分裂、边缘新生、一致合并 |
| `mengli_kanli/fire_engine.py` | 依赖提案 → 授权派发（接收者必须完全一致）→ 合同；平静读取与外部接触分道；多段批次先按回复号分拣、再按序同化书页 |
| `mengli_kanli/crucible_16351.py`、`umwelt_arena.py` | 两场试炼 |

地基不设固定容量：没有规则数、待结算账本、锚点或特征切片的上限。

## 4. 试炼一：16351 旧身体考题

完整性：存档、`last.pt.gz` 与解压后 `.pt` 的 SHA-256 均核对通过（`readonly_integrity_verified: true`），共评估 `8100` 个 episode，载入旧规则 `32` 条。

| 检验 | 新身体 | 旧身体参照 |
|---|---|---|
| 排列 + 冷存降级后预测最大差 | `0.0` | — |
| 新增 10 条被阻断规则后改变的 episode | `0` | — |
| 移除 16351 的 10 条被阻断规则后改变的 episode | `0`（问询翻转 `0`） | `3409`（张量回放）/ `3420`（原生回放），问询翻转 `148` |
| ep24 正交盆地漂移 | `0.0` | — |
| `1e-6` 扰动 / fp32↔fp64 门控翻转 | `0` / `0` | — |
| ep24、ep58 运输—修订交换 `pred_commute_max` | `0.0`、`0.0`（参数差 `8.0e-15`、`1.07e-14`） | — |
| 历史错投情形被拦截 | `38/38`，错误派发 `0` | 错投 `29` |
| 平静读取信用 | 登记 `436`、结算 `436`、缺失 `0`（预装 `200` 个黑洞僵尸） | 缺失 `338` |
| 妈妈多段批次共同支持提取 | `60/60`；书页乱序对妈妈结果差 `0.0` | `0` |
| 来源未知的待解问题合并保留 | `20/20` | — |

## 5. 试炼二：零先验 320 拍四端口异步环世界

端口：书页（被动）、计算器（1 拍延迟）、妈妈（2–3 拍延迟）、黑洞（永不回复）。世界含算术规律、妈妈的一般规律，以及第 90 拍后出现的例外区（企鹅式反转）。

| 指标 | 结果 |
|---|---|
| 版本总数 / 活跃世界头 / 谱系闭合 | `1288` / `4` / 是 |
| 反证分裂 | `1` |
| 问询：计算器 / 妈妈 / 黑洞 | `96` / `130` / `50` |
| 接收者路由正确 | 计算器 `96/96`，妈妈 `130/130` |
| 平静信用结算率 | `1.0`（`320/320`），黑洞僵尸不影响 |
| 自学行动模型：真实端口优于交换端口 | `18/18`，MSE `0.116` 对 `0.531` |
| 运输—修订交换在线核查 | `8` 次，最大误差 `0.0` |

留出集 MSE 轨迹：

| 区域 | 早（0 拍） | 中（160 拍） | 晚（320 拍） |
|---|---|---|---|
| 计算器 | `0.127` | `7.1e-7` | `4.2e-7` |
| 妈妈一般规律 | `0.277` | `6.3e-5` | `6.0e-5` |
| 例外区 | `0.263` | `0.0018` | `0.0031` |

木种实验（12 个组合任务 `h_m = g∘f_m`）：一阶逐个求证需 `48` 次组合问询、MSE `0.0392`；高阶组合直接生成，额外问询 `0`、MSE `6.7e-6`。

### 5.1 本拍发现并修正的环世界错误，以及保留的反面对照

第一次运行时例外区 MSE 从 `0.263` 升到 `0.540`、`0.743`。原因在环世界：书页把例外区的点按一般规律标注，与妈妈的真实回答矛盾；`revise_on_ambient=True` 让两种答案同时灌入同一张例外图，残差方差被抬高后再也触发不了第二次分裂。修正后书页只给世界真值且不进入例外区，例外区 MSE 降到 `0.0018`/`0.0031`。

原行为保留为反面对照 `book_mislabels_exceptions=True`，写入 JSON 的 `crucible_2_conflicting_source_control`：例外区 MSE `0.263 → 0.540 → 0.743`。这暴露了水的一个真实缺口：**同一位置上观察来源与干预来源冲突时，现在的水只会平均，不会按来源仲裁。** 这正是金（求证、鉴别、按来源分权）的职责，交给第二拍。例外区晚段相对中段的小幅回升（`0.0018 → 0.0031`）也记为待查项。

## 6. 交给第二拍：天三生木 → 地八成之 ↔ 地四生金 → 天九成之

- **木（组合生成）**：以 `woodComposeNode` 与 `HigherOrderCombinatorOp` 为入口，让组合结果成为可被修订、可被证伪的一等节点，并研究组合节点在父规律被修订后如何追踪更新（依赖用 `TRACKING` 还是 `PINNED`）。
- **金（求证与仲裁）**：以 5.1 的冲突来源对照为第一考题。证据按来源、干预性和后续行动后果分权；冲突时开孔或开待解问题，而不是平均。
- 两者必须配合：木生成的新组合需要金来检验，金的裁决再改写木下一次生成的条件。

## 7. 复现

```powershell
D:/conda_envs/vox/python.exe -m pytest tests/test_kanli_water_fire_foundation.py -q
D:/conda_envs/vox/python.exe scripts/run_kanli_water_fire_crucibles.py --archive <16351 archive> --checkpoint-gz <last.pt.gz> --metrics <metrics.jsonl> --output results/published/kanli_water_fire_crucibles_20261207.json
```

结果文件：`results/published/kanli_water_fire_crucibles_20261207.json`。
