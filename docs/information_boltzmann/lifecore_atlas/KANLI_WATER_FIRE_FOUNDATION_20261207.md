# 坎离立极：水火同源新世界地基（第一拍，2026-12-07）

> 须知：一切尽毁方是新世界之肇始。
>
> 本拍按河图天地互成循环的前两对——**天一生水 → 地六成之** 与 **地二生火 → 天七成之**——构建统一因果质料新身体 `mengli_kanli/`。核心身体与测试完全独立于旧身体 `scripts/ib_local/` 与 `16351` 遗留存档（零导入、`128` 维零继承、`16351` 仅作为工作区外挂法医对比脚本 `scripts/postmortem_16351_autopsy.py` 只读对照）。

---

## 1. 一气流行：系统闭环与统一因果质料（为何不是碎片模块）

新身体不是“水模块 + 火模块 + 感知插件 + 路由规则”的拼装体，而是在同一个 **48 维内生质料空间 `D`**（`16` 维通用语法/结构锚点通道 + `32` 维原始字节场通道，随概念结晶无限向上生长 `D ≃ B + D×D + (S D)^D`）内部运行的单一闭合动力学：

1. **同一界膜（Membrane）直接编码原始 UTF-8 字节**：
   `MembraneBytePerceptionOp`（海内一等居民 `body_self:perception_utf8`）将界膜上流过的任意条件子句与后果子句映射入同一空间 `D`，并通过 `decode_outcome_utf8` 在线上自发现的原型库中把预测向量直接还原为 UTF-8 文本或数值。系统内**零硬编码领域词表**（`test_zero_hardcoded_domain_words_in_core_body` 强制校验无动物、晶石、性质或旧身体常量）。
2. **因果非对易序敏感性与极性反转**：
   字节场 `[16..31]` 按语法极性粒子调制内容激活（肯定与否定天然反向），`[32..47]` 通过反对称有序字符对投影（`(a, b)` 与 `(b, a)` 严格反号）和因果字节状态空间递推（Byte-SSM）原生分辨施事与受事（如 `"狗追猫"` 对 `"猫追狗"`），零词典先验。
3. **EP 桥梁、交叉充分统计与无损概念结晶（`凝水成象`）**：
   每颗世界水滴携带 `EPDualCausalOp`，以嵌入-投影撤回（`p ∘ e = id`）连接可检查的关系律面 `RelationalProcessFace` 与暗水非线性基通道，并通过精确交叉协方差 `C_da = ∑ w·φ_d^T φ_a` 同步消除早期欠拟合残差偏置。高能量暗水通道经 `crystallize_top_dark_concept` 无损结晶入显式概念轴，预测跳变严格 `< 1e-10`。
4. **跨拍时间工作态、主动问询与因果层级护盾**：
   `TemporalStateOp`（`body_self:temporal_state`）在海内跨拍保持隐状态与句法指代绑定（`token#digits`），在后拍脱离实体提示时仍能恢复完整状态；`PortActionHolonOp` 从零先验出发，在局部核域与回复可靠性 Beta 后验上自学端口专长与黑洞超时淘汰；`CausalOcean` 依 Heaven-1 `causalHierarchyGate` 在单次冲突时即以主动干预真相直接驳回矛盾的被动观察传闻，并保持未冲突处零溢出。

---

## 2. Lean 4 数学地基（天一 + 天七）

| 文件 | 核心定理族 | 覆盖内容 |
|---|---|---|
| `lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/KanLi_Heaven1_CausalOcean.lean` | `V1C–V5` 与 `Domain B` 桥接、三轴正交与规范不变、`shared_slot_zero_write_obstruction`、`rel_cont_ep_retract`、`rel_cont_transport_revision_commutes_exact`、`crystallizeDarkChannel_preserves_semantics_and_expands_concepts`、`interventional_holon_immune_to_observational_mislabel` | 严格区分未决（`⊥ ↦ statisticalZero`）与已决单位律；机器证明布局/驻留不变性、共享槽写零不可能性定理、关系↔连续双面 EP 运输—修订精确交换律、无损概念结晶倍增、以及 `BlockA` 因果层级免疫律 |
| `lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/KanLi_Heaven7_FireClosureAndWoodSeed.lean` | `dependent_fire_zero_recipient_drift`、`feedback_section_closure`（`p ∘ k = id_B`）、`ocean_isolated_lanes_zero_starvation`、`multispan_demux_ambient_invariance`、`action_continuity_end_to_end`、`higher_order_wood_collapses_inquiry_cost`、`composed_holon_metabolic_replacement` | 证实问谁与发给谁同一依赖绑定；控制余代数反馈截面闭合；多黑洞僵尸下平静读取零饥饿；五阶段动作连续性端到端定理；以及由水火生长出的高阶木组合代谢替换定理 |

全库可信审计（`CGBAxioms.lean` + `AuditAll.lean`，在 `task-30794` 实跑通过）：

- 总览：`guards = 10`、`modules = 215`、`declarations = 12866`、`theorems = 7429`
- 坎离两模块：`declarations = 760`、`theorems = 287`、`non_foundational_axioms = 0`

---

## 3. 地六 + 地二：新世界主体与独立运行结果

核心包目录：`mengli_kanli/`（完全不导入 `scripts/ib_local/`，亦不包含任何 `16351` 路径或 `128D` 默认值）。

| 模块 | 职责 |
|---|---|
| `mengli_kanli/schema.py` | `CausalId`/`VersionId`、三轴状态、证据谱系与保留多来源的 `OpenObligation` |
| `mengli_kanli/carriers.py` | 连续局部图 `(G, W)`、线性态射 `(G, B)`、组合子 `HigherOrderCombinatorOp`、`BodySelfPolicyOp` 与充分统计运输验证器 |
| `mengli_kanli/holon_matter.py` | 48D 同空间自同态：`MembraneBytePerceptionOp`、`EPDualCausalOp`（含 `C_da` 交叉协方差）、`RelationalProcessFace`、`TemporalStateOp`、`PortActionHolonOp` |
| `mengli_kanli/ocean_store.py` | 无容量上限 SQLite WAL 只追加版本 DAG、立方局部作用域粘合与 `BlockA` 层级护盾/立即干预驳回 |
| `mengli_kanli/fire_engine.py` | 依赖提案 → 接收者锁定派发 → `p ∘ k = id_B` 截面闭合验证 → 分道平静读取与接触结算、超时与拒答自主学习 |
| `mengli_kanli/umwelt_arena.py` | 零先验纯 UTF-8 界膜四端口异步环世界（`book` / `calculator` / `mother` / `blackhole`） |

### 3.1 独立纯新世界试炼实测（320 tick，零先验、零领域词表、纯 UTF-8 界膜）

以下数值全部来自 `results/published/kanli_water_fire_crucibles_20261207.json`：

| 指标 | 清洁书本组 (`umwelt_320_clean`) | 冲突错误书本对照组 (`book_mislabels_exceptions=true`) |
|---|---|---|
| 活跃世界头 / 版本总数 / 谱系闭合 | `9` / `305` / `true` | `9` / `307` / `true` |
| 早 → 中 → 晚留出集均值 MSE | `0.10270 → 0.0001388 → 0.0001388` | `0.10270 → 0.0001388 → 0.0001388` |
| 留出集 UTF-8 直接解码准确率（早 → 晚均值） | `0.0 → 1.0`（`5` 类全部 `1.0`） | `0.0 → 1.0`（`5` 类全部 `1.0`） |
| 例外区（`mother_exc`）晚段 MSE / 解码率 | `4.96e-7` / `1.0` | `4.96e-7` / `1.0` |
| 施事/受事语序分辨（`"狗追猫"` 对 `"猫追狗"`） | `true`（`"猫躲避"` 对 `"狗躲避"`） | `true`（`"猫躲避"` 对 `"狗躲避"`） |
| 极性否定保持（`"麻雀"` 对 `"企鹅"`） | `true`（`"会飞"` 对 `"不会飞,会游泳"`） | `true`（`"会飞"` 对 `"不会飞,会游泳"`） |
| 跨拍实体记忆召回（有状态 vs 无状态消融） | `18/18` vs `0/18` | `18/18` vs `0/18` |
| 黑洞自主淘汰（前半问询 → 后半问询） | `10` → `0`（可靠性 `0.0882`） | — |
| 端口自学路由留出准确率（计算器 / 妈妈） | `16/16` / `16/16` | `16/16` / `16/16` |
| 动作后果特异性（真实端口 vs 交换端口） | `18/18`（MSE `0.000705` vs `0.300604`） | — |
| 暗水无损结晶（结晶数 / 最大预测跳变） | `4` / `1.27e-11` | `4` / `1.27e-11` |
| 干预反驳裂变 / 护盾拦截矛盾书页次数 | `0` / `0` | `2` / `48` |
| 平静流结算率（含 `60` 黑洞僵尸压测） | `1.0`（`321/321`） | — |
| 反馈截面闭合验证 (`p ∘ k = id_B`) / 代谢花销演变 | `39` / 早 `31.75` → 晚 `0.0` | — |

高阶木种组合验证（12 个两阶段同空间自同态组合任务 `h_m = g ∘ f_m`）：一阶逐个求解消耗 `96` 次组合问询、MSE `0.4123`；高阶木组合消耗 `0` 次额外组合问询，关系面 MSE `1.38e-11`、连续态射 MSE `1.38e-11`。

---

## 4. 外部只读 `16351` 法医对照检验（历史病灶不复发验证）

运行外部只读脚本 `scripts/postmortem_16351_autopsy.py`（核对 SQLite、`last.pt.gz` 与解压 `.pt` 的 SHA-256 均未改动，`readonly_integrity_verified: true`，`8100` 条只读有效经历 + `ep24`/`ep58`）：

- 排列与冷存降级最大预测漂移 `0.0`；移除 16351 的 `10` 条断亲规则后改变经历数 `0`、问询翻转 `0`（旧身体：`3409` / `3420` 局受污染、`148` 次问询翻转）；
- `1e-6` 微扰与 `fp32 ↔ fp64` 门控翻转均为 `0`；
- `ep24` / `ep58` 在图↔态射桥及关系↔连续 EP 桥上 `pred_commute_max = 0.0`、`ep_retract_diff = 0.0`；
- 历史错投案例拦截 `38/38`（错发 `0` vs 旧身体 `29`）；`200` 个预装黑洞僵尸下 `436/436` 平静流全结算（缺失 `0` vs 旧身体 `338`）；`60/60` 妈妈多段批次提取成功且书页乱序差 `0.0`；`20/20` 未知来源合并无丢失；
- `1620` 局真实含动作留出集上动作特异性对比：真实动作 MSE `0.1264` vs 反事实交换 MSE `0.1561`（差异 `0.0848`，旧身体参照 `0.3070` vs `0.3073`）。

---

## 5. 交由第二拍（木金与 RSI 生长边界）

水火地基现已在单一 `D -> D` 空间与闭合因果海上立稳，后续进入**天三生木 → 地八成之 ↔ 地四生金 → 天九成之**时的明确开放边界如下：

1. **木（结构组合与多步因果链生成）**：目前新世界自主实验的组合验证是手工组织的 `12` 个两阶段算子合成与多拍实体绑定。下一拍需让新世界日常运行中自主把共现水滴组合成可修订的 `HigherOrderCombinatorOp`、`WOOD` 一等节点与多步推理子程序，并验证组合图在父节点版本升级后的 `TRACKING` 联动更新。
2. **金（长期自指求证、结构自改与经济预算收缩）**：虽然 `BodySelfPolicyOp` 已作为一等海内公民参与小幅校准，更大尺度的分裂阈值、记忆驻留冷热迁移策略及未知结晶触发策略目前仍是固定启发式超参数，交由金配合真实行动后果开展自主求证与代谢裁撤。
3. **无界符号表征开放性**：当前感知输出原型采用在线字符串原型近邻解码；向开放生成（词元/短语级组合生成）过渡时，需要依托木与金共建多尺度结构解码算子。

---

## 6. 复现方式

```powershell
# 1. 纯新世界单元与端到端闭环验证（完全不依赖任何历史存档）
D:/conda_envs/vox/python.exe -m pytest tests/test_kanli_water_fire_foundation.py -v
D:/conda_envs/vox/python.exe scripts/run_kanli_water_fire_crucibles.py --ticks 320

# 2. 包含外部只读 16351 法医对照的完整发布报告
D:/conda_envs/vox/python.exe scripts/run_kanli_water_fire_crucibles.py `
  --archive "F:/mengli-longrun-16025-20261207/body/causal_archive_6f39a72f91af89ac0e298cd3eae822743fc97bb514e8fbe313abec3b0b49536d.sqlite" `
  --checkpoint-gz "F:/mengli-longrun-16025-20261207/body/last.pt.gz" `
  --metrics "F:/mengli-longrun-16025-20261207/body/metrics.jsonl" `
  --output "results/published/kanli_water_fire_crucibles_20261207.json"
```
