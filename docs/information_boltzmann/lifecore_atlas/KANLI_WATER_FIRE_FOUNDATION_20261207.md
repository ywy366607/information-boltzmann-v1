# 坎离立极：单一可塑因果过程内核与水火地基（供审阅版，2026-12-07）

> 须知：一切尽毁方是新世界之肇始。
>
> 本文档对应分支 `research/kanli-water-fire-foundation-20261207` 最新收敛提交：整个新身体 `mengli_kanli/` 与形式化证明 `KanLi_*` 已将原先分散的 `CausalFire`、`ocean_store.revise_with_evidence` 及五种局部 `.revise()` **彻底收敛为唯一的双向可塑因果过程原语 `CausalProcess[I, O]`（带可塑互模拟 $\approx_{\text{plast}}$ 与外部界膜负熵门）**，并完全独立于旧身体 `scripts/ib_local/` 与 `16351` 历史存档运行。

---

## 零、单一底层原语：`CausalProcess[I, O]` + 可塑互模拟（$\approx_{\text{plast}}$）+ 外部界膜负熵门（供审阅对照）

核心审查标准：**不能按审阅报告分别修动作错配、规律跨载体和学习方式写死三张工单，而必须用同一条底层生成规律让这三类断口同时失去立足点。**

在形式层（[KanLi_PlasticProcessKernel.lean](../../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/KanLi_PlasticProcessKernel.lean)）与身体层（[mengli_kanli/process_kernel.py](../../../mengli_kanli/process_kernel.py)），整个系统只存在一种原子与合成方式：

1. **单一双向原语 `PlasticProcess / CausalProcess[I, O]`**：
   - 前向 `run : (S, Val I) -> (Val O, ContHandle)`：从端口类型 `I` 发射产出到端口类型 `O`，同时产出一个绑定了版本、接口与状态快照的归属续体 `ContHandle`；
   - 反向 `rev : (S, ContHandle, Fb O) -> (S', Fb I)`：消费 `ContHandle` 与真实下游反馈 `Fb O`，同步生发新版本过程 `S'` 并沿同一条因果链向输入端回传上游责任 `Fb I`。
2. **端口类型化合成（消灭“脑、嘴、指向各干各的”断口）**：
   - `PortPointProcess`（`D -> Need(r)`）、`PortPhraseProcess`（`Need(r) -> Utt(r)`）、`PortSendProcess`（`Utt(r) -> Receipt(r)`）是同一条 `SeqProcess` 链；
   - 中途若把下游接收端换成不匹配端口（如 `Utt("mother")` 对接 `calculator` 派发口），合成算子直接因类型不兼容而无法成立（Lean 定理 `port_mismatch_cannot_compose` / `mother_phrase_calc_send_cannot_compose`，Python 抛出 `PortTypeMismatchError`），而不是等错发之后再去修；真实回执返回后由同一条链的 `rev` 自动沿 `Send -> Phrase -> Point` 回传负熵与信用。
3. **可塑互模拟 $\approx_{\text{plast}}$ 与惰性解包编译（消灭“记忆、规律、主干各存各的”断口）**：
   - 替换旧实现 `replace(p_orig, p_cand)` 的充要认证不是“今日行为输出一致”，而是共归纳**可塑互模拟 `PlasticallyEquiv`**（`IsPlasticBisim`）：既要求前向 `run` 一致，又要求在未来真实反馈下返回的 `Fb I` 与演化出的下一代过程依然等价；
   - Lean 机器证明 `plasticBisim_refl/symm/trans`、`plasticBisim_congr_seq`（串行合成同余）、`plasticBisim_congr_par`（并行积同余）、与行为等价的严格分离反例 `behavioral_eq_not_implies_plastic_eq`（仅静态输出一致但在 `rev` 后冻结/分叉的实现被 `PlasticBisimViolationError` 拒之门外）；
   - **`LazyCompiledProcess`（`lazyCompiled_plastically_equiv_composite`）**：前向 `run` 只运行编译后的快载体（被替代的分解计算完全关掉，`provenance_run_calls == 0`），仅当结构性意外/上游变迁打破局部交换边界时才在 `rev` 中唤醒 `cold_provenance`、重放延迟反馈并重编译。
4. **元规则自居于同一过程空间 + 外部界膜负熵门（消灭“会长规律，不会长生成方式”断口）**：
   - 规律修订裁决过程 **`MetaRevisionProcess` ($\mathcal{M}$)**（托管海内 `causalHierarchyGate` 护盾、同位干预反驳、局部反证分裂与结晶触发）和组合生成过程 **`WoodGeneratorProcess` ($\mathcal{W}$)** 同为 `CausalOcean` 里的版本化 `CausalProcess` 公民，不再散落于 `ocean_store.py` 写死；
   - 两者的演化严格受 **外部界膜负熵门 `metaReviseGate`**（`imagined_meta_edit_zero_effect`、`nonpositive_negentropy_rollback`、`positive_real_negentropy_drives_evolution`）与 `Domain B` 自反域闭合（`meta_process_closed_in_domain_B`）约束：幻想回放直接阻断，`gain - cost <= 0` 自动回滚，只有外部真实界膜正负熵才能推动元机制演化。在 320 拍新世界实测中，`MetaRevisionProcess` 已从真实行动正负熵（累计 `+0.2029`）自发完成了 3 次版本演化（`split_z_threshold` 由 `2.8 -> 2.79594`，`rollback_count = 0`）。

---

## 一、全库 Lean 4 形式验证与零公理信任审计（天一 + 天七 + 可塑过程内核）

| Lean 4 模块（全部纳入 `CGBAxioms.lean`） | 核心已证定理族 |
|---|---|
| `KanLi_Heaven1_CausalOcean.lean` | `V1C–V5` 与 `Domain B` 桥接、三轴正交、`ocean_eval_perm_invariant` / `residency_invariant`、`shared_slot_zero_write_obstruction`、`rel_cont_ep_retract`、`rel_cont_transport_revision_commutes_exact`、`crystallizeDarkChannel_preserves_semantics_and_expands_concepts`、`interventional_holon_immune_to_observational_mislabel` |
| `KanLi_Heaven7_FireClosureAndWoodSeed.lean` | `dependent_fire_zero_recipient_drift`、`feedback_section_closure`（`p ∘ k = id_B`）、`ocean_isolated_lanes_zero_starvation`、`multispan_demux_ambient_invariance`、`action_continuity_end_to_end`、`higher_order_wood_collapses_inquiry_cost`、`composed_holon_metabolic_replacement` |
| `KanLi_PlasticProcessKernel.lean` | `port_mismatch_cannot_compose`、`mother_phrase_calc_send_cannot_compose`、`parTensor_rev_right_independent`、`plasticBisim_refl/symm/trans`、`plasticBisim_congr_seq`、`plasticBisim_congr_par`、`behavioral_eq_not_implies_plastic_eq`、`lazyCompiled_run_uses_only_fast`、`lazyCompiled_plastically_equiv_composite`、`imagined_meta_edit_zero_effect`、`nonpositive_negentropy_rollback`、`positive_real_negentropy_drives_evolution`、`meta_process_closed_in_domain_B` |

全库实跑验证（`lake build CGBAxioms` `7514 jobs` + `CGBAxioms/AuditAll.lean`）：

- 全库统计：`modules = 216`、`declarations = 13103`、`theorems = 7539`
- 坎离三大模块合计：`declarations = 997`、`theorems = 397`、`non_foundational_axioms = 0`（无任何 `sorry`、无任何自定义公理）

---

## 二、收敛后的新世界主体结构与 48D 统一因果质料 `D`

核心包目录：`mengli_kanli/`（AST + 扫描强制校验零 `scripts/ib_local/` 导入、零 `16351` 遗留引用、零 `128D` 维度残留、零领域先验词表）。所有器官共享同一 48D 内生空间 $D$（16D 通用语法/结构锚点通道 + 32D 原始字节场通道，随结晶动态生长）：

| 模块 | 统一后的 `CausalProcess` 职责 |
|---|---|
| `mengli_kanli/schema.py` | `CausalId`/`VersionId`、三轴状态、证据物理来源 `EvidenceOrigin`、保留多来源的 `OpenObligation` |
| `mengli_kanli/process_kernel.py` | 唯一内核：`PortType`、`PortTypeMismatchError`、`PlasticBisimViolationError`、`ContHandle`、`Feedback`、`CausalProcess`、`SeqProcess`、`ParProcess`、`LazyCompiledProcess`、`MetaRevisionProcess` ($\mathcal{M}$)、`WoodGeneratorProcess` ($\mathcal{W}$)、`compose`、`tensor`、`replace`、`verify_plastic_bisim` |
| `mengli_kanli/carriers.py` | 双载体 `ContinuousChartCarrier` 与 `ExplicitMorphismCarrier`（`LinearAffineOp`、`SmoothGatedPiecewiseOp`、`SeqComposeOp`、`HigherOrderCombinatorOp`、`BodySelfPolicyOp`）均继承并实现 `CausalProcess` 的 `run`/`rev` 与负熵/反向回传 |
| `mengli_kanli/holon_matter.py` | 48D 同空间自同态进程：`MembraneBytePerceptionOp`（`utf8_bytes -> D`，Byte-SSM + 反对称有序对 + 在线原型还原 `decode_outcome_utf8`）、`EPDualCausalOp`（关系面↔暗水 + 精确交叉协方差 `C_da` + 无损概念结晶）、`TemporalStateOp`（`D -> D` 跨拍工作态）、`PortActionHolonOp`（`D -> Receipt(port)` 零先验自学习端口） |
| `mengli_kanli/ocean_store.py` | 继承 `CausalProcess`，内建无上限 SQLite WAL 只追加版本 DAG，内置 `MetaRevisionProcess` 与 `WoodGeneratorProcess` 一等版本节点并由 `MetaRevisionProcess` 统一驱动结构护盾/反驳/分裂 |
| `mengli_kanli/fire_engine.py` | 将指向/措辞/派发统一为类型化 `PortPointProcess ; PortPhraseProcess ; PortSendProcess` 串行链；支持异步分道（平静流与接触流隔离）、部分/多段回执与向 `MetaRevisionProcess` 输送净负熵 |
| `mengli_kanli/umwelt_arena.py` | 纯 UTF-8 界膜四端口异步环世界（`book` / `calculator` / `mother` / `blackhole`） |

---

## 三、全量验证结果（16/16 单元测试 + 320 拍独立双对照 + 外部 `16351` 法医对比）

### 3.1 16 项自动化单元测试与结构护栏（`pytest` 全部通过）

`D:/conda_envs/vox/python.exe -m pytest tests/test_kanli_water_fire_foundation.py -v` 实跑 **`16 passed in 21.80s`**：
- 含零旧体导入与零领域词表扫描（覆盖 `process_kernel.py`）；
- 无上限冷热驻留、排列/阻塞零漂移、`tau` 光滑性、图↔态射及关系↔暗水精确交换律与无损结晶、局部否定分裂、一等高阶组合；
- **4 项收敛核心验证**：
  - `test_port_typed_compose_impossibility_and_backward_credit`：跨端口混拼直接触发 `PortTypeMismatchError`，同端口链反向回传更新 `expected_gain` 与 `settled_count`；
  - `test_plastic_bisim_congruence_and_behavioral_only_rejection`：行为输出一致但 `rev` 冻结的 `FrozenBehaviorProc` 在 `replace` 中被 `PlasticBisimViolationError` 当场拒斥，而真实双载体及 `compose` / `tensor` 复合链全通过同余验证；
  - `test_lazy_compiled_replacement_turns_off_compute_and_preserves_future_plasticity`：40 次前向调用仅走 `fast_proc`（`provenance_run_calls == 0`），遭遇结构性反证惊喜时唤醒 `cold_provenance`（`unpack_events == 1`）并保持未来等价进化；
  - `test_meta_revision_and_wood_processes_negentropy_gated`：验证 `IMAGINED` 抛异常、非正净负熵回滚不变、正外部真实负熵同时推动 $\mathcal{M}$ 与 $\mathcal{W}$ 升版及 $\mathcal{W}$ 同空间组合拒错。

### 3.2 独立纯新世界 320 拍四端口环世界实测（来自 `results/published/kanli_water_fire_crucibles_20261207.json`）

| 指标 | 清洁书本组 (`umwelt_320_clean`) | 冲突错误书本对照组 (`book_mislabels_exceptions=true`) |
|---|---|---|
| 活跃世界头 / 版本总数 / 谱系闭合 | `9` / `310` / `true` | `9` / `312` / `true` |
| 早 → 中 → 晚留出集均值 MSE | `0.10270 → 0.0001388 → 0.0001388` | `0.10270 → 0.0001388 → 0.0001388` |
| 留出集 UTF-8 直接解码准确率（早 → 晚） | `0.0 → 1.0`（`5` 类全部 `1.0`） | `0.0 → 1.0`（`5` 类全部 `1.0`） |
| 例外区（`mother_exc`）晚段 MSE / 解码率 | `4.96e-7` / `1.0` | `4.96e-7` / `1.0` |
| 施事/受事语序分辨（`"狗追猫"` 对 `"猫追狗"`） | `true`（`"猫躲避"` 对 `"狗躲避"`） | `true`（`"猫躲避"` 对 `"狗躲避"`） |
| 极性否定保持（`"麻雀"` 对 `"企鹅"`） | `true`（`"会飞"` 对 `"不会飞,会游泳"`） | `true`（`"会飞"` 对 `"不会飞,会游泳"`） |
| 跨拍实体记忆召回（有状态 vs 无状态消融） | `18/18` vs `0/18` | `18/18` vs `0/18` |
| 黑洞自主淘汰（前半问询 → 后半问询） | `10` → `0`（可靠性 `0.0882`） | — |
| 端口自学路由留出准确率（计算器 / 妈妈） | `16/16` / `16/16` | `16/16` / `16/16` |
| 动作后果特异性（真实端口 vs 交换端口） | `18/18`（MSE `0.000705` 对 `0.300604`） | — |
| 暗水无损结晶（结晶数 / 最大预测跳变） | `4` / `1.27e-11` | `4` / `1.27e-11` |
| $\mathcal{M}$ 在线负熵自演化（修订数 / 累计净负熵 / 回滚） | `3` / `0.20286` / `0`（`split_z: 2.8 → 2.79594`） | — |
| 干预反驳裂变 / 护盾拦截矛盾书页次数 | `0` / `0` | `2` / `48` |
| 平静流结算率（含 `60` 黑洞僵尸压测） | `1.0`（`321/321`） | — |
| 反馈截面闭合验证 (`p ∘ k = id_B`) / 代谢花销演变 | `39` / 早 `31.75` → 晚 `0.0` | — |

高阶木种组合对照实验（12 个两阶段任务 $h_m = g \circ f_m$）：一阶需 `96` 次组合问询（MSE `0.4123`），高阶木组合 `0` 次额外问询（关系面与连续面 MSE 均为 `1.38e-11`）。

### 3.3 外部只读 `16351` 法医对照（`scripts/postmortem_16351_autopsy.py`）

SHA-256 只读校验全通过（`readonly_integrity_verified: true`，`8100` 局历史有效经历）：
- 排列与冷存降级最大预测差 `0.0`；移除 `10` 条断亲规则改变 `0` 局（旧身体 `3409`/`3420` 局、`148` 翻转）；
- `1e-6` 微扰与 `fp32 ↔ fp64` 翻转均为 `0`；`ep24`/`ep58` 两类运输—修订交换 `pred_commute_max = 0.0`；
- 历史错投拦截 `38/38`（错发 `0` 对旧身体 `29`）；`200` 僵尸下平静流 `436/436` 全结算（缺失 `0` 对旧身体 `338`）；妈妈多段批次 `60/60`（书页乱序差 `0.0`）；未知来源合并 `20/20`；`1620` 局真实动作特异性 `0.1264` 对交换 `0.1561`（差异 `0.0848`，旧身体 `0.3070` 对 `0.3073`）。

---

## 四、后续木金演化入口（基于同一内核自然生长）

既然所有器官与元策略均已在同一 `CausalProcess[I, O]` 内核及 Lean `KanLi_PlasticProcessKernel` 之上立极，第二拍木金不再需要新造外挂模块，只需：
1. **木的日常自发涌现**：启用并演化 `WoodGeneratorProcess`（如 `auto_compile=True`），在日常多拍交互流中自动识别重复共现的过程前缀并压成可懒解包、带 `PlasticBisim` 证人的复合过程节点；
2. **金的自主元裁撤与生成解码**：扩大 `MetaRevisionProcess` 对代谢预算、冷热降级阈值与结晶触发条件的可塑参数范围，并将前端原型解码升级为基于木组合算子的开放结构生成进程。

---

## 五、复现命令

```powershell
# 1. Lean 4 全库编译与信任审计
cd lean/CGBAxioms
lake build CGBAxioms
python scripts/audit.py # 或运行 AuditAll.lean 校验全库 0 非基础公理

# 2. 纯新世界 16 项单元与闭环测试（完全不依赖任何历史存档）
D:/conda_envs/vox/python.exe -m pytest tests/test_kanli_water_fire_foundation.py -v
D:/conda_envs/vox/python.exe scripts/run_kanli_water_fire_crucibles.py --ticks 320

# 3. 含外部只读 16351 法医对照的完整发布报告
D:/conda_envs/vox/python.exe scripts/run_kanli_water_fire_crucibles.py `
  --archive "F:/mengli-longrun-16025-20261207/body/causal_archive_6f39a72f91af89ac0e298cd3eae822743fc97bb514e8fbe313abec3b0b49536d.sqlite" `
  --checkpoint-gz "F:/mengli-longrun-16025-20261207/body/last.pt.gz" `
  --metrics "F:/mengli-longrun-16025-20261207/body/metrics.jsonl" `
  --output "results/published/kanli_water_fire_crucibles_20261207.json"
```
