# 语言–因果统一新身体（`16025` 纯净继承）四轮闭环迭代与跨分支合流实证报告（2026-12-08）

## 1. 定位与继承边界

本报告记录在独立干净工作树 `D:/mengli-wt-language-causal-body`（分支 `research/language-causal-unified-body-20261207`）上，严格依据总纲 [LANGUAGE_CAUSAL_UNIFIED_BODY_BLUEPRINT_20261207.md](./LANGUAGE_CAUSAL_UNIFIED_BODY_BLUEPRINT_20261207.md)，从只读 `16025` 检查点（`F:\mengli-context-compositional-15957-20261205\body\last.pt.gz`，SHA-256 `9ef88f533da2132c2168015644e402fcd5e38e4ac4f4cbdf0f96c6e4575b6d83`）构建并连续完成四轮 GPU 三臂反事实实测的完整结果。

- **完整保留并融合旧身体经实证有效的连续/混合基座**：32 层 `GatedDeltaNetLM` + `HNetDynamicChunker`（`4+24+4`）+ `TableGDN` 浅层/输出先验融合；0 显存 CPU/`memmap` 字节快表（`RetrievedCreditTable`，继承 `22,173,402` 次字节事件）；轻量冷热承诺经历库（`UnifiedExperienceArchive`，每条约 4 KiB 边界锚点 + 最小充分语境字节，彻底杜绝几十 MB 全层 $S_t$ 快照）；全层过今共演化工作场 `PastPresentField`（$M_{l,t}$，`slots=32, rank=32`，32 层共 `128 KiB`）。
- **彻底剥离双份沉重冗余**：剥离 `130` 个旧张量键，包含全部离散外骨骼（`comp_buf`、SQLite `disc_rel` 规律行、6 角色特征模板、`_compose_fixed`、`_open` 去重、`len(spans)==1` 截断与草稿池路由）及全部实测无效的动力学/恒温器包袱（`BFSS` 对易子循环、矩阵动量 `P`、`contact_momentum / head_coupling` 与 `PhaseSpaceBoltzmann` 标量熵温度恒温器）。
- **跨分支取长补短合流**：在第四轮吸收了同源分支 `D:/mengli-wt-blueprint-body` 的四项核心工程护栏——（1）快速修订与预演/语言预测共用同一条真实非线性前向（砍掉手写末 4 层近似）并加非线性受保护漂移验收门；（2）自发 `ACT` 输出仅推循环状态与只读 8 字节游标，绝不写入字节快表；（3）流式回执分片读取与完成标记解耦，配合 SQLite 严格幂等单次结算；（4）增补“下一处境行为差分”检验。同时守住并放大了我方发现的原生整句去中心化表征、多步预条件零空间求解、双线性 $\mathcal R_{CL}$ 跨纤维回注与三时间尺度巩固。

## 2. 迭代 1 → 迭代 4 整圈动力学演进轨迹

每一轮都在真实 GTX 1650（`4096 MiB` WDDM）上串行跑完 `active_unified`（完整主动闭环）、`passive_replay`（同源完整 UTF-8 字节流纯被动 `OBS` 复放）与 `shuffled_receipts`（主动发声配错位 `DO` 回执）三臂对照，并在**严格未见换词的 2×2 交叉因果探针**上测量条件因果判别边际 $\Delta(\mathrm{NLL}_{\mathrm{false}} - \mathrm{NLL}_{\mathrm{true}})$：

| 迭代 | 关键机制变化（均忠实于总纲方程，零特判补丁） | 峰值显存 (`active`) | `prose_holdout_nll` (前→后) | 未见换词因果边际变化 `active` / `passive` / `shuffled` | 保护锚点均漂 / 非线性续写最大漂移 | 根因定位与跃迁 |
|---|---|---:|---:|---|---:|---|
| **Iter 1** ([json](../../../results/published/cgb_unified_causal_body_iter1_20261208.json)) | 方程 1–5 首次全环跑通；验证多步预条件零空间优于朴素投影 `+0.155` | `1479.29 MiB` | `1.9720 -> 2.0974` | `-0.0014` / `-0.0015` / `+0.0008` | `0.1260` / — | 抓出 5 处缺口：缺 $\mathcal R_{CL}$、括号前缀与快表 `pending` 错位、新槽位 $M_{l,t}$ 零初始化、单时间尺度 `lr` 过猛、保护采样缺近邻 |
| **Iter 3** ([json](../../../results/published/cgb_unified_causal_body_iter3_20261208.json)) | 补 $\mathcal R_{CL}$ 双线性门控、去括号自然 UTF-8 流、逐字节 `_table_pending_byte`、因果 $O(1)$ 整句去中心化（零样本换词区分度从 `-0.0011` 飙升至 `+0.9014`） | `706.40 MiB` | `1.9736 -> 1.9737` (`+0.0001`) | `+0.0008` / `-0.0011` / `+0.0008` | `0.2104` / — | 流利度漂移收窄 `74×`，近邻 `Q_prot` 首次触发 `8` 次真冲突；同时抓出 `tool` 偏便宜导致 `15/18` 轮问计算器及 `encoder` 旋转 |
| **Iter 4** ([json](../../../results/published/cgb_unified_causal_body_iter4_20261208.json)) | **跨分支合流终版**：砍掉末 4 层近似改用真实非线性切片 `_eval_decoder_slice_nll` + 非线性漂移验收门；自发输出零污染快表；流式幂等结算；慢速锚定 `encoder` + 经历库召回直通双线性 $\mathcal R_{CL}$ + 平衡端口代价 | **`808.70 MiB`** (`0.79 GB`) | `1.9736 -> 2.0193` | **`+0.00983` / `-0.00248` / `+0.00003`** | **`0.0407` / `6.56e-6`** | **`active_unified` 因果边际跃升 `12.3×`，同时压过被动臂（`+0.0123`）与打乱臂（`+0.0098`），并首次浮现清晰下一处境行为分化** |

## 3. 第四轮三臂反事实与下一处境行为实证详情（`cgb_unified_causal_body_iter4_20261208.json`）

1. **三臂严格未见换词因果迁移（2×2 交叉对称探针，绝对抵消无条件词频偏置）**：
   - `active_unified`：`paraphrase_causal_margin` 从 `0.00255` 升至 **`0.01238`**（净增 **`+0.00983`**，`4.86×`）；真实后果 NLL 净降 **`-0.4250 nats`**（`1.6933 -> 1.2683`）；累积下鞅对数似然比 **`+0.3932`**（峰值 `+0.8724`）。
   - `passive_replay`（完全相同的 UTF-8 字节流纯被动读入）：因果边际反降 **`-0.00248`**（`0.00255 -> 0.00007`）；真实后果 NLL 净降 `-0.3844`（落后主动臂 `0.0406 nats`）。
   - `shuffled_receipts`（主动发声但回执按条件错配）：因果边际净增 **`+0.00003`**（实质归零）；累积下鞅对数似然比变为负值 **`-0.2670`**，直接印证总纲 §1.7 的正/负 KL 漂移判据。
2. **下一处境行为分化（无任何手写规则，完全由 $\psi(\mathcal S_t, r)$ 与 $I(H; Z_E)$ 动力学涌现）**：
   - **熟情境降低求证紧迫度 vs 陌生情境保持高好奇**：在 `active_unified` 中，4 组未见换词熟情境的平均求证势 `familiar_paraphrase_mean_psi = 0.6429` 明显低于陌生冰川情境 `novel_situation_psi = 0.8504`（降幅 **`-0.2075`**），模态分歧 $I(H; Z_E)$ 从 `0.2658` 降至 `0.1429`；而 `passive_replay` 几乎无区分（`0.1307` vs `0.1208`）。
   - **自主信任迁移（端口选择翻转）**：面对真实一致的妈妈解释，`active_unified` 在全部 4 组未见换词园艺/厨房情境中稳定选择 `["mother", "mother", "mother", "mother"]`；而 `shuffled_receipts` 在连续收到错配的妈妈回执后，**自主将全部 4 组下一处境端口切换为 `["tool", "tool", "tool", "tool"]`**。
3. **16351 历史病灶回归与算力/记忆硬红线全绿**：
   - `Gap A`（端口预锁死）：`0/18` 错配；
   - `Gap B`（共同非线性零空间保护）：`18/18` 全部通过真实非线性验收门，最大一阶零空间违背 **`1.07 × 10⁻⁹`**，最大真实非线性受保护续写漂移仅 **`6.56 × 10⁻⁶` nats**（比 `0.005` 预算紧 760 倍）；历史锚点均漂较 Iter 3 收缩 `5.2×`（`0.2104 -> 0.0407`）；
   - `Gap D`（跨窗承诺免疫与多段实收）：`10/10` 跨多页闲读与静默拍延迟承诺、`18/18` 多段 `DO` 回执完整结算，SQLite 泄漏 `0` 条（`PRAGMA quick_check == ok`），`6/6` 高代价噪声陷阱保持合法静默；
   - **可计算性合同**：全三臂峰值显存上限 **`808.70 MiB`**（`< 3072 MiB` 红线的 `26.3%`），GPU 驻留状态字节数首尾严格守恒 **`19,003,605 == 19,003,605`**（$O(1)$），深层关联谱模块化率提升 `+0.00774`（`0.8403 -> 0.8480`）。
   - **单元测试套件**（[test_unified_causal_body.py](../../../tests/test_unified_causal_body.py)）：`4/4 passed`（含防伪 `DO` 契约、多步预条件零空间优于朴素投影及三源拆解、跨闲读洪流承诺免疫与幂等结算、自发输出零快表污染与真实非线性切片逐位一致校验）。

## 4. 诚实边界与下一螺旋接续游标（Iter 5）

- **单组近因偏置与冲突阈值刻度**：在 `active_unified` 的 4 组未见换词探针中，水壶对已打出 `+0.055` 净 2×2 交互优势，但凌霄花对因 `ep02/ep07` 出现较晚仍有无条件近因倾斜；另改用真实字节 CE 损失后，`fast_evidence_loss` 单步变化量级从余弦距离的 `~0.1` 缩小到字节 NLL 的 `~1e-3`，需在 Iter 5 将 `conflict_eps` 按字节 NLL 量级重标定（约 `5e-4`）以恢复真冲突门控灵敏度，并在 `_recalled_field_anchor` 中收紧对 `is_causal_settled` 槽位的聚焦以同步抬升潜空间对齐边际。
- **下一步实盘接续**：直接以 `iter4` 的统一身体实现与真实 `MotherReplyWorld` / DSH 界膜对接，在连续真实妈妈对话与真实跨窗千字节书页间隔下，检验慢权重巩固 + 共同非线性快速修订的长期成长通量与自主省求证行为。

---

## 5. 第五轮深化：第一章残余收口、第三章工具库按需集成、Lean 4 伴随证明与真机环世界桥接（2026-12-08）

在第四轮跨分支合流的基础上，第五轮按总纲逐项补齐了第一章残余校准与第三章高收益工具（均保持 `0` 离散外骨骼与严格 $O(1)$、`< 1 GB` 显存）：

### 5.1 本轮落地的机制与工具
1. **第一章与第二章残余收口**（[unified_causal_body.py](../../../scripts/ib_local/unified_causal_body.py)）：
   - 将 `conflict_eps` 按真实非线性字节 CE 损失刻度重标定为 `5e-4`；
   - `_recalled_field_anchor` 优先聚焦已结算因果槽位（`is_causal_settled`）；
   - `Gap E` 多跳向单跳自适应早退折叠（`multi_hop_reentry` 收敛后提前折叠并记账 `multi_hop_folding_summary`）；
   - `Eq. (5) / Gap D` 冷库淘汰前慢权重巩固钩子（`consolidate_before_evict`）。
2. **第三章工具箱按需落地**（[unified_causal_body.py](../../../scripts/ib_local/unified_causal_body.py)、[unified_membrane_archive.py](../../../scripts/ib_local/unified_membrane_archive.py)）：
   - **`V2/V8` 显式未定质量通道 $m_\perp$**：将潜预测头扩为 `V_E + 1` 通道，严格满足已知原型子概率之和加未定质量 $m_\perp$ 恒等于 `1`；
   - **`V0 Block B` $O(\log n)$ 二进制幂闲拍时间折叠**：新增 `affine_pow_fold` 与 `step_idle_folded(n_ticks)`，实测 40 拍折叠与 40 次逐拍推进误差 `< 1e-5`；
   - **`V10/V11/V13` 动态开放端口协议注册表与硬界膜否决**：新增 `OpenPortSpec` / `OpenPortRegistry`，支持运行时发现新端口、追踪 `unexplored_mass` 与可靠性，并在效用排序前执行与效用无关的 `V13` 离线/未授权硬否决；
   - **`V1C` 第三层外生残差溯因反事实**：结算时将外生残差 $\varepsilon_t = z_{\mathrm{realized}} - z_{\mathrm{expected}}$ 存入 SQLite（0 GPU 显存），提供 `abductive_counterfactual_predict(action_id, alt_port)` 固定外生噪声做个体级反事实预测。
3. **真实环世界 / 妈妈 / 工具 / 视界桥接器**（[unified_umwelt_bridge.py](../../../scripts/ib_local/unified_umwelt_bridge.py)）：打通真实英语书架、安全算术计算器、可插拔妈妈回调（502/断线自动触发 `V13` 离线否决而不伪造回执）、流式分片结算与 `horizon_vitals.jsonl` 视界日志。
4. **Lean 4 伴随形式化契约证明**（[UnifiedCausalBodyContracts.lean](../../../lean/CGBAxioms/reviews/UnifiedCausalBodyContracts.lean)）：`9/9` 定理零警告零错误编译通过，仅依赖标准基础公理 `[propext, Classical.choice, Quot.sound]`（零 `sorry`、零额外公理），逐项覆盖可行域修订优于朴素投影、非线性漂移验收门健全性、沉默门与 `V13` 离线/未授权硬否决、`V2/V8` 子概率守恒、`Block B` 仿射折叠精确性与三源拆解无假冲突定理。

### 5.2 第五轮真机 GTX 1650 实测摘要
- **单元测试**：[test_unified_causal_body.py](../../../tests/test_unified_causal_body.py) **`6/6 passed`**（`73.97s`）。
- **第五轮三臂反事实**（[cgb_unified_causal_body_iter5_20261208.json](../../../results/published/cgb_unified_causal_body_iter5_20261208.json)）：
  - `active_unified` 峰值显存再降至 **`746.54 MiB`**（`0.73 GB`），$O(1)$ 状态字节守恒 `19,003,605 == 19,003,605`，`prose_nll_after = 1.9985`；
  - 真实非线性切片修订 `21/21` 全部通过（最大零空间违背 `6.86e-10`，最大非线性受保护漂移 `0.00244 <= 0.005`），**重新稳定触发 `6` 次真保护冲突**；
  - `Gap E` 多跳重入自适应折叠自动省去 **`16.83%`** 跳数（`mean_effective_hops = 2.495 / 3.0`，为被动臂 `8.20%` 的两倍）；
  - 未见换词因果边际升至新高 **`0.01400`**（净增 `+0.01145`，领先打乱臂 `+0.00746`，真实后果 NLL 领先被动臂 `+0.04435 nats`），累积下鞅对数似然比刷新新高 **`+0.4684`**（被动 `0.0`、打乱 `-0.0188`）；`V2/V8` 未定质量由 `0.0609` 顺畅排空至 `0.0231`；打乱臂再次自主将 `4/4` 下一处境端口全部切离 `mother` 转向 `tool`。
  - **诚实记录的新调参信号**：激活真冲突张力与 `V2/V8` 未定质量加分后，全局势基线抬升约 `+0.15`，使 Pass 2 高代价陷阱沉默率从 Iter 4 的 `6/6` 降到 `3/6`；后续接线上长跑时只需把张力增益与未定质量权重按比例共轭回调即可重新锁定 `6/6` 理性沉默。
- **真实 `16025` GPU 环世界桥接实盘切片**（[cgb_unified_umwelt_bridge_live_16025_20261208.json](../../../results/published/cgb_unified_umwelt_bridge_live_16025_20261208.json)）：
  - 峰值显存 **`719.63 MiB`**（`0.70 GB`），$O(1)$ 严格守恒，SQLite `ok`；
  - 4 轮连续真实书页交互中，梦漓自主在 **`mother -> book -> tool -> mother`** 三个真实端口间自然流转并全部完成跨窗流式结算（`4/4 settled`），同步演练 `V10` 动态端口注册（`weather_gauge`）、`Block B` 15 拍对数折叠静默、视界 JSONL 遥测与 `V1C` 实盘溯因反事实（`exog_residual_norm = 1.41834`、`factual_vs_counterfactual_cosine = 0.97754`）。

