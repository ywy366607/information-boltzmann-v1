# Lifecore Stage D/E/F：四层策略包含归因、三层踏脚石因果审计与七臂全量验证（2026-12-14）

- **前序基线**：远端已发布基线 `44c14f595edda00437fccbde122f9f2bdd19ba31` -> Stage A `330e0702d2e5b83d5a6c747d63cf79ef02cafb6e` -> Stage B/C `fd9d57a1`
- **发布数据**：[lifecore_continuation_stage_def_20261214.json](../../../results/published/lifecore_continuation_stage_def_20261214.json)（SHA-256 前 12 位 `8f3a4f9d2578`，`2,119,433 B`，`10/10` 内部源码与语料哈希全匹配，`11/11` 既有历史发布 JSON 逐字节未改）
- **核心代码**：[joint_public_oracle.py](../../../scripts/witness/lifecore_kernel/joint_public_oracle.py) · [unified_body.py](../../../scripts/witness/lifecore_kernel/unified_body.py) · [future_use_study.py](../../../scripts/witness/lifecore_kernel/future_use_study.py)
- **形式证明与单测**：[LifecoreFutureUse.lean](../../../lean/CGBAxioms/reviews/LifecoreFutureUse.lean)（累计 **33 条**定理，零 `sorryAx`，全部 8 份 Lean `-DwarningAsError=true` 通过） · [test_lifecore_future_use.py](../../../tests/test_lifecore_future_use.py)（42 项，全部 canonical 回归与 `test_v_gob_*.py` 合计 **138 项通过**）
- **主账本约束**：唯一运行体 `UnifiedLifecoreBody`；不增设 LC 编号；不修改 `price='1/256'`、`reward=4`、`rent=1`、`WORK_UNITS_PER_CASH=8`、48 拍日程、语料或种子；`当前最高验收层` 保持 `[3, 0, 8, 9, 4]`，`当前运行体累计覆盖` 保持 `[9, 8, 5, 2]`。

---

## 一、Stage D：为什么实盘 `renewal < renewal_once`——四层分解与五类使用事件

此前在 7 臂对照中出现“允许多次复用的 `renewal` 实盘总分低于首用即废的 `renewal_once`”。本阶段按四层严格拆解，消除“模型缺策略”“求解与执行不一致”与“实盘治理开销拖累”之间的混淆。

### 1. Layer 1 & Layer 2：精确模型策略空间包含与单调性（$\Pi_{\mathrm{once}}\subseteq\Pi_{\mathrm{repeat}} \implies V^*_{\mathrm{repeat}}\ge V^*_{\mathrm{once}}$）

在独立精确有理数神谕 [joint_public_oracle.py](../../../scripts/witness/lifecore_kernel/joint_public_oracle.py) 中实现 `verify_once_subset_repeat_inclusion`：从 `once` 模式求得的最优策略树出发，在 `repeat` 动力学下通过**第一阶段显式释放已暴露组织**构造等价模拟轨迹。全部 **10 组**受控配置（紧预算 `wallet=256` 覆盖 `H ∈ {1,2,3} × allow_formation ∈ {False,True}` 共 6 组 + 宽预算 `wallet=500` 覆盖 `H ∈ {1,2} × allow_formation ∈ {False,True}` 共 4 组）全部满足 `sim_diff == 0`、`V*_repeat >= V*_once`，其中 **6/10 组出现严格优势**（累计触发 `20` 次显式释放）：

| `H` | `allow_formation` | `wallet` | `V_abs(once)` | `V_sim(in repeat)` | `sim_diff` | `V_abs(repeat)` | `repeat - once` | `V_rel(once)` | `V_rel(repeat)` | 显式释放 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `False` | 256 | `10781/2` | `10781/2` | `0` | `10781/2` | `0` | `4988` | `4988` | 0 |
| 1 | `True` | 256 | `10781/2` | `10781/2` | `0` | `10781/2` | `0` | `4988` | `4988` | 0 |
| 2 | `False` | 256 | `49793/8` | `49793/8` | `0` | `27709/4` | `+5625/8` | `44003/8` | `12407/2` | 2 |
| 2 | `True` | 256 | `49793/8` | `49793/8` | `0` | `27709/4` | `+5625/8` | `44003/8` | `12407/2` | 2 |
| 3 | `False` | 256 | `104217/16` | `104217/16` | `0` | `29899/4` | `+15379/16` | `91367/16` | `53373/8` | 6 |
| 3 | `True` | 256 | `104217/16` | `104217/16` | `0` | `29899/4` | `+15379/16` | `91367/16` | `53373/8` | 6 |
| 1 | `False` | 500 | `10781/2` | `10781/2` | `0` | `10781/2` | `0` | `4988` | `4988` | 0 |
| 1 | `True` | 500 | `10781/2` | `10781/2` | `0` | `10781/2` | `0` | `4988` | `4988` | 0 |
| 2 | `False` | 500 | `28739/4` | `28739/4` | `0` | `7920` | `+2941/4` | `24559/4` | `6875` | 2 |
| 2 | `True` | 500 | `123899/16` | `123899/16` | `0` | `16973/2` | `+11885/16` | `44003/8` | `99891/16` | 2 |

Lean 定理 `policy_space_inclusion_repeat_ge_once` 与 `policy_space_strict_repeat_witness` 形式化了该策略空间包含关系与严格优势见证。

### 2. Layer 3：有限预算付费精化底线保持

覆盖本轮全部 **27 条**续存流（`dev_standard` 9 条 + `dev_tight` 9 条 + `heldout_tight` 9 条，合计 **`1,296` 拍**）：
- `funded_clocks = 1,296 / 1,296`，`unfunded_clocks = 0`；
- `late_refused_wallet = 0`，`p1_rejected_after_fee = 0`；
- `late_after_exhausted = 9`（全部 9 次付费精化预算中途耗尽均稳妥回退并执行了已获支付保障的基线 `P0` 晚读，与 Lean 定理 `paid_refinement_preserves_funded_p0` 一致）。

### 3. Layer 4：实盘净值精确代数分解与五类使用事件

严格遵守代数恒等式（Lean `real_net_value_decomposition` 与 `real_net_value_governance_drag_witness`）：

\[
\Delta \mathrm{Score}
= 4\Delta\mathrm{Completed}
+ \Delta\mathrm{EditTerm}
- \frac{1}{256}\Delta\mathrm{GovCost}
- \frac{1}{256}\Delta\mathrm{ExtCost}
\]

其中治理成本 $\mathrm{GovCost} = \text{future-rent} + \text{future-use} + \text{future-filter} + \text{future-rule}$。三组切面的 `renewal - renewal_once` 精确分解如下：

| 切面（3 种子合计） | `Score` 差 | 履约回报差 (`4*Δcomp`) | 编辑收益差 | 治理现金差 (`Δgov`) | 治理折分差 | 外部接触现金差 (`Δext`) | 外部接触折分差 | `bstop` 差 | 主导负因 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `dev_standard` | `-2.41398` | `0.00000` | `-0.01555` | `+690` (`3938` vs `3248`) | `-2.69531` | `-76` | `+0.29688` | `0` | 治理求解费（`future-use: 3399 vs 2710`）+ 编辑微差 |
| `dev_tight` | `-15.45938` | `-16.00000` (`88` vs `92`) | `+0.12655` | `+868` (`3595` vs `2727`) | `-3.39062` | `-974` | `+3.80469` | `+2` (`4` vs `2`) | 治理费挤压余额触发额外 `bstop` 损失 + 治理求解费 |
| `heldout_tight` | `-4.44386` | `-4.00000` (`91` vs `92`) | `-0.04932` | `+585` (`3409` vs `2824`) | `-2.28516` | `-484` | `+1.89062` | `-1` (`0` vs `1`) | 少 1 项完成 + 治理求解费（`future-use: 2962 vs 2382`） |

**五类使用事件与 `renewal_once` 撤销语义实测**（`matched` / `participated_in_solve` / `read` / `changed_choice` / `improved_realized_outcome` 严格分层，不把检索命中冒充真实改善）：

| 切面 | 臂 | `matched` | `participated_in_solve` | `read` | `changed_choice` | `improved_realized_outcome` | `revoked_after_use` | `regenerated_after_revoke` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dev_standard` | `renewal` | 19 | 92 | 10 | 10 | 5 | 0 | 0 |
| `dev_standard` | `renewal_once` | 17 | 79 | 16 | 13 | 6 | 16 | 19 |
| `dev_tight` | `renewal` | 3 | 63 | 3 | 3 | 2 | 0 | 0 |
| `dev_tight` | `renewal_once` | 0 | 24 | 0 | 0 | 0 | 0 | 0 |
| `heldout_tight` | `renewal` | 8 | 56 | 3 | 3 | 3 | 0 | 0 |
| `heldout_tight` | `renewal_once` | 4 | 40 | 4 | 3 | 3 | 4 | 5 |

**Stage D 明确结论**：实盘 `renewal < renewal_once` **不是**因为 `repeat` 缺失 `once` 策略（Layer 1/2 证明 `policy_space_missing = False`），也**不是**求解/执行断裂（Layer 3 `1,296/1,296` 拍全保、`0` 失配）。真正根因是 **Layer 4 治理求解成本**：在当前 48 拍短视窗下，`renewal` 保留多读幸存者进入联合评估额外消耗 `+585 ~ +868` 现金单位（主要集中在 `future-use` 求解功），在标准档直接扣减 `-2.70` 分，在紧预算下还会把余额推近安全底线造成次生履约减少（`-4` 到 `-16` 分），而当前短程语言流中多读带来的编辑净增量尚不足以摊还这笔多出的治理开销。同时 `renewal_once` 严格遵守“仅撤销调用权、保留原始历史与冷再生资格”（标准档撤销 16 次、后续再生 19 次；留出紧撤销 4 次、再生 5 次）。

---

## 二、Stage E：同切口纯调用权踏脚石切断与三层因果追踪

严格区分三层因果（Lean `stepping_stone_tier_separation`），**绝不将 Tier 1 夸大为 Tier 2/3**，也绝不在两臂间切换 `reuse` 模式：

### 1. 历史 `w=476` 切口诚实复核与 `body:9` 产后直接切断
- **切口复核**：Stage A 将预留从过估的 `max_action_need=336` 修正为精确基线 `p0_reserve=273` 后，`w=476` 处的 `free_room` 从 `10` 扩增至 `74`。因此两臂在相同 `reuse='renewal'` 下均能支付 `solve_fee=17` 并以 `formation_choice='now'` 顺利生成 `body:9`（`new_org_created=True`）。
- **`body:9` 产后纯调用权切断（43 拍真实续跑）**：从 `body:9` 诞生后克隆，仅切断 `body:9` 自身调用权并沿同一外生日程 `(cap, goal, n)` 与真实分叉回执续跑 43 拍。`with_body9` 中 `body:9` 参与求解 `1` 次（`participated_in_solve=1`、`matched=0`、`read=0`），两臂后续完成数均为 `26`、总费均为 `9,823`、零分叉拍（`tier2_action_changed=False`、`tier3_delta=0`）。

### 2. Stage B/C 纯调用权踏脚石切口（`w=490`，两臂同为 `reuse='renewal'`）
6 拍 `cap=3` 预热后在 `w=490`（`p0_reserve=273`、`free_room=89`）克隆分叉，**两臂保持完全相同的 `reuse='renewal'`**，仅释放 `lesion_method_same_reuse` 的 `future:renewal_method` 调用权（保留全部历史回执与冷编译再生资格）：

| 审计层级 | `intact_method`（持有 `renewal_method`） | `lesion_method_same_reuse`（仅切断调用权） | 判定 |
|---|---|---|---|
| **Tier 1：新组织形成资格** | `meta='hit'`，`solve_fee=24`，`choice='later'`，**生成 `body:16`**（`new_org_created=True`） | `meta='compile'`，`solve_fee=24`（配额中途截断回退 `P0`），`choice='skip'`（`new_org_created=False`） | **已闭合（`True`）** |
| **Tier 2：后续 41 拍真实动作/诞生改变** | 41 拍续跑 `body:16` `participated_in_solve=1`，`matched=0`，`read=0`，`births_after=11`，分叉拍 `0` | 41 拍续跑 `births_after=11`，分叉拍 `0`（仅租费 `35 vs 34` 与求解费 `1104 vs 1105` 互抵） | **未闭合（`False`）** |
| **Tier 3：可持续正网络净收益** | `completed_after=25`，`final_cost=10,169`，`final_wallet=281` | `completed_after=25`，`final_cost=10,169`，`final_wallet=281`（净分差 `0.0`） | **未闭合（`False`）** |

### 3. 既有紧预算自然分叉重归类
此前 `renewal` 与 `renewal_direct` 之间的全流轨迹分叉（本轮紧预算复测出现于 `seed=235, clock=47`：`renewal=['en_reader',16,False,True]` vs `renewal_direct=['',0,False,False]`）涉及跨出生策略差异，正式重归类为 **`cross_birth_policy_trajectory_divergence`**（`direct_same_cut_causal_claim = False`），不再作为同切口因果踏脚石宣称。

---

## 三、Stage F：七臂完整对照验证（开发标准、开发紧预算、未见留出紧预算）

### 1. 非续存基线逐字段零回归
`never` 与 `cover` 在开发标准（`35/135/235`）与开发紧预算（`35/135/235`）共 **12/12** 条流上，与远端基线 `44c14f59` 在 `counts / cost / realized_score / actions / stream / decision_gain` 六项字段上 **100% 逐字段一致**（`project` 与 `cover_direct` 亦全部保持原值不变）。全部 63 条流均守住 `6/6`（3 种子 `18/18`）原读出义务。

### 2. 开发紧预算（`wallet=430, grant=190`，种子 `35/135/235`，144 提案）

| 臂 | 基线 `44c14f59` 完成/总分（`bstop` / 租金） | Stage D/E/F 完成/总分（`bstop` / 租金 / 增益） | 相对 `44c14f59` 变化 |
|---|---:|---:|---|
| `never` | `94 / 268.46` (`0` / `0`) | `94 / 268.46` (`0` / `0` / `0.0000`) | 逐字段全同（总分仍居第 1） |
| `renewal_once` | `88 / 242.92` (`9` / `59`) | **`92 / 258.14`** (`2` / `47` / `0.0000`) | **`+4` 完成、`+15.21` 分、`-7 bstop`**（反超 `project` 与 `cover`） |
| `project` | `91 / 254.24` (`0` / `990`) | `91 / 254.24` (`0` / `990` / `-0.4249`) | 逐字段全同 |
| `cover` | `91 / 253.86` (`0` / `665`) | `91 / 253.86` (`0` / `665` / `-0.0054`) | 逐字段全同 |
| `cover_direct` | `90 / 250.55` (`0` / `593`) | `90 / 250.55` (`0` / `593` / `+0.3767`) | 逐字段全同 |
| `renewal` | `85 / 230.53` (`11` / `106`) | **`88 / 242.68`** (`4` / `95` / `+0.1266`) | **`+3` 完成、`+12.15` 分、`-7 bstop`**（仍低于 `once` 与 `never`） |
| `renewal_direct` | `85 / 230.83` (`10` / `90`) | `88 / 242.48` (`4` / `95` / `+0.1266`) | `+3` 完成、`+11.65` 分（`renewal` 略高于 `direct`：`28019 < 28069`） |

### 3. 预注册未见 UTF-8 留出紧预算（`wallet=430, grant=190`，种子 `335/435/535`，144 提案）

| 臂 | 基线 `44c14f59` 完成/总分（`bstop` / 租金） | Stage D/E/F 完成/总分（`bstop` / 租金 / 增益） | 相对 `44c14f59` 变化 |
|---|---:|---:|---|
| `never` | `96 / 275.43` (`0` / `0`) | `96 / 275.43` (`0` / `0` / `0.0000`) | 逐字段全同（总分仍居第 1） |
| `renewal_once` | `91 / 255.09` (`5` / `60`) | **`92 / 259.05`** (`1` / `63` / `+0.1957`) | **`+1` 完成、`+3.95` 分、`-4 bstop`**（高于 `project`/`cover`） |
| `project` | `92 / 258.55` (`0` / `894`) | `92 / 258.55` (`0` / `894` / `-0.2207`) | 逐字段全同 |
| `cover` | `91 / 255.24` (`0` / `572`) | `91 / 255.24` (`0` / `572` / `+0.5952`) | 逐字段全同 |
| `renewal` | `90 / 250.55` (`9` / `87`) | **`91 / 254.60`** (`0` / `83` / `+0.1464`) | **`+1` 完成、`+4.06` 分、`bstop: 9 -> 0`**（`3/0` 零负编辑） |
| `cover_direct` | `91 / 254.45` (`0` / `641`) | `91 / 254.45` (`0` / `641` / `-0.1708`) | 逐字段全同 |
| `renewal_direct` | `87 / 239.20` (`12` / `108`) | `90 / 250.40` (`0` / `82` / `+0.1464`) | `+3` 完成、`+11.20` 分、`bstop: 12 -> 0`（`renewal` 高于 `direct`） |

### 4. 开发标准补给（`grant=360`，种子 `35/135/235`，144 提案）

| 臂 | 基线 `44c14f59` 完成/总费/总分（租金） | Stage D/E/F 完成/总费/总分（租金 / 增益） | 诚实备注 |
|---|---:|---:|---|
| `never` | `103 / 30,990 / 290.95` (`0`) | `103 / 30,990 / 290.95` (`0` / `0.0000`) | 逐字段全同（总分第 1） |
| `project` | `103 / 32,761 / 285.71` (`1048`) | `103 / 32,761 / 285.71` (`1048` / `+1.6851`) | 逐字段全同 |
| `cover` | `103 / 32,893 / 285.33` (`784`) | `103 / 32,893 / 285.33` (`784` / `+1.8175`) | 逐字段全同 |
| `cover_direct` | `103 / 33,022 / 284.83` (`784`) | `103 / 33,022 / 284.83` (`784` / `+1.8175`) | 逐字段全同 |
| `renewal_once` | `103 / 32,226 / 287.27` (`106`) | `103 / 32,887 / 284.44` (`112` / `+0.9008`) | 全行动联合评估增加 `+661` 求解功 |
| `renewal` | `103 / 32,536 / 285.92` (`128`) | `103 / 33,501 / 282.02` (`113` / `+0.8853`) | 租金再降（`128->113`），但全行动联合评估总费 `+965`；优于 `renewal_direct` |
| `renewal_direct` | `102 / 32,709 / 281.24` (`118`) | `103 / 33,634 / 281.50` (`106` / `+0.8853`) | `bstop: 1 -> 0`，完成 `102 -> 103` |

---

## 四、诚实保留的开放边界与下一步研究入口

1. **治理求解开销尚未摊还（LC18 / LC19 / LC21）**：在固定 `price='1/256', reward=4, rent=1` 与 48 拍短视窗下，联合精确评估与多读幸存者管理新增的 `future-use` 求解功导致标准档与紧预算下 `never > renewal_once > renewal`。因此 `LC18 / LC19 / LC21 / LC22` 全部保持原有验收层级不提前升级。
2. **踏脚石 Tier 2 / Tier 3 尚未闭合（LC18）**：`w=490` 纯调用权切断严格证实了 Tier 1（`future:renewal_method` 改变下游 `body:16` 的形成资格），但在 41 拍真实续跑中 `body:16` 尚未改变下游行动或产生净收益差（Tier 2/3 为 `False`）。后续进入更长、高复现率的真实语言流（妈妈/书页连续生活）时，应以同一三层口径检验跨组织协同是否自然涌现 Tier 2 与 Tier 3。
3. **验证与复现命令**：
   - 全量回归：`138 passed`（8 份 `tests/test_lifecore_*.py` + 全部 `tests/test_v_gob_*.py`）；
   - Lean 编译：全部 8 份 `lean/CGBAxioms/reviews/Lifecore*.lean` 在 `-DwarningAsError=true` 下 `exit=0`，其中 `LifecoreFutureUse.lean` 累计 33 条定理零 `sorryAx`；
   - 复现：`python -B -X utf8 -m scripts.witness.lifecore_kernel.future_use_study scratch/continuation-stage-def.json --continuation-stage-def`。
