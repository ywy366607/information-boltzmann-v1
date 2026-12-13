# Lifecore 理论依赖图：从公共生成质料到历史现象的真实数学依赖

> 本文按**实际数学推导与不可约依赖**（而非功能模块名称）整理 `V0–V21.35`、`GOB-1–15` 与 `V-GOB`（含 `ed4ab748`、`fa3b0b34`、`da3772a1`）的理论谱系。凡历史档案缺件，均明确标注继承来源与复验边界，绝不凭摘要补造。

---

## 一、自下而上的真实数学依赖图

底层只放经最小性逆向审计无法继续消去的**基础生成质料（Layer 0）**与**不可约接口约束（Layer 1）**；上面三层为从它们严格导出的派生算子与现象级理论。

```mermaid
flowchart BT
    subgraph L0["Layer 0 · 唯一动力学原语与递归载体"]
        DEXEC["受限可执行域 D_exec ↪ D ≅ B + D×D + (SD)^D<br/>V1C / V5 / V6 / V9Boundary"]
        GEN["有类型带标记未归一化生成核 G_a(x; de, dy) ≥ 0<br/>Core / V4 / V8 / V21.4 / GOB-13"]
    end

    subgraph L1["Layer 1 · 审计确认不可消去的五项正交约束"]
        C_PART["L1.1 未归一化偏质量与拒绝分母<br/>V1C / V8.distribute_not_surjective / ConditionalEffectMemory"]
        C_INFO["L1.2 公开可及投影 I 与非前瞻性<br/>PaidContinuation / V21.4 / V21.9 / ActionDomains"]
        C_JOINT["L1.3 非因子化联合耦合与反例域<br/>BlockA / V18 / ConditionDiscovery.necessary"]
        C_PROV["L1.4 因果事件身份与发起冻结账本 Π<br/>V14.1 / V18.5 / V19.7 / V21.31 / GOB-11,15"]
        C_ECON["L1.5 状态耦合库存(B,r)与前置门槛/上限 + 规范 R<br/>GenerativeRequirement.Phase / BlockD / V21.9,27,28"]
    end

    subgraph L2["Layer 2 · 从 G_a 直接导出的四大基本运算家族"]
        OP_FWD["正向输运 μ' = μ G 与序列复合 G_a ▷ B_e<br/>LifecoreUnifiedReduction.forward_comp, comp_assoc"]
        OP_P1["(P1) 线性期望回拉 G^*_a f（精确伴随）<br/>forward_pullExpect_adjoint / V2 / V20.5 / GOB-13"]
        OP_P23["(P2) 全称责任回拉 G^∀(Q) ⊂ (P3) 存在可达 G^∃(Q)<br/>pullAll_eq_compl_blocked / pullAll_subset_pullSome"]
        OP_P4["(P4) 公开策略 Galois 对偶 A ⊆ B↓ ⇔ B ⊆ A↑<br/>galois_continuation / PaidContinuation / PublicContinuationCover"]
        OP_VAR["精确双线性有限变分 Δ(μG) 与切向 Jet / 闭合<br/>delta_forward_exact / affine_jet / scalar_derivative_closure_noncomm"]
    end

    subgraph L3["Layer 3 · 二次派生机制：抽象、求证、编辑切口与再生经济"]
        DER_ABST["联合反证最小横截与安全放宽 ↔ 主动降反对求证<br/>abstraction_and_inquiry_from_one_refutation_domain (V_GOB_CONDITION_DISCOVERY)"]
        DER_QUOT["临时查询商 / 后缀复用 vs 受保护持久精确商<br/>GOB-12,13 / EditableObservation / V21.9"]
        DER_CUT["首次生效切口（同化≠编辑≠首读）与源态射变化<br/>V21.30–35 / V_GOB_EDIT_CUT / V_GOB_PRODUCTION"]
        DER_REG["反复恢复核 νZ.Attr(T∩Z∩CPre) 与 安全遗忘 vs 净划算释放<br/>V21.5,27,32 / V_GOB_RESIDUAL / BlockD"]
        DER_AUTO["证据去重闭包(S △ T) 与 替代路径保留切断<br/>V19.7 / V_GOB_MAKERS,PURPOSE,RECEIPT_PATH"]
    end

    DEXEC --> GEN
    GEN --> OP_FWD
    C_PART --> OP_FWD
    OP_FWD --> OP_P1
    OP_FWD --> OP_P23
    C_INFO --> OP_P4
    C_JOINT --> OP_P4
    GEN --> OP_VAR
    C_PROV --> OP_VAR

    OP_P4 --> DER_ABST
    C_JOINT --> DER_ABST
    OP_P1 --> DER_QUOT
    C_INFO --> DER_QUOT
    OP_VAR --> DER_CUT
    C_PROV --> DER_CUT
    OP_P23 --> DER_REG
    C_ECON --> DER_REG
    C_PROV --> DER_AUTO
    C_ECON --> DER_AUTO
```

---

## 二、六组跨版本重名概念簇的严格辨析（禁止口号式合并）

按任务 §2 要求，对历史上反复出现的 6 组相似术语，逐项核定它们究竟是**同一对象的不同投影**、**同一规律的特殊情形**、**正反伴随算子**，还是**存在不可消去的数学差异**：

### 1. 未来作用域 / 共同后续 / 适配域 / 程序守卫
| 概念 | 精确数学定义与来源 | 与同簇其他概念的关系 | 不可消除差异 |
|---|---|---|---|
| **未来作用域（Scope / Protected Use）** | 从给定出口出发允许被读取或执行的未来程序/编辑集合 $\mathcal U$（`V16.1 FutureEq`、`V18.2`、`EditableObservation.joint`）。 | 作为其余三者的**规范输入**（保护哪些用途）。 | 自身不决定求解或表示，只是保护合同 $\mathcal R$ 指定的观测/动作族。 |
| **共同后续（Common Continuation）** | 存在单一公开策略使同纤维集合 $U$ 内全部历史均满足保护关系 $\exists p\,\forall h\in U,\ \mathrm{ok}(h,p)$（`PaidContinuation.Common`、`ActionDomains`、`GOB-13`）。 | **存在性极化投影**：在 Galois 对偶中等于极集 $U^\uparrow \neq \varnothing$；在行动域等于 $\exists a,\ U \cap \mathrm{losing}(q,a) = \varnothing$。 | 若把共同后续替换成“每个兼容历史各有可行策略”($\forall h\,\exists p$)，直接破产（见 `pointwise_feasible_not_implies_public_common`）。 |
| **适配域（Viability / Recurrent Domain $\mathcal R$）** | 状态与世界轨迹上在合法菜单与硬预算约束下能保安全并反复抵达目标的最大不动点 $\nu Z.\,\mathrm{Attr}_Z(T\cap Z\cap \mathrm{CPre}(Z))$（`BlockD.viabilityKernel`、`V21.5`、`V21.27`）。 | **时序闭环迭代投影**：将单步共同后续与全称责任回拉 $\mathsf G_a^\forall$ 反复耦合到长期状态—资源转移上。 | 需要额外的不动点语义、下降秩与物理钱包条件；单步共同后续成立不代表多步不会耗尽预算（`BlockD.feedback_loop_not_implies_viable`）。 |
| **程序守卫（Program Guard）** | 公开条件读取坐标上的可判定子集条件 $S$，使得命中区间 `cell U read S` 完全躲开反例域 `losing(q,a)`（`ResidualRoute.Solve`、`ConditionDiscovery.Serves`、`V_GOB_CONDITION_DISCOVERY`）。 | **同一反例域的向内可执行实现**：$U \cap \mathrm{losing}(q,a)=\varnothing$ 在给定历史上的条件化句法提取，可跨进程脱壳执行。 | 仅凭形成集局部观测归纳出的等式守卫，若缺少对全局分离器的联合反证验证，仍会产生真实误判（`passive` 151+168 次误判）。 |

### 2. 历史信用 / 变化迹 / 后用价值 / 真实生效位置
| 概念 | 精确数学定义与来源 | 与同簇其他概念的关系 | 不可消除差异 |
|---|---|---|---|
| **变化迹（Change Trace / Tangent Jet）** | 沿真实固定发起—结算参数轨迹累积的一阶灵敏度 $J' = JA + S\,dA + dB$（`V1D`、`V20.2`、`V21.22–35`），或有限变更传播 $\Delta(\mu \mathsf G)$。 | **正算局部导数 / 有限变分**：由 $\mathsf G_a$ 的双线性差直接导出，当且仅当 $dA_i=\lambda_i A_i$ 时在非交换乘法下闭合为标量累加（`scalar_derivative_closure_noncomm`）。 | 丢弃 $J\,\Delta A$ 后对非微小有限变分失真；且只描述“某参数若变则下游状态如何变”，**本身不包含世界证据**。 |
| **历史信用（Causal Credit）** | 冻结预测在收到**真实外部回执**后，按原发起版本、原读出投影计算的局部梯度 $Q\,\delta_{\mathrm{logit}}(p - y)$ 或删写对比（`V20.1`、`V21.30–31`、`unified_causal_body` 三态审计）。 | **变化迹与外部真回执的配对乘积**（带版本守卫）：将“可微局部灵敏度”绑定到“独立世界证据”。 | **不可把预测变好当成收到新证据**；过期票据（`stale`）只准入史，不得将旧参数梯度的信用写入新参数版本。 |
| **后用价值（Later-Use Value）** | 某次已获认识/写入/组织在后续真实处境中实际被读出后引起的损失或收益改善 $g_{\mathrm{read}}, g_{\mathrm{persistent}}, G^*_a f$（`V20.5/6`、`V21.15/24/33`、`Iter 7`）。 | **期望价值回拉的经验测量版本**：衡量已采纳变更沿后缀 `v` 的净增量 $\langle b\,\delta L, v\rangle$。 | 没有后续“真实读者”（如 `V21.28` 容量 22 下 `337` 笔准入但 `0` 读者）或受 `grant` 封顶截断时，正后用价值也无法转化为策略优势。 |
| **真实生效位置（First Causal Effect Cut）** | 一次被采纳变更从发起版本提交到第一次参与真实写入、再到第一次能被后续合法读出所见到的精确事件边界（`V21.31`、`V_GOB_EDIT_CUT`、`edit_cut_zero_before_first_write`）。 | **时序因果切口合同**：决定上述三者分别在何处合法求值。 | 在新参数参与写入前，紧接发起预测的变化恒为 `0`（`136/136` 次）；拿整个前缀重估替代首次可见切口会得出完全相反的符号（`-1.11875` vs `+0.52636 nats`）。 |

### 3. 组织生成 / 知识生成 / 工具生成 / 证据生成
| 概念 | 数学本质与来源 | 同源性与不可消除差异 |
|---|---|---|
| **组织生成（Organization Formation）** | 把多步或高阶条件过程凝结为可复用的较低成本/共享载体（`V19.5`、`V21.25/35`、`V_GOB_ORGANIZATION`、`ResidualRoute`、`V_GOB_LIVING_DOMAINS`）。 | 同受 `(S, E, a, r, context) -> q` 超边与 $\mathsf G_a$ 组合律支配。**不可约差异**：组织只降本、改变缓存或扩展有界菜单，**绝不增加关于世界的独立统计似然**（选择与重编译本身不是外部证据）。 |
| **知识生成（Hypothesis / Differentiating Law Formation）** | 从失配或反例分裂最小相容解释/扩大关系区分粒度（`V18.14/16`、`V21.1`、`V_GOB_RELATION_OBJECTS`、`V_GOB_LOCAL_AUDIT`）。 | 改变内部相容假设集合 $U$ 的几何划分；“发现需要新类”与“知道如何划分”是不同时刻，必须靠行动实收排除竞争假设。 |
| **工具生成（Tool Birth / Action Menu Expansion）** | 通过合法物理制造改变未来可用的行动菜单与状态库存（`V21.8`、`V21.27`、`V_GOB_MAKERS`、`V_GOB_PURPOSE`）。 | 真正扩展了状态转移核的可选动作集（改变了 $\mathsf G$ 的定义域与可行前驱 $\mathrm{CPre}$），但**只有通过实际使用取得新回执才能产生新证据**；制造出的物体（物理存量）与“如何再造它的配方”（生成组织）是两个产物。 |
| **证据生成（Evidence Receipt Production）** | 经合法界膜端口发起有代价试探后由独立世界返回的实际标记 $e$（`V19.7`、`V19.8`、`V20.10`、`V21.29`）。 | **唯一拥有真实世界约束权的来源**，受事件身份去重（$S \triangle T$ 抵消）与同源噪声边界约束（`V19.8`），任何内部推演都不可假冒外部证据。 |

### 4. 遗忘 / 释放 / 压缩 / 再生 / 临时不可用
| 概念 | 精确数学差异 |
|---|---|
| **精确/永久压缩（Permanent Quotient Compression）** | 对受保护合同内全部未来合法延续/编辑/硬安全均满足交换图 $q_{t+1}\circ F_e = \bar F_e \circ q_t$ 后的等价合并（`V21.9`、`EditableObservation`）。信息无需重建。 |
| **临时不可用 / 查询商（Temporary Query Quotient / Cold Residency）** | 不删源事实与版本身份，仅在当前查询步合并中间求值或在本地热区卸载至温冷区（`GOB-12`、`R5 lifecore_metabolism`、`offload_cold_objects`），不改真值。 |
| **可再生遗忘 / 释放（Paid-Regenerable Release）** | 从主动维持库中释放组织 $z$ 省下维护费，使其仍留在**有偿生成闭包** $\mathcal C_{\mathsf G}^{\le K}(B \setminus \{z\})$ 内（`V21.32`、`V21.33`、`V_GOB_RESIDUAL`、`safe_forgetting_iff_covers_regeneration`）。**不保证一定比保留更划算**（`regenerable_not_implies_profitable_release`）。 |
| **非单调撤回 / 反例遗忘（Counterexample Retraction）** | 原规则被真实反例证伪后缩小其适用范围或降权撤回（`BlockC.nonmonotonic_revision_reduces_error`、`V_GOB_EVIDENCE_REOPENING`、`reopen`）。这是真值修正而非资源卸载。 |

### 5. 主动性 / 条件反求 / 因果辨识 / 长期准备
- **共源**：全部源于 `RefutationDomain` / 反向回拉。
- **区分（不可合并）**：
  - **条件反求**：纯内部运算，从后继需求逆推当前最小库存/前提或无反对守卫（`GeneratedContinuation.pull`、`ConditionDiscovery.discover`）；
  - **因果辨识**：对多个相容世界区分哪个公开动作能降低最坏剩余反对（`ConditionDiscovery.probe`、`RefutationDomain.public_choice`、`ActionDomains`）；
  - **长期准备**：多拍资源跨期协同，第 $t$ 拍牺牲局部收益/额外制造，只为在第 $t+k$ 拍进入更高价值或唯一可行的恢复区（`V20.10` `causal vs sham/fleeting`、`V_GOB_LIVING_DOMAINS` 第 14 拍、`V_GOB_WHEN_TO_ACT`）。

### 6. 自催化 / 组合复用 / 生成资格 / 可再生适配
- **共源**：受条件形成超边 $(B, E, a, r, \text{context}) \to q$ 与有偿生成闭包 $\mathcal C_{\mathsf G}^{\le K}(B)$ 统摄。
- **区分（不可合并）**：
  - **组合复用**：旧组织片段或编译后继被多次/跨任务拼接使用（`V_GOB_RESIDUAL` 74 次新拼路），只算计算复用的潜在节省；
  - **生成资格（Reachability / Admissibility）**：组织存在降低了下一生成式的启动门槛，使原本超预算的目标跨入 $\mathcal C_{\mathsf G}^{\le K}$；
  - **自催化（True Net Autocatalysis）**：必须有同证据切断对照组证明「删去该组织且允许所有合法替代路径重求后，新组织的形成变得更昂贵或不可达」，且生命周期完整扣费后仍有净盈余（`V19.7`、`GOB-6`、`V21.27` `grant=6` `667->683`、`V_GOB_PRODUCTION`、`V_GOB_RECEIPT_PATH`）；
  - **可再生适配（Regenerative Viability）**：世界可独立漂移甚至破坏既有工具/假设，身体能在有限预算下反复退回并重新建立对新世界的适配关系 $\mathcal R(B, W)$（`GOB-14/15`、`BlockD`、`V_GOB_AUTONOMY`）。

---

## 三、历史档案完整性与真实边界清点

1. **完整存在于仓库代码库且本轮直接验证**：
   - **V0–V13**：`lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/` 下全部 **77 个 `.lean` 模块及 `.olean`**。
   - **V14.0–V21.10、V21.12–V21.25、V21.27–V21.32、V21.34–V21.35**：全部分别位于 `lean/纯粹数学模型/解压/` 与 `合卷/` 中。
   - **GOB-2、GOB-4–GOB-13、GOB-15**：完整原包均位于 `lean/纯粹数学模型/解压/` 与 `合卷/`。
   - **V-GOB（`ed4ab748`、`fa3b0b34`、`da3772a1`）**：全部 20 份 Lean `reviews/*.lean` 源码、全部 `scripts/witness/` Python 模块、`tests/test_v_gob_*.py` 与 `results/published/v_gob_*` JSON 均直接可用。
2. **仅通过后继继承包还原/定位，无独立压缩包的 6 组历史子版本**：
   - `V21.11`（缺失 `objects.py`，`V21.28` `test_live` 无法直接导入重跑，仅核对已保存的 `cold_21.json.gz`/`shared_21.json.gz` 账本）；
   - `V21.26`（缺失 `organization.py`/`recovery.py`，由 `V21.27`/`V21.28` `INHERITANCE.zh.md` 索引）；
   - `V21.33`（缺失 `use.py`/`test_use.py`，由 `V21.34`/`V21.35` `dependencies.sha256` 验证定位）；
   - `GOB-1`（完整参考代码及继承测试保存在 `GOB-2/gob1_reference.py` 与 `test_gob1_reference.py`）；
   - `GOB-3`（完整核生成代码保存在 `GOB-4/birth.py` 与 `grow.py`）；
   - `GOB-14`（完整说明、`CROSSWALK14-reference.md` 与 `audit14.py` 保存在 `GOB-15` 中）。
