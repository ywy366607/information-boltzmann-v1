# 全身生成综合 · 施工路线与对齐合同

**上位文档**：[WHOLE_BODY_GENERATIVE_SYNTHESIS_20261207.md](WHOLE_BODY_GENERATIVE_SYNTHESIS_20261207.md)（1a0d785）。本文把那份设计落成可执行的阶段、退出条件和数学约束，供实施者逐刀执行、评审者逐刀核对。设计文档的总令、禁令和 §5 验收全部继续有效；本文只补充顺序、判据和数学细节。

**基线**：f846586（R5）+ 0220fcf（界膜回环修复）+ 1a0d785（设计）。活体源档 `E:\mengli-shared-innovation-16060-20261206`（16064，`7eadf1bf…971dee`）只读。

---

## 0. 一句话诊断：同一条生成规律被手写了八次

设计文档说"统一停在输出层，没进入生产过程"。在普通 GDN 上，这句话可以数出来。现役 `decay_then_delta` 这条规律

$$r=S^\top k,\quad e=\tau(v,r)-\gamma\alpha r,\quad P=\alpha S+\beta k e^\top,\quad S^+=\mathrm{Admit}_b(P),\quad o=(S^+)^\top q$$

在代码里有至少八份独立手写的实现，各自决定规律长什么样：

| # | 实现 | 位置 |
|---|---|---|
| 1 | 参考逐步循环 | `gated_deltanet.py::GatedDeltaNetLayer.forward` |
| 2 | Triton 前向 | `gdn_fused.py::_state_step/_forward_kernel` |
| 3 | Triton 反向 | `gdn_fused.py::_backward_kernel` |
| 4 | 单字节解码 | `gdn_decode_step.py::_recur` |
| 5 | 接触动量融合扫描 | `contact_momentum_fused.py::_scan/contact_tangent` |
| 6 | 接触动量参考 | `contact_momentum.py::transition/observe`、`momentum_contact_reference.py` |
| 7 | BFSS 动量捕获 | `bfss_gdn_capture.py::observed_momentum`、`bfss_momentum_fused.py` |
| 8 | 分层/端点切片 | `table_gdn.py::_run_layer_slice/predict` |

工作区里正在进行的第一刀（`gdn_process.py`，预测增益 \(\gamma\)）为了改一个子项，**不得不手改 #1–#8 中的七处**。这正是割裂的度量。

所以 A 阶段的真实目标可以写成一个可数的量：

> **改变生成项的一个合法子项，需要手改的独立代码处数，从 8 降到 1（生成项本身）；其余实现只声明自己能匹配哪些子项模式，并由生成项派生的测试检验。**

这就是"Triton 内核成为生成结构的一种有效实现，而不再独立决定生成规律"的操作含义。

---

## 1. 数学对齐：普通 GDN 生成项的文法、编辑与合法域

### 1.1 子项文法（有限、已审核）

```
read      ρ(S,k)      = Sᵀk
predict   π           = γ · α · ρ                 # γ 为结构常数，现役 γ=1
target    τ(v,ρ)      = v                         # 现役
                      | v + η(softsign(gρ+v) − v) # feedback 目标（已有 FEEDBACK lowering）
residual  e           = τ − π                     # 导出子项：动量与敏度的唯一来源
write     P           = αS + β k eᵀ
admit     S⁺          = P                          # 无预算
                      | P · b / max(R(P), C(P), b) # 行/列 L1 预算（现役 b=32）
readout   o           = (S⁺)ᵀ q
```

两条纪律：

- **消费者引用子项，不重算子项。** 0ccf8dd 的共用接触残差定理已经说明：动量 \(M^+=M+gk(e-M^\top k)^\top\) 与记忆共享同一个 \(e\)。在生成项里，\(e\) 是 `Bind` 导出的子项（WIP 的 `_body()` 已经导出 `Pair(o, Pair(S⁺, e))`）。#5–#7 应当消费这个导出量的语义，而不是各自重写 `r = v - memory*αSᵀk`。
- **生成项只描述单层单事件的状态转移。** 投影、卷积、门控、MLP、H-Net 路由仍由原生路径维持，并在状态合同里逐项声明。

### 1.2 编辑分类与对应合同

| 编辑 | 例子 | 合同 | Lean 依据 |
|---|---|---|---|
| E0 等价重写 | \(\alpha(S^\top k)\to(\alpha S)^\top k\)（WIP `reassociate`） | 在 \(Q=\{o_t,S^+,e_t,P^+,\text{敏度},\partial L/\partial\theta\}\) 上浮点容差内相等 | V10 `eval_rewrite`/`eval_inline` |
| E1 有界非等价子项替换 | \(\gamma\in\{0.75,0.5\}\) | 新行为符合新项语义；持存、历史、学习保持 | V9 `propagate_correct`/`propagate_application`，V8 `higher_order_change_correct` |
| E2 目标子项替换 | \(\tau\): identity → feedback | 同 E1，并要求接触动量 lowering 匹配或显式拒绝 | 同上 |
| E3 准入子项替换 | Admit 形式变化 | 同 E1，且须重新给出收缩条件 | 同上 |

### 1.3 合法域由收缩性推出，而不是手写清单

WIP 用 `ADMITTED_GAINS = (0, .5, .75, 1)` 列出允许的 \(\gamma\)。更好的做法是从动力学推出合法域，再把有限清单降为"已编译的 lowering 集合"。

取 \(\|k\|=1\)（现役 `F.normalize(k)`），沿 \(k\) 方向的读出 \(y=S^\top k\) 在一次写入下满足

$$y^+=\alpha(1-\beta\gamma)\,y+\beta\,\tau .$$

不考虑准入时，沿 \(k\) 的收缩条件是 \(|\alpha(1-\beta\gamma)|<1\)，即

$$0\le\gamma<\frac{1+1/\alpha}{\beta}.$$

因为 \(\alpha,\beta\in(0,1)\)，右端恒大于 2，所以 **\(\gamma\in[0,2]\) 在任何数据下都沿 \(k\) 收缩**；垂直于 \(k\) 的分量只受 \(\alpha\) 衰减。由此得到两条可检验预测：

1. 不动点 \(y^\*=\tau/\gamma\)（\(\alpha\to1\)）：\(\gamma<1\) 使检索量放大到 \(1/\gamma\) 倍，于是 **准入预算会更频繁地起作用**，`budget_correction_rms` 应上升。
2. \(\gamma=0\) 退化为带衰减的赫布累积，同样稳定，但会丧失删除能力，同键改写时误差 `error_norm` 应上升。

这两条预测是 B 阶段"用真实证据区分两个解释"的天然材料（见 §3 P2）。

**Lean 任务（小，必做）**：在 `lean/CGBAxioms/reviews/` 增加标量沿键动力学的收缩定理：\(\alpha,\beta\in(0,1),\ \gamma\in[0,2]\Rightarrow|\alpha(1-\beta\gamma)|<1\)，以及不动点 \(y^\*=\beta\tau/(1-\alpha(1-\beta\gamma))\)。lowering 的合法性检查引用这个区间，不再引用手写元组。

### 1.4 时间折叠在可编辑项上的形式

无准入作用时，单步是仿射的：

$$S^+=A S+B,\qquad A=\alpha(I-\beta\gamma\,kk^\top),\qquad B=\beta k\,\tau^\top .$$

（\(\tau=v\) 时退回设计文档的形式。）组合律 \((A_2,B_2)\circ(A_1,B_1)=(A_2A_1,\ A_2B_1+B_2)\) 不变。关键在于：**\(\gamma\) 被编辑后，折叠公式自动跟着变**。从生成项派生的实现天然与编辑相容，手写实现做不到这一点。这是 D 阶段要证明的东西，不是性能本身。

准入有一个精确的可检条件：\(\mathrm{Admit}_b(P)=P\) 当且仅当 \(\max(R(P),C(P))\le b\)（`corr == 0`）。所以"在一个区间内准入不起作用"本身就是一种可以从运行数据中获得、事后核验的认识。

---

## 2. 对工作区进行中第一刀（`gdn_process.py`）的评审

工作区里已经有实施者在做 A 的第一刀：对象 `lifecore:body:gdn:terminal-association`，子项 `prediction = γ·α·Sᵀk`，有限 lowering 到 Triton `MEMORY` constexpr，绑定最后一层，经 `stage_edit → commit_lifecore_change` 发布。方向与设计一致，予以确认。

**做得对的地方**

- 生成项是真实子项组合，不是 `Primitive("gdn")`。
- 等价重写（`reassociate`）与非等价编辑（\(\gamma\ne1\)）分开见证。
- `lower()` 只认有限审核模式，其余拒绝。
- 发布失败时回绑旧版本；checkpoint 配置与归档版本有一致性校验（`validate_archive_binding`）。
- \(\gamma\) 已贯穿参考、融合前向/反向、接触动量、BFSS 捕获和端点切片。

**提交前必须补的六项**

1. **唯一写者。** `layer._association_gain` 是任何代码都能写的属性。`bind()` 应是唯一写者；增加一个测试，扫描源码确认没有其他赋值；恢复时由 checkpoint 中 pinned `VersionRef` 重新派生。
2. **合法域。** 改为 §1.3 的收缩区间加 Lean 引用；`ADMITTED_GAINS` 只表示已编译的 lowering。
3. **经历记忆键漂移。** 最后一层（index 31）就是 `experience_layer=31`。编辑它会改变 4096 条经历记忆的检索键分布。状态合同必须声明：已存键不重写，新键在新版本下生成，并在 A/B 中报告检索命中率变化。否则就要改选一个非经历层，并在报告里说明理由。
4. **退化路径的代价。** \(\gamma\ne1\) 时，`gdn_decode_step` 与 `bfss_momentum_fused` 会退回慢路径。要在报告中给出实际耗时，不能隐藏。补上 `_recur` 的 `MEMORY` 支持属于 P1.5 的内容，不在本刀做。
5. **中断恢复。** 测试三种情形：commit 后、checkpoint 保存前崩溃；checkpoint 保存后、归档未 commit；两者都完成。前两种都要能恢复到一致状态（checkpoint 的 pinned 版本优先，归档保留全部版本）。
6. **语义—生产相容测试。** 用 `eval_term` + `primitive_registry()` 在小张量上求出参考值，与 #1、#2、#5、#7、#8 在 \(\gamma\in\{1,0.75,0.5\}\) 下逐项比较 \(Q\) 中的量。这是 \(\llbracket\mathrm{Edit}_{body}(b,e)\rrbracket\simeq_Q\mathrm{Edit}_D(\llbracket b\rrbracket,e)\) 的实际形态。

---

## 3. 阶段路线：一条纵线贯穿，再横向吸收

原则：先让**同一个生成项**纵向穿过 A→B→C→D，再横向扩到其他层和其他递推。每个阶段都要有一条旧权威真实退出，否则不算完成。

```mermaid
flowchart LR
  P0["P0 阻断缺陷"] --> P1["P1 横梁：生成项接管最后一层"]
  P1 --> P15["P1.5 实现由生成项派生"]
  P15 --> P2["P2 自我认识与共同变化"]
  P2 --> P3["P3 开放条件生成求证"]
  P3 --> P4["P4 认识生成更经济实现"]
  P4 --> P5["P5 横向吸收"]
```

### P0 · 阻断缺陷（一个提交，不展开）

- 12,749 与 12,752 源头对象数差异：查明并写入台账。
- `CalibratedPreviewCarrier` spot-check 在第 8 次候选后卡住。
- R5 读 `engine._r2_preview_carrier`，R2 写 `model._r2_contact_carrier`：统一为一个名字。
- `test_schema23_event_reference_valued_in_joint_condition_use`：确认是基线既有问题，最小修复或标为已知问题。
- `can_substitute` 的 transport 认证按坐标、时域、观测分别检查，不能用单个布尔值覆盖。

**退出**：上述五项各有测试或台账结论。

### P1 · 横梁：生成项成为最后一层普通递推的唯一权威

承接 WIP，补齐 §2 的六项。

**退出条件（全部满足）**

- 在 16064 研究副本上做 A/A（E0 重写）：权重 SHA 不变；735 个张量键、48,204,863 个元素不变；logits、\(S\)、\(P\)、敏度在容差内一致；存盘重载一致。
- A/B（\(\gamma=0.75\)，相同字节、相同随机上下文）：下一次真实转移改变；学习一步后继续可学；重载后绑定与归档版本一致；§1.3 两条预测给出实测值（成立或不成立都如实报告）。
- 对该层而言，`recurrence` 字符串分支不再能覆盖生成项。
- 不扩到 32 层，不写代码生成器。

### P1.5 · 实现由生成项派生（A 真正完成的标志）

- 由 `lower(closure)` 产生一个 **lowering 签名**（例如 `{MEMORY: γ, FEEDBACK: bool, BUDGET: b}`），作为 #1–#8 的唯一输入；删除各处 `getattr(layer, '_association_gain', 1.0)`。
- 每个实现声明 `supports(signature) -> bool`。不支持就走参考路径或明确拒绝；不允许静默忽略子项。
- 从生成项自动产生性质测试：对每个声明支持的签名，比较该实现与 `eval_term` 参考值。
- 补 `gdn_decode_step._recur` 的 `MEMORY` 支持（单个 constexpr，而不是内核重写）。

**退出**：改一个合法子项只需改生成项；§0 表中八处实现都由签名驱动，并有派生测试覆盖。

### P2 · 同一机制产生"关于身体的认识"和"身体的变化"（B）

**目标**：让编辑显式规律的那套变化机制，也能提出对身体生成项的编辑；让编辑本身由证据驱动，而不是由研究者手写 `proposal(version, gain)`。

1. **自我因果认识对象。** 在 lifecore store 中登记一个显式假设，例如"最后一层预测增益影响准入频率与同键改写误差"。它带两个竞争解释：H₁ 来自 §1.3 的 \(1/\gamma\) 放大机制；H₂ 认为是保持率 \(\alpha\) 的分布在起作用。两者对 `budget_correction_rms` 和逐头 `esq` 给出不同预测。
2. **证据。** 在已记录的真实经历切片上做共享 \(\Xi\) 的影子 A/B（只读，不污染在线状态）。用 V9 `select_spec` 在有限候选 \(\{\gamma=1,0.75,0.5\}\) 上选择，收益为留出 NLL 减去完整成本。产物是**候选编辑**，不是发布。
3. **生产者入共同变化。** 复用 `lifecore_change._lc_propose_meta_edit` / `run_learner_closure` 的模式，由 learner closure 产生身体生成项的 `EditSpec`。`gdn_process.proposal()` 退为合法性约束（类型 + 收缩区间），不再是提案来源。
4. **连续学习的共同合同。** `step_optimizer` 的 lineage 记录当时 pinned 的身体生成项版本。结构发布时声明 \(\mu_e\)：没有新增参数，优化器矩恒等运输；有新增参数（如 E2 的 \(\eta,g\)）时，新参数以零矩、等价初值进入。
5. **候选生成开放化。** `relation_discovery` 不再用固定六切片和前四 ID 作为上限。候选按目标类型、开放条件和可用依赖生成；身体生成项是同一文法下的合法目标。

**退出**：至少一项旧的专用提案或终裁（`proposal()` 手写入口，或 `relation_discovery` 固定切片）被共同类型化变化接管，并且这个变化穿过 P1 的生产路径。发布仍需维护者批准；自然证据不足时，保留未知和证据需求，不制造成功剧本。

### P3 · 未闭合的假设自己生成求证行动（C）

P2 的假设若缺少区分条件，就是一个未完成的 `ContinuationVal`。

- 候选行动由开放条件生成：在自身记录上计算（影子 A/B）、重激活经历、读书页、问妈妈、暂缓。它们共享同一个开放条件和后继合同，不先归入 `direct_slow / memory_recall / external_probe` 三档。
- 评分 = 预期后继 × 可辨别性（两个解释的预测分歧）× 任务相关性 − 完整代价。不把字节数、未知质量或固定 bonus 当信息收益。
- `three_tier_gate.decide_tier` 对这类过程退出终裁，只作为初始提案来源之一。
- 409/502、未确认、稍后回复都进入续体，走 `reroute_or_defer_commitment` 的真实生产路径；新动作必须由界膜合法发出。

**退出**：同一个真实开放过程能继续、等待、恢复、改道或合法暂缓；至少一个旧的固定档位不再决定它。单测与自然接触分别报告。

### P4 · 认识生成更经济的实现（D）

**先测再建。** 在真实切片上统计逐块 `corr == 0` 的比例，即准入不起作用的区间占比，以及真实生活中各类调用的序列长度分布（解码以 T=1 为主；书页读取和端点查询是长 T）。

- 若长 T 路径上准入不起作用的块占比高：由生成项派生分块仿射（WY 形式）实现，块末用 `corr` 事后核验，不满足就回退逐步递推。它必须对 \(\gamma\) 编辑自动相容（§1.4）。候选生产路径是书页预填充和 `terminal` 端点查询。
- 若占比低或没有净收益：**报告"未找到经济折叠"并停止**，不做无关内核测量。
- H-Net：让分块边界成为折叠区间的候选来源；旧分块遥测不计为新收益。
- 驻留、重开、局部塑性的代价进入实现选择，不只记账。

**退出**：一条真实生产路径由生成项派生的实现接管，后继与学习保持，完整代价有净收益；或者有依据地报告开放边界。

### P5 · 横向吸收

按"能否吸收旧机制"排序，每一步先问它是否只是同一文法的新子项：

1. 其他层的普通递推（同一生成项，不同绑定）。
2. E2 feedback 目标：已有 `FEEDBACK` lowering，但当前融合内核在 feedback 时禁用接触动量（`not feedback`）。这是手写分支的人为排斥：生成项里 \(e\) 已含目标子项，动量直接消费 \(e\) 即可。合并这一处等于吸收一条旧分支。
3. `contact_exchange` / `evidence_exchange`、卷积历史：先写成子项再迁移，不能写就保留原生并声明。

---

## 4. 贯穿全程的纪律（实施者必读）

**每个提交回答设计文档 §5.2 的六问**，另加两条：

- 本提交后，§0 表中独立手写实现还剩几处？
- 本提交退出了哪一条旧权威？没有退出的，标为"支撑性提交"，不计入阶段完成。

**防漂移绊线**

- 连续两个提交没有退出任何旧权威，就停下来重新对齐路线，不继续做局部优化。
- 只改内核、指标、日志、缓存或遥测的提交，不报为融合进展。
- 发现更好的共同切口可以调整，但要在提交说明里写出依据的共同规律。

**禁止**

- `Primitive("gdn" | "optimizer" | "plan")` 整器官打包。
- 任意 Python/CUDA 代码生成执行器。
- 中央元控制器、自我改造代理、第二套执行器或规律库。
- 每个 token 写结构版本；把 GPU 张量序列化进 SQLite。
- 让待验证假设为自身改造提供唯一证明。
- 修改授权、界膜边界、存活保护、验证器或资源上限。

**物理与运行约束**

- 16064 源档只读，所有实验在同源研究副本上做。
- 等价迁移保持 735 键 / 48,204,863 元素；非等价发布若改变参数集，必须在迁移合同中声明。
- 显存 ≤ 2.8 GiB；GPU 与 pytest 串行运行；GPU Python 用 `D:/conda_envs/vox/python.exe`。
- 只推送 `ib-repo codex/cgb-stage123-samebase-freeze-20261127`；不暂存无关脏文件。
- 妈妈服务不可达时保留真实边界，不伪造回复，不阻塞身体重构。
- 用语：环世界、界膜、视界。

---

## 5. 最终见证（争取，不预设）

真实经历 → 关于最后一层生成项的自我因果认识（两个解释）→ P3 产生的求证行动取得区分证据 → 共同变化机制提出编辑 → 独立核验 + 维护者批准 → 生成项发布、八处实现随之改变 → 连续状态与经历记忆迁移 → 再次真实经历 → 同一认识被修订或复用 → P4 依据该认识选择更经济的实现。

只实现一部分时，报告缺失的边界，身体继续真实生活。
