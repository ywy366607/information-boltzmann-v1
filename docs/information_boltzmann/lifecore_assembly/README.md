# Lifecore 总装入口

2026-12-14　[历史合流 Stage 1–3](HISTORICAL_CONFLUENCE_20261214.md) · [合流实测 `69a6434f708d`](../../../results/published/lifecore_historical_confluence_20261214.json) · [让后一次推演继承前一次已经买到的选择](PAID_VISITS_20261214.md) · [旧轨迹重放](../../../results/published/lifecore_visit_cuts_20261214.json) · [27 条文件流](../../../results/published/lifecore_paid_visits_20261214.json) · [26 次核验](../../../results/published/lifecore_visit_marks_20261214.json)

2026-12-14　[一个组织凭什么再活一拍](#一个组织凭什么再活一拍) · [统一继续标准补给](../../../results/published/lifecore_renewal_20261214.json) · [统一继续紧预算](../../../results/published/lifecore_renewal_tight_20261214.json) · [留出与三世界适应](../../../results/published/lifecore_renewal_heldout_20261214.json) · [凝结求解办法与判断自身的形成规律](#凝结求解办法与判断自身的形成规律) · [覆盖见证标准补给](../../../results/published/lifecore_coverage_20261214.json) · [覆盖见证紧预算](../../../results/published/lifecore_coverage_tight_20261214.json) · [未来用途共同决定求证、接触和修订](#未来用途共同决定求证接触和修订) · [标准补给](../../../results/published/lifecore_future_use_20261214.json) · [低补给](../../../results/published/lifecore_future_use_tight_20261214.json)

2026-12-13　[唯一进度账本 LC01–LC24](Lifecore-assembly-progress.csv) · [跨载体准入 C1–C7](Lifecore-assembly-contract.md) · [历史来源 T01–T26](../lifecore_reduction/REDUCTION_LEDGER.csv) · [三方交叉复验](../../../results/published/lifecore_assembly_audit_20261213.json) · [复验代码](../../../scripts/witness/lifecore_kernel/assembly_audit.py)

**三方已经接入同一条本地历史。** 以 `6fd9ca79` 为共同基线，LC21 为接合任务。一次求解留下可再执行的做法，带上它成立的条件。下一次支付、运行和实收，可以重用这段做法，也可以反驳它。让这段做法本身参加后续组合和修订，便可以检验认识怎样反过来改变身体。

[最新接合与复验](#一次求解留下什么) · [联合支撑结果](../../../results/published/lifecore_joint_support_20261213.json) · [有偿后用结果](../../../results/published/lifecore_paid_program_20261213.json)

同一个适用域判据已用于选择共同动作和恢复历史计算。前一项保留了 39 处真实分歧，后一项让两次原本付不起的检验得以进行。总装优先保护原有学习与履约能力。两份检验都保留原来的任务和输入。

## 先辨认继承关系

Git 的两次 merge-base 核验都返回前一个提交。三方工作已经在同一条祖先链上。当前本地签出已快进至第三行，复验直接读取该提交的固定归档。此页将进度判断交给原 LC 账本，不另列一份竞争状态。

| 节点 | 接下来继承什么 | 用它裁定哪一类争议 |
|---|---|---|
| [da3772a1](https://github.com/ywy366607/information-boltzmann-v1/commit/da3772a16d1d21d5eb6c7f38d3a09940afeee36b) · 本地 V/GOB | [联合支撑](../../../scripts/witness/v_gob/local_relations.py)、[行动反例域](../../../scripts/witness/v_gob/action_domains.py)、[从反证生成条件](../../../scripts/witness/v_gob/condition_discovery.py)、[主动求证](../../../scripts/witness/v_gob/condition_inquiry.py) | 哪些条件一旦变化，原做法就可能失效。原始求解器、留出日程和反例是对照 |
| [21c830d2](https://github.com/ywy366607/information-boltzmann-v1/commit/21c830d224c21b8cdd895114e910750005b9f93f) · Gemini | [约化](../lifecore_reduction/LIFECORE_UNIFIED_THEORY.md)、[Lean](../../../lean/CGBAxioms/reviews/LifecoreUnifiedReduction.lean)、[有限核与仿射计算](../../../scripts/witness/lifecore_kernel/kernel.py) | 哪些运算可以相互推出、哪些条件删去会使反例复活。五组核验与十一条反例分开看待 |
| [6fd9ca79](https://github.com/ywy366607/information-boltzmann-v1/blob/6fd9ca7931a2ca28a81a969dc65b9d6f03f44202/docs/information_boltzmann/lifecore_assembly/CORE_COMPACT.md) · ChatGPT | [版本程序](https://github.com/ywy366607/information-boltzmann-v1/blob/6fd9ca7931a2ca28a81a969dc65b9d6f03f44202/research/lifecore_assembly/threeway/assembly.py)、[付费后用](https://github.com/ywy366607/information-boltzmann-v1/blob/6fd9ca7931a2ca28a81a969dc65b9d6f03f44202/research/lifecore_assembly/online/online.py)、[原事务](https://github.com/ywy366607/information-boltzmann-v1/blob/6fd9ca7931a2ca28a81a969dc65b9d6f03f44202/research/lifecore_assembly/online/paid.py) | 何时生效、谁承担费用、何时真正得到标签、政策改动是否值得保留 |

基线核验时，附件 ZIP、合同和 CSV 与第三行相应 Git 文件逐字节一致。工作簿压缩包字节不同，三张表的单元格坐标和值逐项相同，共 354 格。以 CSV 作进度依据。四份研究包的摘要见复验 JSON，三路包由 Git 中的八段按序合成。可读镜像缺少历史运行依赖，重放使用三路完整包叠加在线增量的临时副本。

## 三方共同要保护的量

给定版本、余额、时限和当前要保护的后续作用。记 \(U\) 为公开历史仍容许的联合解释，\(B_p\) 为做法 \(p\) 会违背该责任的输入范围。给定这项责任后，已有三种计算可以沿同一判据接续。

\[
  p\text{ 可公开采用}\quad\Longleftrightarrow\quad U\cap B_p=\varnothing.
\]

- **向内试改**。暂时改变读数、删去某次修订，重算是否落入反例域。保留下来的最小条件必须拦住每个联合反例。最小性相对于允许测试的读数与给定分离器成立。
- **向外求证**。若没有共同做法，就寻找一次合法接触，让各个可能回执下还反对候选的解释变少。未知仍兼容所有未被排除的回执。内部试改没有新增证据的资格。
- **将来再用**。若 \(D_i\) 是支持同一后续的已证条件区域，只需 \(U\subseteq\bigcup_{i:p_i=p}D_i\)。允许不同历史凭不同理由支持同一做法。要求单个区域覆盖全体更强，逐坐标边缘拼接又可能制造根本不存在的解释。缺少覆盖只表示这些证明不够，保留原求解和补证路径。

保护范围决定压缩深度。只保护今天的第一步时，后续可以在实收后重新求解。若还要保护尚未结清的行动、编辑归属、重新评分或再生能力，两个同动作的程序可能必须分开。跨载体的精确替换另需满足合同中的 \(K^{P}_{a,m}Q'_P=Q_PK_{a,m}\)，连同合法菜单、公开信息、时间和费用。支持证明只回答可行性，概率质量、有限删除的有符号差以及未来净收益各有自己的读数。

**由此可以做一次结构上的减法。** 让一次执行留下有适用条件、版本路径和可再生成实现的程序。记忆是尚需承担的后续，抽象是把足够多的理由压成可调用的做法，反证收紧的是该做法的适用范围，结算更新的是本次取得的观测。多个程序可以共享数值计算，原来的证据和未决义务仍各有归属。只有在后续任务中再次使用这些产物并省下完整成本，才能进一步谈有偿催化。

## 基线交叉复验

### 共同程序经过两道独立检验

[在线原报告](https://github.com/ywy366607/information-boltzmann-v1/blob/6fd9ca7931a2ca28a81a969dc65b9d6f03f44202/research/lifecore_assembly/online/REPORT.zh.md) · [原条件发现](../V_GOB_CONDITION_DISCOVERY_20261213.md) · [本次数据](../../../results/published/lifecore_assembly_audit_20261213.json)

1. 把 Gemini 的 `RefutationDomain.compile_rules` 放进原 V/GOB 冻结检验，补齐两个仅供计数的字段。相等条件和集合条件两臂合计编译 1,284 次。360 条留出日程重新执行，逐拍与独立求解核对行动、回执、留存、费用和分歧。禁止重新求解时，原记录、最小相等条件、扩大允许值集合分别通过 113、133、153 条完整日程。最后一臂在 767 次付费组合中整拍复用 492 次，后半程 17/112。Gemini 原 Oracle 3 为一个入口重算条件并读入全批总数，本次补了编译器在全批上的替换核验。
2. 从归档原样运行 12 条文件事务流，再用相同输入重新运行 12 条。替换臂在付费后用程序中使用本地 `discover`，逐次对照 Gemini 的最小条件及反例，改用其 `AffineMacroKernel` 生成数值片段，最后换回原程序的矩阵布局。210 次条件调用，638 次后用片段生成。每臂 384 张回执、192 次重开、384 次拒绝重复结算、96 次过期检查。信用记录、回执和账务逐项一致，57 笔付费读数的两臂收益差最大为 0。另在这 384 张票据的冻结参数下独立检验两个变化方向，最大绝对误差 \(5.55\times10^{-16}\)。在线后用运行的是零切向读数，双向导数单独核验。

两个实验的工作负载有别。360 条检验程序能否服务多种相容解释，12 条检验真实文件回执能否合法改变学习。替换仅发生在隔离复验里。相同的结果支持合并重复实现，仍需把两项责任压到同一笔持存事务上。

### 原来 67 次失配，哪些可以凭已有认识解决

限定在后半程、主动付费、多解释、已知入口键、冻结入口失配。每次在发出前用当时的联合解释分布支撑检查全部已存条件，实收后另查后段命中。逐例索引见 JSON 的 `held_out.missed.cuts`。

| 已有程序能证明什么 | 次数 | 原求解有共同最优 |
|---|---:|---:|
| 一条放宽条件覆盖全部解释 | 4 | 4 |
| 多条条件合起来才支持同一动作 | 1 | 1 |
| 支撑都被覆盖，但给出相冲突的动作 | 3 | 0 |
| 至少部分解释缺少任何已存证明 | 59 | 23 |
| 合计 | 67 | 28 |

5 次可获证的入口均与原求解吻合，实收后 3 次连后段也能沿用。这是同流只读诊断，原 17/112 保留。**23 次有共同选择却缺证明**，适合检验求解后留下的做法能否长出新条件。**39 次连共同最优也不存在**，适合检验主动取证或原有保守决策。盲目扩大已有条件，会把这两种代价混在一起。

### 读出正确与学习收益分开裁决

顺序补给 512 时，原策略、同样购买读数但切断反馈、反馈控制的费用分别为 1,790、10,824、10,403。三者首字节八位合计平均损失分别为 5.382019、5.382019、5.476906。两种顺序补给共阻断 34 次修订，逆序组无此行为差。原策略保留。在线代码的 `Online.init` 参数默认写了 `feedback`，复现实验始终显式传入策略；任何承接入口应显式选 `base`。历史增量保持原样。

## 只保留一个总装的取舍

| 职责 | 继续维护的实现 | 其余用法 |
|---|---|---|
| 实收、乱序、冻结、结算和钱包 | V21.32 的持久事务及 V21.33 的可付费恢复合同 | Gemini 内存票据作数值与时序对照，不能同时成为第二个结算者 |
| 一份联合支撑上的反证 | V/GOB 联合图、`discover` 与实际分离器 | ChatGPT 的 `astra_guard.py` 是原函数摘录。Gemini 的 `discover_guard` 作差分核验，集合编译器可供共用 |
| 有版本的执行和组合 | `Program.word` 保存调用身份，数值实现按后续需求选取 | 零阶、Jet、现成宏和冷重算都服从同一条版本路径。正质量输运负责证据，带符号的变化负责比较 |
| 持存和再生 | 同一个程序的检查点和适用域 | 在线 `Arena` 每次后用调用重新创建。V21.33 的恢复见证用另一条调用链，后文已在原事务内接通费用和归属 |

### 追溯索引

T 号用于查理论来源。LC 号用于查最高验收层与重开条件。C 号是在更换载体时复核的要求。下表按主要来源归并，交叠表示同一证据承担多项责任。T 表已修复 CSV 引号，26 行均为 9 列，除引号以外保留所有原字节。

| 唯一账本中的责任 | 主要理论来源 | 准入 |
|---|---|---|
| LC01–03 生成、可及信息与精确商 | T01–03、T06、T09、T14–15、T18、T21–22 | C1、C2 |
| LC04–06 共同后续、恢复与生产 | T12、T18–19、T23–25 | C2、C4、C5 |
| LC07–09 变化、事务和后用 | T04–05、T10–11、T17、T20、T23 | C1、C3 |
| LC10–11 条件发现与程序组合 | T08、T10、T17、T23–26 | C2、C4 |
| LC12–15 再生、凝结与跨组织依赖 | T16–17、T19–20、T24–26 | C4、C5 |
| LC16–19 世界变化、规律发现、自催化与成本 | T15–22、T24 | C3、C5、C6 |
| LC20 高阶生成与部分性 | T01–12 | C1、C3、C4 |
| LC21–23 在线闭合、语言生活与跨载体 | T12–13、T17–20、T22–26 | C1–C7 |
| LC24 历史追溯 | T01–26 | 各项保留原前提与反例 |

LC04/10/11 本轮仍为共同计算已验，新增编译替换、67 个分歧和事务内最小条件复验。LC07/08/09 保留实际接入已验，新增后用数值替换和逐笔核对。LC12 继承旧检查点验收。LC19 仍为历史已有解法。LC21/22/23/24 保留待闭合。Lean 编译检查了实际声明。特别地，`v0_v13_vgob_cross_line_compiled_bridge` 的结论是递归域不可数，后面的 `#check` 确认引用可用。一般递归域到执行体的精化仍属 LC20 的长期问题。

## 一次求解留下什么

**保留在不同后续下仍能成立的那部分计算。** 同一件事有两种读法。面向未来，遇到几个仍相容的世界，找出它们现在共同允许的动作。回望过去，比较几种不同的修订，找出它们都没有改变的历史计算。两者复用 [first_common](../../../scripts/witness/lifecore_kernel/continuation.py) 的一个判据。令 \(D_p\) 是做法 \(p\) 的适用域，\(U\ne\varnothing\) 是本次仍须保护的全部情况，候选顺序由这次责任给出。

\[
  p^*=\operatorname{first}_{p}\{\,U\setminus D_p=\varnothing\,\},
  \qquad B_p=U\setminus D_p.
\]

每个提前淘汰的做法留下非空反例域。没有共同解时，已经算出的区别仍可进入下一次求证。支持域用联合决策图或有限集合表达。原政策决定如何处理分歧，真实接触与原来的结算事务各保留自己的身份。这一步统一了选择的计算，两个实验仍各用其原始环境。

### 从求解中保存分歧

[原留出流重跑](../../../results/published/lifecore_joint_support_20261213.json) · [执行入口](../../../scripts/witness/lifecore_kernel/joint_study.py)

以前有时在看见一个局部并列时就选走了其中一项。例如甲容许 \(\{a,b\}\)，乙只容许 \(\{b\}\)。一旦甲只留下 \(a\)，就会丢失本来可以共用的 \(b\)。现在从原形成集的求解中留存每个行动按得分分区的条件，等当下可见的联合支撑到来，先保留并列，再按原公开顺序取第一项。每个更早的候选只需在某个仍可能的解释上确实落败，这些反例可以各不相同。

\[
 D_a=\bigcup_v \left(\{h:q(h,a)=v\}\setminus\{h:\exists b,\ q(h,b)>v\}\right).
\]

5 个既有世界共 360 条留出流、17,280 步。每臂从同一日程独立执行。已知入口失配时，条件重新绑定到当时的公开对象。支撑有真分歧时，把刚算出的分区直接交回原决策过程。事后才读取旧审计的 67 处标签，全程没有用事后分类来选动作。

| 同一公开政策的计算方式 | 付费步骤完整接续 / 767 | 后半程付费步骤 / 112 | 全流均接续 / 360 |
|---|---:|---:|---:|
| 原有条件 | 492 | 17 | 153 |
| 允许共同并列，分歧回退 | 623 | 45 | 202 |
| 共同并列，分歧沿原分区接续 | 659 | 72 | 203 |

完整接续要求入口、保留与后段命令都能接上。后半程指 `t ≥ 24`，与回执延迟无关。旧 67 处里，原先可证的 5 处全部保留，缺证的 23 处全部取得共同入口，其中 13 处在第二行已能接完整步。其余 39 处都保留为分歧。第三行全程有 68 次带着分歧接续。三行逐流行动、回执、日志和原费用均与直接求解吻合，原口径费用 37,783，`cert` 合计 2,512。

另让同一批分区进入原主动求证政策，逐流与独立执行该政策的结果吻合。相对普通政策，1 条流的行动日志改变，费用 37,781，`cert` 仍为 2,512。两条政策各用自己行动的后继。原形成集另花了 1,643,562 次估价，留下 25,626 个分区。此处的 37,783 只含原生活流口径，不能把接续率换算成全程加速或净收益。

### 从一次付费中保留下一种用途

[逐笔账务及版本](../../../results/published/lifecore_paid_program_20261213.json) · [事务内实现](../../../scripts/witness/lifecore_kernel/paid_program.py) · [独立复验](../../../scripts/witness/lifecore_kernel/paid_study.py)

V21.32 的 `Paid.commit` 和 V21.33 的 `Use.submit/fulfill` 共用一份持久状态、原回执身份和钱包。一次恢复导数所付费留下的 \((S,J_\alpha)\)，在另一笔回执检查过去的修订时还能贡献 \(S\)。此时 \(U\) 取本次须比较的各个合法编辑，\(D_n\) 包含到第 \(n\) 个位置仍能用同一结果的编辑。按长到短检查共同起点。扫描、证明与重建进同一本账，改变候选历史的计算没有新增真实回执。

必须区分两种长度。设 \(i\) 为从发出版本即可证明所有待比较编辑都不影响的前缀，\(n\) 为实际有合格数值结果的起点。先提取前 \(i\) 项，余段才展开编辑组合、用原有 `discover` 和逆像检查条件。若 \(n<i\)，按序补算中间缺口。若 \(n>i\)，每个保留编辑还须在额外区间上逐项相容。检查点须具有真实来源、匹配版本与摘要、有效租期和已结清的发出前缀。迟到补入会改变顺序，拒用相应起点。既有上次提交前的状态 `shadow` 和从零重算一直参与选择。普通顺序下几乎总有现成近路，额外档案在主臂的此类后用中零次获选。

两种仿射实现分别用稠密块与逐头因子执行同一有序程序。逐次对照最终余额、费用、行动、用途、补给截止时状态和删除读数。提交后用独立冷重算和双方向导数复核，全部数值检查的最大绝对差 \(1.78\times10^{-15}\)。比较量是固定发出参数和实收日程下，去掉一次已生效增量后，后续回执首字节八位合计损失减事实损失。正数支持原修订。若重新训练会改变后续行动，需另取后继。

原 V21.33 文件端口每次取 8 字节，来自 V21.9 合同与 V21.28 原文。7 臂 × 2 种顺序 × 2 档补给，共 28 条配对流，2,016 笔回执、相同数量的重复提交拒绝、1,148 次重开、140 次原用途、675 次有偿后用。这些数包含配对重放。每条流持续到 72 张票据和 5 次原用途完成，并独立保留第 36 次补给的快照。

| 到达方式与每次补给 | 展开整个证明 full | 切断跨用途复用 cut | 共同前缀与跨用途复用 reuse | 原政策 base 费用 |
|---|---:|---:|---:|---:|
| 顺序 512 | 30 / 23,140 / 4 | 68 / 20,445 / 0 | 68 / 20,445 / 0 | 7,180 |
| 顺序 256 | 18 / 14,676 / 8 | 34 / 14,665 / 8 | 34 / 14,665 / 8 | 7,180 |
| 逆序 512 | 17 / 22,313 / 4 | 15 / 22,393 / 4 | 24 / 22,052 / 4 | 7,215 |
| 逆序 256 | 10 / 16,624 / 16 | 10 / 14,405 / 7 | 15 / 14,448 / 8 | 7,215 |

单元格依次为有偿后用笔数、最终总费用、额外等待补给数。`full` 仍可复用数值，`cut` 仍保存并支付原导数用途所需的检查点。另三臂为冷重建、旧反馈策略与稠密复验。`base` 继续履行原用途，省去新增的后用研究。全表沿用声明的资源单位。对长度 \(t\) 的历史扫描计 \(1+2t\)，对 \(k\) 种编辑组合的证明计 \(k[2(t-i)+16]+32\)，从起点后按每项 \(2\,\mathrm{bytes}+1\) 计重建。物理耗时与这些单位分开。

同样给 36 次补给，顺序 512 下，`full` 已完成 64 张回执及 4 次原用途，`reuse` 和 `cut` 均完成 72 张及 5 次。这个差别来自证明前缀。逆序 256 下，`reuse` 相比 `cut` 多完成 5 次后用，也多花 43 单位、多等 1 次补给。二者在第 36 次补给都完成了 60 张回执和 3 次原用途。只看最终笔数会掩盖等待。

### 能否检验与检验结果分开记录

主臂逆序时，原检查点跨用途被用 33 次。其中两次在同一时刻、同一余额下，原有合法近路和冷重算都付不起，检查点却使检验可行。这里把付完证明费后余额记作 \(w\)，保留额 \(r=216\)，新旧报价满足 \(c_{\rm reuse}\le w-r<c_{\rm alt}\)。

| 真实票据与补给 | 当时可支配 | 原最低报价 | 由第 20 项接续 | 原修订的后用差值 |
|---|---:|---:|---:|---:|
| `body:36` · 逆序 256 | 290 | 578 | 238 | +0.06253149 nats |
| `body:54` · 逆序 512 | 839 | 884 | 544 | −0.00013260 nats |

这两次分别来自不同补给日程。旧结果让身体多了一次核实自己的机会，也可能核实出原来那次改变有害。沿用旧的反馈准入规则，顺序两档各少 47 次编辑，平均损失从 5.413746 升到 5.497406，后 40 张从 5.439128 升到 5.513806。逆序两档持平。保留原学习政策。接下来要让程序决定保留哪些生成条件，计入形成、失效、重建和等待，再观察留下的资源是否保护了未来的必要用途。

### 本次合同记录

[五条 Lean 定理](../../../lean/CGBAxioms/reviews/LifecorePaidProgram.lean) 分别证明局部并列域、公开首选、公共前缀、从较短结果接续、局部支付资格。[数值与事务测试](../../../tests/test_lifecore_paid_program.py) 负责拒绝空支撑、缺价、迟到插入、过期、损坏、余额差一单位、重复提交以及回滚后的状态错误。原件版本为 `6fd9ca79`，两个报告中的 `files`、`archives` 记录对应指纹。

| ID | 原状态→新状态 | 实际替换 | 原件/哈希 | 通过/失败 | 尚缺 | 重开反例 |
|---|---|---|---|---|---|---|
| LC04、10 | 共同计算已验→保持 | 按作用保留联合有效域 | 联合报告 `files` | 23 处补证、39 处分歧保留 | 形成及失效在线计费 | 局部并列被提前裁断 |
| LC11 | 共同计算已验→保持 | 同一分区接回求证，同一有序程序两种求值 | 两报告 `files` | 360 流及 4 对数值路径一致 | 跨任务条件持存 | 分歧重发或证据重绑 |
| LC12 | 实际接入已验→保持 | 恢复导数的旧结果参与有限删除 | 付费报告 `archives` | 33 次，2 次改变可支付集合 | 在后续期限下选择保留 | 缺口被免费跳过 |
| LC21 | 待闭合→保持 | 检验证明与原义务同账 | 付费报告 `files` | 675 次，旧反馈在顺序下退化 | 条件随实收形成并有偿续用 | 核实更多却延误原用途 |
| LC23 | 待闭合→保持 | 稠密块与逐头因子同源比较 | `kernel.py` 指纹 | 两种仿射表示一致 | 实质不同载体及物理预算 | 同输出异编辑 |

下一项把形成集里预先算出的分区改成由实际求解留下、由后来的调用支付维护费的条件程序。沿用同一个公开判据。切断它的后用时保留原始求解、已有近路和合法重建。在相同补给时钟下，核对下一件原有义务是否按时完成，以及后来独立的证据到底支持哪次改变。

### 条件在线形成、有偿维护与后续独立证据

[在线分区结果](../../../results/published/lifecore_online_partition_20261213.json) · [在线分区入口](../../../scripts/witness/lifecore_kernel/online_partition.py) · [有偿条件续用结果](../../../results/published/lifecore_paid_condition_20261213.json) · [有偿条件事务](../../../scripts/witness/lifecore_kernel/paid_condition.py) · [独立后续研究](../../../scripts/witness/lifecore_kernel/paid_condition_study.py) · [四条 Lean 定理](../../../lean/CGBAxioms/reviews/LifecoreOnlineCondition.lean) · [在线条件单测](../../../tests/test_lifecore_online_condition.py)

这一刀消除了前两步之间的最后一条裂缝：不再在形成集免费预计算 1,643,562 次分区，也不再在每张回执上重复发现并丢弃条件守卫，而把**条件生成、有偿续命、洞口作废、义务保底与多次独立验证**放进同一条闭环。

1. **V-GOB 360 留出流（零离线预计算 `effects.contest`）**：遇到 `Residual` 未命中或从零启动时，只对当前联合支撑尚未覆盖的子支撑调用 `Direct.price`（`AnonRead`），把真实读取轨迹写进匿名分支树并在四分支全同时折叠冗余读数，按调用续租（`lease_steps=24` / `240`）、到期清除。所有 360 条留出流及 360 条训练流逐拍轨迹、回执、费用（37,783 / 37,781）与 `cert`（2,512）与独立 `Direct` / `Inquiry` 完全一致。

| 策略臂 | 完整通过 / 360 | 付费步骤闭口 / 767 | 全条件树直通 | 部分复用 | 在线求解叶片数 | 到期清除数 |
|---|---:|---:|---:|---:|---:|---:|
| `cut`（切断条件形成，仅保原 `Residual` 近路） | 113 | 426 | 0 | 0 | 8,149 | 0 |
| `online_stream`（单流内零预计算形成，`lease=24`） | 113 | 426 | 298 | 42 | 4,813 | 602 |
| `online_life`（全零冷启动连跑 `27200..27215`，`lease=240`） | 126 | 362 | 15,990 | 118 | 6,211 | 760（+786） |
| `online_probe`（在线条件 + 主动求证） | 113 | 426 | 300 | 40 | 4,806 | 602 |

`online_stream` 在保留原近路前提下将未闭口求解叶片从 8,149 降到 4,813（`cond_maint_calls=340`、`cond_birth_fee=9,626`）。全冷启动的 `online_life` 跨流在留出集达到 **15,990 / 17,280（92.53%）** 全条件树直通命中（97 条长寿入口存活至终点），完整通过增至 126/360；同时也暴露真实代价：`tails`/`code` 需同步在线积累且 `lease=240` 会淘汰罕见余额条件，故 `online_life` 的单拍 `paid_closed` 低于预装 `prior` 臂（362 < 426，如实保留）。

2. **SQLite 持久化条件续用、义务保护与多回执独立验证**：在 [paid_condition.py](../../../scripts/witness/lifecore_kernel/paid_condition.py) 中，每条条件反事实程序以 `COND_BIRTH=12` 落盘，后续独立回执以 `COND_MAINT=4` + 增量字节工作量续算推进（每条编辑最多跟踪 `MAX_OBS=3` 次独立检验，`COND_LEASE=24`）；`cond_duty` 臂在 `P.SAFE` 之上显式预留 `DUTY_RESERVE=560` 保护原 `Use` 义务。20 条配对流（`sequential`/`reverse` × `512`/`256` × 5 臂，含 `dense` 后端对照）全部与独立冷重建 `A.cold_reference` 一致（最大误差 $1.78\times 10^{-15}$），`factored` 与 `dense` 费用、等待与增量收益完全对齐，账本 7 类费用逐笔对平。

| 到达方式与补给 | 策略臂 | 总费用 | 独立观测总数（cond 续用） | 额外等待补给 | 36 补给钟完成义务 / 5（已结回执） | 后续追踪编辑（同号 / 反转） |
|---|---|---:|---:|---:|---|---|
| `sequential 512` | `cut_cond` | 23,110 | 18 (0) | 4 | 4 (64) | 6 (3 / 3) |
| `sequential 512` | `cond_reuse` | 22,470 | 39 (26) | 4 | 4 (64) | 13 (6 / 7) |
| `sequential 512` | `cond_duty` / `dense` | 21,675 | 36 (24) | 3 | 4 (66) | 12 (6 / 6) |
| `sequential 256` | `cut_cond` | 15,231 | 14 (0) | 10 | 3 (60) | 5 (2 / 3) |
| `sequential 256` | `cond_reuse` | 14,641 | 24 (16) | 8 | 3 (60) | 8 (4 / 4) |
| `sequential 256` | `cond_duty` / `dense` | 13,987 | 24 (16) | **6** | **4** (60) | 8 (4 / 4) |
| `reverse 512` | `cut_cond` | 22,832 | 18 (0) | 4 | 4 (64) | 6 (2 / 4) |
| `reverse 512` | `cond_reuse` | 22,624 | 24 (8) | 4 | 4 (64) | 8 (3 / 5) |
| `reverse 512` | `cond_duty` / `dense` | 21,754 | 23 (8) | 3 | 4 (66) | 8 (3 / 5) |
| `reverse 256` | `cut_cond` | 14,499 | 13 (0) | 8 | 3 (60) | 4 (2 / 2) |
| `reverse 256` | `cond_reuse` | 14,510 | 17 (6) | 8 | 3 (60) | 6 (2 / 4) |
| `reverse 256` | `cond_duty` / `dense` | 13,798 | 15 (5) | **6** | **4** (60) | 5 (2 / 3) |

两项清晰结论直接服务下一步 `LC21`：**（一）义务保护不靠猜**：256 低补给下，没有保护余量的 `cut_cond` 与 `cond_reuse` 都只按时完成 3/5 件原 `Use` 义务，而 `cond_duty` 把等待补给从 10/8 降到 **6**，顺序与逆序两条流都在第 36 次补给时钟准时完成 **4/5** 件原义务；**（二）单张回执首字节信号高度带噪**：跨全表取得后续独立回执的编辑里，`cond_reuse` 有 **20/35（57.1%）**、`cond_duty` 有 **18/33（54.5%）** 的编辑，其首张回执 `gain_first` 符号与后续独立回执累计和 `gain_later_sum` **完全相反**（例如 `sequential 512 cond_duty` 中 `edit=2` 首字节 $+2.77\times 10^{-5}$ 而后续独立两张为 $-0.007980$，`edit=5` 首字节 $+0.001327$ 而后续为 $-0.028036$；`edit=4` 则从 $+0.034101$ 被后续强化到 $+0.119093$）。这从独立实测解释了此前单拍 1 字节 `feedback` 准入退化的物理原因。

### 共同组织基板、条件化修订闭环与真钱包入账

[V21.35 五包原件核验](../../../results/published/lifecore_v2135_confluence_audit_20261213.json) · [核验脚本](../../../scripts/witness/lifecore_kernel/v2135_confluence_audit.py) · [指纹清单](../../../research/lifecore_assembly/V2135_CONFLUENCE.sha256) · [条件化修订闭环结果](../../../results/published/lifecore_closed_loop_20261213.json) · [共同 Material 实现](../../../scripts/witness/lifecore_kernel/unified_material.py) · [闭环研究](../../../scripts/witness/lifecore_kernel/closed_loop_study.py) · [真钱包分区计费结果](../../../results/published/lifecore_wallet_partition_20261213.json) · [真钱包研究](../../../scripts/witness/lifecore_kernel/wallet_partition_study.py) · [四条 Lean 定理](../../../lean/CGBAxioms/reviews/LifecoreMaterialClosure.lean) · [闭环合同单测](../../../tests/test_lifecore_material_closure.py)

围绕对 `c753fb19` 的源码审阅意见，这一轮依次完成了原件归档、共同 `Material` 基板合流、条件化证据闭环控学，以及 V-GOB 计算成本进入真实钱包的核验：

1. **五份 V21.35 合流原件逐字节入库与核验**：将 `MengLi-V21.35-{body-world-fit,changing-interface,common-organization-material,paid-plan-regeneration,policy-validity-region}-confluence.zip` 全部迁入 [archives](../../../research/lifecore_assembly/archives/) 并校验 [V2135_CONFLUENCE.sha256](../../../research/lifecore_assembly/V2135_CONFLUENCE.sha256)，五包文件均与包内 `SHA256SUMS.json` 逐字节一致。离线复验确认：共同 `Material` SQLite 生命周期、`LC13` 7 张规划证书（`190` 下规划费 `1,418 -> 392`）、`LC14` `190/80` 有效域合并（`80` 下 `merged=6`、最大字节 `2,787`）、`LC15` 共同 `Material` 释放切断 `+41` 额外费用（`95/128` 履约），以及 `LC16` `changing` `50/64` 与 `fit` `120/120` 适配结论；同时诚实标注上游未随五包发布的 `v2135_adaptive_life`、`v2135_long_use`、`v2135_life_cut` 三项源码哈希，故 `LC13`、`LC14`、`LC16` 维持 `旧体接入已验`。
2. **消除伪 `first_common`、接通共同 `Material` 与 `Step.pull` 资源反求（`LC15` 升至 `实际接入已验`）**：在 [unified_material.py](../../../scripts/witness/lifecore_kernel/unified_material.py) 中，以 V21.35 共同 `organization` SQLite 表替代独立的 `cond_program` 表，同时承载 `'counterfactual'` 与 `'revision_scope'` 两类组织，消除此前固定传入完整支撑的伪 `first_common` 与硬编码常数 `DUTY_RESERVE=560`、`COND_LEASE=24`、`MAX_OBS=3`。候选子集 $D_p \subseteq U$ 现由规范化 `Program.word` `prefix_digest`、经 `discover` 写入的 `guards` 位掩码校验及 `Step.pull` 内生预留的可支付域联合确定；任一条件被证伪时（如篡改 `S_digest` 或掩码不符），`first_common` 真实淘汰该组织并留下非空反例集合。
3. **条件化后用证据 $\Delta_e(c)$ 真正控制学习并生成自身后继**：对上下文 $c=(\text{source},\text{prev\_cls})$ 累积多回执独立后用读数，交由 `discover` 提取最小负收益反证守卫存入 `Material`（`'revision_scope'`），令 `admit_edit` 真正改写参数轨迹与预测后继（另保留 `2*LAG` 周期探针以允许分布变化时重测）。20 条闭环流（`sequential`/`reverse` × `512`/`256` × 5 臂，含 `dense` 后端对照）全部与冷重建参考对齐（最大误差 $1.78\times 10^{-15}$），`factored` 与 `dense` 两载体结果一致（累计 `gsum` 差 $<5\times 10^{-15}$）：

| 到达方式与补给 | 策略臂 | 总费用 | 全流 NLL | 后 40 张 NLL | 实际编辑（门控阻断） | 独立观测（org 续用） | 等待 / 36 钟义务（回执） | 发现的负作用域 |
|---|---|---:|---:|---:|---|---:|---|---|
| `sequential 512` | `base` | 7,180 | 5.413746 | 5.439128 | 71 (0) | 0 (0) | 0 / 5/5 (72) | 0 |
| `sequential 512` | `old_feedback` | 14,484 | 5.497406 | 5.513806 | 24 (47) | 23 (0) | 0 / 5/5 (72) | 0 |
| `sequential 512` | `cond_policy_cut` | 20,965 | 5.413746 | 5.439128 | 71 (0) | 18 (12) | 0 / 5/5 (72) | 1（`init`） |
| `sequential 512` | `cond_policy` / `dense` | 20,965 | **5.412264** | **5.437048** | 56 (15) | 36 (24) | 1 / **5/5** (70) | **2**（`init` + `history∧utf8`） |
| `sequential 256` | `base` | 7,180 | 5.413746 | 5.439128 | 71 (0) | 0 (0) | 0 / 5/5 (72) | 0 |
| `sequential 256` | `old_feedback` | 13,396 | 5.497406 | 5.513806 | 24 (47) | 21 (0) | 3 / 4/5 (68) | 0 |
| `sequential 256` | `cond_policy_cut` | 13,237 | 5.413746 | 5.439128 | 71 (0) | 14 (9) | 2 / 4/5 (68) | 1（`init`） |
| `sequential 256` | `cond_policy` / `dense` | 13,177 | **5.412264** | **5.437048** | 56 (15) | 24 (16) | 2 / 4/5 (68) | **2**（`init` + `history∧utf8`） |
| `reverse 512` | `base` | 7,215 | **5.449470** | 5.503853 | 35 (0) | 0 (0) | 0 / 5/5 (72) | 0 |
| `reverse 512` | `old_feedback` | 22,052 | 5.449470 | 5.503853 | 35 (0) | 24 (0) | 4 / 4/5 (64) | 0 |
| `reverse 512` | `cond_policy_cut` | 20,808 | 5.450085 | 5.500485 | 17 (18) | 18 (12) | 0 / 5/5 (72) | 1（`utf8`） |
| `reverse 512` | `cond_policy` / `dense` | 20,479 | 5.450085 | **5.500485** | 17 (18) | 23 (15) | 0 / **5/5** (72) | 1（`utf8`） |
| `reverse 256` | `base` | 7,215 | **5.449470** | 5.503853 | 35 (0) | 0 (0) | 0 / 5/5 (72) | 0 |
| `reverse 256` | `old_feedback` | 14,448 | 5.449470 | 5.503853 | 35 (0) | 15 (0) | 8 / 3/5 (60) | 0 |
| `reverse 256` | `cond_policy_cut` | 13,075 | 5.449470 | 5.503853 | 35 (0) | 13 (8) | 2 / 4/5 (68) | 0 |
| `reverse 256` | `cond_policy` / `dense` | 13,009 | 5.450085 | **5.500485** | 17 (18) | 17 (11) | 2 / 4/5 (68) | 1（`utf8`） |

在 `sequential 512/256` 中，`cond_policy` 凭借 `Material` 延续续用获得了 36/24 次独立观测，自主从负后用样本里分出单维条件 `prev_cls == 'init'`（`[[1, 0]]`，累计 `-0.007952`）与二元联合条件 `source == 'history' ∧ prev_cls == 'utf8'`（`[[0, 1], [1, 2]]`，`512` 下 `cnt=9, gsum=-0.141973`），而保留净正收益的 `'contract' + 'utf8'`；由此仅阻断 15 次有害修改，将全流损失首次降到 `base` 之下（`5.413746 -> 5.412264`，后 40 张 `5.439128 -> 5.437048`），并在 `512` 补给下保持 36 钟 `5/5` 原义务完结；切断 `Material` 延续的 `cond_policy_cut` 仅获得 18/14 次观测，未能发现二元联合守卫，因此停留在 `base` 轨迹（`5.413746`）。同时如实保留未闭口现象：`sequential 256` 下仍因核实费占用在 36 钟完成 `4/5` 义务（`wait=2`）；`reverse` 下后 40 张降至 `5.500485`，但全流均值略升（`5.449470 -> 5.450085`），且外部固定 `DEMANDS` 负载尚未替代，故 `LC21` 保持 `待闭合`。
4. **V-GOB 求解与条件维护进入 `Sites.play` 真钱包并暴露计算摊还阈值**：在 [wallet_partition_study.py](../../../scripts/witness/lifecore_kernel/wallet_partition_study.py) 中，以预托管 `MAX_ESCROW=4` 与 `LEAF_UNIT=8, BIRTH_FEE=1, MAINT_FEE=1` 将每次真实求解叶片数、条件树诞生与调用维护费直接从 `makers.build_fee`（`wallet`）扣减。360 条留出流、17,280 拍全部满足 `wallet >= C.RES`：

| 计费对照臂 | 合计 `cert` | 总成本 | 钱包扣缴计算费（`solve / birth / maint`） | 条件全直通 / 部分复用 |
|---|---:|---:|---|---:|
| `free_oracle_ref`（免费求解对照） | 2,512 | 37,783 | 0 | 0 / 0 |
| `cold_billed`（逐拍真实求解计费） | 1,884 | 49,936 | 17,320 (`17,320 / 0 / 0`) | 0 / 0 |
| `org_cut_billed`（建树计费但切断续用） | 1,868 | 49,832 | 17,341 (`17,321 / 20 / 0`) | 0 / 0 |
| `org_paid_adaptive`（在线条件全计费续用） | 1,870 | 49,852 | 17,342 (`17,281 / 17 / 44`) | 44 / 5 |

从 `2,512` 降到 `1,884 / 1,870` 实证了此前免费求解遮盖的真实预算约束；同时可见有偿条件续用优于切断续用的 `org_cut_billed`（`1,870 > 1,868`，`uniform` 世界 `723 > 721`，且有 2 条留出流高于 `cold_billed`），但也如实暴露负结果：5 个世界中 4 个（`expensive`/`rich`/`scarce`/`switch`）单拍求解叶片多在 1–8 内，即 `solve_fee = 1 == MAINT_FEE`，叠加 `BIRTH_FEE = 1` 后在局部无摊还余量，使总 `cert` 仍低于 `cold_billed`（`1,870 < 1,884`）。这为 [compute_saving_expands_actions](../../../lean/CGBAxioms/reviews/LifecoreMaterialClosure.lean) 所证 `maintCost < coldCost` 前提提供了直接定量反例。

| ID | 原状态→新状态 | 实际替换 | 原件/哈希 | 通过/失败 | 尚缺 | 重开反例 |
|---|---|---|---|---|---|---|
| LC15 | 旧体接入已验→**实际接入已验** | V21.35 `Material` 替换 `cond_program` 统一两类组织；原五包入库 | `V2135_CONFLUENCE.sha256`、`closed_loop` `files` | 20 闭环流 + V21.35 原件释切 `+41` 费用全部复验通过 | 一般跨任务多表释放经济重标 | `Material` 内含不可解组织或伪释放 |
| LC09/10/12 | 实际接入已验 / 共同计算已验 / 实际接入已验→保持 | `discover` 守卫 + `Step.pull` 动态预留接入真实学习控学与 `first_common` 选域 | `closed_loop`、`v2135_audit` `files` | `sequential` 发现 `init` 与 `history∧utf8` 二元守卫并降 `nll` 至 `5.412264` | 连续非有限离散上下文与跨世界自动重训 | 单个二元条件漏记；探针周期过期滞后 |
| LC13/14/16 | 旧体接入已验→保持 | 五份合流原件逐字节入库；LC14 凸区间最优由 Lean 形式化 | `V2135_CONFLUENCE.sha256` | 原件哈希、规划证书 `1418->392`、有效域 `304` 与切换 `50/64` 全通过 | 补齐未随包发布的三项上游分支文件后迁入当前内核 | 缺文件用摘要替补；跨合同合并有效域 |
| LC18/19 | 历史已有解法→保持 | 求解叶片与组织诞生/续费进入 `Sites.play` 真钱包并满足硬保底 | `wallet_partition` `files`、`compute_saving_expands_actions` | `17,280` 拍全部 `wallet >= C.RES`；`org_paid_adaptive` `1,870 > cut 1,868` | 在多叶分摊窗口内达到严格省费并消除冷重启优势 | 单步 `solve_fee == MAINT_FEE` 仍建树并声称扩域 |
| LC21 | 待闭合→保持 | 多回执上下文证据 $\Delta_e(c)$ 经 `Material` 控学并在自身后续中实测 | `closed_loop` `files` | 顺序两档首次超越 `base` 损失，512 保住 `5/5` 原义务 | 低补给 `256` 下兼顾 `5/5` 义务、逆序全流优化及退出固定 `DEMANDS` | 只用全局标量阈值；低补给挤占原义务 |
| LC24 | 待闭合→保持 | 五份 V21.35 原件入库并记录三项上游引用指纹 | `V2135_CONFLUENCE.sha256` | 4 个 Lean 审查文件 `-DwarningAsError=true` 与零 `sorryAx` 编译通过 | 上游未随包的三项脚本、旧体全量运行追溯 | 缺件替身或只报静态通过当运行态通过 |

### 单一后续质料、事前预算精化与上游原件闭环

[上游原件指纹清单](../../../research/lifecore_assembly/V2135_UPSTREAM.sha256) · [V21.35 全包原装复验结果](../../../results/published/lifecore_v2135_full_rerun_20261213.json) · [全包原装复验入口](../../../scripts/witness/lifecore_kernel/v2135_full_rerun.py) · [全操作事前计费结果](../../../results/published/lifecore_strict_budget_partition_20261213.json) · [全操作事前计费实现](../../../scripts/witness/lifecore_kernel/strict_budget_partition.py) · [单一后续质料实现](../../../scripts/witness/lifecore_kernel/generative_closure.py) · [生成闭合对比与反例研究](../../../scripts/witness/lifecore_kernel/generative_closure_study.py) · [生成闭合实测结果](../../../results/published/lifecore_generative_closure_20261213.json) · [七条 Lean 定理](../../../lean/CGBAxioms/reviews/LifecorePlannedClosure.lean) · [Phase 4 合同单测](../../../tests/test_lifecore_planned_closure.py)

针对 `205f7af2` 的源码审阅与七项合流约束，本轮不再为已有模块叠加局部补丁，而是将三类组织机制压回同一条有偿后续生成关系 $p: x \xrightarrow[D_p]{C_p} y$，并同步闭合历史原件运行链与事前计算预算合同：

#### 1. 本轮实际消去的重复计算、独立生产路径与手写假设

| 既往独立机制 / 手写假设 | 消元后归入的共同计算 |
|---|---|
| `counterfactual` / `revision_scope` / `plan_region` 三类分立组织结构 | `Material` 内唯一的 `Organization(kind='continuation')`，统一共享域匹配 $D_p$、`Step.pull` 资源回拉 $C_p$、字节租金与权利位依赖（`RIGHT_PREFIX_STATE`、`RIGHT_POLICY_SCOPE`、`RIGHT_DUTY_PLAN`） |
| `Material.produce(..., lambda: True)` 空布尔门控与外置手工扣费 | 真实事务生产 `run_step`：`emit()` 内完成实际收缩、策略树实例化或 `discover` 编译并在同一 SQLite 事务内计入 `lease` / `ledger`（新增显式 `cond-compile`、`plan-cert`、`plan-replay` 入账） |
| 硬编码 `MIN_FLOOR_MARGIN=200` 与 `2*(work+34)+READOUT` | 继承 `LC13` `regenerate.py` 的公开条件树 `Step.pull` + `Need.both` + `reveal(grant)` 多轮回拉，结合公开 `U.LEASE=32` 到期边界内生导出每步义务保底额 |
| 硬编码 `ORG_SLOTS=4` 与 `obs_counts < 3` | 按全表 `ceil(payload_bytes / 4096)` 字节租金与双读源分支覆盖度（跨两个读源且具备独立编辑复制后自然释放）内生代谢 |
| `eligible % (2 * P.LAG) == 0` 周期盲目改写活体参数探针 | 对门控跳过（`postgate`）的候选修订执行非侵入式影子反事实续算（`edit_applied=0`、$\theta_{\mathrm{frozen}}+\delta_{\mathrm{cand}}$），在不污染活体 $\theta$ 的前提下打破自我确认闭锁 |
| 仅按出生处境 `(source, prev_cls)` 聚合、将未知单元连带封禁且忽略重叠编辑 | 仅用 $H_t$ 可测历史信念 $b_t\in[0,1000]$ 的 `LC13/14` 仿射期望条件树 $Q(e\mid H_t)$（零未来 $c_{\mathrm{use}}$ 泄漏）、严格内点 $(0,1000)$ 凸区间合并、`discover` 未知保护（$G\cap\mathrm{Unknown}=\varnothing$）、独立编辑复制门槛（`COUNT(DISTINCT edit) >= 2`）及 V20.6/9 四掩码 Shapley 联合归因（$\widehat g_1+\widehat g_2=\Delta_{12}$） |
| `wallet_partition_study` 求解后 `min(escrow, solve_fee)` 事后截断与免计费留存/BDD | `ComputeMeter` 在索引、BDD 拆分、叶片求值、编译、守卫校验、留存与 `O(1)` 保守回退**发生前**扣减配额；预算耗尽时已执行功必入账、未覆盖支撑保持 `unknown` 且已付部分分支树跨拍续算 |

#### 2. V21.35 全包上游原件恢复与原装运行核验（LC24 / LC13–17）

将找回的三份上游原件 `MengLi-V21.35-{adaptive-life-confluence,life-continuation-audit,public-long-use-confluence}.zip` 连同 `MengLi-V21.35-relational-compiler-delta.zip`、`MengLi-V21.34-shared-source-growth-delta.zip`、`MengLi-V20.10-world-affordance-part1.zip` 原样归档至 [V2135_UPSTREAM.sha256](../../../research/lifecore_assembly/V2135_UPSTREAM.sha256)（6 份上游包 + 5 份合流包共 11 份原件 ZIP 逐字节校验）。在隔离临时树中解析全部 9 个 `v2135_*` 包的 `dependencies.sha256`：**115 / 115 条依赖源码指纹零缺失、零失配**；原样执行 **16 / 16 条 V21.35 原装单测与审计命令（46 项 unittest + 7 项轨迹/覆盖复核）全部 `returncode=0` 且 10 份 `summary.json` 逐字一致**。同时严格遵守 `LC24` 诚实记录原则：原样保留 `v2134_generated_credit/test_growth.py` 在 Windows 与 Linux BLAS 间因 `1.11e-16`（`0.5 ULP`）浮点尾差触发的原始断言失败（独立核验其离散决策、余额与规则 100% 一致，全轨迹最大浮点差 $2.66\times 10^{-15}$），以及 `v2134` 引用的单份未随包清单文本 `v2133_use_continuation/dependencies.sha256`（`use.py` 本体指纹 `c9e53c3a...` 已核验一致）。

#### 3. 全操作事前预算约束与紧资源世界自催化扩域（LC19 / LC18）

在 [strict_budget_partition.py](../../../scripts/witness/lifecore_kernel/strict_budget_partition.py) 中，以 `1 cash = 8 work_units` 建立事前 `ComputeMeter`（当 `escrow > 0` 时预留 `1` 单位给 `O(1)` 保守留存回退；当 `escrow == 0` 时执行 `0` 次 BDD 查询与 `0` 次求解，直接履行 `O(1)` 安全静默留存合同）。全部 360 条留出流、17,280 拍均无需任何事后截断即满足 `org_fee = ceil(spent / 8) <= escrow` 与 `wallet >= C.RES`：

| 世界 / 360 留出流总计 | `free_oracle_ref`（`cert` / 总费） | `strict_cold`（`cert` / 总费） | `strict_org_cut`（`cert` / 总费） | `strict_org_adaptive`（`cert` / 总费 / 组织费 / 恢复） |
|---|---:|---:|---:|---:|
| `expensive` | 185 / 6,336 | 56 / 9,991 | 57 / 9,805 | **70** / **9,604** / 4,257 / 19 |
| `rich` | 544 / 7,869 | 165 / 9,356 | 120 / 8,863 | 126 / 8,703 / 4,032 / 43 |
| `scarce` | 149 / 4,647 | 6 / 7,470 | 6 / 7,471 | **37** / 7,939 / 3,798 / 0 |
| `switch` | 593 / 8,125 | 166 / 9,347 | 120 / 8,858 | 127 / 8,704 / 4,032 / 43 |
| `uniform` | 1,041 / 10,806 | 229 / 9,069 | 203 / 8,884 | 213 / 9,005 / 4,100 / 16 |
| **合计（17,280 拍）** | **2,512 / 37,783** | **622 / 45,233** | **506 / 43,881** | **573 / 43,955 / 20,219 / 121** |

把隐藏在 BDD 拆分（`6,397` 单位）、索引（`40,491` 单位）、守卫校验（`39,062` 单位）、编译（`1,813` 单位）与留存回退（`207` 单位）中的免费计算全部显式入账后，真相更加清晰：`strict_org_adaptive` 将真实叶片求值从 `21,008` 压至 `1,555`（减少 **92.6%**），在预算耗尽中断后跨拍恢复已付部分分支 **121 次**（完结 9 棵完整树），在**全部 5 个世界**上均优于切断续用的 `strict_org_cut`（`573 > 506`）；尤其在资源紧缺的 `scarce` 世界（履约 `37 vs 6`，提升 **6.17 倍**）与高成本 `expensive` 世界（`70 vs 56` 且总成本下降 `387`），已有条件组织显著扩大了未来可达履约集合（共 **66 条留出流**超越 `strict_cold`）。同时如实保留丰裕短叶世界（`rich`/`switch`/`uniform`）中维护校验开销（`33,692` 单位）高于直接冷求值导致总 `cert` `573 < strict_cold 622` 的经济边界。

#### 4. 单一 `continuation` 生成闭合、三元因果准入与五项反例见证（LC13 / LC14 / LC15 / LC09 / LC10 / LC21）

在 [generative_closure.py](../../../scripts/witness/lifecore_kernel/generative_closure.py) 与 [generative_closure_study.py](../../../scripts/witness/lifecore_kernel/generative_closure_study.py) 中，20 条配对事务流（`sequential`/`reverse` × `512`/`256` × 5 臂，含 `dense` 后端对照）逐拍通过独立 `A.cold_reference` 单删及四掩码联合删除核验（最大数值差 $<3\times 10^{-11}$），10 类 `lease` 与 `ledger` 全额对平，`factored` 与 `dense` 决策哈希、损失、余额、费用与 36 钟快照逐项全同：

| 到达方式与补给 | 策略臂 | 总费用 | 全流 NLL | 后 40 张 NLL | 实际编辑（门控阻断） | 观测数（联合四掩码 / org 续用） | 等待补给 / 36 钟完成义务（回执） | 驻留 `edit_policy` / `duty_plan` |
|---|---|---:|---:|---:|---|---|---|---:|
| `sequential 512` | `base` | 7,180 | 5.413746 | 5.439128 | 71 (0) | 0 (0 / 0) | 0 / **5/5** (72) | 0 / 0 |
| `sequential 512` | `old_feedback` | 14,484 | 5.497406 | 5.513806 | 24 (47) | 23 (0 / 0) | 0 / 5/5 (72) | 0 / 0 |
| `sequential 512` | `gen_closure_cut` | 21,149 | 5.411047 | 5.438481 | 70 (1) | 14 (5 / 0) | 0 / 5/5 (72) | 0 / 0 |
| `sequential 512` | `gen_closure` / `dense` | **20,795** | **5.413067** | 5.442660 | 50 (21) | **22** (6 / **13**) | **0** / **5/5** (72) | 1（`[250,500]`） / 1 |
| `sequential 256` | `base` | 7,180 | 5.413746 | 5.439128 | 71 (0) | 0 (0 / 0) | 0 / **5/5** (72) | 0 / 0 |
| `sequential 256` | `old_feedback` | 13,396 | 5.497406 | 5.513806 | 24 (47) | 21 (0 / 0) | 3 / 4/5 (68) | 0 / 0 |
| `sequential 256` | `gen_closure_cut` | 12,250 | 5.436254 | 5.462191 | 43 (28) | 10 (4 / 0) | 0 / 5/5 (72) | 1 / 0 |
| `sequential 256` | `gen_closure` / `dense` | **12,232** | **5.411047** | **5.438481** | 70 (1) | **17** (5 / **10**) | **0** / **5/5** (72) | 0 / 1 |
| `reverse 512` | `base` | 7,215 | **5.449470** | **5.503853** | 35 (0) | 0 (0 / 0) | 0 / **5/5** (72) | 0 / 0 |
| `reverse 512` | `old_feedback` | 22,052 | 5.449470 | 5.503853 | 35 (0) | 24 (0 / 0) | 4 / 4/5 (64) | 0 / 0 |
| `reverse 512` | `gen_closure_cut` | 20,731 | 5.449470 | 5.503853 | 35 (0) | 15 (5 / 0) | 0 / 5/5 (72) | 0 / 0 |
| `reverse 512` | `gen_closure` / `dense` | **20,656** | **5.449470** | **5.503853** | 35 (0) | 15 (5 / **3**) | **0** / **5/5** (72) | 0 / 1 |
| `reverse 256` | `base` | 7,215 | **5.449470** | **5.503853** | 35 (0) | 0 (0 / 0) | 0 / **5/5** (72) | 0 / 0 |
| `reverse 256` | `old_feedback` | 14,448 | 5.449470 | 5.503853 | 35 (0) | 15 (0 / 0) | 8 / 3/5 (60) | 0 / 0 |
| `reverse 256` | `gen_closure_cut` | 12,150 | 5.449470 | 5.503853 | 35 (0) | 11 (4 / 0) | 0 / 5/5 (72) | 0 / 0 |
| `reverse 256` | `gen_closure` / `dense` | 12,171 | **5.449470** | **5.503853** | 35 (0) | **12** (4 / **3**) | **0** / **5/5** (72) | 0 / 1 |

两处上一轮遗留缺口均由共同机制自然消解：**（一）低补给 `256` 下 `wait=0` 与 `5/5` 义务完结**：`duty_plan` 依据公开 `U.LEASE=32` 到期边界（`use:10` 存档在第 52 张票据到期后回退冷起点 `work=1020`）通过多轮 `Step.pull` + `reveal(grant)` 提前留足余额，使 `sequential 256` 与 `reverse 256` 在第 36 次补给钟全部达成 `wait=0`、`5/5` 原义务与 `72/72` 回执；且 `sequential 256` 上 `gen_closure`（`5.411047`）显著优于切断续用的 `gen_closure_cut`（`5.436254`）与 `base`（`5.413746`）；**（二）`reverse` 逆序微退消除**：逆序流中 `(history, ascii, d0_pos)` 在两类读源上呈现正负相反的刀锋抵消（`c_mean=-0.02782`、`h_mean=+0.02731`），仅在单点 `b=500` 微弱为负而在二进锚点 `250` 为正（`lo==hi==500`），`LC04+LC14` 置信区间共同最优判据拒绝将单点抵消冒充区间反证，从而消除逆序退化（保持 `5.449470`）。

五项专门反例见证同步验证通过：
1. **未见条件与未知保护**（`unseen_unknown_protection`）：10 个未观测单元与正单元同入保护集，`discover` 精确输出三元守卫 `[[0,1],[1,0],[2,0]]`，绝不越界封禁未见 `(contract, init)` 或反向 `d0_neg`；内点 `[300,600]` 合法合并，边界 `b=0` 跨支撑合并被拒。
2. **非线性联合变化非加性**（`joint_edit_nonadditivity`）：20 流中实测 **58 次** $\Gamma_{12}\neq 0$（如 `body:5` 上 $\Delta_1=+0.002047,\Delta_2=+0.010624,\Delta_{12}=+0.013378,\Gamma_{12}=+0.000707$），Shapley 归因严格满足 $\widehat g_1+\widehat g_2=\Delta_{12}$。
3. **极端紧预算保护**（`tight_budget_180`）：补给压至 `180` 时全程最低余额 `26 >= P.SAFE=16`（原始 V21.29/32 运行时安全底线为 `16`），`wait_grants=2`，`5/5` 原义务全部兑现，NLL `5.411047`。
   （附诚实对照说明：上表 `wait=0` 与 `5/5` 均针对 `gen_closure` / `gen_closure_cut` / `dense` 新闭合臂，不包括 `old_feedback` 负对照臂；`sequential 512` 下完整臂 NLL `5.413067` 略逊于切断臂 `5.411047` 与 Phase 3 的 `5.412264`，完整代理成本约为 `base` 的 `1.69–2.90` 倍。）
4. **世界切换与影子反事实破除自证闭锁**（`world_shift_shadow_recovery`）：在零周期盲改写（`periodic_blind_mutation_used=false`）条件下，被 `edit_policy` 门控跳过的 `history` 修订继续获得 `2` 次真实回执影子反事实核验（`edit_applied=0`）。
5. **跨组织依赖切断与在线再生**（`cross_org_lesion_regeneration`）：持有 `RIGHT_PREFIX_STATE` 将策略编译费由冷态 `3` 降至 `1`；第 18 步强制清空全部 `7` 个在驻 `continuation` 后，身体在后续真实事务中自主有偿再生新组织，完成 `5/5` 原义务（NLL `5.412571`）。

| ID | 原状态→新状态 | 实际替换 | 原件/哈希 | 通过/失败 | 尚缺 | 重开反例 |
|---|---|---|---|---|---|---|
| LC13 | 旧体接入已验→**实际接入已验** | 原装复跑 `plan_regeneration`；公开条件树 `Step.pull`+`Need.both`+`U.LEASE` 多轮回拉迁入 `continuation` 替代硬编码 `200/34` | `V2135_UPSTREAM.sha256`、`generative_closure` `files` | 原装 `4/4` 单测+回放通过；20 流（含 `256` 低补给）全部 `wait=0`、`5/5` 履约 | 扩展至开放外部语言对话的多步动作树 | 可执行误当最优；忽略租期到期跳跃 |
| LC14 | 旧体接入已验→**实际接入已验** | 原装复跑 `policy_region`；严格内点 `(0,1000)` 同 `shape`/同菜单/同 `need` 凸信念区间合并迁入 `duty_plan` 与 `edit_policy` | `V2135_UPSTREAM.sha256`、`LifecorePlannedClosure.lean` | 原装 `5/5` 单测+`cover_audit` 通过；内点 `[250,500]`/`[300,600]` 合并且拦截 `0/1000` 端点与异费同名动作 | 高维多源信念单纯形多面体合并 | 端点同值或同名动作跨合同合并 |
| LC15 | 实际接入已验→保持 | 三类组织消解为单一 `kind='continuation'` 与真实 `Material.produce`；`RIGHT_PREFIX_STATE` 跨组织降编译费 `3->1` | `generative_closure` `files` | 消除 `lambda:True` 空门控；第 18 步清空 7 组织后在线有偿再生并通过 `5/5` 义务 | 多级高阶生成产物的深层再生网络 | 三器官固化；空门控绕过事务扣费 |
| LC09/10/11/12 | 实际接入已验 / 共同计算已验→保持 | 因果三元期望价值 $Q(e\mid H_t)$、未知保护 `discover`、四掩码 Shapley 联合归因及跳过项影子反事实 | `generative_closure` `files`、`LifecorePlannedClosure.lean` | 58 次非加性联合见证；10 未知单元零越界；`sequential 256` 降至 `5.411047` 且 `reverse` 零退化 | 连续非有限特征上下文与高阶联合截断 | 未来 $c_{\mathrm{use}}$ 泄漏；单编辑多回执冒充独立复制 |
| LC16/17 | 旧体接入已验→保持 | 找回三份 V21.35 上游包及 `relational_compiler`、`V21.34`、`V20.10`，完成原装运行复验 | `V2135_UPSTREAM.sha256`、`v2135_full_rerun` `files` | 9 包 `115/115` 依赖指纹、`16/16` V21.35 命令（46 单测）全通过 | 可变读粒度与符号关系认证迁入当前 `continuation` 内核 | 原装通过冒充新核已接；固定 8 字节锁定接口 |
| LC18/19 | 历史已有解法→保持 | `ComputeMeter` 事前约束索引/BDD/叶片/编译/守卫/留存/回退全操作；中断必入账、未覆盖保 `unknown`、部分树跨拍恢复 | `strict_budget_partition` `files`、`LifecorePlannedClosure.lean` | `escrow=0` 零计算；360 流 `121` 次跨拍恢复，全部 5 世界胜 `cut`（`573>506`），`scarce` `37>6`、`expensive` `70>56` | 丰裕短叶世界免建高维护树；并入真实 CPU/GPU 物理耗时租金 | 事后截断藏免费计算；回滚抹去已做功 |
| LC21/24 | 待闭合→保持 | 单一 `continuation` 闭环新闭合臂达成 `512/256` `wait=0` 与 `NLL<=base`；11 份原件 ZIP 与 5 份 Lean 零 `sorryAx` 闭合 | 三份新结果 JSON、`LifecorePlannedClosure.lean` | 86+ 项单测与 5 份 Lean `-DwarningAsError=true` 全通过；原样保留 `v2134` BLAS `<=4 ULP` 记录 | 脱离固定 `DEMANDS` 进入连续语言生活；补 `V0–13` 与 `V21.11/26` 早期源 | 自选简单考题删原责任；新码冒充旧原件 |

### 运行时前提闭合、`LC16/17` 迁入与 `LC22` 双语 UTF-8 纵切

[Phase 5 闭环内核](../../../scripts/witness/lifecore_kernel/metered_material.py) · [Phase 5 综合实证](../../../scripts/witness/lifecore_kernel/phase5_confluence_study.py) · [Phase 5 结果 JSON](../../../results/published/lifecore_phase5_confluence_20261214.json) · [五条 Lean 运行时前提定理](../../../lean/CGBAxioms/reviews/LifecoreRuntimePremise.lean) · [Phase 5 合同与反例单测](../../../tests/test_lifecore_phase5_runtime.py)

本轮先关闭 `2c98e84a` 源码审阅指出的三项共同质料合同缺口，随后直接迁入唯一尚留的 `LC16` 与 `LC17` 两块旧体已验能力，并以 48 轮不重置的双语 UTF-8 连续流开启 `LC22` 入口实测：

1. **消除「先计算，后准入」（`LC19 + LC15`）**：[MeteredMaterial](../../../scripts/witness/lifecore_kernel/metered_material.py) 将 `ComputeMeter` 嵌入 `produce_metered` 事务内部，把 `certify_public_tree_metered`、细胞统计、未知保护 `discover_metered_with_clash_hotstart` 及 `sympy` 多项式证明全部移入 `emit_fn(meter)`。`escrow=0` 时调用次数 `0`、消耗 `0`；`max_escrow=1`（`8u`）中途耗时 `5u` 触发 `BudgetExhausted` 后仍按 `ceil(5/8)=1` 实时入账（绝不抹除已执行计算）。
2. **修复 `LC14` 跨价值函数误合并（`LC14 + LC10`）**：每张延续证书的 `menu_sig` 现完整绑定 `evidence_version` 与全部合法动作的分枝有理数奖励向量 `value_vector`。在审阅给出的真实反例 $Q_{\mathrm{old}}(b)=-1$ vs $Q_{\mathrm{new}}(b)=3b-2$ 上：尽管两者在 $b=250$ 同选 `skip` 且树形、资源要求相同，但 `merge_value_safe_region` 拒绝跨版本合并，`revalidate_region_under_new_value` 重验端点并准确捕捉到 $b=750$ 处翻转（`apply` 净得 $+0.25 > 0$），同时由 [LifecoreRuntimePremise.lean](../../../lean/CGBAxioms/reviews/LifecoreRuntimePremise.lean) 形式化证明反例与同 `menu_sig` 保序条件。
3. **取消手工编制折扣，改由真实产物继承减功降费（`LC17 + LC15 + LC20`）**：删除了此前的固定 `3 -> 1` 价格折扣。当 `Material` 经 `sympy` 多项式环证明并驻留 `rel:native`（认证 $\mathrm{d}A_\alpha=(1-a)A$，同时拒绝不闭合的 `block=1` 与 `direction=1`）时，下游包收缩从每字节 `10` 次 `(H,D,D)` 矩阵乘法实际降至 `7` 次（8 字节包 `80 -> 56`）、应用由 `5` 降至 `4`、单包字节由 `6,145` 降至 `5,129`（`-16.5%`）；增量 `discover` 复用上游 `rejected_clashes` 将计算单元从 `6u` 降至 `3u`（`guards_identical=true`）。
4. **`LC16` 可变读粒度、变化界面与真实世界切换恢复**：`AdaptivePort`（`cap ∈ {1, 3}`）与 `MeteredContinuationBody.choose_read_blocks`（`blocks ∈ {1, 2, 3}`，不再锁死 8 字节）共享 `interface_plan` 与 `HAZARD=0.065` 公开后验过滤，在 24 轮世界切换流（`cap: 3 -> 1 -> 3`）下对比 4 臂（两档补给 `320 / 190`）：

| 补给与策略臂 | 实收字节 | 总费用（`iface-plan`） | 实际矩阵乘法（`compose / apply`） | 三阶段平均块数（`p1 / p2 / p3`） | 适应 `p2` / 恢复 `p3` 轮数 | 4/4 原义务 |
|---|---:|---:|---:|---|---:|---:|
| `320` `fixed_8b` | 192 | 2,230（0） | 2,040（1,920 / 120） | `1.0 / 1.0 / 1.0` | `1 / —` | 4 |
| `320` `fixed_belief_950` | 448 | 4,937（24） | 4,600（4,480 / 120） | `3.0 / 3.0 / 3.0` | `— / 1`（盲问3块） | 4 |
| `320` `adaptive_cut` | 416 | 4,641（24） | 4,280（4,160 / 120） | `3.0 / 1.5 / 2.5` | `2 / 3` | 4 |
| `320` `adaptive_unified` | **416** | 4,678（**7**） | **3,081**（**2,984 / 97**） | **`3.0 / 1.5 / 2.5`** | **`2 / 3`** | **4** |
| `190` `adaptive_unified` | **416** | 4,678（**7**） | **3,081**（**2,984 / 97**） | **`3.0 / 1.5 / 2.5`** | **`2 / 3`** | **4** |

`adaptive_unified` 在界膜从 `cap=3` 突缩至 `cap=1` 后 **2 轮**即降为单块（`phase_mean_belief: 880.6 -> 243.1`），`cap=3` 恢复后 **3 轮**自主重新试探并恢复 3 块读取（`663.9`）；复用 `interface_plan` 将 `iface-plan` 规划费从 `24` 压至 `7`，并通过共享 `relation_rule` 将总矩阵乘法从 `4,280` 压至 `3,081`（`-28.0%`）、序列化状态载荷从 `147,480 B` 压至 `124,112 B`（`-15.8%`）。第 10 轮强制切除 `rel:native` 后先自然退回 `70+` 乘法的稠密收缩（不损坏 `S/J/wallet`），紧接着在下一实收包重新有偿认证恢复（`rebuilt_rule_after_lesion=true`）。

5. **`LC22` 首段连续不重置双语 UTF-8 纵切与诚实开放边界**：将同一 `adaptive_unified` 身体连续 48 轮直接接入真实英语早教流（`data/cgb_early_english_reader_20261204/early_reader.bin`）与中文散文多字节 UTF-8 流（`data/cgb_chinese_gentle_prose_20261126/validation.bin`），中段加入 `cap=1` 界面收紧与 6 次 `Use` 义务：

| 双语 48 轮不重置切片（`resets=0`） | `fixed_8b` | `adaptive_unified` |
|---|---:|---:|
| 实收有效字节 | 384 B | **832 B（2.17×）** |
| 6/6 原义务兑现 / `quick_check` | 6/6 / `ok` | **6/6 / `ok`** |
| 三阶段平均块数（`p1 / p2 / p3`） | `1.0 / 1.0 / 1.0` | `3.0 / 1.0 / 2.5` |
| 实际矩阵乘法 / 每字节乘法 | 4,080 / 10.625 | 6,089 / **7.319（-31.1%）** |
| 序列化载荷字节 | 294,960 B | **247,208 B（-16.2%）** |
| 首字节前向 NLL（总 / 英 / 中） | **5.268158**（5.046849 / 5.489466） | 5.441723（5.306606 / 5.576839） |
| 代理总费 / 实测耗时 / 峰值内存 | 4,426 / 1.7516 s / 138.25 KiB | 9,549 / 10.6544 s / 272.20 KiB |

如实保留两项负结果与开放边界：**（一）** 读取更大有效字节（`832 B vs 384 B`）使代理总成本与物理耗时更高（`9,549 vs 4,426`、`10.65s vs 1.75s`），且更快推进到后段更难的中英文文本使首字节均损高于停留在前 384B 的 `fixed_8b`；**（二）** 48 轮仍由外部时钟触发固定义务，故 `LC22` 保持 `待闭合`，尚待自然妈妈/视界开放对话检验。

| ID | 原状态→新状态 | 实际替换 | 原件/哈希 | 通过/失败 | 尚缺 | 重开反例 |
|---|---|---|---|---|---|---|
| LC16 | 旧体接入已验→**实际接入已验** | `AdaptivePort` + `choose_read_blocks` + `HAZARD=0.065` 滤子与 `interface_plan` 迁入共同 `continuation` 内核，解除固定 8B 锁死 | `lifecore_phase5_confluence_20261214.json`、`LifecoreRuntimePremise.lean` | 24 轮 `3->1->3` 切换：2 轮适应紧缩、3 轮恢复 3 块；`iface-plan` `24->7` 且 `4/4` 义务全通过 | 多源异步不等步长并发竞态调度 | 固定8B退化；短读错识或未恢复 |
| LC17 | 旧体接入已验→**实际接入已验** | `sympy` 多项式符号认证 `rel:native` 与标量闭合收缩迁入同一 `Material`，消去手写价格折扣 | `lifecore_phase5_confluence_20261214.json`、`LifecoreRuntimePremise.lean` | 实际矩阵乘法 `80->56` / `3081 vs 4280`（`-28%`）、字节 `-16.5%`，第 10 轮切除后自然再生 | 从连续学习率变化自身发现新符号律替代离散分类 | 未经多项式证明误认标量；手工折扣冒充减算 |
| LC14/15/19 | 实际接入已验 / 历史已有解法→保持 | `MeteredMaterial` 将 `ComputeMeter` 嵌进 `produce_metered`；`menu_sig` 绑定 `evidence_version+value_vector` | `phase5_confluence_study` `files`、`LifecoreRuntimePremise.lean` | `escrow=0` 零执行、`5u` 中断扣 `1`；阻断 `Q_old=-1 -> Q_new=3b-2` 越界合并并捕捉 `b=750` 翻转；`discover` 复用反例 `6u->3u` | 真实物理 CPU/GPU 耗时租金统一与丰裕世界建树抑制 | 收费前免费求解；跨版本假合并 |
| LC22/24 | 待闭合→保持 | 同一身体 48 轮不重置连续读取 `early_reader.bin` + 中文 `validation.bin`；6 份 Lean 文件全过 | `test_lifecore_phase5_runtime.py`、`LifecoreRuntimePremise.lean` | 实收 `832B`、`6/6` 义务、`prods/B` 降 `31.1%`；**91 项联合单测**与 6 份 Lean 零 `sorryAx` 全通过 | 开放妈妈/视界连续自然对话与 `V0-13` 早期缺件 | `adaptive_unified` 首字节 NLL 与绝对耗时高于固定 8B |

### 单一当前运行体累计合流、原生 `LC17` 替换与 `LC22` 公平全字节评测

[单一运行体内核](../../../scripts/witness/lifecore_kernel/unified_body.py) · [Phase 6 累计合流研究](../../../scripts/witness/lifecore_kernel/phase6_cumulative_study.py) · [Phase 6 结果 JSON](../../../results/published/lifecore_phase6_cumulative_20261214.json) · [Lean 累计合同定理](../../../lean/CGBAxioms/reviews/LifecoreCumulativeContract.lean) · [Phase 6 累计单测](../../../tests/test_lifecore_phase6_cumulative.py)

针对 `83269080` 源码审阅指出的「Phase 5 与 Phase 4 分别继承 `PaidProgram`、未在同一个当前运行体同时成立」以及 `LC17`/`LC19`/`LC14`/`LC16`/`LC22` 五处深入运行时边界，本轮在不改动任何 Phase 1–5 冻结文件、不增设 `LC` 编号的前提下构建单一运行体工厂 `UnifiedLifecoreBody` 并完成同体累计验收：

1. **同一运行体同时通过 Phase 4 与 Phase 5 考题（`单一运行体联合已验` 9 项：`LC07–09, LC12–17`）**：在 `UnifiedLifecoreBody` 上直接复跑 Phase 4 闭环流（`sequential 512/256`、`reverse 512`、`dense`），全部达成 `uses=5/5`、`wait=0`、`max_error <= 1.78e-15`，实测 `alt_state` `org` 续算命中（`13 / 10 / 3`）、四掩码非线性 $\Gamma_{12}\neq 0$（`6 / 5`）、多轮 `duty_plan` 回拉及 `LC20` `consumes` 消耗链（`7` 条）；同时同一身体跑通 Phase 5 的 `LC16` 世界切换（`cap: 3 -> 1 -> 3`：2 轮适应紧缩、3 轮恢复 3 块读取）与 `LC17` 原生减算及第 10 轮损伤再生。台账新增`当前运行体累计覆盖`列明确区分 `单一运行体联合已验`（`9`）、`单运行体内核调用（抽象层已验）`（`8`）、`单运行体局部见证（待完整闭合）`（`5`）、`待跨载体/历史补全`（`2`）。
2. **`LC17` 原生进入 `refine()` 与 `recover_alpha()`（零丢弃旁路）**：认证标量规则 $\mathrm{d}A_\alpha=(1-a)A$ 直接驱动 `refine()`（`retain` 模式下实际总乘法 `4,280 -> 3,081`、真实 `slot.op` 紧凑编码 `b'R6'` 字节载荷 `147,552 B -> 124,184 B`；两档补给 `320 / 190` 下皆为 `3,081`）与 `recover_alpha()`（`checkpoint` 模式下实际乘法由 `4,875` 降至 `2,440`，实降 **`-49.95%`**），最大数值误差 `1.11e-16`（`< 3e-11`）。
3. **逐步 `LC19` 计量与独立 `IrreversibleBurnJournal` 跨回滚入账**：逐字节回放（`relational_compile_packet_for_q`）、域证明（`metered_domain_and_quotient`）与反例搜索均受 `ComputeMeter` 逐步约束（`5u` 即触发 `BudgetExhausted`）；独立自动提交日志 `*.burn.sqlite` 在模拟 SQLite 主事务崩溃回滚后仍保留 `12u / fee=2` 物理耗功，并于重开时自动对账扣入 `body.wallet`（`500 -> 498`）、`ledger` 与 `lease`。
4. **`LC14` 调用时版本失效、`discover` 多单元交集与 `LC16` 作用相容观测**：`admit_edit` 在 `evidence` 更新（`ev:1:1 -> ev:2:2`）且未重编译时拒绝旧策略并发出 `stale_policy_audit`（回退合法 `'apply'`）；`intersect_guard_certificates` 对守卫覆盖全部单元求交集（`[250,500] ∩ [500,750] = [500,500]`），交集为空（`[200,400] ∩ [600,800]`）时拒绝合并并退回单单元守卫；`condition_interface_belief_v6` 采用 $n_{\mathrm{recv}}=\min(n_{\mathrm{req}},n_{\mathrm{cap}})$（`req=2, seen=16 -> [0,1]`、`req=1, seen=8` 保持先验、`eof`/`changed`/`unavailable` 与截断不误判容量）。
5. **`LC22` 公平全字节在线前向 NLL 与等字节对照（取消 `len(data)%2` 源重映射）**：在 `refine()` 内部逐字节先预测后结算写入 `byte_losses`，并按实际注册源 `('en_reader', 'zh_prose')` 动态构造源信念（`evidence` 零 `'contract'`/`'history'` 伪标签）：

| `LC22` 双语流对照臂 | 轮数 / 实收字节 | 全字节 NLL（英 / 中） | 公共 `384 B` NLL | 首字节 NLL | 原生 `refine` 乘法 / 槽载荷 | 代理总费（每字节费） | 物理耗时（吞吐 / 峰值内存） |
|---|---:|---:|---:|---:|---:|---:|---|
| `fixed_8b_48r` | 48 / 384 B | **5.257992**（5.107031 / 5.408953） | **5.257992** | **5.264544** | 4,080 / 295,104 B | **3,562**（**9.276/B**） | 1.4856 s（258.47 B/s / 100.25 KiB） |
| `unified_full_48r` | 48 / 832 B | 5.298039（5.139343 / 5.456735） | 5.309642 | 5.441450 | 6,089 / 247,352 B | 14,456（17.375/B） | 8.2085 s（101.36 B/s / 278.37 KiB） |
| `unified_full_matched_384B` | 16 / 384 B | 5.309642（5.158895 / 5.460389） | 5.309642 | 5.383306 | **2,825**（**-30.8%**）/ **83,128 B** | 6,877（17.909/B） | 3.2014 s（119.95 B/s / 221.30 KiB） |

如实保留负结果与开放边界：等字节（`384 B`）条件下，自适应宽块因每轮一次参数修订间隔更长（仅 `16` 轮而非 `48` 轮），其全字节前向 NLL（`5.309642`）仍高于逐步高频更新的 `fixed_8b`（`5.257992`），且代理每字节成本（`17.909`）与物理耗时（`3.20 s`）高于基线（`9.276` / `1.49 s`）；同时当前切片仍使用外部固定轮次时钟，`LC22` 保持 `待闭合`。

### 未来用途共同决定求证、接触和修订

2026-12-14。在原工厂 [UnifiedLifecoreBody](../../../scripts/witness/lifecore_kernel/unified_body.py) 接入有迟揭晓用途的原生票据。一个公开选择同时确定是否接受本次提议、是否提前读、读哪份原文、读多长。重查历史的理由也由这个选择给出。若同一项旧证据在两个可行后续中作用相等，它对两者的选择价值恰为零，即使它对各自预测都很重要。

**继承关系。** V21.35 的 public-long-use 给出先准备、后揭晓的时序，adaptive-life 给出三个公开需求模型、0.065 的切换率与只按已揭晓需求更新的规则。交付上限仍用 Phase 6 的 1/3 块观测合同。二者在本实验中以乘积分布组合，保留来源与长度的联合分布。GOB-13 的正反向效应、GOB-15 的有标记分支，分别用于合并公共后续与区分实际和假想参数日程。现役的 Step.pull、pull_tree、eval_tree、Material、原生 Jet、账本、端口和 commit 继续执行。一次用途最多一次提前接触与一次末段补读，和上游两次提前接触的时钟不同。

**为什么可以停算。** 令 \(p\) 为在揭晓前选定的程序，\(g\) 为未来的来源和目标区间，\(e\) 为合法交付分支。令 \(I_{pge}\) 表示能否按期完成该区间，\(d_p\) 表示本次是否修改，\(C\) 是相应的票据净费用及编辑费。只比较最坏分支仍能保护原义务的程序。把共同结果提前收缩，得到

\[
 V_p(x)=b_p+\sum_g h_{pg}x_g,\qquad
 b_p=\mathbb E[4 I_{pge}-C/256],\qquad
 h_{pg}=d_p\sum_e \Pr(g,e)I_{pge}.
\]

\(x_g\) 用过去同提案来源、同编辑方向和同目标来源的最近完整样本估计。沿实际顺序读完整后缀，保留其他来源对中间状态的作用，只在指定位置相加 \(\ell_{\rm hold}-\ell_{\rm edit}\)，再截到 \([-1,1]\)，以十亿分之一量化。按第一参数增量的符号分组沿用 edit_dir_label。原生候选仍来自提案票据首字节梯度。后用改变是否采纳该提案。缺少相应用例时采用零增益基准，已经有原始用例、还未重算的坐标构成集合 \(J\)。因此下式保证的是这个经验菜单的选择，外推可信度另由后来实收评价。

\[
 \max_{x_J\in[-1,1]^J}(V_q-V_p)
 =V_q(\hat x)-V_p(\hat x)+\sum_{g\in J}|h_{qg}-h_{pg}|,
 \qquad \hat x_J=0 .
\]

若对每个竞争者都不为正，并列时也守住原顺序，就可停止。若仍有分歧，按可能改变选择的幅度与回读费之比排队，同源的多个区间一次求解。只有剩余选择损失上界超过报价且能保住原有可行菜单，才支付重算和再比较。价格或储备导致的停止单列。这个顺序是有界启发式。完整回放在独立审计端进行，实际控制流拿不到审计答案。[Lean](../../../lean/CGBAxioms/reviews/LifecoreFutureUse.lean) 在 PaidProgram.accepts 上证明区间判据、相同轨迹的分段加法及部分付款余量。[有限程序](../../../scripts/witness/lifecore_kernel/future_use.py) 额外处理并列顺序。

**接续。** 在已有 issue 后、dispatch 前，用 open_future(ticket, sources=(...)) 登记公开模型，或传入具体分布。commit 在原余额、候选更新和回执事务内选择程序。future() 取回未完成部分，按 request 调用原 issue、dispatch、commit。到 reveal 阶段才可 reveal_future(seed, source, length)，末段最多 8 字节。中间票据继续更新 S、Jet 和界面认识，冻结此次比较的参数日程。目标完成时，同一原点可作为以后核验的正反事实入口。每个作用域保留最近一个用例，求出整段差值后可释放入态和参数副本。未声明用途的票据沿用原入口。新合同要求串行，没有给原异步结算附加伪造的用途。

**同一历史的五次分叉。** [复验入口](../../../scripts/witness/lifecore_kernel/future_use_study.py) 的 same_cut 复制同一主库、计费库、端口与在途提案。实际需求最后一律揭晓为英文 24 字节。给定概率质量依次表示英文长、中文长、英文短、中文短。下表是机制见证，含人为选取的临界分布。

| 质量 | 重查 | 提前行动 | 参数 | 实收完成 |
|---|---|---|---|---|
| 6 / 1 / 2 / 1 | 同一旧案 | 英文 16 B | 写入 | 是 |
| 1 / 6 / 1 / 2 | 同一旧案 | 中文 16 B | 写入 | 否 |
| 1 / 1 / 1 / 997 | 跳过 | 等待 | 保留 | 否 |
| 298 / 302 / 200 / 200 | 同一旧案 | 中文 16 B 转为英文 16 B | 保留转为写入 | 是 |
| 1 / 997 / 1 / 1 | 跳过 | 中文 24 B | 保留 | 否 |

临界分布中，body:4 的一次核验费用为 7，分别得到 8 B 与 24 B 的历史增益 0.067045 和 0.444821 nats。最终参数由 (0, 0) 改为 (−0.037521, −0.130949)。最后两种无需重查的处境分别产生等待和实际接触，内用与外用可以分离。最终需求在行动时仍不可见。

**成对运行。** [原补给报告](../../../results/published/lifecore_future_use_20261214.json) 使用仓库英汉原文、三条需求日程，每条 48 个外部时刻，额定补给 360，钱包上限和初值均为 4096。先后切换需求模型与 3→1→3 块交付上限。每个时刻固定一张 8 B 提案，来源交替。每八个时刻提交原导数读出义务。每组 18 项均按期完成。三个种子改变需求，语料来自相同文件，中文 validation 文件在这里作为输入使用。所有费用为声明的代理单位，未标价的数据库、内存和独立审计开销不算入钱包。

| 策略 | 完成 / 144 | 重算 | 费用 | 分数 | 字节 |
|---|---:|---:|---:|---:|---:|
| 按需复用 | 103 | 92 | 32761 | 285.71 | 3312 |
| 保留生产、切断读用 | 103 | 225 | 33740 | 281.89 | 3312 |
| 只留原始入口、每次冷算 | 103 | 225 | 33740 | 281.89 | 3312 |
| 从不建后用用例 | 103 | 0 | 30990 | 290.95 | 3312 |
| 有可付入口就核验、允许复用 | 103 | 92 | 32761 | 285.71 | 3312 |
| 固定左侧需求先验 | 108 | 93 | 36173 | 293.02 | 3712 |

分数为每项完成得 4，加上已采用编辑在该次完成区间上的截断增益，减全费 / 256。它随声明的收益和单价变化。每个种子中，复用、切断、冷算、充分核验四组逐次行动与实收损失流哈希一致。复用节约 979 个费用单位，重算减少 59.1%。切断和冷算代价相同，因为当前租金按用例数收取，未区分载荷大小。复用组有 173 次区间读用，31 次一次重算回答多个长度。29 次重查改变了当时的联合选择。独立逐字节重算最大事实误差小于 \(4\times10^{-15}\)。有提前停止的时刻，另用对应历史实收全部补算，原补给各组均未发现选择差异。

与从不建用例相比，按需复用仍多付 1771。67 次编辑里，44 次有完整目标可核验，24 次改善、20 次变差。三条日程的局部配对增益分别为 +0.9144、+0.8621、−0.0915 nats。复用组整体逐字节损失 5.15682，对照 5.18872，第三条日程更差。这个对照也移除了基于用例的编辑。固定先验组接触了更多字节。当前结果支持计算复用，同时把同方向的上一次收益能否迁移和组织能否回本重新列为待检验项。

**低补给复验。** [起始 430、每次补给 190](../../../results/published/lifecore_future_use_tight_20261214.json) 取 V21.35 的起点和本地 Phase 6 的低补给档。其余时钟、交付和揭晓顺序保持配对。保持复用、切断、全程不建用例的完成数依次为 91、87、94，费用为 27990、28030、27529，分数为 254.24、238.55、268.46。复用相对切断在三条日程分别多完成 1、1、2 项，原导数读出仍各完成 18/18。三个组后来访问了不同的字节，比较单位是同一外部时钟下的履约。按需复用组有三次因价格或储备停止，其中两次如果允许免费补算，选择会变。证书判定可以停算的那次，补算后选择保持。固定后缀编辑的局部总增益变为 −0.42485 nats，需保留这条反例。

**原入口与新入口共用的约束。** 原接口的计划命中和新求解都按申请时需要冻结的全款核对可支付性。计划预算使用实际履约所需的导数，已有完整 Jet 时只预留读出；部分 Jet 在新合同时保留至末段的恢复费并考虑检查点到期。持有有条件的否决证书不能免除其他方向的编辑费。空规则和未获资源准入的对象不产生使用资格。燃费单据以 step_id 关联同事务的 lease，恢复只付未付的差额。已落账但未确认的单据可以重复重启，余额不足时下次补给再接续。该保证以独立燃费记录已写入为前提。原入口首个自然票据，提交前中断 3979→3973→3973，提交后中断 4018→4018→4018。[测试](../../../tests/test_lifecore_future_use.py) 还在挂有新用途的票据上实际中断并恢复。

| ID | 原状态→新状态 | 实际替换 | 原件/哈希 | 通过/失败 | 尚缺 | 重开反例 |
|---|---|---|---|---|---|---|
| LC02、04、06 | 共同计算已验→保持 | 公开分支与共同差值取代独立筛选 | 两报告 files、Lean public_stop | 共同停止核对通过 | 更一般的相关支撑 | 并列先后或可支付性失真 |
| LC08、09、12、13、16 | 实际接入已验→保持 | 已声明用途的原生事务内一次选取证、准备和参数修订 | 两报告 files、identical_cut | 通过，代价停止存在改判 | 跨方向及多编辑共同归因 | 实收顺序、位置或证据版本变化 |
| LC18、19 | 历史已有解法→保持 | 复用与再付费、实际中断后的剩余支付 | 同源三组、测试 8180201e | 低补给多履约，生长总账仍负 | 物理资源、组织留存价值 | 不建组织完成更多 |
| LC21、22 | 待闭合→保持 | 英汉原文连续提交及后续用途反馈 | 两报告 files | 内外选择实际联动 | 自发形成用途、开放交互及能力迁移 | 第三条日程编辑负收益 |

原总装完整复跑通过，原生顺序、逆序及稠密对照的读出都保持 5/5。低补给原入口交付 368 B，384 B 配对下旧选读全字节损失仍为 5.309642，费用 8202，固定读法为 5.257992 和 3562。原历史报告保留原版本的账，使用本轮入口复验时应以当前代码重算。合计 106 项回归通过，新增 Lean 单文件以警告视为错误编译通过。

### 哪些区别需要跨过下一次用途

2026-12-14，接续 LC15、18、19。V21.33 的有偿再生允许请求先于结果存在，GOB-12 按可观察作用取商，GOB-13 让不同程序复用同一后缀，V21.7 要求为公开程序先保留执行资格。这四件事在已有的 open_future、核验、结算和下一次租约上共同起作用。两份新报告使用与上一节相同的文字、世界、日程和原义务。

**共同尺度。** 设一个用例 \(o\) 在候选 \(p\) 中的作用为 \(e_o(p)=\sum_{g\in o}h_{pg}x_g\)。相对于删掉这份用例的菜单，令

\[
 D_o=\max_p e_o(p)-\min_p e_o(p).
\]

对任意其余贡献 \(B(p)\)，若 \(a\) 在去掉 \(o\) 后最优，则

\[
 \max_b\{B(b)+e_o(b)-B(a)-e_o(a)\}\le D_o.
\]

若用两个实现的差作为 \(e_o\)，则 \(D_o=0\) 等价于二者在同一可支付菜单上保留所有成对分差。未来若改变收费或可行域，还要重新核对作用资格。尚未求证的区间给出 \(x_g\in[-1,1]\)，这时 \(\sup_x D_o=\max_{p,q}\sum_{g\in o}|h_{pg}-h_{qg}|\)。这与停止回读的方程使用相同的差。按所有前缀截断后的分数所构成的盒子可能比实际支撑宽。[Lean](../../../lean/CGBAxioms/reviews/LifecoreFutureUse.lean) 的 equal_margins_iff、omit_regret 和 one_use_rent 分别证明分差、遗忘遗憾上界和单次回本必要条件。

**哪些结果可以直接替换。** 首次完整实收后，沿用原生已付费的入口，保存提案后的递归入态、两套参数日程、票据和位置，按需付费做一次有标记回放。八字节为一块，合法用途只涉及 8、16、24 字节的前缀。对每个合法长度先对原曲线作完整前缀求和，再截断并按旧精度量化。结果最多三个有理数，逐项保存原程序的读出，所有分差随之保留。新默认 project 在原事务内以这些结果替换已解用例的曲线和重算入态。相同作用域、起源和版本继续约束调用，原始回执与实际更新留在历史账本。原 retain 可复验，未请求的旧曲线继续可读。按字节任意切割、改损失或改变作用域会超出本次取商合同。

**哪些结果还需要实验。** select 在下一张提案上使用 [同一组公开效应](../../../scripts/witness/lifecore_kernel/future_use.py)。先冻结已付得起的最贵候选和比较费用，剩余余额可用于判断、续租和取得新入口。按 \(m_o(D_o-\lambda C_{\rm read})-\lambda C_{\rm rent}\) 的正值降序购买等价租位。已解决用例无需回读，未解决用例用盒子上界并计一次回读与再比较。当前匹配的机会权重为 1，其他取来源和两个方向均匀出现的单次先验，下一次许可菜单以此刻代理。每份租金为 1，另给可支付的新提案一次形成机会。费用不足以完成筛选时，保留原程序资格，未获续租的活动用例退出。没有删除已落账的事实。首次建造仍按预算和可编辑性准入，同域仍保留最近一项。

这里的正值只说明尚有可能回本。未知证据可能根本不用查，修改也可能改变未来的可行菜单。先验、单次使用和强制回读的成本假设都需要单独检验。select_cut 保持同一续租判断和结果生产，切断的是决策对已算分数的直接读取，保留原始入口供重算。因此它额外携带冷入口，不能拿来比较字节节省。

| 模式 | [标准补给](../../../results/published/lifecore_future_leases_20261214.json) 完成 / 费用 | [紧预算](../../../results/published/lifecore_future_leases_tight_20261214.json) 完成 / 费用 |
|---|---:|---:|
| retain 留整条曲线 | 103 / 32761 | 91 / 27990 |
| project 只留合法读数 | 103 / 32761 | 91 / 27990 |
| select 按分差上界续租 | 103 / 32890 | 90 / 28025 |
| select_cut 续租但切断直接读用 | 103 / 33152 | 91 / 28161 |
| never 不建用例 | 103 / 30990 | 94 / 27529 |

每格为 3 条日程 × 48 次提案，另有 18 项原导数义务全部完成。六对 retain 与 project 的每次选择、参数日程、实收字节和损失流以及分项费用相同。解出部分的累计 JSON 载荷由 225772 降到 53711、204035 降到 50152 字节·时刻，下降 76.21% 和 75.42%。计入尚需再生的用例，所有活动用例的降幅为 14.13% 和 13.37%。这衡量每次用途完成后 use_case 的 payload，未计原始账本、索引、临时峰值和运行时对象。租金仍按份收取，生成前缀读数归入原有逐字节回放，未另收序列化费。

标准补给下 select 节省 423 租金，筛选本身花费 566，参数写入少 14 次，总费用增加 129。紧预算下省 503 租金，筛选花费 471，完整时钟又少完成 1 项。相同金额的余额在选择前和选择后出现，对可行行动的影响有别。由此保留精确取商作为默认，选择性续租留作显式对照。

**一个具体分叉。** 紧预算 seed 135，select 与 select_cut 前 46 次的提前接触相同。第 47 次，前者先读中文 16 B，后者等待，实际揭晓英文 24 B，两者都未完成。第 48 次再遇英文 24 B，前者等待，后者先读英文 16 B，补读后完成。最终费用分别为 9254、9372，履约分别为 28、29。直接读用已算结果有局部收益，跨时钟调配这些节余又有独立后果。此处分支历史已经分化，单凭这两个时刻无法把差异全归因于余额。

**下一次可证伪的合流。** 当前最贵的驻留物是尚未核验的入态。在第一次生成入态时就比较两种继续方式，一种在后缀到齐时立即求完所有可用前缀并释放入态，另一种租用可再生入口等待以后用途。需要保护的是同一未来可支付菜单，立即求值占用的余额可能让当下的一次接触失去资格。把这两项连同放弃形成放到首次付款之前，按独立后续同钟比较。每次重新检查所有用例是否值得维持的开销也须进入该比较。

复验记录见本节两份 JSON，SHA-256 前缀依次为 551934391d52 与 7f732dd4a5c8。计入两档的 30 条流共 1440 次提案、180 项原读出义务。独立递推实收端的最大误差为 5.33 × 10⁻¹⁵，逐时刻核对 project 可读取前缀共 1755 次，含重复驻留。总装和 V/GOB 相关回归 109 项通过，LifecoreFutureUse 的七条定理已编译通过。

### 凝结求解办法与判断自身的形成规律

2026-12-14，接续 `LC03 / 04 / 06 / 11 / 12 / 14 / 15 / 18 / 19 / 20 / 21`。从 [三选一形成交接](GEMINI_FORMATION_HANDOFF_20261214.md) 出发，在同一 [UnifiedLifecoreBody](../../../scripts/witness/lifecore_kernel/unified_body.py) 原生提案事务上完成了两层连续推进：**先让认识的形态（立即求值并凝结 / 保留再生条件 / 放弃形成）服从第一次回访的形成律，再用共同覆盖见证与元形成律凝结求解方法本身。**

**从三选一形成到答案区域的负结果。** 设同源同向提案再现概率为 \(p\)、体制切换率为 \(h=0.065\)，则体制终结前期望占用钟数 \(L=1+(1-p)(1-h)L\)、首次回访概率 \(q=pL\)。两种实现保留同一作用时，期望收益 \(X\) 在 `now` 与 `later` 间相消，净差化为

\[
V_{\rm now}-V_{\rm later}=L\,[p m k-(1-p)h R].
\]

[标准形成报告](../../../results/published/lifecore_formation_20261214.json)（`364b317b60ec`）与 [紧预算形成报告](../../../results/published/lifecore_formation_tight_20261214.json)（`0d96496ff45c`）实测在同一序列中自然分化出三种形态（标准档 `62 / 9 / 32`，紧预算 `47 / 15 / 28`）。但沿用 `formation_region` 缓存**获胜答案**的有效域时，标准档三类 `grow` 因最优答案随参数与后验频繁切换，复用虽较切断（`1,323`）省下 `248`，总形成费（`1,075`）却仍比无状态直接求解 `grow_direct`（`903`）多花 `172`。此外在接手审计中一并消除两处隐性偏差：显式传入先验 `prior` 时不再因 `model` 非空而多收 `1` 单位自适应需求过滤费；`_formation` 在不可编辑与预算跳过分支亦写回无偏 `scope_counts`（使修正后标准档 `grow` 形成费为 `1,107`，对照最强无状态域无关直接解 `cover_direct` 为 `663`）。

**共同覆盖见证与元形成。** 求解瓶颈在于按公开来源 \(s\) 与截止长度 \(n\) 求最大覆盖影响力 \(C_{s,n}=\max_{p\in\mathcal P_{\rm paid}}\sum_{j:s_j=s,n_j\le n}h_{pj}|x_j|\)。因先验权重、交付概率与 \(|x_j|\) 均非负，一件可支付编辑行动 \(p_s^*\) 对**所有**后验分布、权重与实收分差达到同步最大，当且仅当其初等标记分支位掩码在来源 \(s\) 上等于全体可付编辑行动位掩码的按位并（[LifecoreFutureUse.lean](../../../lean/CGBAxioms/reviews/LifecoreFutureUse.lean) `dominating_witness_iff`、`tier_validity_sound`）：

\[
\forall j\,(s_j=s):\quad p_s^*.\mathrm{mask}[j]=\big|_{p\in\mathcal P_{\rm paid}} p.\mathrm{mask}[j],\qquad \mathrm{need\_slack}\le \mathrm{slack}<\mathrm{ceiling\_slack}.
\]

在当前串口上，[future_use.py](../../../scripts/witness/lifecore_kernel/future_use.py) 的 `compile_coverage_witness` 自动从全菜单位掩码发现低门槛共同支配元（如 `en_reader` 16 B 门槛 `272` 即覆盖 24 B `336` 全分支，静默等待 `''` 门槛 `135` 即覆盖 8 B `208`），无需任何硬编码宽度逻辑；当两候选各胜一个分量而不存在单支配元时，`compile_coverage_witness` 精确提取 Pareto 未被支配子集（`kind='pareto'`），Lean `phantom_union_strict_gap` 证明严禁拼凑幽灵行动。**判断自身亦受元形成律约束**（`meta_rule_amortization`）：若省下最多比较次数仍不足抵扣检查费则事前停算（`bound_below_check`）；仅当体制预期净省费 \(L_{\rm reg}(p_{\rm edit}\Delta C_{\rm hit}-r_{\rm rule})>C_{\rm build}\) 时才编译并持存见证。诚实边界：此处节省相对**领域无关**的通用直接求解成立；若为特定单提前窗端口手写免证最大宽度捷径，虽能省下每日租金 `1`，却会在多档截断或无可比菜单上给出错误边界，且无法发现 `16 B` 对 `24 B` 的较低资金门槛区间。

| 模式 | [标准补给](../../../results/published/lifecore_coverage_20261214.json) 完成 / 总费 / 形成(判+生+租) | [紧预算](../../../results/published/lifecore_coverage_tight_20261214.json) 完成 / 总费 / 形成(判+生+租) | 命中 / 跨选 / 涵盖结果 |
|---|---|---|---|
| `grow` 缓存答案域 | `103` / `33466` / `1107` (`891+78+138`) | `90` / `28288` / `909` (`699+86+124`) | `0` / `0` / `—` |
| `cover` 共同覆盖见证+元形成 | `103` / `32893` / **`534`** (`396+3+135`) | `91` / `28194` / **`477`** (`388+8+81`) | `135` / `124` (`3`) · 紧 `77` / `37` (`3`) |
| `cover_cut` 强切断见证调用 | `103` / `33475` / `1116` (`843+138+135`) | `89` / `28153` / `798` (`644+78+76`) | `0` / `0` / `1` |
| `cover_direct` 最强域无关直解 | `103` / `33022` / `663` (`663+0+0`) | `90` / `28115` / `542` (`542+0+0`) | `0` / `0` / `—` |
| `project` 上代延迟求证 | `103` / `32761` / `0` | `91` / `27990` / `0` | `—` |
| `never` 不建后用用例 | `103` / `30990` / `0` | `94` / `27529` / `0` | `—` |

标准档四条 `grow / cover / cover_cut / cover_direct` 逐种子保持完全相同的外部行动、损失流哈希与参数更新日程（最大递推误差 `1.78e-15`）。`cover` 借助无偏计数器与元形成在首拍（无编辑）与第 2 拍（低编辑概率 `decline_condense=3`）自动跳过编译，第 3 拍起每个种子**仅编译 1 次（总 `birth=3`）**并连续命中 `135` 次——其中 **相邻命中结果直接翻转 `65` 次、异于出生时刻结果的跨选复用 `124` 次，同一见证跨尽 `skip / later / now` 全部 `3` 类选择**，形成总费 `534` 较答案域 `1,107` 降 `51.8%`、较切断 `1,116` 降 `52.2%`、较最强无状态域无关直接解 `663` 再降 `19.5%`，且生活总费 `32,893` 同步低于 `cover_direct`（`33,022`）与 `grow`（`33,466`）。紧预算下元形成全部四个分支真实触发（`decline_condense=39`、`bound_below_check=8`、`compile=8`、`hit=77` 含 `37` 次跨选复用），使 `cover` 形成费降至 `477 < 542 / 798 / 909` 且完成 `91 > 90 / 89`。两档报告 SHA-256 前缀分别为 `d0cd469f544b` 与 `b4cd453364f1`（内含 `7/7` 源码/语料哈希全匹配）。

| ID | 原状态→新状态 | 实际替换 | 原件/哈希 | 通过/失败 | 尚缺 | 重开反例 |
|---|---|---|---|---|---|---|
| LC03、04、14 | 共同计算/实际接入→保持 | 阶梯门槛 `[need_slack, ceiling_slack)` 覆盖支配元取代逐候选取最与答案区缓存 | 报告 `d0cd469f544b`、`tier_validity_sound` | `135/138` 见证命中、无幽灵集合同过 | 更多维非矩形约束域上的精确覆盖基 | 跨门槛跃迁、签名变更、无可比分裂 |
| LC06、11、20 | 共同计算/历史解法→保持 | 求解方法自身凝结为可验证持存程序并跨越 3 类形成答案复用（`124` 次跨选） | 报告 `d0cd469f544b`、`dominating_witness_iff` | 4 套 `grow/cover` 流完全同构且降费 `51.8%` | 更高阶多步程序方法自我组合 | 错把答案复用当成方法复用 |
| LC15、18、19 | 实际接入/历史解法→保持 | 元形成门控（上界停算+体制寿命净收益准入）约束编译与租金；修正显式 `prior` 与无偏计数 | 报告 `b4cd453364f1`、`meta_rule_amortization` | 紧预算完成 `91 > 90 / 89`，形成费 `477` 最低 | 长期演化的 `never` 净胜问题尚未解决 | `never`（`94` / `268.46`）仍领先；第 3 种子负编辑增益 |
| LC21、24 | 待闭合→保持 | 单一总装 8 份 Lean（14 条 `LifecoreFutureUse` 定理零 `sorryAx`）与 115 项全回归闭合 | 全 8 Lean `-DwarningAsError=true`、115 pytest | 115 项全过，SHA-256 全验 | 脱离外部固定时钟与第 3 种子编辑正迁移 | 手写港口捷径或隐瞒 `never` 负对照 |

### 一个组织凭什么再活一拍

2026-12-14，按 [统一生命律交接](GEMINI_RENEWAL_HANDOFF_20261214.md) 接续 `LC04 / 05 / 06 / 09 / 12 / 15 / 16 / 18 / 19 / 21 / 22 / 24`。在单一 [UnifiedLifecoreBody](../../../scripts/witness/lifecore_kernel/unified_body.py) 原生提案与 `future` 事务上，以同一个有限视野残余继续价值 Bellman 求解器替换此前三套互相分裂的寿命假设——新生 `formation_terms` 单次回访报价、`select` 逐钟短租以及 `meta_should_condense` 的无限视野 `1/HAZARD` 摊还——使**组织形成、多钟存续/有偿核验/释放、求解方法自身存废**出自同一种继续价值比较：

\[
D_h(m)=Q_h^m-Q_h^0,\qquad
D^{\mathrm{fixed}}=\mathbb E\!\left[\Delta G_{[0,\tau)}+V_{h-\tau}(z_\tau^+)-V_{h-\tau}(z_\tau^0)\right].
\]

**1. 共同继续求解、事件止损折叠与严格 V21.9 独立对照。** 在 [future_use.py](../../../scripts/witness/lifecore_kernel/future_use.py) 中，`scope_residual_value` 对受控可达状态空间以有限视野 \(H=16\) 联合评估当前作用域保留子集 \(M_\sigma \subseteq O_\sigma\)、有偿冷重算（`replay_once`）、后继核验与释放（默认不丢失每钟零费退出权）；`folded_wait_value` 对空等待段执行 \(O(1)\) 几何 Bellman 折叠（非可行分支立即清零，可行分支精确等于逐钟最大算子展开）；`solve_renewal_cut` 在 `open_future` **扣除租金与冻结外部动作前**先预留 `Step.pull` 基线保护，再按同一价值尺度同步选择新生 `use_case` 形态（`skip / later / now`）、既有组织存留/释放及 `future:renewal_method`（覆盖见证 + `surv_certs` 域存留证书）；`empirical_postuse_distribution` 仅从已结算有偿 `_use_replay` 回执（按 `origin` 去重、受 `EXPLORE_BUDGET_CAP=64` 有界冷探索约束、严禁读取 `cold_curve` 或未购分支真值）在线校准后继分布。三项对照核验均零误差通过：
- **V21.9 独立精确 DP（`audit_v219_dp_oracle`）**：在 `(recipe_1, quot_2) × h ∈ {1,2,3,4,16} × revoke ∈ {False, True}` 共 20 项组合上，`folded_wait_value` 与无折叠逐钟 `enumerate_public_renewal_dp` 及 `scope_residual_value(..., allow_fold=False)` 最大有理差 **`0`**（`v219_contract_verified=True`；`h=16` 下 `recipe_1` 折叠耗 `6` 功单位 vs 逐钟 `96`，`quot_2` `9` vs `144`）。
- **Lean 形式化新增 4 条（累计 18 条零 `sorryAx`）**：[LifecoreFutureUse.lean](../../../lean/CGBAxioms/reviews/LifecoreFutureUse.lean) 新增 `folded_horizon_split`（止损拆分）、`confluence_zero_tail`（汇合零尾）、`geometric_wait_fold_exact`（离散最优带退出的 Bellman 折叠双向等价）与 `joint_deletion_nonadditive`（协同增效与冗余可同时出现非加性）。

**2. 七臂同源对照与存留重建审计。** 在开发种子 `(35, 135, 235)`（每种子 48 次提案、合计 144 次，保持 `price='1/256', reward=4, rent=1` 不变）的标准补给（`wallet=4096, grant=360`）与紧预算（`wallet=430, grant=190`）下实测：

| 模式 | [标准补给](../../../results/published/lifecore_renewal_20261214.json) 完成 / 总费 / 总分 / 增益 / 租金 | [紧预算](../../../results/published/lifecore_renewal_tight_20261214.json) 完成 / 总费 / 总分 / 增益 / 租金 / 预算停算 | 多用 `origin`（最大复用） |
|---|---|---|---|
| `never` | `103` / `30990` / `290.95` / `+0.0000` / `0` | `94` / `27529` / `268.46` / `+0.0000` / `0` / `0` | `0` (`0`) |
| `project` | `103` / `32761` / `285.71` / `+1.6851` / `1048` | `91` / `27990` / `254.24` / `-0.4248` / `990` / `0` | `46` (`12`) · 紧 `49` (`9`) |
| `cover` | `103` / `32893` / `285.33` / `+1.8175` / `784` | `91` / `28194` / `253.86` / `-0.0054` / `665` / `0` | `36` (`11`) · 紧 `30` (`9`) |
| `cover_direct` | `103` / `33022` / `284.83` / `+1.8175` / `784` | `90` / `28115` / `250.55` / `+0.3767` / `593` / `0` | `36` (`11`) · 紧 `31` (`6`) |
| `renewal` | `103` / `32536` / `285.92` / `+1.0114` / **`128`** | `85` / `28118` / `230.53` / **`+0.3639`** / **`106`** / **`11`** | **`2`** (`2`) · 紧 **`2`** (`3`) |
| `renewal_once` | `103` / `32226` / `287.27` / `+1.1546` / `101` | `88` / `27917` / `242.92` / `-0.0267` / `59` / `9` | `0` (`1`) · 紧 `0` (`1`) |
| `renewal_direct` | `102` / `32709` / `281.24` / `+1.0114` / `118` | `85` / `27927` / `230.83` / `-0.0776` / `90` / `10` | `2` (`2`) · 紧 `1` (`2`) |

存留表逐条重建（全部满足 `opened_total + rent_clocks_total == costs['future-rent']`）：
- **标准档**：`cover` 开启 `92` 次、支付 `692` 钟存留租（合计 `784`），完成记录 `71` 条，但 `178` 次读用中竟有 **`135` 次未改变任何动作（`zero_marginal_reads=135`）**；`renewal` 仅开启 `66` 次、支付 **`62`** 钟存留租（合计 `128`，总租金下降 **`83.7%`**），其中 **`36` 条由求解器主动及时释放（`released_by_solver=36`）**，`zero_marginal_reads` 由 `135` 剧降至 **`6/20`（降 `95.6%`）**，总费 `32,536` 低于 `cover`（`32,893`）、`cover_direct`（`33,022`）及未凝结的 `renewal_direct`（`32,709`，且后者在种子 35 触发 `1` 次 `budget_stop` 少完成 1 项），同时多读记录 `multi_read_records=2` 证实允许合法多次复用，而首用撤销基线 `renewal_once` 为 `0`（`max_uses_per_origin=1`）。
- **紧预算**：`cover` 开启 `106`、存留租 `559`（合计 `665`，`107/138` 次零边际读用、总编辑增益 `−0.0054`）；`renewal` 开启 `77`、存留租 **`29`**（合计 `106`，降 **`84.1%`**，`released_by_solver=42`，`zero_marginal_reads=1/8`，总编辑增益保持正值 `+0.3639`）。

**3. 真实流纵切全过程实例、同切口联合非加性与因果踏脚石。**
- **无效组织及时代谢 vs 多读长期保留（真实流实例）**：在种子 35 第 2 拍诞生的 `origin='body:4'`（提案 `zh_prose`，`d0_neg`，目标 `en_reader 24 B`，实测前缀分 `[-0.005, -0.1731, -0.1416]` 无法跨过编辑门槛），`cover` 将其留存 **`30` 钟**至第 32 拍被覆写，期间付出 `5` 次零边际读用（时钟 `[8, 14, 20, 22, 32]`）而改变决策 **`0` 次**；而 `renewal` 于次拍（第 3 拍）判定 $p^+(o)=p^0(\varnothing)$ 立即 `released_by_solver`，`rent_clocks=0`。相对地，具有真实高分值的种子 35 `body:16`（`[0.1161, 0.2169, 0.3007]`）存留 `6` 钟并于 `[10, 12]` 两次独立读用，种子 135 `body:13`（`[0.011, 0.5169, 0.7437]`）存留 `4` 钟并于 `[7, 9]` 两次读用且 **两次均实际改变动作（`changed=2`）**；而 `renewal_once` 在首次读用后即写入 `revoked_after_use` 并退出。
- **同切口联合二组织删除非加性（`same_cut_joint_audit`）**：在标准档 `cover` 种子 35 第 7 拍（`body:19`）检查同作用域两条记录 `['body:13', 'body:7']`，四掩码估值与最优动作真实分化为 \(Q_{11}=568862675742447/2\times 10^{14}\)（`en 16B+edit`）、\(Q_{10}=568894810424047/2\times 10^{14}\)（`en 16B+edit`）、\(Q_{01}=Q_{00}=638492409/256000000\)（`en 16B+hold`），算得严格非零交互项 **\(\Gamma_{12}=-1255261/7812500000\neq 0\)**；而紧预算第 15 拍（`body:30`）四掩码动作均保持 `en 16B+hold`，动作边际与 \(\Gamma_{12}\) 均为 `0`。
- **跨组织因果踏脚石（`stepping_stone_lesion`）**：在 `w0=476` 冻结快照分叉检验中，持有 `o1=future:renewal_method` 省下前端判定算力使剩余可支付余额维持 `331`（`solve_fee=9, meta='hit'`），触发下游组织 `o2`（`en_reader 16B`）以 `form='now'`（`work_reserve=7`）诞生；切断 `o1` 边（`lesion_o1_edge_severed`）后需重算前端导致 `budget_meter` 超限（`affordable=340, solve_fee=9`），`o2` 退化为 `form='skip'`。此外紧预算实流中共捕获 **3 次自然紧预算踏脚石分叉**（种子 35 第 6 拍、种子 135 第 6 拍、种子 235 第 47 拍：`renewal` 得以支付 `['en_reader', 16, False, ...]`，而未凝结 `renewal_direct` 被压回静默 `['', 0, False, False]`）。

**4. 预注册未见 UTF-8 留出语料与三种世界体制适应（诚实边界保留）。** 在不碰训练/开发切片的预注册留出区段（`early_reader.bin[4096:9117]` `5,021 B` SHA-256 `0acaa2d603...`；`validation.bin[6146:15630]` `9,484 B` SHA-256 `9a4b35890c...`）及新种子 `(335, 435, 535)` 与三类世界变化上（[留出与三世界报告](../../../results/published/lifecore_renewal_heldout_20261214.json)，`25c2d0be6454`）：

| 测试场景 | `never` 完成 / 总费 / 总分 | `cover` 完成 / 总费 / 总分 / 增益 / 租 | `renewal` 完成 / 总费 / 总分 / 增益 / 租 | `renewal_direct` 完成 / 总费 / 总分 / 增益 / 租 |
|---|---|---|---|---|
| 留出·标准 | `107` / `30981` / `306.98` | `107` / `32852` / `300.48` / `+0.8125` / `723` | `107` / `32283` / `301.99` / `+0.0967` / **`83`** | `107` / `32503` / `301.13` / `+0.0967` / `83` |
| 留出·紧预算 | `96` / `27794` / `275.43` | `91` / `27995` / `255.24` / `+0.5952` / `572` | `90` / `28063` / `250.55` / `+0.1681` / **`87`**（`bstop=9`） | `87` / `27866` / `239.20` / `+0.0516` / `108`（`bstop=12`） |
| 世界·`dense_return` | `99` / `34461` / `261.39` | `99` / `36448` / `256.05` / `+2.4234` / `644` | `99` / `36072` / `256.97` / `+1.8754` / **`113`** | `99` / `36368` / `255.81` / `+1.8754` / `112` |
| 世界·`sparse_return` | `116` / `24322` / `368.99` | `116` / `26163` / `361.72` / `−0.0790` / `844` | `116` / **`25505`** / **`364.40`** / **`+0.0251`** / **`71`** | `116` / `25698` / `363.62` / `−0.0012` / `68` |
| 世界·`bursty_tight` | `96` / `27794` / `275.43` | `91` / `28070` / `255.07` / `+0.7216` / `533` | `91` / **`27873`** / `255.33` / `+0.2112` / **`84`**（`bstop=13`） | `92` / `27933` / `259.11` / `+0.2221` / `103`（`bstop=9`） |

（`bursty_tight` 中 `renewal_once` 完成 `94` / `28213` / `266.04` / `+0.2509` / `81`。）必须诚实保留的开放边界：（一）在维持 `price='1/256', reward=4, rent=1` 不变的前提下，**`never`（不建任何组织）在全部标准/紧预算与留出/世界切换对照的总分上仍居第一**（开发标准 `290.95 > 285.92`，开发紧预算 `268.46 > 230.53`，留出标准 `306.98 > 301.99`），说明当前有限视野在线计算与冷启动校准的边际费用仍高于字节预测微调回报；（二）开发与留出紧预算下，`renewal` 为先守住 `Step.pull` 基线主动触发 `budget_stop`（开发紧预算 `11` 次、完成 `85 < cover 91`；留出紧预算 `9` 次、完成 `90 < cover 91`），虽保住了正编辑增益（`+0.3639 / +0.1681`、留出紧 `5/0` 零负编辑）和最低残余钱包安全（`71 / 80 >= 63`），但在完成条数与分数上让步，故 `LC18 / LC19 / LC21 / LC22` 继续保持原验收层级而不提前升级。

| ID | 原状态→新状态 | 实际替换 | 原件/哈希 | 通过/失败 | 尚缺 | 重开反例 |
|---|---|---|---|---|---|---|
| LC04、05、06 | 共同计算已验→保持 | `solve_renewal_cut` + `scope_residual_value` + `folded_wait_value` 以单一 \(D_h(m)\) 与 `Step.pull` 基线先保取代三套寿命规则 | 报告 `bb56a5cf57e3`、Lean `geometric_wait_fold_exact` | V21.9 DP 20 项误差 `0`；紧预算保护触发 `bstop=11` | 多维/长期非稳态环境下自动自适应视野与先验 | `never` 总分仍最高；紧预算 `bstop` 牺牲 `85<91` 完成 |
| LC09、12、15 | 实际接入已验→保持 | 统一控制 `use_case` 出生/多读复用/即时释放与 `future:renewal_method`；按已结算 `_use_replay` 校准后继分布 | 报告 `bb56a5cf57e3`、`3107ad35194b` | 租降 `83.7%`，零边际降 `95.6%`，\(\Gamma_{12}\neq 0\)，`renewal_once` 正确撤销 | 在高回报/高复用语言处境下形成稳定正净收益 | 首用即废导致 `multi_read` 仅 2 条；第 3 种子微负 |
| LC16、18、19 | 实际接入/历史解法→保持 | 留出与三世界适应实测；`w0=476` + 3 次自然紧预算踏脚石；严格有界冷探索、零 Oracle 泄漏 | 报告 `25c2d0be6454`、`stepping_stone_lesion` | `sparse_return` `+0.0251 > cover -0.0790`；7/7 哈希全匹配 | 解决固定 `price=1/256` 下自催化相对 `never` 净负账 | `never` 全面领先 `score`；仅在特定紧步与 `sparse` 胜过 `cover` |
| LC21、22、24 | 待闭合→保持 | 预注册未见 UTF-8 双语留出切片（`5,021B/9,484B`）与 8 份 Lean（`LifecoreFutureUse` 18 定理）+ 123 项单测闭合 | 3 份 JSON、全 8 Lean `-DwarningAsError=true`、123 pytest | 123 项全过，零 `sorryAx`，历史 JSON 逐字节保留 | 脱离外部固定时钟进入自主语言生活与长期净回本 | 人工改价/配额凑正净值；抹除 `never` 负对照 |

### Stage A：已获支付保障的后续在付费精化中存活（2026-12-14）

依据 [RENEWAL_REVIEW_20261214.md](RENEWAL_REVIEW_20261214.md) 先行完成 Stage A（详情见 [CONTINUATION_STAGE_A_20261214.md](CONTINUATION_STAGE_A_20261214.md) 与报告 [lifecore_continuation_stage_a_20261214.json](../../../results/published/lifecore_continuation_stage_a_20261214.json) `39b1be76697b`）：
- **共同签约程序与真实门控（A1–A3）**：`_sign_program` 为 `_select_renewal` 与 `_select_future` 全部出口签发 `f['program']`；`reveal_future` 以 `prog['funded']` 与现时 `wallet >= leaf_need` 取代 `f['reason'] != 'budget'`；`_select_renewal` 改为仅保护 `p0_reserve`、`solve_renewal_cut` 在扣费下界 `wallet_post_bound = wallet_now - escrow` 下求解且强制评估 `prefix=0`，执行期取消删减挤压循环与 `cand_f` 重选，直接运行 `avail_exec` 公开分支。
- **不可逆燃费事前授权（A4）**：`IrreversibleBurnJournal` 新增 `status/escrow`（幂等迁库），`authorize_burn` 于 `emit_fn` 前登记托管负债、`reconcile_unsettled_burns` 在中断重开后按 `escrow` 保守结算并支持余额不足延后清偿（`test_stageA_a4_burn_preauth_partial_and_failed_org` 子进程 `os._exit(92)` + `wallet=P.SAFE+2` 验证）。
- **验证与诚实边界（A5）**：`never` / `cover` 开发紧预算 `6/6` 逐字段全同；18 条紧预算流全部守住 `6/6` 原义务（`late_refused_wallet=0`、`p1_rejected_after_fee=0`），开发紧 `renewal` `85/230.53 -> 92/258.46`（`budget_stop: 11 -> 3`），留出紧 `renewal` `90/250.55 -> 93/263.30`（`budget_stop: 9 -> 0`），开发常规 `renewal_direct` `102 -> 103`；同时保持 `never` 总分领先（`268.46` / `290.95`）与 Stage B/C 联合求解/证书留待下一阶段。[LifecoreFutureUse.lean](../../../lean/CGBAxioms/reviews/LifecoreFutureUse.lean) 增至 **22 条**零 `sorryAx`（全 8 份 `-DwarningAsError=true` 通过），全部 canonical 回归与 `test_v_gob_*.py` **130 项通过**。

### Stage B/C：联合公开后续、独立精确神谕与结构证书五轴零失真（2026-12-14）

完成 Stage B/C 联合公开后续求解与拓扑结构证书拆分（详情见 [CONTINUATION_STAGE_BC_20261214.md](CONTINUATION_STAGE_BC_20261214.md) 与报告 [lifecore_continuation_stage_bc_20261214.json](../../../results/published/lifecore_continuation_stage_bc_20261214.json) `1b2c1d9f88f7`）：
- **独立精确神谕与 V21.9 零误差对齐（B1/B4）**：新增独立精确 `Fraction` 两阶段神谕 [joint_public_oracle.py](../../../scripts/witness/lifecore_kernel/joint_public_oracle.py)，在 `H ∈ {1,2,3} × revoke ∈ {False,True}` 上与上游 V21.9 `contract.py` 及 `solve_renewal_cut(exact_joint=True)` 全部 `6/6` 精确差为 `0`（含 `H=3` `53373/8`、`91367/16`）。
- **联合行动与单一后继合并（B2/B3/B5）**：消除先贪心选 `p_br` 再算未来（B2 活体 `renewal` 选 `en_reader/later`、`never` 选 `zh_prose/skip`）与新生/幸存残值相加（B3 通过冗余/互补/资源竞争/跨作用域成本协同/替换冲突 5 类反例），显式区分四类剪枝并在预算耗尽时保 `best_plan >= P0`。
- **结构/价值证书解耦（C1–C3）**：拆分 `structure_digest` 与 `value_digest`，命中编译结构后按当前后验精确重算 Bellman 价值，三随机种子（`35/135/235`）五轴审计 `32` 次结构证书命中五轴失真全为 `0`（`0/0/0/0/0`）。

### Stage D/E/F：四层策略包含归因、三层踏脚石因果审计与七臂全量验证（2026-12-14）

完成 Stage D/E/F 收束审计与 63 条全量 7 臂配对复验（详情见 [CONTINUATION_STAGE_DEF_20261214.md](CONTINUATION_STAGE_DEF_20261214.md) 与报告 [lifecore_continuation_stage_def_20261214.json](../../../results/published/lifecore_continuation_stage_def_20261214.json) `8f3a4f9d2578`）：
- **Stage D 四层“玄关”拆解与五类使用事件**：Layer 1/2 在 10 组精确配置（`H=1..3` × `wallet ∈ {256, 500}` × `allow_formation ∈ {False,True}`）中通过第一阶段显式释放构造性证明 $\Pi_{\mathrm{once}}\subseteq\Pi_{\mathrm{repeat}}$（`10/10` `sim_diff=0`、`20` 次显式释放、`6/10` 组严格优势 `V*_repeat > V*_once`）；Layer 3 全部 27 条续存流 `1,296/1,296` 拍全保底线（`late_refused_wallet=0`、`p1_rejected_after_fee=0`、`late_after_exhausted=9`）；Layer 4 以精确代数分解与五类使用事件（`matched / participated_in_solve / read / changed_choice / improved_realized_outcome`）证明实盘 `renewal < renewal_once` 并非缺策略或求解/执行失配，而是多读幸存者进入联合评估带来的治理求解现金开销（`Δgov = +585 ~ +868`，折分 `-2.29 ~ -3.39` 并在紧预算触发次生余额底线停算）。
- **Stage E 纯调用权踏脚石与三层因果分离**：诚实复核历史 `w=476`（Stage A 修正 `p0_reserve=273` 后两臂均形成 `body:9`，产后切断 43 拍 Tier 2/3 为 `False`）；在 `w=490` 保持两臂同为 `reuse='renewal'` 仅切断 `future:renewal_method` 调用权，严格闭合 **Tier 1**（`intact` `meta='hit'` 生成 `body:16` vs `lesion` `meta='compile'` 回退 `skip`），随后 41 拍真实续跑如实记录 **Tier 2 / Tier 3 未闭合**（`completed=25 vs 25`、`cost=10,169 vs 10,169`）；既有紧预算 `renewal` vs `renewal_direct` 分叉（`seed=235, clock=47`）正式重归类为 `cross_birth_policy_trajectory_divergence`。
- **Stage F 七臂全量对照与形式闭合**：非续存 `never`/`cover` 在开发标准与开发紧预算 `12/12` 与 `44c14f59` 逐字段全同；开发紧预算 `renewal` `85/230.53 -> 88/242.68`（`bstop: 11 -> 4`）、`renewal_once` `88/242.92 -> 92/258.14`；留出紧预算 `renewal` `90/250.55 -> 91/254.60`（`bstop: 9 -> 0`）、`renewal_once` `91/255.09 -> 92/259.05`；诚实保留 `never` 领先（`268.46 / 275.43 / 290.95`）与标准档全行动联合评估总费增加（`32,536 -> 33,501`，租金 `128 -> 113`）。全部 8 份 Lean（[LifecoreFutureUse.lean](../../../lean/CGBAxioms/reviews/LifecoreFutureUse.lean) **33 条**零 `sorryAx`）`-DwarningAsError=true` 与 **138 项**全量回归通过，`10/10` 内部哈希与 `11/11` 既有历史发布 JSON 零改动。

### Stage 1–3 历史合流与收口（2026-12-14 · 基线 `58c33a7c`）

在唯一 [UnifiedLifecoreBody](../../../scripts/witness/lifecore_kernel/unified_body.py) 上完成三阶段历史原型合流与重复求值收口（详情见 [HISTORICAL_CONFLUENCE_20261214.md](HISTORICAL_CONFLUENCE_20261214.md) 与 [lifecore_historical_confluence_20261214.json](../../../results/published/lifecore_historical_confluence_20261214.json) `28cf92c7cb8f6bbd`，不改冻结 `price='1/256', reward=4, rent=1` 与既有 31 份 JSON，严格按 L1–L5 诚实分级）：
- **Stage 1 与统一格点收口（`8a744b2` + 收口）**：将 [future_use.py](../../../scripts/witness/lifecore_kernel/future_use.py) `_post_reveal_step`、`_compile_scope_structure`、`_build_exact_lattice_options` 与 `_eval_scope_lattice(exact/interval)` 统一为单一求值主干；补齐 `method_ub_d0`、`w_min_d1`/`w_min(k)` 与预边界 `upper_bound_known=False`，180 冻结切口分层全过（`127` exact、`10/10` 独立无停算稠密 DP 核验 `certified_economic`、`41` budget funded、`2` pre-frontier）；`solve_two_scope_exact_oracle` 与 `audit_v219_dp_oracle` `20/20` 精确差为 `0`（次可加 `-126` / 超可加 `+2`），GOB-12 `38/38` `real_path_equivalence_witness` 全等（`13,419 == 13,419`）。
- **Stage 2（`96e0859` + 全额计量修复）**：GOB-8 在途 `ticket/slot` 依赖驻留保护与 `P0 + floor` 优先、五类职责不相交成本/工作账本，及复用同一 `_eval_scope_lattice(..., mode='interval')` 并预留 `>=24` 活跃工时的 V21.32 `[p_min, p_max]` 休眠续存租约（27 流全额计费实测命中 `2` 次、真实唤醒 `105` 次含 `cross_scope_coupling=6`、`0` 误跳，推翻定额 `thinking_tax`）。
- **Stage 3（付费行动商分片、隔离审计与 27 流重算）**：事前生成 Regime A 半空间（`renewal_once`）与 Regime B 单调箱界（`renewal`，验证 `monotonicity_premises_verified`），运行时支付 `verify_partition_guard`（预算耗尽安全回退）并隔离内存 `_shadow_audit_inputs` 与 `formal_cpu_s`/`shadow_audit_cpu_s` 计时；`19+7` 26 次零偷窥核验实现 `same_terms=true` `12` 命中 / `5` 未命中 -> `3` 真实再认证成功 / `2` 安全回退（5 轴影子 `15/17` 与 `post_class_eq 17/17`）、`same_terms=false` `0` 误命中 / `6/6` 再认证（全轴 `6/6`）。27 流均保 `6/6` 义务（`never 9/9` 与 `58c33a7c` 全同）；9 流合计 `renewal 790.5633`（较 `58c33a7c` `+1.08173`，主来自留出紧 `+1.1993`），并诚实保留 `never`（`834.8398`）总分居首与 `w=490` Tier 3 未闭合；全 8 份 Lean（`LifecoreFutureUse` **51 条**零 `sorryAx`，含收口新增 3 条）与 **154 项**完整 pytest 全过（`154 passed in 667.05s`）。

## 复验入口

在仓库根执行。固定 Git 对象缺失时先取回对应研究分支。脚本只读归档并在临时目录执行，输出要求新文件。需要 Python、NumPy、PyTorch、`sympy` 和原实验用的本地 V 线归档。

```powershell
git fetch --no-tags ib-repo research/lifecore-assembly-ledger-20261213
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
python -B -X utf8 -m scripts.witness.lifecore_kernel.v2135_confluence_audit scratch/v2135-recheck.json
python -B -X utf8 -m scripts.witness.lifecore_kernel.v2135_full_rerun scratch/v2135-full-rerun.json
python -B -X utf8 -m scripts.witness.lifecore_kernel.assembly_audit scratch/assembly-recheck.json
python -B -X utf8 -m scripts.witness.lifecore_kernel.joint_study scratch/joint-recheck.json
python -B -X utf8 -m scripts.witness.lifecore_kernel.paid_study scratch/paid-recheck.json
python -B -X utf8 -m scripts.witness.lifecore_kernel.online_partition scratch/online-partition-recheck.json
python -B -X utf8 -m scripts.witness.lifecore_kernel.paid_condition_study scratch/paid-condition-recheck.json
python -B -X utf8 -m scripts.witness.lifecore_kernel.closed_loop_study scratch/closed-loop-recheck.json
python -B -X utf8 -m scripts.witness.lifecore_kernel.wallet_partition_study scratch/wallet-partition-recheck.json
python -B -X utf8 -m scripts.witness.lifecore_kernel.strict_budget_partition scratch/strict-budget-recheck.json
python -B -X utf8 -m scripts.witness.lifecore_kernel.generative_closure_study scratch/generative-closure-recheck.json
python -B -X utf8 -m scripts.witness.lifecore_kernel.phase5_confluence_study scratch/phase5-recheck.json
python -B -X utf8 -m scripts.witness.lifecore_kernel.phase6_cumulative_study scratch/phase6-recheck.json
python -B -X utf8 -m scripts.witness.lifecore_kernel.future_use_study scratch/future-recheck.json
python -B -X utf8 -m scripts.witness.lifecore_kernel.future_use_study scratch/future-tight.json --wallet 430 --grant 190 --controls
python -B -X utf8 -m scripts.witness.lifecore_kernel.future_use_study scratch/leases.json --leases
python -B -X utf8 -m scripts.witness.lifecore_kernel.future_use_study scratch/leases-tight.json --leases --wallet 430 --grant 190
python -B -X utf8 -m scripts.witness.lifecore_kernel.future_use_study scratch/formation.json --formation
python -B -X utf8 -m scripts.witness.lifecore_kernel.future_use_study scratch/formation-tight.json --formation --wallet 430 --grant 190
python -B -X utf8 -m scripts.witness.lifecore_kernel.future_use_study scratch/coverage.json --coverage
python -B -X utf8 -m scripts.witness.lifecore_kernel.future_use_study scratch/coverage-tight.json --coverage --wallet 430 --grant 190
python -B -X utf8 -m scripts.witness.lifecore_kernel.future_use_study scratch/renewal.json --renewal
python -B -X utf8 -m scripts.witness.lifecore_kernel.future_use_study scratch/renewal-tight.json --renewal --wallet 430 --grant 190
python -B -X utf8 -m scripts.witness.lifecore_kernel.future_use_study scratch/renewal-heldout.json --renewal-heldout
python -B -X utf8 -m scripts.witness.lifecore_kernel.future_use_study scratch/continuation-stage-a.json --continuation-stage-a
python -B -X utf8 -m scripts.witness.lifecore_kernel.future_use_study scratch/continuation-stage-bc.json --continuation-stage-bc
python -B -X utf8 -m scripts.witness.lifecore_kernel.future_use_study scratch/continuation-stage-def.json --continuation-stage-def
python -B -X utf8 -m scripts.witness.lifecore_kernel.confluence_study scratch/historical-confluence.json
$tests = (Get-ChildItem tests -Filter 'test_v_gob_*.py' -File).FullName
python -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_lifecore_unified_reduction.py tests/test_lifecore_paid_program.py tests/test_lifecore_online_condition.py tests/test_lifecore_material_closure.py tests/test_lifecore_planned_closure.py tests/test_lifecore_phase5_runtime.py tests/test_lifecore_phase6_cumulative.py tests/test_lifecore_future_use.py $tests
Set-Location -LiteralPath lean/CGBAxioms
lake env lean -DwarningAsError=true reviews/LifecoreUnifiedReduction.lean
lake env lean -DwarningAsError=true reviews/LifecorePaidProgram.lean
lake env lean -DwarningAsError=true reviews/LifecoreOnlineCondition.lean
lake env lean -DwarningAsError=true reviews/LifecoreMaterialClosure.lean
lake env lean -DwarningAsError=true reviews/LifecorePlannedClosure.lean
lake env lean -DwarningAsError=true reviews/LifecoreRuntimePremise.lean
lake env lean -DwarningAsError=true reviews/LifecoreCumulativeContract.lean
lake env lean -DwarningAsError=true reviews/LifecoreFutureUse.lean
```
