# V 与 GOB 的共同生成关系及交叉核验

2026-12-12　[研究继承账本](../../lean/纯粹数学模型/研究继承与合流账本.md) · [共同生成 Compact 理论](../../lean/纯粹数学模型/梦漓与世界的共同生成.md) · [原始归档](../../lean/纯粹数学模型/README.md) · [可复核记录](../../results/published/v_gob_unification_20261212.json) · [复跑入口](../../scripts/witness/v_gob/audit.py)

**研究问题是两条线什么时候能替换彼此的计算。** V21.9 已经把未来编辑、真实义务和再生资格纳入保护范围。GOB-11 已经处理分支共用历史和依据旧版本结算，GOB-12、13 也已区分临时共算与永久合并。这次把已有解法放在同一个输入和同一条路径上核验。下文把历史结论、本机交叉复验和条件推论分开记录。

## 1　把两条线压到同一张图

取一个真实可及的历史入口。世界、身体、资源和未完成义务共同生成后继。给定一项合法作用，沿它的每个可见标记继续。允许的身体编辑也能成为后继。设 \(q_i\) 表示在第 \(i\) 个位置想保留的区别。

~~~text
细致实现   xᵢ    ─────  Fᵢ  ────→  xᵢ₊₁
           │ qᵢ                      │ qᵢ₊₁
           ↓                         ↓
另一实现   sᵢ    ─────  Gᵢ  ────→  sᵢ₊₁
~~~

要求 \(q_{i+1} F_i=G_i q_i\)。对于函数，等价于 \(q_i(x)=q_i(y)\) 时 \(q_{i+1}F_i(x)=q_{i+1}F_i(y)\)，因此可在像上定义 \(G_i\)。对部分作用还须保留定义域、失败和对应的即时读数。用这一关系比较演化，源空间和目标空间可以随位置改变。

- [V16.1](../../lean/纯粹数学模型/解压/V16.1/MengLi-V16.1-verified/research/v161_future/README.zh.md) 的 FutureEq、factor_iff 和 pending_credit_no_factor 已经给出确定性判据。[V18.2](../../lean/纯粹数学模型/解压/V18.2/MengLi-V18.2-verified/research/v182_organization/README.zh.md) 的 36 个程序从 7 个当前函数类细分为 18 个稳定编辑类，恒等函数又分 4 类。此处引用原档案。
- [V21.4](../../lean/纯粹数学模型/解压/V21.4/MengLi-V21.4-joint-measure-delta/research/v214_joint/measure.py) 对隐藏质量检验每个标记和后继类的联合输运。[V21.9](../../lean/纯粹数学模型/解压/V21.9/MengLi-V21.9-theory-closure-delta/research/v219_closure/FINAL_CONTRACT.zh.md) 在**公开可递推**的信息图上额外保留合法菜单、费用、保护谓词和恢复语义。隐藏候选编号不能交给策略作决策输入。
- [GOB-5](../../lean/纯粹数学模型/解压/GOB-5/MengLi-GOB-5-joint-organization-transport/GOB-5/README.zh.md) 的结构运输改变候选坐标。[GOB-11](../../lean/纯粹数学模型/解压/GOB-11/MengLi-GOB-11-responsible-fork-confluence/GOB-11/README.zh.md) 对两种已有认识的读取可以是次随机矩形矩阵，按正质量归一化。读取没有产生新证据。它与外部标记共享矩阵复合的算法，各自有不同的合法来源。

用行向量表示质量，\(T_i\) 是细致一步，\(\bar T_i\) 是另一个实现，\(Q_i\) 是表示变换。对要求保持联合质量的作用，

\[
T_iQ_{i+1}=Q_i\bar T_i
\ \Longrightarrow\
bT_iQ_{i+1}v=bQ_i\bar T_i v.
\]

左侧可沿 GOB 的共同历史推进，右侧可沿其共同后缀回拉。固定当前查询，只要求相应的配对一致，允许不同查询按不同的有序核分组。把结果长期当作状态，则必须对未来每次合法延续、迟到回执的所有仍可能标记、结构变换及受保护读出成立。只对未知标记的平均核满足等式，不足以在实收后补算。

**在同一步，取商的对象可以不同。** GOB-12 可以临时把两项质量相加、算一次同一表达式。GOB-11 同时保留它们在原分支与提议分支里的责任。V18.2 共享两处相同计算时也保留两个可编辑的位置。共同计算、逻辑编辑位置、真实证据身份各有自己的等价关系。

## 2　同一个未来后缀可以计算价值、检查变化、检验再生

沿一条在两边都合法的有类型路径，记 \(x_{i+1}=F_i(x_i)\)，终端读数为 \(h\)。令 \(h_i=h\circ G_{n-1}\cdots G_i\)，\(h_n=h\)。把每处的两个结果分别送过同一个后缀，再相减，

\[
 h(q_n x_n)-h_0(q_0x_0)
 =\sum_{i=0}^{n-1}
 \left[h_{i+1}(q_{i+1}F_i x_i)-h_{i+1}(G_iq_i x_i)\right].
\]

这是逐项消去的恒等式。**在终点相减**允许非线性更新、跨类型变化和非线性读出。两项都要有定义。遇到某个实现单方面丢失合法作用，先判明菜单分离，不能只比较剩余两边都能走的路径。一个终值碰巧相同允许局部误差抵消，逐段合同要求对整个受保护的未来族检验。

直接复用 [V2 的 TypedEditPath 与 pullback_loss_exact](../../lean/CGBAxioms/CGBAxioms/GenerativeCausalDomain/V2_ChangeRecursionBridge.lean)。本次把路径合成与终点差写成 [EditableObservation.lean](../../lean/CGBAxioms/reviews/EditableObservation.lean) 的 square_comp、PairedPath.read_difference 和 read_preserved_iff。证明只针对已给定的合法路径与比较映射。Python 执行和 Lean 的对应由下面的复验支持。

对未归一线性质量，局部项化为

\[
 b_i (T_i Q_{i+1}-Q_i\bar T_i)\,v_{i+1}.
\]

其中 \(b_i\) 由实际前缀决定，\(v_{i+1}\) 由后缀决定。三种已有算法从这里接上。

1. **估价。** [GOB-13](../../lean/纯粹数学模型/合卷/GOB-13-dual-effect-confluence/effects.py) 对每个公开策略树求 \(v_P=-c(a)\mathbf 1+\sum_m L_{a,m}v_{P_m}\)。先在联合认识上求值，再在公开程序间选择。若编辑改变菜单，程序本身也要重新核对资格。
2. **修订。** 当 \(Q=I\) 时，[GOB 原有 delta_word](../../lean/纯粹数学模型/合卷/GOB-13-dual-effect-confluence/inherited/algebra.py) 的 \(\Delta x\,y+x\Delta y+\Delta x\Delta y=\Delta x\,y+(x+\Delta x)\Delta y\)，恰是用更新后的前缀和原先的后缀分解有限变化。固定可微路径的切向版本接 [V20.1–3](../../lean/纯粹数学模型/解压/V20.1/MengLi-V20.1-versioned-credit-delta/research/v201_credit/COMMON_INVARIANTS.zh.md)。有限改动的交叉项和随路径改变的资格不能靠一阶近似自动恢复。
3. **再生。** 对目标域 \(Z\) 令终端读出是离开 \(Z\) 的指示函数。合法作用后继支持非空时，\(\sum_m L_{a,m}\mathbf1_{Z^c}=0\) 在给定行成立，等价于所有可能后继仍在 \(Z\)。对可及信息图求存在这样一项共同合法作用的状态，即 [V21.5](../../lean/纯粹数学模型/解压/V21.5/MengLi-V21.5-constrained-value-delta-1/research/v215_value/README.zh.md) 的可控前驱。图只有支持时，直接用布尔乘法和析取。用这一前驱反复做吸引与最大不动点，就得到最坏支持下的反复恢复域。收益大小和是否有坏后继的判断需要不同读出，近似价值接近不会自动保留硬保证。

因此，V 的变化回拉和 GOB 的价值回拉有相同的合成方向。前者在变化上读损失差，后者在世界状态或联合认识上读后继用途。二者在注明输入、变化幅度与合法路径后可以共算。后用对照里的局部变化只能解释固定比较口径，不能当成改走另一条行动轨迹的真实收益。

## 3　同一个问题交给两条线的原算法

### 联合预测、程序值和公开选择

[交叉核验代码](../../scripts/witness/v_gob/effect_crosswalk.py) 读取 GOB-13 原有三组核、12 个联合入口和 2,424 棵同菜单的条件程序。每棵最多两次探测，最后执行一次目标作用。每组按以下路径独立计算。

- V21.4 的 marked_quotient 与 push 检查 384 个联合位置按相同生成词对和微状态归入 368 个位置。三组共 4,608 个基向量与标记的输运等式逐项成立。用 branches 在联合质量上生成公开分支。
- V21.9 的 refine、quotient 和 dp 在每个入口的公开图求解。每张图从 4 个初始标签细化到 22 个节点，全部可区分。原图、商图和逐树枚举的最优值在有理数下相等。
- GOB-13 原 tree_value 用有序不可变节点分组和反向后缀求值。与 V 逐树结果的最大差为 \(5.56\times10^{-15}\) 以内，12 次择优都落在 V 的精确最优集中。原始输入为双精度数，V 的有理化用每行最大单元吸收行和舍入差，最大调整 \(1.09\times10^{-15}\) 以内。两种数制间报告数值对照。

**这组数据同时允许合并隐藏候选、共享后缀计算，又要求保全所有公开决策节点。** 一个层面的压缩率不能代替另一个层面的结论。

### 分支选择和回执

[编辑核验](../../scripts/witness/v_gob/effect_edit_audit.py) 按 GOB-13 二次准入档案里 48 条动态轨迹的原提议和采纳记录，直接调用原 expand、共享分岔和两种 select，获取 768 份矩形矩阵。用 V21.9 的 signature 与 canon 复用按后继分组求和的部分，与直接矩阵拉回比较。85,696 行、1,920 次分区比较一致。条件读取只调用分组运算，不作为公开随机行动送进 validate。

| 归档模式 | 选择次数 | 假设永久按同词对合并，会丢失被选分支读取的次数 | 原算法采纳数 |
|---|---:|---:|---:|
| shadow_word | 96 | 32 | 6 |
| shadow_both | 96 | 33 | 5 |

这 65 次指假设删去原分支区别后，读取矩阵无法由纯词对分组唯一确定。它们均为**原设计保留分支的理由**。例如 valid、102011、第 128 拍，局部槽 0 与 6 的前向词对相同，选父分支时的目标质量系数分别为 1 和 0。该比较针对各状态行的联合读取合同，未断言 65 次实际错选，也未断言在可达后验上没有更小的其他编码。按已发生的分支路径回拉未来所需区别属于离线核验。

[连续轨迹核验](../../scripts/witness/v_gob/effect_stream_audit.py) 另取 24 条固定闭包轨迹，直接在 46 个词对类上推进。9,889 次事前预测最大差 \(1.12\times10^{-15}\) 以内，3,072 次公开选择相同，148,960 个候选值落在原档案给出的界内，28 笔跨结构出生的回执按原位置补入。两组复验分工不同，动态组检查结构作用，固定组检查整条流。GOB-11 的原始分支结算对照见其归档。

### 同一后继的支持读出和自催化

[支持读出核验](../../scripts/witness/v_gob/recurrence.py) 使用 V21.27 的原菜单、工具和费用生成八张图。沿后继反向读出坏状态是否可达，与原 V21.5 返回的每个恢复状态及下降层级逐项比较。14,976 个图内状态、8,753 个恢复层级一致。保留原图最坏支持语义，无须指定隐含的均匀概率。

在原版目标和费用下，补给 6、丢失后间隔 3，保留已有组织对下一次编译的减费作用，反复恢复的边界状态有 683 个，切断后有 667 个。空组织、余额 4 的入口两边都在域外。补给 5 时两边均为 0，补给 8 时两边均为 768。每轮都可被清除时，补给 8 仍有 192 个安全边界状态，反复恢复为 0。数字来自 [V21.27](../../lean/纯粹数学模型/解压/V21.27/MengLi-V21.27-common-economy-assembly-VIII-delta/research/v2127_common_economy/README.zh.md)，本次复验使用相同图。

由此接上 [V19.7](../../lean/纯粹数学模型/解压/V19.7/MengLi-V19.7-autocatalysis-delta/research/v197_autocatalysis/README.zh.md) 的切断干预与 [GOB-8](../../lean/纯粹数学模型/合卷/GOB-8-paid-organization/GOB-8/README.zh.md) 的有偿复用。设一项组织使相同语义的后继更便宜。若完整计费后恰能在截止前多执行一次合法作用，它便可能改变恢复域。若收益只够抵消维护费，或在下次使用前世界已改变，语义等价照样成立，持存优势会消失。[GOB-13](../../lean/纯粹数学模型/合卷/GOB-13-dual-effect-confluence/README.zh.md) 的运算代理降低而 CPU 时间近乎持平正好保留了这个区分。

## 4　附加核验，只回答各自的条件问题

**可达行与未来列。** [V18.7](../../lean/纯粹数学模型/解压/V18.7/MengLi-V18.7-verified/research/v187_predictive/README.zh.md) 已经有可达行空间与可观测列空间的配对，[V21.20](../../lean/纯粹数学模型/解压/V21.20/MengLi-V21.20-unified-assembly-I-delta/research/v2120_assembly/README.zh.md) 已经有模素数秩下界。这次仅代入 GOB 核。固定两端口 C、D 下，0–5 步全部标记词要求的线性秩含质量列为 1、3、11、43、171、368。取可达历史时，从均匀入口只做 C，固定过去长度 0–6。保持三步 C 预测与在按六个闭包等权扩张后保持三步 C、D 预测，两者的秩差依次为 0、0、0、0、8、24、35。按相同长度所有可能公开词计算，非档案策略的单条路径。证书把原子核的双精度值当有理数逐行归一，在素数 1000003 下构造非零子式，下界达到列数、行数及相同词对给出的上界。与原浮点编译所得的预测维度一致。这是指定公开端口字母表的精确线性问题，秩不能直接给出存储成本或非线性下界。[预测状态表示](https://pages.ucsd.edu/~rbelew/courses/readings/littmanSuttonSingh-nips01.pdf) 和[按价值压缩](https://papers.neurips.cc/paper/2192-value-directed-compression-of-pomdps.pdf) 可作外部参照。

**条件读取和预测时点。** 对方向开放的入口域、线性编码 \(q\)、正分母 \(d\) 和非常数条件读数 \(n/d\)，精确可读当且仅当 \(\ker q\subseteq\ker n\cap\ker d\)。证明沿被编码抹掉的方向交叉相乘，再取两处不同读数。若只要求已验证标记到达后的常数读数，可释放其分母。若先要预测该标记，则仍要保留它的质量。见 [Lean 条件命题](../../lean/CGBAxioms/reviews/ConditionalEffectMemory.lean)。[V21.2 原核](../../lean/纯粹数学模型/解压/V21.2/MengLi-V21.2-active-recovery-delta/research/v212_recovery/README.zh.md) 的六种世界、四档预算、两种阅读时点共 48 个最优见证。在 branch 中，两步主动查询后，当前标签可完全由真实标记确定。同一叶子在两份先验下发生概率为 1/4 与 3/8。恢复后的读出不能倒作事前预测。零维仅指无需保存随入口先验变化的附加标量。

**学习读出。** 在加权平均更新下，当前判断同为 \(c\)，一次共同反证 \(y\ne c\) 使读数变为 \((rc+wy)/(r+w)\)。已知 \(w>0\) 时，新旧读数足以反推旧权重 \(r\)。这给 V16.1 的未来等价一个具体实例。用 V21.29 的只读端口回放本机 59 封旧回复，按前两词计数。出现 991 次从唯一续接到不同续接，其中 44 次原续接重复过。动作 action:1214 之前，you want 后的 to 出现 4 次。遇到 for 后，to 的经验比例是 4/5，若仅存一次旧命中则得到 1/2。该核验只测计数修订。

**守恒允许另一种存法。** 一条连续有向路径的边次数满足 \(Df=\delta_{\rm end}-\delta_{\rm start}\)。已知图、端点和生成树外的计数就能还原树内计数。借鉴[马尔可夫流的回路表示](https://ricerca.univaq.it/retrieve/e2188bfa-6ba8-f28d-e053-d805fe0ac2bb/spa.pdf)，[Lean 路径分解](../../lean/CGBAxioms/reviews/WalkCurrent.lean) 对可加统计给出重建及追加后不变性。上述回放中 8,735 次转移、7,987 种边、5,737 个顶点，树外有 2,251 个计数位置。仅非默认次数的差分编码从 904 到 270 字节，未计图、索引与计算。计数对次序不敏感，非交换的回执与编辑继续沿 [V18.22](../../lean/纯粹数学模型/解压/V18.22/MengLi-V18.22-ordered-kernel-delta/research/v1822_ordered_kernel/README.zh.md) 和 GOB-11 的有序语义执行。此例不支持语言能力或长程因果能力判断。

## 5　复核与剩余的统一问题

运行目录为仓库根，使用 Python 3.10 以上及 NumPy。每个历史目录只读，V21.27 所需脚本按旧版的相对布局临时组合。复验须启用断言。历史回复附加项依赖本地 outbox，SHA-256 见 JSON，移除该参数可独立核验两条数学线。

~~~text
python -B -X utf8 -m scripts.witness.v_gob.audit --outbox F:/mengli-longrun-16025-20261207/event_outbox.jsonl --output results/published/v_gob_unification_20261212.json
python -B -X utf8 -m pytest -q tests/test_v_gob_unification.py
~~~

在 lean/CGBAxioms 下用 lake env lean 分别编译 reviews/EditableObservation.lean、reviews/ConditionalEffectMemory.lean 和 reviews/WalkCurrent.lean。首份依赖仓库已编译的 V2_ChangeRecursionBridge。

**代价参与生成已有多次验证。** [V21.7](../../lean/纯粹数学模型/解压/V21.7/MengLi-V21.7-paid-refinement-delta/research/v217_live/README.zh.md) 已经把规划托管和反复写入机会接起来。[V21.28](../../lean/纯粹数学模型/解压/V21.28/MengLi-V21.28-live-economy-assembly-IX-delta/research/v2128_live_economy/live.py) 已经在选择前保护结算预算。本轮按[继承约定重新核对](../../lean/纯粹数学模型/研究继承与合流账本.md)，将问题收窄到**GOB 的具体计算节省能否在改变下一项资格前保留下来**。 语义相同的两种执行若耗时、花费、在途占用不同，下一步的合法菜单就可能不同。可以在纯任务读出上判等，在包含资源的完整过程上把它们当作两个可选择的作用。可以沿用 V21.28 的准入顺序，将 GOB 的实际工作计数按声明价格入账，核对下一次可行动的时点，再沿用 V21.27 调用 V21.5 的办法检查恢复路径。这项跨线结论要由同一闭环支持，上面的三组核验已经分别给出可复用的求解入口。
