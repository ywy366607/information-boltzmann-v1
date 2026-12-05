# 梦漓代码库的职责与精简建议

2026-12-02 · 基于当前工作区（含未提交修改）；最近提交 `f3abae1`。本文是静态代码审阅。优先级按一次行为变更需要同步修改多少生产入口、遗漏后会改变什么来排。

**我的判断是先统一身体如何装配、一个行动如何跨拍延续、一次学习何时完成。** 这三处决定新规律怎样进入身体、怎样用来求证、后来收到的证据又修订了哪一次选择。把这三条路径收好，后续研究才有条件只改它要研究的方程。

## 阅读范围

按 `rg --files` 在当前工作区可见的源码建清单，读取并解析了 `scripts/`、`information_boltzmann/`、`fine_grain/`、`tests/` 下的 **2,546 份 Python 文件**（分别为 1,653、212、55、626）。用函数体语法树识别重复候选，再沿正式启动、恢复、行动、结算、读出和观察路径精读。Lean、JS/TS、配置与文档按目录、构建入口和消费者抽读。第三方源码、环境、模型、原始数据、运行结果和构建缓存排除在源码统计外。下文的“共用”是源码事实，“迁移”是建议；文件数不代表可删除数量。

| 范围 | 本轮关注点 | 整理方向 |
|---|---|---|
| 正式生命循环与 `scripts/ib_local/` | 正式入口实际导入哪些实验脚本，配置和跨拍状态在哪里重建 | 优先收口运行职责，保留旧入口的可调用性 |
| `information_boltzmann/` 与 `fine_grain/` | 共享物理算子、视觉原型、相同读出函数、包发现范围 | 按继承的 API 和实现等价性决定归属 |
| Lean、文档与配置 | 309 份可见 Lean 源文件；已有生产索引、探索证明和历史推导 | 保留证明与实现的独立性，统一当前路线的导航 |
| 工具、观察端、独立展示 | DSH 服务、家庭界面、指标界面、`ts_connectome/` 及展示资产 | 统一事件语义和构建依赖定位，各界面保留自己的用途 |
| 复现实验与测试 | 重复评估函数；`scripts/` 内另有 33 个 `test_*.py`，默认 pytest 配置指向 `tests/` | 当前维护的接口测试应能被默认发现；历史实验保留固定口径与入口 |

## 一、第一批一起做：训练入口、装配顺序、规则版本

**1. 解除正式运行对实验入口的反向依赖。** 正式生命循环从 `run_alif_executive_battle.py` 导入评估函数、语料规格、文件散列、JSON 写入和指向 E 盘的暂存路径。身体构造函数又从名为训练和实验入口的模块导入 `TableGDN`、`WaterReplyEngine`。这解释了为什么整理一份看似已经结束的实验，会牵动正在使用的身体。[生命循环入口](../../scripts/run_unified_mengli_life.py) · [对照入口](../../scripts/run_alif_executive_battle.py) · [身体构造](../../scripts/ib_local/native_navigation_body.py)

先把两边都用的固定评估协议和文件工具从对照入口移出；让暂存目录由运行方提供。模型与引擎的正本由身体模块导出，老实验模块保留原导入名。逐个迁走已确认的依赖，无需搬空整个目录。**完成标志**是修改旧实验的默认磁盘或报告格式，不会改变正式生命循环的配置；正式入口也能独立导入。

**2. 身体只装配一次，恢复与研究覆盖有明确先后。** `load_strict_engine` 先构造 CLI 参数、走 `prepare_continuation`，再配置认识估值、摊还决策、节律、回放和优化器。续训入口内部也按存档配置安装其中多项。同一项最后采用什么值，要同时读两个函数。有些二次设置承担严格基线的特定覆盖，简单删掉会改变实验。[严格加载](../../scripts/ib_local/life_runtime.py) · [续训装配](../../scripts/ib_local/run_mother_continuation.py)

抽出一个普通 Python 装配入口，直接接收存档配置、运行资源和显式覆盖。CLI 负责把参数转给它；严格基线负责提供自己的覆盖。清楚区分“恢复已学状态”“为缺失的旧字段提供默认值”“用户显式要求改变策略”“预热临时缓存”。同一配置先解析后生效，每项机制在应有的位置安装一次。与第 1 项同批交付，避免把现有装配顺序原样搬进一个新外壳。

**3. 把历史版本解释移到规则生效的地方。** `shared_revision_learning_schema` 出现在 `scripts/ib_local/` 直属的 **15 个非测试 Python 文件**。已有 `configure_revision_learning` 描述各版本增加什么，但慢读出、选择继承、写入和运行循环仍各自解释数字。例如同一族的证据何时可以共享，以及一个反例应重开哪个局部，关系密切，分散的版本比较增加了改漏的机会。[版本配置](../../scripts/ib_local/finite_use_value.py) · [慢读出](../../scripts/ib_local/slow_response_read.py) · [选择继承](../../scripts/ib_local/selective_inheritance.py) · [跨拍恢复](../../scripts/ib_local/navigation_checkpoint.py)

把持久化版本一次解析成有实际行为差异的规则，如证据作用域、读出覆盖规则和写入规则；多个版本行为相同就指向同一实现。**当前新决策采用恢复后的规则，已发出但尚未结算的决策沿用发出时的版本。** 这是现有恢复代码已经指出的要求。若仅把 22 个版本号翻成 22 个全身布尔开关，维护成本会原样留下。

## 二、第二批一起做：跨拍行动的归属与权重写入

**4. 让一个尚未结算的行动拥有自己的跨拍状态。** 现在 `event_world_runtime` 负责维护 `_event_pending_expression`、`_event_deferred_expressions`、上一批已读事件和阶段；其余选择上下文、引用键、实际投递回执和冻结的用途估值又临时挂到 engine 上。导航存档另列 `CARRY`；快照、运行时清空和延迟恢复各自要知道哪些字段属于这次行动。这是“加一个字段，到处适配”最具体的来源之一。[表达、收取与结算](../../scripts/ib_local/event_world_runtime.py) · [快照携带字段](../../scripts/ib_local/navigation_checkpoint.py)

以现有 `action_id` 为身份，把发出时已经确定且后续结算确需的内容收进同一份待结算记录，继续使用现有记录队列。短暂的计算张量留在单次调用中；世界的实际投递和读取继续由事件账本持有。恢复时由这个记录的持有者读写自己的字段，旧键在读档处迁移。**完成标志**是一次表达跨越存档再收到回复时，后来收益仍回到原行动；没有回应、回应尚未到达、已经结算三种情况保持可区分。无需再增加追踪服务。[事件账本](../../scripts/ib_local/event_world_ledger.py)

**5. 收敛一次真实学习步的提交顺序。** `outcome_write_step` 已经把写入诊断与编码器投影组合起来；其他路径仍直接调用优化器、单独使用投影上下文，另一个运行入口还通过替换 `optimizer.step` 计数。诊断关心真实执行的位移，投影会改变最终位移，顺序本身就是算法语义。[学习循环](../../scripts/ib_local/world_learning_cycle.py) · [平静学习](../../scripts/ib_local/alif_executive.py) · [更新计数](../../scripts/ib_local/autonomous_runtime.py) · [写入诊断](../../scripts/ib_local/three_tier_gate.py) · [编码器投影](../../scripts/ib_local/encoder_subspace_metric.py)

从已有的 `outcome_write_step` 收口，列明哪些步由哪一个优化器拥有、哪些参数组参与、何时做保护与记录。主干步和独立巩固微步都能给出各自的实际更新；晚到的行动信用沿第 4 项回到对应选择。优先消掉生产路径中为观察同一步而临时替换方法的需求。**保留** CPD 和 BudgetedAdamW 各自的数值更新、Fused 与参考实现、Gram 投影和记忆锚点。它们处理的数学问题确实不同。

**6. 逐段缩短 `super().step()` 的历史控制链。** `FilmEngine`、`WoodCalibratedEngine`、`TypedWoodEngine` 等把本层工作放在父类一步之前或之后。单看文件名和继承关系，不能断言每个历史类都会在同一次训练中执行。先以现役身体工厂实际选中的类为起点，只把参与当前执行、且具有明确输入输出的阶段移入现有学习循环。旧类名保留给存档与独立实验。先落实第 4、5 项，再做此项，才能说明移动一段代码前后使用的是同一拍证据、同一次更新。[身体工厂](../../scripts/ib_local/native_navigation_body.py) · [草稿阶段实例](../../scripts/ib_local/language_navigation_kanli_v4i.py) · [预测阶段实例](../../scripts/ib_local/language_navigation_kanli_v4m.py)

## 三、可以独立完成、收益明确的整理

| 项目 | 源码证据 | 具体处理 |
|---|---|---|
| 让观察端统一解释一次互动 | Python 的 `batch_observation` 已从真实消费区间导出发言者、已读文字和回复身份；JS 的 `training_observer` 又根据 source、channel 和默认值推断 actor、kind、trigger。 | 新格式在产出端给出事件含义；JS 的推断集中到旧日志适配。前端从同一记录显示“谁说的、谁实际读了、收益是否结算”。保留提供者完整答案与实际读入部分的区别。[观测生成](../../scripts/ib_local/event_observation.py) · [观察服务](../../scripts/ib_local/mengli_harness/training_observer.mjs) |
| 移除前端构建的跨项目磁盘依赖 | 家庭与指标界面各写了一遍指向另一个 OCR 项目 F 盘 node_modules 的默认路径，两者已有环境变量覆盖。 | 共用一处 DSH 包定位，本项目依赖或明确配置提供路径；家庭界面的上游源码适配只留在构建端。两个界面用途独立，继续分别构建。[家庭构建](../../scripts/ib_local/mengli_harness/native-family-client/build.mjs) · [指标构建](../../scripts/ib_local/mengli_harness/native-metrics-client/build.mjs) |
| 合并实验里已经逐句相同的评估 | 静态比较找到 6 份相同的 `evaluate_never_reset_stream` 函数体、4 份一组的 `compute_field_diagnostics`。另有同叫 `evaluate_model` 但分属不同实现的组。 | 优先迁还有调用者的同协议函数，固定数据、重置策略、分母与聚合方式。历史成绩仍指向产生它的原协议。[连续评估示例](../../scripts/ib_local/train_never_reset_unified_3000.py) · [另一入口](../../scripts/ib_local/train_ultra_deep_k1024_3000.py) · [诊断示例](../../scripts/ib_local/run_master_tournament.py) |
| 兼容导入取代双份读出实现 | 两份 `readout_probes.py` 的多个构造与前向函数体相同；核心包还包含额外的 `PredictivePhysicalReadAgent`。 | 以类为单位核对签名、参数名和历史 pickle 导入路径。等价的类由旧路径重新导出；有差异的类保持各自语义。整文件覆盖会丢掉核心包独有实现。[核心包](../../information_boltzmann/core/readout_probes.py) · [旧入口](../../scripts/ib_local/readout_probes.py) |
| 修正包说明与测试发现 | 布局文档把 `scripts/ib_local` 全部描述为历史材料，但正式入口导入这里的运行模块；`pyproject.toml` 默认安装 `fine_grain*`，默认只从 `tests/` 收集测试。 | 给导航补上现役梦漓入口、共享物理包、视觉原型和复现实验的区别；明确哪个分发包承诺安装哪些模块。把长期维护的生产合同测试纳入默认收集，保留需要实机或独立资源的脚本显式运行。[布局](LAYOUT.md) · [包与测试配置](../../pyproject.toml) · [当前事件测试示例](../../scripts/ib_local/test_v21_event_driven_social_world.py) |

## 四、哪些“重复”应保留

- **热快照、磁盘检查点、存档摘要各有职责。** 热快照明确拒绝携带盘上因果归档；原子发布保护上一个完整文件；状态摘要按张量类型、形状和内容计算。可以共用普通文件散列和写盘服务，不能用一份文件 SHA 替代状态语义，或把整份磁盘归档塞入热快照。[导航快照](../../scripts/ib_local/navigation_checkpoint.py) · [原子发布](../../scripts/ib_local/checkpoint_commit.py) · [状态摘要](../../scripts/ib_local/checkpoint_digest.py)
- **生成内核与 Lean 索引维护其源头。** 本次发现的最大相同函数体来自两个 `organism_leap_K64` 生成文件；两份 rates 生成文件也相同（忽略换行形式）。名字属于生成/加载约定，手删一个副本可能破坏按名称加载。若要减重复，应由生成器按内容复用产物并保留原名字的寻址合同。Lean 的生产索引已有自动生成和源码映射，探索证明另列；继续沿用这一套。[内核生成和加载](../../information_boltzmann/core/cgb_nested_organism_triton.py) · [Lean 索引](CGB_PROVEN_INDEX.md)
- **“书”“世界”“观察”应保持三种身份。** 上轮形成的书架管理取页和版本，事件账本掌握到达、可见与实读，观察端展示发生过的事。一次取页可以尚未送达，一次送达也可以只读了半页。这些分别是不同的事实；压成一个“阅读成功”字段会使主动求证与信用再次混淆。[书架](../../scripts/ib_local/world_books.py) · [事件账本](../../scripts/ib_local/event_world_ledger.py)
- **独立研究与展示资产按用途归档。** `fine_grain/information_boltzmann` 自称隔离原型，且旧脚本仍导入其碰撞算子；`ts_connectome` 是针对特定检查点的三维展示。相近的名字或同用一份数据不足以判定可以删除。[视觉原型](../../fine_grain/information_boltzmann/__init__.py) · [三维展示](../../ts_connectome/README.md)

## 实施顺序与停止条件

**首选交付第一批。** 目标是从一份已有存档构造同一个身体，新实验显式声明它要改变的部分；加载器、旧对照和新训练入口都能复用这一能力。这样下一次改“什么情况下允许复用旧规律”，研究者可以直接定位规则，而不必重新推演几个启动脚本的覆盖顺序。

**随后交付第二批。** 沿同一行动身份接上跨拍状态与实际参数写入后，活跃步骤才适合从历史继承链迁出。观察端据此显示同一份事实。相同函数体、构建路径等机械整理可独立提交；历史档案的物理清理另作决定。

**停止条件**是常见改动有一个明确的维护位置：改书页曝光规则到书架或消费账本，改未决行动到其持有者，改学习规则到其生效处，改评估口径到对应协议。达到这一点后，继续压文件数或追求统一类名，已经不值得打断研究。


## 两批实施结果

- 正式训练、历史续训和保存后评估共用运行装配。装配显式处理恢复、执行设置和发布，把已经解压的存档交给身体构造。历史命令和导入名继续指向原有用途。[运行装配](../../scripts/ib_local/life_runtime.py) · [评估协议](../../scripts/ib_local/life_evaluation.py)
- 共享修订的版本编号和各机制的起始版本集中定义。慢读出在发出时保存版本，后来由关联回应触发读入与结算。旧记录通过统一的版本读取入口恢复。[修订版本](../../scripts/ib_local/revision_rules.py) · [读出与结算](../../scripts/ib_local/slow_response_read.py)
- 等待外部后果的行动按行动身份保存。旧字段在恢复入口转换成同一份记录。权重写入共用一个执行入口，接收路径从这里观察原始优化器位移与最终写入。[行动记录](../../scripts/ib_local/event_participation.py) · [权重写入](../../scripts/ib_local/body_weight_update.py)
- 现役联合接收路径直接安排身体准备、原始观测、写后结算、关系提交和日志收集的先后顺序。历史独立引擎仍可通过各自的入口执行，双方共用阶段实现。[联合接收](../../scripts/ib_local/navigation_joint_cycle.py) · [关系提交](../../scripts/ib_local/world_learning_cycle.py)
