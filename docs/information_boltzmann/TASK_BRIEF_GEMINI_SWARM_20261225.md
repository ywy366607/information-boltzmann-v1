# Gemini 蜂群任务书 12-25：蜂群第 0 波（G1、G2、G3、G5）

依据 CLAUDE.md 第四节“蜂群工作流”（用户与 Astra 12-25 审定）与 [PLATFORM_INTERFACES.md](PLATFORM_INTERFACES.md)。四项互不依赖，可以并行。全部只用 CPU。

G4（L2 世界开关）要等接口请求 R-001（实收时钟）的规格定稿后另发；G6（GPU 计时冒烟）要等 G4 验收后，由 Claude 统一排队。本任务书不含这两项。

## 纪律（四项通用）

- **只在 `D:/ib-project-temp/swarm_20261225/<任务号>/` 里写文件。** 不改仓库里的任何文件，不提交，不推送。
- **只读的源码与数据：** `D:/information-boltzmann-v1`（主仓库）、`E:/mengli-runs/mengli_n/`、`E:/mengli-runs/oldbody_inventory_20261224/src_c6acc16b/`。只读，不在其中运行会写文件的命令，不删除、移动或覆盖任何东西。
- **禁止：**
  - 读取任何名为 `sealed` 的目录；
  - 访问 F 盘；
  - 在 `D:/mengli-oldhost-20261209` 里运行 Python；
  - 使用 GPU（设 `CUDA_VISIBLE_DEVICES=-1`）；
  - 清理或删除任何文件，包括你认为是垃圾的文件。
- **Python：** `D:/conda_envs/vox/python.exe`，加 `PYTHONDONTWRITEBYTECODE=1`。只用标准库与已装的包，不安装新包。
- **停止条件：** 遇到下列任一情况，停下来写进 `report.md` 交回，不要自己想办法绕过：
  - 规格没写到的情况；
  - 需要改清单外的文件；
  - 机械检查连续三次不过。
- **不加启发式。** 判定规则只按本任务书执行；你觉得更好的规则，写在报告的“建议”一节，不实施。
- **汇报：** 每个任务交一份 `report.md`。先写结论和数字，再写限制（最多五条）。

---

## G1 符号索引

**目的。** 让各部门调研时能按名字直接定位代码，不必通读整个源码树。

**输入（只读）：**
- 梦漓-N：`E:/mengli-runs/mengli_n/mengli_n/` 下所有 `.py`，加 `E:/mengli-runs/mengli_n/tests/`（若存在）；
- 一代旧体：`E:/mengli-runs/oldbody_inventory_20261224/src_c6acc16b/information_boltzmann/` 与 `.../src_c6acc16b/scripts/` 下所有 `.py`。

以上两处都排除 `.git`、`__pycache__`、`site-packages`、`.venv` 目录。

**做法：** 用 Python 标准库 `ast` 解析每个文件，列出：
- 模块级函数；
- 类；
- 类的方法；
- 嵌套函数（记明它所在的外层函数）。

解析失败的文件，记入失败清单，不要猜。

**输出：** `D:/ib-project-temp/swarm_20261225/G1/`
- `index_mengli_n.jsonl` 与 `index_oldbody_c6acc16b.jsonl`，一行一个符号，字段如下：
  - `tree`：`mengli_n` 或 `oldbody_c6acc16b`；
  - `path`：相对于树根的路径，用正斜杠；
  - `qualname`：如 `Body._settle`、`outer.<locals>.inner`；
  - `kind`：`function`、`async_function`、`class` 或 `method`；
  - `lineno`、`end_lineno`；
  - `args`：参数名列表；
  - `doc_first_line`：docstring 的第一行，没有就是空串；
  - `calls`：函数体内出现的调用名，去重排序，只记 `ast.Call` 的 `func` 是 `Name` 或 `Attribute` 时的最后一段名字。
- `failures.txt`：解析失败的文件和错误信息。
- `build_index.py`：可复现的生成脚本。
- `report.md`：每棵树的文件数、符号数、各 `kind` 的数量、失败数。

**机械检查（全部通过才算完成）：**
1. 对每棵树，用 `grep -c "^\s*def \|^\s*async def \|^\s*class "` 数出的行数，与索引中的符号数之差不超过 1%。差异写进报告并解释，例如字符串里出现的 `def`。
2. 用固定种子 `20261225` 随机抽 20 条，打开文件确认 `lineno` 那一行确实是该符号的 `def` 或 `class` 行。
3. 两次运行 `build_index.py` 的输出逐字节相同。

---

## G2 性质库数据卫生报告（只报告，不改库）

**目的。** 给核心组的“性质消元”和各部门的 S1 提供底数据。**本任务不修改任何 yaml 文件**，也不给性质分配研究线：把旧主题标签对应到研究线是设计判断，由 Claude 做。

**输入（只读）：** `D:/information-boltzmann-v1/docs/information_boltzmann/property_graph/` 下的 `properties.yaml`、`relations.yaml`、`witnesses.yaml`、`families.yaml`。

**输出：** `D:/ib-project-temp/swarm_20261225/G2/`，每张表一个 CSV（UTF-8 带 BOM），加 `report.md` 与生成脚本 `hygiene.py`。

| 文件 | 每行一个 | 列 |
|---|---|---|
| `no_line.csv` | `lines` 里没有以 `L.` 开头的标签的性质 | id、status、lines（原样）、statement 前 60 字 |
| `no_mengli_n.csv` | 没有 `mengli_n` 字段或该字段为空的性质 | id、status、lines |
| `orphans.csv` | 不出现在任何关系的 `if` 或 `then` 中的性质 | id、status、lines |
| `dangling.csv` | 关系的 `if`、`then`、`world`、`witnesses` 中引用了不存在的 id | 关系 id、字段、缺失的 id |
| `near_duplicates.csv` | 两个性质的 statement 用 `difflib.SequenceMatcher(None, a, b).ratio()` 计算相似度 ≥ 0.6 的对 | id_a、id_b、ratio（保留 3 位）、两条 statement 全文 |
| `relation_counts.csv` | 按（type、status）分组的关系条数 | type、status、count |
| `line_matrix.csv` | 研究线两两之间的关系条数：一条关系的两端性质分属线 A 与线 B 时，给（A, B）计 1；只统计 `L.` 开头的标签 | line_a、line_b、all、verified |

近似重复只是给人看的线索，不作任何结论，报告里写明这一点。

**机械检查：**
1. `no_line.csv` 的行数应当是 147（Claude 12-25 的计数）；不一致时停下来报告两边的计数方法，不要改。
2. `relation_counts.csv` 的总和等于 `relations.yaml` 里的关系条数。
3. 两次运行的输出逐字节相同。
4. 在主仓库运行 `git status --porcelain docs/information_boltzmann/property_graph/`，确认任务前后没有变化。

---

## G3 信用簇已证关系的 Python 参照实现与一致性测试

**目的。** 信用簇已有若干条关系由 Lean 证明。将来平台的结清实现（F2）必须满足它们。本任务把这些定理所涉及的定义照原样转写成一个小的 Python 参照模块，再写测试，让以后任何结清实现都能拿这些测试来对照。

**范围：** 下面 7 个 Lean 声明。文件都在 `D:/information-boltzmann-v1/lean/CGBAxioms/` 下，用 `grep -rn "<声明名>"` 定位。

| 关系 | Lean 声明 | 所在文件 |
|---|---|---|
| R.L45 | `telescopes`、`same_evidence_same_total`、`add_out_of_order` | `AsynchronousContactCredit.lean` |
| R.L46 | `replay_zero` | `AsynchronousContactCredit.lean` |
| R.L47 | `reactivated_age_independent` | `WindowedContactCredit.lean` |
| R.L48 | `exact_credit_iff` | `NativeDelayedActionContrast.lean` |
| R.L43 | `delayed_action_credit_requires_state_separation` | `LanguageLifeKernel.lean` |

**做法：**
1. 对每个声明，读它的陈述以及它依赖的定义（`def`、`structure`），把这些定义逐一转写成 Python 函数。每个函数的 docstring 第一行写 `Lean: <文件>#L<行号> <定义名>`。
   - 不得增加 Lean 里没有的参数、默认值或规则。
   - 实数用 `fractions.Fraction`，不用浮点。
   - 有限集合用 `frozenset`。
2. 对每个定理写一个测试函数 `test_<声明名>`：
   - 在有限的随机实例上检查陈述成立：固定种子 `20261225`，每个定理 500 个实例；实例规模在小范围内随机，例如证据集大小 0–6、取值为 −5 到 5 的有理数。
   - 测试 docstring 第一行写 `Lean: <文件>#L<行号> <声明名>`。
   - 若定理是“不推出”或“当且仅当”，正反两个方向都测。“不推出”这一方向，用 Lean 里给出的构造性反例的同一组数值做一个具体实例。
3. 若某个定义依赖的东西无法用有限实例表达（例如任意类型上的函数空间），停下来，在报告里列出是哪一个、为什么，不要自己设计近似。

**输出：** `D:/ib-project-temp/swarm_20261225/G3/`
- `credit_reference.py`：参照定义，只用标准库；
- `test_credit_reference.py`：pytest 测试；
- `mapping.md`：一张表，列出每个 Python 函数或测试、对应的 Lean 文件:行号与声明名、是否完整转写、未能转写的部分；
- `report.md`。

**机械检查：**
1. `pytest -q test_credit_reference.py` 全部通过。
2. `mapping.md` 中 7 个声明全部出现，各有至少一个测试。
3. 每个 Python 函数都有 `Lean:` 行，`grep -c "Lean:"` 不少于函数个数。
4. 变异检查：把 `credit_reference.py` 里结清增量的计算故意改错一处（例如把“新证据集减旧证据集”改成“新证据集”），至少 R.L45 与 R.L46 的测试应当失败。在报告里写明你改了哪里、哪些测试失败，然后恢复原样。

---

## G5 磁盘只读巡检

**目的。** 按 CLAUDE.md 的水位线（C 盘 5 GB、D 盘 8 GB、E 盘 8 GB）与各部门配额（每部门 `E:/mengli-runs/<线名>/` 不超过 3 GB）做每日检查。**只读，不清理任何东西**，包括你认为可以删的东西。

**输出：** `D:/ib-project-temp/swarm_20261225/G5/`
- 脚本 `disk_audit.py`。命令行为 `python disk_audit.py <输出目录>`，每次运行生成 `disk_<YYYYMMDD_HHMM>.md` 与同名 `.json`。
- 首次运行的结果。
- `report.md`。

**报告内容（固定格式）：**
1. C、D、E 三盘的剩余空间（GB，保留 1 位小数），每盘标“正常”或“低于水位”。F 盘只用 `shutil.disk_usage` 读剩余空间，不列目录。
2. `E:/mengli-runs/` 下每个一级子目录的大小，按大小降序。超过 3 GB 的标“超配额”；守护目录标“守护”，守护目录清单照 CLAUDE.md 第五节抄写。
3. `D:/ib-project-temp/` 下每个一级子目录的大小，同样按大小降序。
4. 比上一份巡检结果（如果存在）增长超过 1 GB 的目录。

**机械检查：**
1. 脚本里不出现 `remove`、`unlink`、`rmtree`、`rename`、`replace`、`open(..., 'w')` 指向输出目录以外的写操作。在报告里贴出 `grep -n "remove\|unlink\|rmtree\|rename" disk_audit.py` 的输出（应为空）。
2. 三盘剩余空间与 `shutil.disk_usage` 的读数一致。
3. 遇到无权限读取的目录，记“无法读取”并继续，不报错退出。

---

## 交付

四个任务各自交到 `D:/ib-project-temp/swarm_20261225/<任务号>/`。哪个先完成就先汇报，不必等其他任务。Claude 审阅后决定是否合入。

---

# 追加 12-25 晚：G4、G7、G8、G9

依据门 1 定稿的平台合同暂定版 v1（[PLATFORM_INTERFACES.md](PLATFORM_INTERFACES.md)，请求表 R-011、R-016、R-003、R-014）。纪律同上。四项互不依赖，也不依赖 G1–G3、G5，可以与它们并行。全部只用 CPU。

**补充的只读输入：**
- A2 钉住世界：`E:/mengli-runs/a2_world_pins/94c48ef/`（`scripts/exam/a2/` 下 `world_a2.py`、`tasks.py`、`caregiver.py`、`scripted_bodies.py` 等）。不得读其中任何 `sealed` 目录；不得修改这棵树。
- 梦漓-N 的 A2 接线：`E:/mengli-runs/mengli_n/mengli_n/a2_life.py`。

## G4 世界开关层的框架与“全关逐位不变”回归（R-011，F5 合同 C1、C2、C6）

**目的。** 以后一切世界改动（示范、延迟、可打开的来源、族世界接入）都放在开关后面。本任务只搭框架并证明“全关等于原世界”，**不实现任何具体开关的世界行为**。

1. 在 `D:/ib-project-temp/swarm_20261225/G4/world_switches.py` 写 `WorldSwitches` 包装器：
   - 包住 `a2_life.make_world` 返回的（ledger, membrane, world），对外接口与原世界完全相同；
   - 构造时核对钉住源树：对 `scripts/exam/` 下全部 `.py` 按路径排序后算 SHA-256，与参数给出的哈希不符就拒绝启动；
   - 开关配置是一个 dict，默认全关；配置的规范化 JSON 的 SHA-256 记为 `config_hash`；
   - `state()` 返回原世界状态加上开关配置与 `config_hash`；`load()` 能还原两者（F5 C6）。
2. 只登记一个空开关 `noop`（打开也不改变任何东西），用来测试框架本身。
3. **回归测试** `test_world_switches.py`：用 `scripted_bodies.py` 里现有的每一个脚本身体（逐个列出），各跑 2 个种子（7、11）× 300 拍，对比“原世界”和“包装器全关”“包装器只开 noop”三种情况。三者必须全等：
   - 每拍交给身体的观察字节；
   - 每拍结束后的账本头哈希；
   - 每拍结束后 `world.state()` 去掉开关字段后的规范化 JSON 的 SHA-256。
4. 另测一次分叉：在第 150 拍 `state()` 存下、`load()` 回来继续跑到 300 拍，与不中断运行全等。

**停止条件补充：** 脚本身体或 `make_world` 需要 GPU、需要梦漓-N 身体、或无法在 CPU 上跑 300 拍，就停下报告，不要改用别的身体。

**交付：** 代码、测试、`report.md`（脚本身体清单、每种情况的拍数与哈希一致与否、单次运行耗时）。

## G7 每拍费用随生命长度的放大测试（R-016）

**目的。** 无限流生命要求每拍费用不随生命长度增长。节律部门读代码找出了下面五处疑似 O(生命长度) 的位置，本任务用合成数据实测，**只测量、不改代码**。

| 编号 | 位置 |
|---|---|
| S1 | `a2_life.py:79-89` `Services.obligations()` 遍历全部界膜记录（`body.py:504-508`、`647-649` 每拍调用两次） |
| S2 | `notes.py:268-275` `Notes.due` 与 `pending_ticks` 连已退场的笔记一起遍历 |
| S3 | `ways.py:433` `ways.propose` 遍历全部使用记录 |
| S4 | `body.py:651` 附近 keep 集每拍由全部签发重建 |

1. 对每一处，用该模块自己的类构造合成状态，规模 N = 10²、10³、10⁴、10⁵（记录、笔记、使用记录或签发的条数），只计时那一个函数或那一段代码，每个规模重复 5 次取中位数。
2. 构造合成状态需要的字段，照源码中实际读取的字段填写，取值用固定种子 `20261225` 随机生成。若某一处必须构造完整的梦漓-N 身体（例如需要加载主干权重）才能调用，就停下，在报告里写明缺什么，不要改源码绕过。
3. 对每一处，拟合 log(耗时) 对 log(N) 的斜率，报告斜率与 95% 区间，并给出 N = 10⁵ 时的单次耗时。

**交付：** `bench_per_tick.py`、`results.json`、`report.md`（每处一行：斜率、N=10⁵ 耗时、是否需要完整身体）。

## G8 身体可达代码的考官通道静态检查（R-003，F1 合同 C11）

**目的。** 第 1 波查到两处泄露都是“身体读到了考官或事务时钟的东西”。本任务写一个静态检查器，以后每次改动都能自动跑。

1. 范围：`E:/mengli-runs/mengli_n/mengli_n/` 下全部 `.py`。
2. 用 `ast` 找出所有满足下列任一条件的位置，输出文件、行号、所在函数、命中的规则：
   - 读取属性或下标，名字或字符串键中含 `event_meta`、`obligation_`、`grade`、`verdict`、`examiner`、`sealed`、`answer_key`、`transaction`；
   - 调用 `Services` 的方法（列出所有被调用的方法名及调用位置）；
   - 读取 `membrane.ledger` 的全部记录，而不是经 `effective()`（凡是遍历 `ledger` 的地方都列出）。
3. 生成“身体可调用服务清单”：`Services` 类的每个公开方法、它读了界膜或世界的哪些字段（同样用 `ast` 列出它函数体内访问的属性名与字符串键）。
4. 不判断哪一处是违例。规则只按上面的字面条件命中；判断由 Claude 做。

**机械检查：** 已知的两处必须命中：`a2_life.py` 中 `obligations()` 里读 `obligation_close` 的位置；`body.py:504` 附近调用 `obligations()` 的位置。若没命中，说明检查器有错，修检查器，不改规则。

**交付：** `check_examiner_channel.py`、`hits.csv`、`services.md`、`report.md`。

## G9 A2 冷学标定：先出计划，停下等确认（R-014，世界部门“限额续验”）

**目的。** 世界部门估计钉住的 A2 冷学太便宜（未知量约为 11 物 8 地中的一个参数，约十次接触学会），但这只是读代码的估算。需要用参照学习者实测。

本项**只交计划，不实现**：
1. 读 `docs/information_boltzmann/EXAM_A2_WORLD.md`（全文）与 `EXAM_AND_CURRICULUM.md` 第 7 节、第 12 节，列出 A2 中“需要学会的东西”有哪几类（例如物品位置、人物偏好、任务形式），每类的假设空间大小怎样从世界配置算出来（写明配置文件与字段）。
2. 对每一类，说明一个冷学参照（不记得过去、按最优提问策略）和一个库参照（记得本条生命里学过的）怎样实现、接触成本怎样计。
3. 列出规格没写清、需要 Claude 决定的地方。
4. 估计实现与运行的 CPU 时间。

交付 `plan.md` 后停下，等 Claude 确认再实现。

---

# 追加 12-25 夜：G10、G11、G12（三项互不依赖，全部只用 CPU，纪律同上）

## G10 Lean：AND 催化下，纯前向催化的 RAF 仍为空

**背景。** `lean/CGBAxioms/reviews/RafNeedsMaintenance.lean` 已证明单个催化者时的 `raf_empty_of_forward`。文件注释写明它不覆盖 AND 催化，也就是几个产物一起才催化。本任务补上这种情况。

**交付文件：** `D:/ib-project-temp/swarm_20261225/G10/RafAndCatalysis.lean`。第一行 `import Mathlib`，用本地已有缓存，不下载、不更新任何包；命名空间 `MengLi.RafAndCatalysis`。

**必须逐字使用的定义与定理陈述**（证明自己写；陈述、名字、参数顺序一个字不许改）：

```lean
variable {α : Type*} [DecidableEq α]

/-- `S` is a RAF under set catalysis: every member is formed with a non-empty catalyst set inside `S`. -/
def IsRafAnd (cat : Finset α → α → Prop) (S : Finset α) : Prop :=
  ∀ x ∈ S, ∃ C ⊆ S, C.Nonempty ∧ cat C x

theorem raf_and_empty_of_forward (cat : Finset α → α → Prop) (age : α → ℕ)
    (forward : ∀ C x, cat C x → ∀ y ∈ C, age y < age x) (S : Finset α)
    (h : IsRafAnd cat S) : S = ∅

/-- Single catalysis is the special case of singleton catalyst sets. -/
theorem isRafAnd_singleton_iff (cat1 : α → α → Prop) (S : Finset α) :
    IsRafAnd (fun C x => ∃ y, C = {y} ∧ cat1 y x) S ↔ (∀ x ∈ S, ∃ y ∈ S, cat1 y x)
```

**机械检查**（全部要过）：
1. `cd D:/information-boltzmann-v1/lean/CGBAxioms && lake env lean D:/ib-project-temp/swarm_20261225/G10/RafAndCatalysis.lean` 退出码为 0。
2. 文件中没有 `sorry`、`admit`、`axiom`、`unsafe`。
3. 文件末尾加 `#print axioms raf_and_empty_of_forward` 和 `#print axioms isRafAnd_singleton_iff`，输出只允许出现 `propext`、`Classical.choice`、`Quot.sound`。
4. 用 `diff` 证明两个定理的陈述与本任务书逐字一致（从 `theorem` 到 `:=` 之前）。

`lake` 若要求下载或重建 Mathlib，立即停下报告，不要执行。

## G11 Lean：送达之前，身体的输入与判分时刻和判分结果无关（R-017）

**背景。** 接口请求 R-017 要求两件事：把 3f072aa 的 `SharedCommitmentEvents.lean` 移过来；证明“送达前身体输入与事务时刻无关”。这对应施工第三步 R-001：结清只由她实收的事实触发。

**交付：**
- `D:/ib-project-temp/swarm_20261225/G11/SharedCommitmentEvents.lean`：用 `git -C D:/information-boltzmann-v1 show 3f072aa:lean/CGBAxioms/reviews/SharedCommitmentEvents.lean` 取出原文，逐字节不改。
- `D:/ib-project-temp/swarm_20261225/G11/ReceivedSettlement.lean`：只用 Lean 核心库，不 `import Mathlib`；命名空间 `MengLi.ReceivedSettlement`。

**必须逐字使用的定义与陈述：**

```lean
/-- One settlement: the world decides it at `close`, delivers the public line at `deliver`. -/
structure Settlement where
  task : Nat
  close : Nat
  deliver : Nat
  verdict : Bool

/-- What the body has received by tick `t`: the delivered (task, verdict) pairs, in list order. -/
def received (ss : List Settlement) (t : Nat) : List (Nat × Bool) :=
  (ss.filter (fun s => decide (s.deliver ≤ t))).map (fun s => (s.task, s.verdict))

/-- Close ticks never matter: equal delivery schedules give equal inputs at every tick. -/
theorem received_independent_of_close (ss ss' : List Settlement)
    (h : ss.map (fun s => (s.task, s.deliver, s.verdict)) = ss'.map (fun s => (s.task, s.deliver, s.verdict)))
    (t : Nat) : received ss t = received ss' t

/-- Flipping the verdict of a settlement not yet delivered leaves every earlier input unchanged. -/
theorem received_independent_of_undelivered_verdict (pre post : List Settlement) (s : Settlement)
    (t : Nat) (hlate : t < s.deliver) :
    received (pre ++ s :: post) t = received (pre ++ { s with verdict := !s.verdict } :: post) t
```

**机械检查：**
1. 两个文件分别执行 `lake env lean <文件>`（在 `D:/information-boltzmann-v1/lean/CGBAxioms` 下），退出码都为 0。
2. 没有 `sorry`、`admit`、`axiom`、`unsafe`、`import Mathlib`。
3. `#print axioms` 两个新定理的输出只允许出现 `propext`、`Classical.choice`、`Quot.sound`。
4. 陈述与本任务书逐字一致。
5. 另交 `test_received.py`（纯 Python）：按上面的定义实现 `received`，随机生成 1000 组结清表，检查两条定理对应的性质都成立。测试的首行注释写 `Lean: ReceivedSettlement.received`。之后 Claude 用它对照 R-001 的 Python 实现。

## G12 考官通道门禁脚本（把 G8 的检查变成可重复运行的门禁，R-003）

**交付：**
- `D:/ib-project-temp/swarm_20261225/G12/examiner_gate.py`：命令行 `python examiner_gate.py <mengli_n 根目录>`。只用 `ast` 解析，注释和文档字符串不算命中。有命中时退出码为 1，并逐行打印 `文件:行 规则 片段`；没有命中时退出码为 0。
- `test_examiner_gate.py`。
- `report.md`。

**规则**（只按这里执行，不加别的）：
- **A1：** 在“身体侧文件”`mengli_n/body.py`、`mengli_n/ways.py`、`mengli_n/notes.py`、`mengli_n/fast_gdn.py` 中，任何字符串常量含子串 `obligation` 或 `event_meta`。
- **A2：** 同一组文件中，任何名为 `obligations` 的属性访问（`x.obligations`），以及 `getattr(…, 'obligations', …)`。
- **A3：** 同一组文件中，属性链里同时出现 `ledger` 或 `membrane`，并以 `.records` 结尾的访问（例如 `self.env.membrane.ledger.records`）。`self.records` 这类不含 `ledger`/`membrane` 的不算。
- **B1：** `mengli_n/a2_life.py` 的 `class Services` 中，公开方法（名字不以 `_` 开头）的集合不在允许表内。允许表写成脚本顶部的常量 `ALLOWED_SERVICES = {'readback', 'read'}`。

**机械检查：** 在 `E:/mengli-runs/mengli_n` 当前提交 `0591e4a` 上运行，命中必须恰好是下面三条，多一条少一条都停下报告：
- `mengli_n/body.py:504 A1`（同一行还会命中 A2，算作同一行的两条，报告里写清）；
- `mengli_n/body.py:647 A1/A2`；
- `mengli_n/a2_life.py Services B1 obligations`。

测试用 `tmp_path` 里的最小假文件，覆盖 A1、A2、A3、B1 各一个正例、一个反例，包括 `self.records` 不命中、文档字符串里的 `obligation` 不命中。只读 mengli_n，不写入其中。

## 交付（G10–G12）

每项交 `report.md`：先写结论与机械检查的原始输出，再写限制（最多五条）。G10、G11 若证不出来，停在 `sorry` 之前，写清卡在哪一步，不得改陈述来绕过。

## 追加 12-25 深夜：G9-a 至 G9-e（A2 冷学标定的实施，Claude 已拍板测量设计部分）

依据：`D:/ib-project-temp/swarm_20261225/G9/claude_decisions.md`（Claude 的 D1–D16 决定稿，第 6 节就是本组任务的完整表格；以该表为准）。

**共同纪律：**
- 只用 CPU（`CUDA_VISIBLE_DEVICES=-1`）。
- 不读任何 `sealed/`。
- 钉住树 `E:/mengli-runs/a2_world_pins/94c48ef/` 只读，改动只能放在 G4 的 `world_switches.py` 开关体系里。
- 遇到规格没写的情况，停下来报告，不得自行加入启发式。
- 并行不超过 4 个进程，每个不超过 1.5 GB；临时文件放 `E:/mengli-runs/world/`。
- C、D、E 盘任一低于 5、8、8 GB，就停止写盘。
- 交付目录：`D:/ib-project-temp/swarm_20261225/G9/impl/`。

**执行顺序：** G9-a、G9-b、G9-c 三项互相独立，可以并行；G9-d 依赖 G9-a；G9-e 依赖全部前四项。

- **G9-a 商空间枚举器**：按决定稿第 6 节表格。
- **G9-b 问句修复开关**：同上。
  - 其中 `cond_query_public_syntax` 是修实现错误（L-b），开关默认打开。
  - `cond_query_counterfactual`（L-c）**只实现、默认关闭**：它改变世界规律，须用户确认后才能用于正式标定。G9-e 里它的“开”列只作敏感性报告。
- **G9-c Lean 下界**：陈述逐字取自 `D:/ib-project-temp/swarm_20261225/G9/QueryLowerBound_statement.lean`。该文件已用 `lake env lean` 编译，只有两个 `sorry`。
  - 只把 `sorry` 换成证明，不改任何定义和陈述。
  - 只用核心库。
  - 机械检查同 G10、G11：无 sorry、admit、axiom、unsafe；`#print axioms` 只允许 propext、Classical.choice、Quot.sound。
- **G9-d 冷学参照与打乱库参照**：按决定稿第 6 节表格。库参照的先验与复用规则不归你写：只留接口，Claude 补。
- **G9-e 标定扫描**：按决定稿第 6 节表格。
  - **开发种子**为 9001 至 9020。正式确认种子另由冻结提交的哈希派生，本任务不用。
  - 只出数字，不判通过与否。

**交付审阅：** Claude 重跑每一项的机械检查，抽查 G9-a 的三组合并例子与 G9-d 的 AST 检查。
