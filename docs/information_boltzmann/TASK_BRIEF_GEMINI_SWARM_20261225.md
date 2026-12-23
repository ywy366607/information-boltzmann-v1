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
