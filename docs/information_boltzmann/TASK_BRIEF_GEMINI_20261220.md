# 交给 Gemini 的三项任务

2026-12-20 · Claude 起草，用户转交 · 完成后交回 Claude 复核

## 共同约束（三项都适用）

1. 先读仓库根目录的 `CLAUDE.md`，了解项目的路线和规则。
2. **只写每项任务指定的输出位置**，不修改、移动、删除其他任何文件。
3. 不做任何 git 写操作（不 commit、不 checkout、不切分支、不 stash），只用只读命令。
4. 不运行训练、测试或 GPU 任务，不联网下载。
5. 不碰两处别人正在写的代码：`scripts/exam/`（Claude）、`scripts/ib_local/lifecore_*` 与 `docs/information_boltzmann/ASTRA_GENERATIVE_KERNEL_SPEC_20261220.md`（Astra）。
6. 受保护存档不打开：`F:/` 下的身体存档，`C:/Users/85750/.codex/cgb_native_topology_20261116/`，`D:/mengli-oldhost-20261209/` 下的 `.pt` 和 `inheritance/*.zip`。
7. 每项交付末尾写一节“自查”，逐条对照该项的验收标准，如实写明通过、未通过或没做到的地方。

三项互相独立，可以并行。优先级：任务二 > 任务一 > 任务三。

## 任务一：仓库与工作树盘点

按 [TASK_BRIEF_REPO_INVENTORY_20261220.md](TASK_BRIEF_REPO_INVENTORY_20261220.md) 执行，产出 `docs/information_boltzmann/REPO_INVENTORY_20261220.md`。补充说明：

- 当前基线提交：`04c6afb7`（Lifecore 语言原型与新路线文档）、`cbbb181c`（共同考卷地基）。这两个提交里的文件一律“现役保留”。
- Astra 正在进行的工作标为“现役保留（Astra 进行中）”：`scripts/ib_local/lifecore_*`、`docs/information_boltzmann/ASTRA_GENERATIVE_KERNEL_SPEC_20261220.md`、`docs/information_boltzmann/examples/`。
- 主仓工作区约有 750 项未提交改动。逐项归类，至少按目录汇总，并单独列出哪些看起来是有价值的研究产物、需要先提交或归档再清理。

## 任务二：准备考卷语料（最急，考卷 L0 要用）

**目标：** 把本地语料整理成考卷可直接读取的纯 UTF-8 字节文件，按文档哈希切出封存部分，过程可复现。

**输出目录：** `D:/information-boltzmann-v1/data/exam_corpus_20261220/`（新建，只写这里）。处理脚本也存放在这个目录，命名 `prepare.py`，只用 Python 标准库，项目 Python 为 `D:/conda_envs/vox/python.exe`。

**来源：**

|语言|来源|处理|
|---|---|---|
|中文|`data/cgb_chinese_stories_20261124/`、`data/cgb_chinese_prose_science_20261125/`、`data/cgb_chinese_gentle_prose_20261126/` 的 `train.bin` 与 `validation.bin`|已是 UTF-8 字节。先读各自 `manifest.json`，查清文档之间如何分隔，按文档切分|
|英文|`data/cgb_bilingual_dialogue_20261124/dialogues.jsonl` 中的英文场景；`data/cgb_early_english_reader_20261204/14640.txt`、`14642.txt`|对话按“说话人：内容”逐轮一行写出，场景之间空一行，一个场景算一个文档。先核对哪些场景是英文（manifest 里 zh/en 各 8000 场景）|
|不用|`data/cgb_chinese_natural_20261124/`（manifest 写简体，实际是繁体）、`data/ib_owt_gpt2*`（是 GPT-2 token id，本机无法解码）|在 manifest 里记录排除原因|

**切分规则：** 对每个文档的 UTF-8 字节求 SHA-256，取其整数值 mod 32：
- `== 0` → `sealed/`（封存，只供未见族与旧体 L0 测量，任何身体不得读取）；
- `== 1` → `validation/`；
- 其余 → `public/`。

**输出文件：** `public/zh.txt`、`public/en.txt`、`validation/zh.txt`、`validation/en.txt`、`sealed/zh.txt`、`sealed/en.txt`，以及 `manifest.json`。manifest 记录：
- 各输出文件的字节数、文档数、SHA-256；
- 各来源文件的 SHA-256；
- 切分规则；
- 排除的来源及原因；
- 各文件中 `【` `】` 的出现次数（考卷会把它们转义，记下来备查）。

**验收标准：**
1. 再跑一遍 `prepare.py`，所有输出文件的 SHA-256 与第一次完全一致。
2. 所有输出文件都是合法 UTF-8。
3. 任何文档不会同时出现在两个切分里（按文档哈希核对，写出核对结果）。
4. 来源目录中的任何文件都没有被修改（处理前后核对来源 SHA-256）。

## 任务三：V/GOB 成果一次性三类分类

**目标：** 按路线文件 [ROUTE_SEED_20261220.md](ROUTE_SEED_20261220.md) 第 2 节，把指定范围内的每一项数学成果归入三类之一，并写明它在新路线里落在哪里。只做这一次，范围固定，不扩表。

**范围：**
- `D:/ib-codex-worktrees/lifecore-native-confluence/information-boltzmann-v1/docs/information_boltzmann/lifecore_assembly/V_GOB_INHERITANCE_20261217.md` 中的 34 项（A01–D08）；
- `D:/information-boltzmann-v1/lean/纯粹数学模型/UNIFICATION.zh.md` 第 3 节表格的各行。

**三类：**
1. **事实与不变量**：归入事实界膜与检查器，要求精确，可用 Lean 保证；
2. **生成动力学**：作为种子的候选成分；
3. **涌现能力与验收**：归入考卷的课程与判据。

**每项写一行：**

|编号|一句话内容|类别|理由（一句）|落点|现状|
|---|---|---|---|---|---|

- 落点要具体：第一类写对应的检查器（现有检查器见 `scripts/exam/checkers.py`，只读不改）或需要新增的检查器名称；第二类写对应的种子成分（见 `CLAUDE.md` 第一节第 2 条）；第三类写考卷规格 `EXAM_AND_CURRICULUM.md` 的哪一节、哪一级。
- 现状填“已覆盖”“部分覆盖”“未覆盖”，并说明依据。
- 与思想谱系 [INSIGHTS_REGISTER_20261220.md](INSIGHTS_REGISTER_20261220.md) 重合的，注明谱系编号。

**输出：** `docs/information_boltzmann/CLASSIFICATION_V_GOB_20261220.md`。末尾汇总三类各多少项、第一类中有多少项需要新增检查器、各列出名称。

**验收标准：**
1. 范围内每一项都有一行，没有遗漏，也没有超出范围的新增项。
2. 每一行的类别和落点都能从原文出处读出依据（写出原文的行号）。
3. 第一类提出的新检查器，每个都写清楚它在账本上检查什么。
