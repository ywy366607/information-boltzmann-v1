# 任务说明｜梦漓仓库与工作树盘点（交给执行 agent）

2026-12-20 · 由 Claude 起草，用户转交执行 · 只读任务，产出一份清单交用户定夺

## 目的

项目在过去两个月积累了大量分支、工作树、脚本和数据目录，多数已不再使用，干扰新人和 AI 接手。本任务只做**盘点与建议**，不做任何清理。清理在用户逐项确认后另行进行。

新路线见 `docs/information_boltzmann/ROUTE_SEED_20261220.md`，规则见 `CLAUDE.md`。判断“还活着”的依据是新路线：考卷与种子线、旧体线（Astra）、数学线（只产出检查器与考题）。

## 硬性约束

1. **只读。** 不 checkout、不切分支、不 commit、不删除、不移动、不改任何文件，包括 `.gitignore`。只用 `git log`、`git show`、`git ls-tree`、`git diff --stat`、`git branch -a`、`git worktree list`、`ls`、`du`、`grep` 等只读命令。
2. **不要碰这些位置的内容**（可以列出，不要打开其中的大文件）：`F:/` 下的身体存档、`C:/Users/85750/.codex/cgb_native_topology_20261116/`、`D:/mengli-oldhost-20261209/` 下的 `.pt` 与 `inheritance/*.zip`。
3. **不运行任何训练、测试或脚本。** 判断脚本是否在用，看谁引用它，不要执行它。
4. 工作树 `D:/ib-codex-worktrees/lifecore-native-confluence/...` 与 `D:/mengli-oldhost-20261209` 有他人未提交的工作，只读。

## 盘点范围

1. **分支**：主仓 `D:/information-boltzmann-v1` 的全部本地分支与 `ib-repo/*`、`origin/*` 远端分支。
2. **工作树**：`git worktree list` 列出的全部，以及 `D:/ib-codex-worktrees/` 下的目录、`E:/ib_main_wt`、`D:/视觉编码器测试`、`D:/oldhost-before03-fna82lei`、`D:/oldhost-review-se41jlim`、`D:/tmp_lifecore`、`D:/ib-project-temp`、`D:/ib-experiment-archive`。
3. **主仓顶层目录与 `scripts/`**：`scripts/ib_local/`、`scripts/witness/`、`scripts/` 顶层脚本、`information_boltzmann/`、`fine_grain/`、`tests/`。
4. **主仓 `docs/` 与 `results/published/`**：文档与结果文件。
5. **主仓未提交改动**：`git status` 中的修改与未跟踪文件。
6. **大目录占用**：`data/`、`lean/纯粹数学模型/解压/`、`D:/ib-project-temp/` 等的磁盘占用（`du -sh`）。

## 每项要回答

|字段|说明|
|---|---|
|位置|路径或分支名|
|最新改动|日期与提交|
|内容一句话|它是什么|
|谁引用|被哪些现役文件、脚本、测试或文档引用（grep 结果）；无人引用写“无”|
|未合并独有内容|分支：相对主仓当前分支独有的提交数与关键文件；工作树：未提交文件数|
|建议|只能取：**现役保留** / **只读保留（历史参照）** / **可归档（打包后移出现役树）** / **可删除（可从远端或其他位置完整恢复）** / **需用户判断**|
|理由|一句话，说明依据；“可删除”必须写明从哪里能恢复|

## 产出

在 `docs/information_boltzmann/REPO_INVENTORY_20261220.md` 写一份文档（这是本任务唯一允许新建的文件），包含：

1. 按上面六类分节的表格。
2. 一节“建议汇总”：各建议类别的数量与总占用磁盘。
3. 一节“风险项”：有未提交改动、未推送提交、或被现役代码引用却建议归档的条目，逐条列出。
4. 一节“需要用户拍板的问题”，不超过十条。

## 验收标准（Claude 复核时检查）

- 每个“可删除”都写明了恢复来源，且抽查属实。
- 没有任何文件被修改、移动或删除（复核 `git status` 与目录时间戳）。
- 被 `CLAUDE.md`、`AGENTS.md`、路线文件、考卷规格或思想谱系引用的路径，一律不得建议“可删除”。
- 分支的“未合并独有内容”数字可用 `git rev-list --count` 复现。
