# 梦漓仓库与工作树只读盘点（2026-12-20）

2026-12-20 · 按 [TASK_BRIEF_REPO_INVENTORY_20261220.md](TASK_BRIEF_REPO_INVENTORY_20261220.md) 与 [TASK_BRIEF_GEMINI_20261220.md](TASK_BRIEF_GEMINI_20261220.md) 执行 · **纯只读盘点，未做任何修改/移动/删除或 git 写操作**。

基线提交：`04c6afb7`（Lifecore 语言原型与 12-20 路线文档）、`cbbb181c`（共同考卷地基，当前 `HEAD`）。新路线判断依据：`CLAUDE.md`、`AGENTS.md`、`ROUTE_SEED_20261220.md`、`EXAM_AND_CURRICULUM.md`、`INSIGHTS_REGISTER_20261220.md`。

> **备注（受保护位置）**：`F:/` 下的身体存档、`C:/Users/85750/.codex/cgb_native_topology_20261116/`、`D:/mengli-oldhost-20261209/` 下的 `.pt` 与 `inheritance/*.zip` 均未打开内容，仅做路径与目录级汇总。

---

## 一、分支盘点（本地 20 + `ib-repo/*` 20 + `origin/*` 3 = 43 个引用）

> “未合并独有内容”中的 `+A/-B` 均相对主仓当前分支 `HEAD`（`codex/cgb-stage123-samebase-freeze-20261127` @ `cbbb181c`），由 `git rev-list --count HEAD..<ref>` 与 `git rev-list --count <ref>..HEAD` 计算，可直接复现。`origin` 指向 `fine-grain-vision.git`，`ib-repo` 指向 `information-boltzmann-v1.git`。

### 1.1 本地分支（20 条）

|位置|最新改动|内容一句话|谁引用|未合并独有内容|建议|理由|
|---|---|---|---|---|---|---|
|`codex/cgb-stage123-samebase-freeze-20261127`|2026-12-20 `cbbb181c`|当前主仓分支（含 `04c6afb7` + `cbbb181c`）|`CLAUDE.md`、任务说明|+0/-0（比 `ib-repo` 同名分支 `af105f1e` 超前 2 提交；工作区 759 项未提交）|现役保留|当前唯一现役开发主分支，且包含 2 个未推送基线提交与未提交工作。|
|`codex/mengli-third-body-20261208`|2026-12-09 `63ccbfaa`|三代因果身体（`unified_causal_body.py` 4268 行）与在线预演|`CLAUDE.md`、`ROUTE_SEED_20261220.md`、`INSIGHTS_REGISTER_20261220.md`|+25/-28（比 `ib-repo` 同名分支 `6d882781` 超前 1 提交未推送；工作树 2 项未提交）|只读保留（历史参照）|被三份核心文档引用为界膜对照实现，且存在 1 个未推送提交。|
|`research/lifecore-proof-value-confluence-20261215`|2026-12-17 `04c9d31e`|Lifecore 第一阶段 7/7 合同与最新收口分支|`CLAUDE.md`、`ROUTE_SEED_20261220.md`、`INSIGHTS_REGISTER_20261220.md`|+430/-2（与 `ib-repo` 同名分支一致；对应工作树 65 项未提交）|只读保留（历史参照）|被现役文档引用为第一阶段与不变量来源，且对应工作树有未提交现场。|
|`exp/old-body-16025-to-16351-20261207`|2026-12-07 `73136514`|一代旧体 16025→16351 长跑 runner 与健康监控|`ROUTE_SEED_20261220.md`、`INSIGHTS_REGISTER_20261220.md`|+1/-70（与 `ib-repo` 同名分支一致）|只读保留（历史参照）|被路线文档与谱系引用为旧体基线来源。|
|`research/language-causal-unified-body-20261207`|2026-12-08 `4f61d543`|二代 Iter 7（多视界潜预测、DSH Harness）|`CLAUDE.md`、`ROUTE_SEED_20261220.md`、`INSIGHTS_REGISTER_20261220.md`|+19/-28（与 `ib-repo` 同名分支一致）|只读保留（历史参照）|被核心文档引用为界膜与多视界目标起点。|
|`research/kanli-water-fire-foundation-20261207`|2026-12-07 `db9afefb`|坎离水火理论与 `CausalProcess[I,O]`|`INSIGHTS_REGISTER_20261220.md`（引 SHA `db9afefb`）|+9/-28（与 `ib-repo` 同名分支一致）|只读保留（历史参照）|谱系明确引用其提交结论（分道零饥饿等），不建议删除本地分支。|
|`codex/mengli-blueprint-body-20261208`|2026-12-08 `8bf4946b`|二代原生后继身体（多视界 −0.0438 见证）|`CLAUDE.md`、`ROUTE_SEED_20261220.md`、`INSIGHTS_REGISTER_20261220.md`|+20/-28（**无远端引用**，仅本地存在）|只读保留（历史参照）|被核心文档引用为 S0 起点，且无远端备份。|
|`codex/mengli-open-causal-body-20261207`|2026-12-07 `bf4628fe`|开放因果过程与在途替换原型|`INSIGHTS_REGISTER_20261220.md`|+9/-28（**无远端引用**，仅本地存在）|只读保留（历史参照）|谱系引用其定理与反例，且无远端备份。|
|`codex/mengli-single-gdn-20261207`|2026-12-08 `ca6e0b9a`|单 GDN 生命与 Doob 前缀重加权实验|`INSIGHTS_REGISTER_20261220.md`|+4/-28（**无远端引用**，仅本地存在）|只读保留（历史参照）|谱系 #79 引用，且无远端备份。|
|`claude/m-main-resume`|2026-10-15 `40536aa5`|早期果蝇脑分支（`E:/ib_main_wt` 检出）|`INSIGHTS_REGISTER_20261220.md` §10.3|+3/-422（**无远端引用**；工作树 1007 项未提交）|需用户判断|非梦漓主线但无远端备份且挂载活跃脏工作树。|
|`claude/nostalgic-taussig-60b772`|2026-10-15 `475608cc`|早期果蝇脑 `fly_bptt_learning` 分支|无（仅 `D:/视觉编码器测试/.claude/worktrees/...` detached 检出）|+1/-392（**无远端引用**，工作树干净）|需用户判断|仅本地存在，确认不再需要果蝇实验后可归档或删除。|
|`claude/rebirth-birth-scale`|2026-10-15 `d0bc31ce`|早期果蝇脑 birth-scale 回退分支|无|+2/-422（**无远端引用**，与 HEAD diff 0 文件变化）|需用户判断|无远端备份，虽与当前无关但须用户确认是否弃置。|
|`claude/writer-gain-ab`|2026-10-15 `f6c7813a`|早期果蝇脑 `writer_gain_ab` 对照分支|无|+2/-422（**无远端引用**，3 个文件独有）|需用户判断|无远端备份，需用户确认是否归档或弃置。|
|`codex/archive-stage123-20261128-124435`|2026-11-28 `f3abae1a`|Stage 1-2-3 冻结归档点|无|+0/-75（已被 17 个远端分支包含，含 `ib-repo/codex/cgb-stage123-samebase-freeze-20261127`）|可删除（可从远端或其他位置完整恢复）|完整包含于当前 `HEAD` 及远端 `ib-repo/codex/cgb-stage123-samebase-freeze-20261127`，可按 SHA `f3abae1a` 恢复。|
|`codex/cgb-physical-closure-20261022`|2026-11-25 `971b848c`|11-25 UI 修复与物理闭合里程碑|无|+0/-84（精确指向 `ib-repo/main` 与同名远端）|可删除（可从远端或其他位置完整恢复）|完整包含于 `HEAD`，且远端 `ib-repo/main` 与 `ib-repo/codex/cgb-physical-closure-20261022` 精确保存 `971b848c`。|
|`codex/information-boltzmann-v1`|2026-10-15 `0b80a660`|早期 cAMP 交接节点|无|+0/-378（被 19 个远端分支包含，含 `ib-repo/main`）|可删除（可从远端或其他位置完整恢复）|完整包含于 `HEAD` 及 `ib-repo/main`，可按 SHA `0b80a660` 恢复。|
|`codex/lifecore-native-confluence`|2026-12-15 `436e9f76`|Lifecore 中期合流快照|无|+80/-2（被远端 `ib-repo/research/lifecore-proof-value-confluence-20261215` 完整包含）|可删除（可从远端或其他位置完整恢复）|所有提交均已在远端 `ib-repo/research/lifecore-proof-value-confluence-20261215`（`04c9d31e`）历史中，可按 `436e9f76` 恢复。|
|`research/lifecore-cumulative-acceptance-20261215`|2026-12-16 `1af41493`|Lifecore 累计验收中期快照|无|+116/-2（被远端 `ib-repo/research/lifecore-cumulative-acceptance-20261215` `43961837` 完整包含）|可删除（可从远端或其他位置完整恢复）|落后于同名远端分支，全部提交可从 `ib-repo/research/lifecore-cumulative-acceptance-20261215` 恢复。|
|`feat/spatial-address-prior-champion`|2026-09-06 `a6f76a8c`|视觉切片冠军分支|无|+0/-677（精确指向 `origin/main`）|可删除（可从远端或其他位置完整恢复）|精确等于 `origin/main`（`a6f76a8c`）且已并入 `HEAD`，可从 `origin/main` 恢复。|
|`main`|2026-09-06 `a6f76a8c`|视觉仓主分支指针|无|+0/-677（精确指向 `origin/main`）|可删除（可从远端或其他位置完整恢复）|与 `origin/main` 完全一致且为 `HEAD` 祖先，但若需保留默认分支名可保留（无额外占用）。|

### 1.2 远端分支 `ib-repo/*`（20 条）与 `origin/*`（3 条）

|位置|最新改动|内容一句话|谁引用|未合并独有内容|建议|理由|
|---|---|---|---|---|---|---|
|`ib-repo/codex/cgb-stage123-samebase-freeze-20261127`|2026-12-14 `af105f1e`|主仓远端基线（落后本地 2 个基线提交）|`INSIGHTS_REGISTER_20261220.md`|+0/-2|现役保留|主仓对应远端跟踪分支，待用户授权推送 `04c6afb7`/`cbbb181c`。|
|`ib-repo/main`|2026-11-25 `971b848c`|梦漓远端默认分支|无|+0/-84|只读保留（历史参照）|远端默认分支指针，历史节点已在 `HEAD` 祖先链上。|
|`ib-repo/codex/cgb-physical-closure-20261022`|2026-11-25 `971b848c`|物理闭合阶段远端分支|无|+0/-84|只读保留（历史参照）|与 `ib-repo/main` 同指向 `971b848c`。|
|`ib-repo/codex/information-boltzmann-v1`|2026-10-10 `c41b919f`|介质线早期入库远端节点|无|+0/-614|只读保留（历史参照）|早期历史锚点（远端清理需另行授权）。|
|`ib-repo/codex/mengli-gcd-v8-v9-integration`|2026-12-06 `a14da287`|V8/V9 与 V1E 整合节点|无|+0/-63|只读保留（历史参照）|已并入主仓历史，远端保留只读。|
|`ib-repo/codex/mengli-gcd-v10-open-interface`|2026-12-06 `9a95386c`|V10 开放接口节点|无|+0/-62|只读保留（历史参照）|已并入主仓历史，远端保留只读。|
|`ib-repo/codex/mengli-gcd-v13-review`|2026-12-06 `04db08c1`|V13 动作研究节点|无|+0/-59|只读保留（历史参照）|已并入主仓历史，远端保留只读。|
|`ib-repo/codex/mengli-lifecore-atlas-review`|2026-12-06 `0dd61a35`|S01 综合与融合对照表节点|无|+0/-55|只读保留（历史参照）|已并入主仓历史，远端保留只读。|
|`ib-repo/codex/mengli-old-body-16351-review`|2026-12-07 `b21b9c16`|16351 生命周期审计与可回放见证|无|+4/-28|只读保留（历史参照）|含 4 个独有审计提交（21 文件），留作历史参照。|
|`ib-repo/codex/mengli-third-body-20261208`|2026-12-08 `6d882781`|三代远端备份（落后本地 1 提交）|`CLAUDE.md`、`INSIGHTS_REGISTER_20261220.md`|+24/-28|只读保留（历史参照）|三代界膜参考远端镜像。|
|`ib-repo/exp/old-body-16025-to-16351-20261207`|2026-12-07 `73136514`|一代旧体 runner 远端分支|`ROUTE_SEED_20261220.md`、`INSIGHTS_REGISTER_20261220.md`|+1/-70|只读保留（历史参照）|旧体源码锚点。|
|`ib-repo/experiment/v0-v13-predictive-carrier`|2026-12-07 `bb1078d5`|16351 预测载体独立复现实验|`INSIGHTS_REGISTER_20261220.md`|+2/-28|只读保留（历史参照）|谱系 #46 明确引用其结论与 Lean 见证。|
|`ib-repo/research/kanli-water-fire-foundation-20261207`|2026-12-07 `db9afefb`|坎离水火基础远端镜像|`INSIGHTS_REGISTER_20261220.md`|+9/-28|只读保留（历史参照）|谱系引用分支。|
|`ib-repo/research/language-causal-unified-body-20261207`|2026-12-08 `4f61d543`|二代 Iter 7 远端镜像|`CLAUDE.md`、`ROUTE_SEED_20261220.md`、`INSIGHTS_REGISTER_20261220.md`|+19/-28|只读保留（历史参照）|多视界起点远端镜像。|
|`ib-repo/research/lifecore-assembly-ledger-20261213`|2026-12-13 `6fd9ca79`|Lifecore 总装账本中期节点|无|+0/-19|只读保留（历史参照）|已并入主仓历史，远端保留只读。|
|`ib-repo/research/lifecore-cumulative-acceptance-20261215`|2026-12-17 `43961837`|Lifecore 累计验收远端分支|`INSIGHTS_REGISTER_20261220.md` §10.3|+187/-2|只读保留（历史参照）|含 187 个独有提交与 CI 工作流，历史证据。|
|`ib-repo/research/lifecore-native-checkpoint-material-20261215`|2026-12-15 `e2c4d11c`|LC14/18/19 原生检查点质料节点|无|+72/-2|只读保留（历史参照）|被 `04c9d31e` 包含，远端保留只读。|
|`ib-repo/research/lifecore-paid-substate-confluence-20261214`|2026-12-15 `faa362b2`|LC21 租约边界反例节点|无|+58/-2|只读保留（历史参照）|被 `04c9d31e` 包含，远端保留只读。|
|`ib-repo/research/lifecore-proof-value-confluence-20261215`|2026-12-17 `04c9d31e`|Lifecore 最新远端分支|`CLAUDE.md`、`ROUTE_SEED_20261220.md`、`INSIGHTS_REGISTER_20261220.md`|+430/-2|只读保留（历史参照）|第一阶段 7/7 合同远端镜像。|
|`ib-repo/research/unified-causal-matter-brief-20261207`|2026-12-07 `656e26b3`|天地共生成研究简报分支|无|+7/-28|只读保留（历史参照）|含 7 个独有文档提交，远端只读保留。|
|`origin/main`|2026-09-06 `a6f76a8c`|视觉仓 `fine-grain-vision` 主分支|无|+0/-677|只读保留（历史参照）|异仓（视觉实验），与梦漓无关，勿混动。|
|`origin/docs/native-slice-mot-vlm`|2026-08-05 `caf02ce3`|视觉仓 VLM 文档分支|无|+0/-690|只读保留（历史参照）|异仓分支，只读保留。|
|`origin/feat/native-slice-mot-vlm`|2026-08-05 `52db189d`|视觉仓 VLM 语料门控分支|无|+8/-689|只读保留（历史参照）|异仓分支，含 8 个独有提交。|

---

## 二、工作树与仓外目录盘点

|位置|最新改动|内容一句话|谁引用|未合并独有内容|建议|理由|
|---|---|---|---|---|---|---|
|`D:/information-boltzmann-v1`（9.6 GiB / 63,937 文件）|2026-12-20 `cbbb181c`|现役主仓（考卷、路线、种子原型、数据、Lean）|`CLAUDE.md`、`AGENTS.md`|759 项未提交（`-uall` 17,381 文件）|现役保留|当前唯一现役开发主工作树。|
|`D:/ib-codex-worktrees/lifecore-native-confluence/information-boltzmann-v1`（634.2 MiB / 9,959 文件）|2026-12-17 `04c9d31e`|Lifecore 研究工作树（含 12-18/19 未提交 `DAY_ONE` 等）|`CLAUDE.md`、`INSIGHTS_REGISTER_20261220.md`、任务三来源|65 项未提交（含 `lifecore_assembly/` 10 项、`lifecore_kernel/` 7 项、`LifecoreLanguageUse.lean` 等）|只读保留（历史参照）|已停作身体开发，但有 65 项未提交研究现场且被现役文档引用。|
|`D:/ib-codex-worktrees/mengli-third-body/information-boltzmann-v1`（348.9 MiB / 6,841 文件）|2026-12-09 `63ccbfaa`|三代工作树（`codex/mengli-third-body-20261208`）|`INSIGHTS_REGISTER_20261220.md`|2 项未提交（台账 + `oldhost_refactors/`）+ 1 个未推送提交|只读保留（历史参照）|界膜对照参考且存在未推送提交与未提交目录。|
|`D:/视觉编码器测试`（5.3 GiB / 68,070 文件）|2026-09-06 `a6f76a8c`|独立视觉 MoT 实验工作树（`main`）|`INSIGHTS_REGISTER_20261220.md` §10.3|187 项未提交|需用户判断|非梦漓工作树，严禁混动；由用户按视觉项目单独管理。|
|`D:/视觉编码器测试/.claude/worktrees/nostalgic-taussig-60b772`（3.6 GiB / 2,739 文件）|2026-10-15 `475608cc`|早期果蝇脑 detached HEAD 工作树|无|0 项未提交（对应本地分支 `claude/nostalgic-taussig-60b772` +1/-392 无远端）|需用户判断|占 3.6 GiB 且干净，但所指提交无远端备份，须用户决定是否归档后移除工作树。|
|`E:/ib_main_wt`（5.9 GiB / 2,695 文件）|2026-10-15 `40536aa5`|早期果蝇脑工作树（`claude/m-main-resume`）|`INSIGHTS_REGISTER_20261220.md` §10.3|1,007 项未提交|需用户判断|非梦漓主线但有 1,007 项未提交现场，须用户确认后处理。|
|`D:/mengli-oldhost-20261209`（2.0 GiB / 5,634 文件）|2026-12-20（目录含 `16025.pt`/`16351.pt` 等）|一代旧体非 Git 工作目录（Astra 维护）|`CLAUDE.md`、`ROUTE_SEED_20261220.md`、`INSIGHTS_REGISTER_20261220.md`、`TO_ASTRA_ARCHITECTURE_20261220.md`|非 Git；含 `.pt` 与 `inheritance/*.zip`（未打开）|现役保留（Astra 进行中）|旧体基线与考卷适配器目录，保护条款明确禁止覆盖。|
|`D:/oldhost-before03-fna82lei`（146.2 KiB / 3 文件）|目录检查|旧体审核前快照（3 个 `scripts/ib_local/*.py`）|无|非 Git，仅 3 个旧快照文件|可归档（打包后移出现役树）|极小一次性审阅快照，无现役引用。|
|`D:/oldhost-review-se41jlim`（583.6 KiB / 29 文件）|目录检查|旧体审阅临时副本（5 个 `.lean`、`scripts/`、`tests/`）|无|非 Git，29 个副本文件|可归档（打包后移出现役树）|一次性旧体审阅副本，打包归档可保留溯源。|
|`D:/tmp_lifecore`（32.5 MiB / 454 文件）|目录检查|pytest 临时输出目录（仅 `pytest-of-85750/`）|无|非 Git，临时测试残留|需用户判断|纯 pytest 临时目录，无远端恢复来源但可安全清理（待用户拍板）。|
|`D:/ib-project-temp`（11.9 GiB / 32,204 文件）|目录检查|历史临时运行产物 178 项（`root-gpt-*` 1.3 GiB、`contact*`/`combined*` 各 ~295 MiB）|无|非 Git，大体积运行快照/临时数据库|需用户判断|占用磁盘最大（11.9 GiB），清理前须确认是否有唯一复现存档。|
|`D:/ib-experiment-archive`（5.4 GiB / 8,982 文件）|2026-12-15（含 `ClaudeCleanupBackup/20261215-122804` 与 `mengli-s19-isolated-reply-14106-20261202`）|历史清理备份与 S19 隔离运行归档|无|非 Git，已是外部归档目录|只读保留（历史参照）|外部归档备份本身，不作为现役树清理。|

---

## 三、主仓顶层目录与代码目录

|位置|最新改动|内容一句话|谁引用|未合并独有内容|建议|理由|
|---|---|---|---|---|---|---|
|`scripts/exam/`（80.3 KiB / 8 文件）|2026-12-20 `cbbb181c`|共同考卷实现（账本、界膜、世界、检查器、运行器、身体宿主）|`EXAM_AND_CURRICULUM.md`、`ASTRA_GENERATIVE_KERNEL_SPEC_20261220.md`、`TO_ASTRA_ARCHITECTURE_20261220.md`|干净（属 `cbbb181c` 基线）|现役保留|基线 `cbbb181c` 核心代码（Claude 负责）。|
|`scripts/ib_local/lifecore_*` + `s1.life` + `s1.py`（10 文件）|2026-12-20 `04c6afb7` + 未提交|Lifecore 源语言与执行内核、Astra S1 原型|`CLAUDE.md`、`AGENTS.md`、`ROUTE_SEED_20261220.md`、`ASTRA_GENERATIVE_KERNEL_SPEC_20261220.md`|`lifecore_language_runtime.py` 已改（+198/-?）；`s1.life`/`s1.py` 未跟踪|现役保留（Astra 进行中）|共同底座与 Astra S1 活跃开发文件。|
|`scripts/ib_local/mengli_harness/`|2026-12 历史|一代/二代 DSH 界膜与网页观测 Harness|旧体线与历史文档|干净（含浏览器测试 artifact 文件）|只读保留（历史参照）|二代界膜接口参考，但非新考卷运行器；勿混动网页观测依赖。|
|`scripts/ib_local/` 其余 649 个文件（`train_*` 49、`audit_*` 91、`test_*` 9、其他 500）|2026-12 前为主|历史训练、审计与实验脚本（合计 `scripts/ib_local/` 101.5 MiB / 2,069 文件含缓存）|`CLAUDE.md` 笼统指向 `scripts/ib_local/`|7 个 `train_*` 已改（删约 31–42 行）|可归档（打包后移出现役树）|旧实验脚本不再驱动新路线，但改动过的 7 个训练脚本需先确认是否弃置/提交。|
|`scripts/witness/lifecore_kernel/`（1.8 MiB / 53 文件）|2026-12-14 `af105f1e`|Lifecore 内核停产基线代码|`TO_ASTRA_ARCHITECTURE_20261220.md`（历史参照）|干净|只读保留（历史参照）|内核已停作身体开发，保留作不变量提取与对照参照。|
|`scripts/witness/v_gob/`（840.9 KiB / 116 文件）|2026-12-13 `da3772a1`|V_GOB 12-12/13 有限见证脚本|无直接代码导入（文档引用结论）|干净|只读保留（历史参照）|历史有限见证复现脚本。|
|`scripts/witness/*continuations*.py` + `independent_distinctions.py`（5 文件）|未跟踪|未提交的续体/区分见证脚本（合计 ~15.7 KiB）|无|5 个未跟踪 `.py`|需用户判断|未提交研究脚本，须核实归属后决定提交或归档。|
|`scripts/witness/` 其余 38 个顶层脚本（含 `ecosphere_*`、`clo*`、`organization_*`、`use_time*` 等）|2026-10 至 12-13|历史数学/生态/组织见证脚本（整个 `scripts/witness/` 3.4 MiB / 223 文件）|`CLAUDE.md` §六笼统列出|干净|可归档（打包后移出现役树）|旧见证脚本已沉淀入谱系与 Lean，可按主题归档。|
|`scripts/` 顶层脚本（517 文件，含 `run_lifecore_language.py`）|2026-12-20 `04c6afb7` 及历史|含基线入口 `run_lifecore_language.py` 及 516 个历史实验/抓取/迁移脚本|`run_lifecore_language.py` 属 `04c6afb7` 基线|干净|现役保留（`run_lifecore_language.py`）/ 可归档（其余旧脚本）|基线脚本保留；其余 516 个历史脚本无现役调用，可归档。|
|`scripts/archive/`（244.9 KiB / 36 文件）与 `scripts/legacy/`（614.6 KiB / 70 文件）|2026-12-05 / 未跟踪|已归档旧脚本与未跟踪遗留副本|无|`legacy/` 未跟踪（被 `.gitignore` 忽略或未入库）|可归档（打包后移出现役树）|历史遗留脚本，打包移出可大幅降低检索噪声。|
|`scripts/ib/`（12.2 MiB / 1,018 文件）|2026-10-31 `14416046`|早期果蝇脑与信息玻尔兹曼旧脚本|无|干净|可归档（打包后移出现役树）|与新考卷/种子路线无关。|
|`scripts/maintenance/`（39.7 KiB / 10 文件）、`scripts/robot_pet/`（108.3 KiB / 9 文件）、`scripts/world/`（12.6 KiB / 2 文件）、`scripts/cuda_int_matmul/`（0 B）|2026-10 至 11-24|维护工具、早期机械宠物、旧世界与空目录|无|干净（`cuda_int_matmul/` 空）|可归档（打包后移出现役树）|无现役引用；空目录可一并清理。|
|`information_boltzmann/`（31.2 MiB / 1,040 文件）|2026-12-05 `eae34919` + 未提交|核心历史包（含果蝇/GDN/评估）|`CLAUDE.md`、`AGENTS.md`、`tests/test_lifecore_language.py` 等|`evaluation.py` 有未提交修改（+75 行）|现役保留|被现役规则与测试路径引用，且 `evaluation.py` 有未提交改动。|
|`fine_grain/`（2.3 MiB / 182 文件）|2026-10-31 `14416046`|视觉切片实验包（Transolver/Native MoT）|`CLAUDE.md` §六|干净|只读保留（历史参照）|虽非梦漓主线，但在仓库根目录与 `CLAUDE.md` 共存，保留原状勿混删。|
|`tests/test_exam_foundation.py`（1 文件）|2026-12-20 `cbbb181c`|考卷地基 23 项测试|`EXAM_AND_CURRICULUM.md`、`ASTRA_GENERATIVE_KERNEL_SPEC_20261220.md`|干净|现役保留|属 `cbbb181c` 基线。|
|`tests/test_lifecore_language.py` + `tests/test_lifecore_contact.py`（2 文件）|2026-12-20 `04c6afb7` + 未提交|Lifecore 源语言与接触测试|`ASTRA_GENERATIVE_KERNEL_SPEC_20261220.md`|`test_lifecore_language.py` +106 行；`test_lifecore_contact.py` 未跟踪|现役保留（Astra 进行中）|属 `04c6afb7` 基线及 Astra 活跃开发测试。|
|`tests/` 其余 681 文件（`test_lifecore*` 18、`test_cgb/mengli/ib/gdn` 71、`test_fly*` 76、视觉/其他 516；总 28.7 MiB / 1,853 文件含缓存）|2026-10 至 12-14|历史各代/果蝇/视觉测试集合|无（仅旧体/内核线按需跑）|干净|可归档（打包后移出现役树）|新考卷与种子线不再运行这些旧测试，可按域分包归档（或保留只读）。|
|`lean/CGBAxioms/`（842.0 MiB / 2,847 文件）|2026-12-14 `af105f1e`|Lean 4 形式化工程与 `.lake` 构建缓存|`CLAUDE.md`、`AGENTS.md`、`INSIGHTS_REGISTER_20261220.md`|干净（主要体积来自缓存）|现役保留|第一类不变量形式化规格所在位置（数学线产出地）。|
|`lean/纯粹数学模型/`（1.2 GiB / 16,819 文件）|2026-12-13 `ed4ab748` + 大量未跟踪|14 份综合 `.md` + 200 份 `.zip` 原包 + `解压/`（660.6 MiB）+ `合卷/`（292.5 MiB）+ `研究中/`（9.1 MiB）+ `补充原件/`（112.1 KiB）|`INSIGHTS_REGISTER_20261220.md`、任务三 `UNIFICATION.zh.md`|720 项未跟踪（`-uall` 15,624 文件）|只读保留（历史参照）|含 `UNIFICATION.zh.md` 及 V0–V21/GOB 原包，需先将关键 `.md`/`.zip` 归档或决定入库，再清理重复解压件。|
|`configs/`（67.3 KiB / 43 文件）|2026-12-05 `eae34919`|历史实验配置|无|干净|可归档（打包后移出现役树）|体积小，无现役引用。|
|`external/TinyRecursiveModels` + `external/grh-lean-main/`（合计 47.2 MiB / 1,668 文件）|2026-09-20 `aea30823` / 未跟踪|外部参考仓子模块与未跟踪 Lean 参考仓|无|`TinyRecursiveModels` 子模块脏；`grh-lean-main/` 未跟踪（1,614 文件）|需用户判断|均未被新路线引用，清理前须确认外部仓来源与是否还有参考价值。|
|`present/`（122.2 MiB / 394 文件）、`research/`（8.7 MiB / 65 文件）、`showcase/`（1.4 MiB / 8 文件）、`ts_connectome/`（41.1 KiB / 8 文件）|2026-10 至 12-14|演示前端、历史研究脚本、展示、果蝇 connectome 工具|无|干净|可归档（打包后移出现役树）|体积合计约 132 MiB，均无现役路线引用。|
|`scratch/`（105.2 MiB / 510 文件）、`artifacts/`（43.5 MiB / 27 文件）、`.venv/`（868.5 MiB / 29,567 文件）|未跟踪|本地临时运行现场、制品、CPU Python 虚拟环境|`.venv` 为 `CLAUDE.md` §六注明的 CPU 环境；`scratch/agent_todo` 为 `AGENTS.md` 工具路径|未跟踪（多为本地忽略目录）|需用户判断|`.venv` 建议保留；`scratch/` 与 `artifacts/` 需核实是否有唯一恢复线索后再清。|
|根目录杂项（`heic0307a.tif` 147.9 MiB、`run_arms_bcd_3000.log`、`research_tree.json`、`优化器升级.txt`、`mini_cns.npz`、`MUJOCO_LOG.TXT`、`hang_trace.log`、`probe_out.log`、`_pending_weight_cleanup/`）|混杂|大测试图、旧日志、优化器笔记、空目录|`research_tree.json` 为历史研究树|多个未跟踪文件|需用户判断|`heic0307a.tif`（147.9 MiB）疑为视觉测试原图；其余旧日志确认后可清。|

---

## 四、主仓 `docs/` 与 `results/published/`

|位置|最新改动|内容一句话|谁引用|未合并独有内容|建议|理由|
|---|---|---|---|---|---|---|
|`docs/information_boltzmann/` 2026-12-20 现役文档（8 份：`ROUTE_SEED`、`EXAM_AND_CURRICULUM`、`INSIGHTS_REGISTER`、`LIFECORE_LANGUAGE`、`TO_ASTRA_ARCHITECTURE`、`TASK_BRIEF_REPO_INVENTORY`、`TASK_BRIEF_GEMINI`、`ASTRA_GENERATIVE_KERNEL_SPEC`）|2026-12-20 `04c6afb7`/`cbbb181c` + 未提交|新路线、考卷规格、83 条思想谱系、内核规格与任务说明|`CLAUDE.md`、`AGENTS.md` 全面引用|`ASTRA_GENERATIVE_KERNEL_SPEC` 有修改；`TASK_BRIEF_GEMINI` 未跟踪|现役保留（其中 `ASTRA_GENERATIVE_KERNEL_SPEC` 为 Astra 进行中）|项目当前唯一路线与合同文件集合。|
|`docs/information_boltzmann/rules_archive/`（36.1 KiB / 2 文件）|2026-12-20 `04c6afb7`|12-20 之前的 `AGENTS.md`/`CLAUDE.md` 归档|`CLAUDE.md`、`AGENTS.md`|干净|现役保留|属 `04c6afb7` 基线且被新规则明确溯源。|
|`docs/information_boltzmann/examples/`（3.1 KiB / 3 文件）|2026-12-20 `04c6afb7` + 未跟踪|`.life` 源语言示例（含未跟踪 `continuation.life`）|`ROUTE_SEED_20261220.md`、任务说明|`continuation.life` 未跟踪|现役保留（Astra 进行中）|基线示例及 Astra 正在推进的新示例。|
|`docs/information_boltzmann/CGB_CURRENT_STATE_AND_RESEARCH_LEDGER.md` 等 `CGB_*` 核心/索引文档（顶层 431 文件）|2026-12-20 修改（台账 +4 行）|主研究台账、证明索引、联合动力学、公理等|`CLAUDE.md`、`AGENTS.md`、`INSIGHTS_REGISTER_20261220.md`|主台账有 4 行未提交增量；`CGB_THIRD_BODY_DESIGN_20261208.md` 未跟踪|只读保留（历史参照；主台账为现役保留）|台账仍为唯一结论台账，且核心大文件被思想谱系广泛引用。|
|`docs/information_boltzmann/V_GOB_*`（33 篇）|2026-12-12/13|V_GOB 专题全部 33 篇研究文档|`INSIGHTS_REGISTER_20261220.md`|干净|只读保留（历史参照）|被谱系 #1–#83 广泛引用的原始洞见文档。|
|`docs/information_boltzmann/lifecore_assembly/`（332.4 KiB / 14 文件）|2026-12-14 `af105f1e` + 未跟踪|总装账本与审阅文档|`INSIGHTS_REGISTER_20261220.md`|`RENEWAL_REVIEW_20261214.md` 未跟踪|只读保留（历史参照）|记录 LC 历史证据与负结果（#31、#35 等）。|
|`docs/information_boltzmann/lifecore_atlas/`、`lifecore_reduction/`、`CGB_THEOREMS/`、`archive/`、`history/`|2026-11 至 12-13|历史图谱、归约账本、定理摘要、归档|部分被谱系间接引用|干净|只读保留（历史参照）|体积均小（共 <3 MiB），留作历史查阅。|
|`docs/information_boltzmann/FLY_*`（109 文件）|2026-10|早期果蝇脑文档|无|干净|可归档（打包后移出现役树）|与新考卷/种子路线无关。|
|`docs/` 顶层视觉/CBIM/旧 PDF/arXiv/Adam（`docs/` 总 37.1 MiB / 1,006 文件）|混杂|视觉/CBIM 文档、未跟踪论文包（`arXiv-*`、`2603.19312v1.pdf`）、`Adam改进名称查询*`（9.7 MiB）、`MengLi_Lifecore_Body_Synthesis.md`|`MengLi_Lifecore_Body_Synthesis.md` 被 `INSIGHTS_REGISTER_20261220.md` 引用|54 项未跟踪（含 `Adam改进名称查询_files/` 52 文件）|只读保留（`MengLi_Lifecore_Body_Synthesis.md`）/ 可归档（其余）|仅合成文档被谱系引用；其余外部网页/PDF 占 ~19 MiB 无现役引用。|
|`results/published/`（221.2 MiB / 2,207 文件）|2026-12-14 `af105f1e` + 未跟踪|可复现结果摘要 JSON、图表与 2 个清理证据目录|`CLAUDE.md`、`AGENTS.md` §六|6 项未跟踪（2 个 `cleanup_evidence_*` 目录 + 4 个 `mengli_*` JSON）|只读保留（历史参照）|被规范列为可复现摘要位置，未跟踪的 4 个实测 JSON 建议先归档或提交。|
|`results/` 顶层未跟踪日志（约 18 MiB / 181 文件）|未跟踪|历史运行 stdout/stderr 日志与早期诊断 JSON|无|未跟踪（被忽略或临时）|需用户判断|纯历史运行日志，无远端恢复来源，可按需归档/删除。|

---

## 五、主仓未提交改动汇总（`git status --porcelain` 共 759 项 / `-uall` 共 17,381 文件）

> `git status --porcelain`（默认折叠未跟踪目录）精确为 **759 项**：`14` 项已跟踪修改（无暂存，`M` 标记系 `ASTRA_GENERATIVE_KERNEL_SPEC_20261220.md` 处于已暂存区？核实：1 项 `M ` 已暂存修改 `ASTRA_GENERATIVE_KERNEL_SPEC_20261220.md` + 14 项 ` M` 工作区修改 = **15 项已跟踪修改**）+ **744 项未跟踪**。按目录归类如下：

### 5.1 按目录汇总

|位置|最新改动|内容一句话|谁引用|未合并独有内容|建议|理由|
|---|---|---|---|---|---|---|
|`lean/纯粹数学模型/`（720 项，`-uall` 15,624 文件）|未跟踪|14 份综合 `.md` + 200 份 `.zip` 原包 + 解压件/补充件|任务三、`INSIGHTS_REGISTER_20261220.md`|720 项未跟踪（占全仓脏项 **94.9%**）|只读保留（历史参照）|包含 `UNIFICATION.zh.md` 与 V/GOB 原件；建议只入库关键 `.md` 与原 `.zip` 或外迁归档，不对 `解压/` 全量入库。|
|`scripts/ib_local/`（10 项：8 修改 + 2 未跟踪）|未提交|`lifecore_language_runtime.py` (+198 行)、`s1.life`/`s1.py`、7 个 `train_*` 脚本删减|`ASTRA_GENERATIVE_KERNEL_SPEC_20261220.md`|8 修改 + 2 未跟踪|现役保留（Astra 进行中：`lifecore_language_runtime.py`/`s1.*`）；需用户判断（7 个 `train_*`）|Astra 活跃改动保护不动；7 个旧训练脚本修改须用户确认原因。|
|`docs/information_boltzmann/`（6 项：2 修改 + 4 未跟踪）|未提交|`ASTRA_GENERATIVE_KERNEL_SPEC`（已暂存修改）、台账 (+4 行)、`TASK_BRIEF_GEMINI`、`CGB_THIRD_BODY_DESIGN`、`examples/continuation.life`、`RENEWAL_REVIEW_20261214`|`CLAUDE.md`、`INSIGHTS_REGISTER_20261220.md`|2 修改 + 4 未跟踪|现役保留（Astra 进行中：内核规格/`continuation.life`；其余为现役保留/只读保留）|全部为近期核心研究文档或活跃任务说明。|
|`results/published/`（6 项未跟踪）|未提交|`cleanup_evidence_20261129/`、`cleanup_evidence_20261204/`、4 个 `mengli_*contact*/cut.json`|`CLAUDE.md` §六|6 项未跟踪|只读保留（历史参照）|清理证据与实验结果 JSON，应先提交或外迁归档。|
|`scripts/witness/`（5 项未跟踪）|未提交|`continuation_need.py`、`discovered_continuations.py`、`independent_distinctions.py`、`learned_continuations.py`、`optional_continuations.py`|无|5 项未跟踪|需用户判断|未提交见证脚本，清理前须核实是否有独有结果。|
|`tests/`（2 项：1 修改 + 1 未跟踪）|未提交|`test_lifecore_language.py` (+106 行)、`test_lifecore_contact.py`|`ASTRA_GENERATIVE_KERNEL_SPEC_20261220.md`|1 修改 + 1 未跟踪|现役保留（Astra 进行中）|与 Astra 源语言/接触开发配套。|
|`information_boltzmann/evaluation.py`（1 项修改）|未提交|评估模块新增 75 行|`CLAUDE.md`、`tests/`|1 修改（+75 行）|需用户判断|影响现役共享包，须确认作者与是否合入。|
|`pyproject.toml` + `requirements.txt`（2 项修改）|未提交|两处均移除 `scipy>=1.11` 依赖声明|项目打包配置|2 修改（-2 行）|需用户判断|疑似误改（当前环境仍有 `scipy 1.15.3`），应核实后再决定恢复或提交。|
|`external/TinyRecursiveModels` + `external/grh-lean-main/`（2 项）|未提交|子模块脏态 + 1,614 文件未跟踪外部仓|无|2 项|需用户判断|与新路线无直接依赖。|
|`docs/Adam改进名称查询*`（3 项）+ `优化器升级.txt`（1 项）|未提交|浏览器保存的问答网页（52 资源文件）与优化器文本笔记|无|4 项未跟踪|可归档（打包后移出现役树）|参考阅读笔记，移出仓库不影响任何代码或文档链接。|

### 5.2 有价值的研究产物（清理前须先提交或归档）

1. **Astra 正在开发的 S1/内核改动（优先保护，勿动）**：`scripts/ib_local/lifecore_language_runtime.py`、`scripts/ib_local/s1.life`、`scripts/ib_local/s1.py`、`docs/information_boltzmann/ASTRA_GENERATIVE_KERNEL_SPEC_20261220.md`（已暂存修改）、`docs/information_boltzmann/examples/continuation.life`、`tests/test_lifecore_language.py`、`tests/test_lifecore_contact.py`。
2. **核心文档与任务说明**：`docs/information_boltzmann/TASK_BRIEF_GEMINI_20261220.md`、`docs/information_boltzmann/CGB_CURRENT_STATE_AND_RESEARCH_LEDGER.md`（+4 行）、`docs/information_boltzmann/CGB_THIRD_BODY_DESIGN_20261208.md`、`docs/information_boltzmann/lifecore_assembly/RENEWAL_REVIEW_20261214.md`、`docs/MengLi_Lifecore_Body_Synthesis.md`。
3. **可复现证据与见证脚本**：`results/published/mengli_contact16351_v4.json`、`mengli_joint1_contact.json`、`mengli_joint3_contact.json`、`mengli_joint3_cut.json`、`results/published/cleanup_evidence_20261129/`、`results/published/cleanup_evidence_20261204/`、`scripts/witness/*continuations*.py`、`scripts/witness/independent_distinctions.py`。
4. **数学原件与综合文档**：`lean/纯粹数学模型/` 根下 14 份 `.md`（含 `UNIFICATION.zh.md`、`Compact-V21.10.md`、`FINAL_CONTRACT.zh.md`）及 200 份原始 `.zip`（`298.3 MiB`）——原件应外迁备份或分批归档，而非直接删除。

---

## 六、大目录磁盘占用（精确字节扫描）

|位置|最新改动|内容一句话|谁引用|未合并独有内容|建议|理由|
|---|---|---|---|---|---|---|
|`data/malecns_v1/`（4.6 GiB / 178 文件）|2026-10|果蝇脑连接组数据（占 `data/` 5.8 GiB 的 79%）|无（仅旧果蝇实验）|本地大文件（不在 Git）|可归档（打包后移出现役树）|与新考卷/种子路线无关，移至外部存储可立即腾出 4.6 GiB。|
|`data/gpt2_model.safetensors`（522.7 MiB / 1 文件）|本地文件|GPT-2 权重文件|无|本地大文件|需用户判断|与 UTF-8 字节考卷无关，确认无旧实验依赖后可归档或删除。|
|`data/harness/`（264.0 MiB / 778 文件）|历史运行|DSH Harness 历史测试夹具与运行记录|旧体/二代历史|本地文件|可归档（打包后移出现役树）|包含大量历史 test fixture 目录，可整体冷备。|
|`data/sudoku-extreme-1k-aug-100/`（125.8 MiB / 13 文件）+ `smoke`（35.7 KiB）|历史数据|数独基准数据集|无|本地文件|可归档（打包后移出现役树）|无现役引用。|
|`data/ib_owt_gpt2*`（共 87.4 MiB）+ `data/material_owt_domains_20261028/`（62.6 MiB）+ `data/pretrained_embeddings_owt_128d.pt`（73.6 MiB）|历史数据|GPT-2 token ID 数组与旧预训练嵌入|考卷文档明记“不用”|本地文件|可归档（打包后移出现役树）|本机无 BPE 表且考卷改用纯 UTF-8 字节。|
|`data/cgb_chinese_stories_20261124/`（39.9 MiB）、`cgb_bilingual_dialogue_20261124/`（18.9 MiB）、`cgb_chinese_prose_science_20261125/`（10.0 MiB）、`cgb_chinese_gentle_prose_20261126/`（1.3 MiB）、`cgb_early_english_reader_20261204/`（121.8 KiB）|2026-11/12|考卷语料原始来源（合计 ~70.2 MiB）|任务二 `prepare.py`、`EXAM_AND_CURRICULUM.md`|本地文件（非 Git）|现役保留|新考卷 `data/exam_corpus_20261220/` 的唯一溯源原件。|
|`data/cgb_chinese_natural_20261124/`（10.3 MiB / 3 文件）|2026-11-24|繁体中文语料（manifest 误标简体）|考卷文档明记“不用”|本地文件|可归档（打包后移出现役树）|新考卷明确排除。|
|`data/ib_owt_10000/`（0 B）+ `cgb_english_clean_prose_20261125/`、`cgb_english_dialogue_20261128/`、`cgb_natural_text_20261115/`、`eval/`（全 0 B）|空目录|空数据占位目录|`CLAUDE.md` 点名 `data/ib_owt_10000` 为空|空|只读保留（历史参照：`ib_owt_10000`）/ 需用户判断（其余空目录）|`ib_owt_10000` 被 `CLAUDE.md` 引用作历史不可复现说明，不建议删除。|
|`data/cgb_eval_lambada/`（1.0 MiB）+ `data/ib_smoke/`（7.8 KiB）|历史评测|LAMBADA 验证集与极小字节烟测|无|本地文件|可归档（打包后移出现役树）|体积很小，无现役依赖。|
|`lean/CGBAxioms/`（842.0 MiB / 2,847 文件）|2026-12-14|Lean 4 证明工程与构建缓存|`CLAUDE.md`、`AGENTS.md`|干净|现役保留|现役 Lean 规格目录（若需减重可清 `.lake` 后重编）。|
|`lean/纯粹数学模型/解压/`（660.6 MiB / 14,367 文件）|2026-12-13 `ed4ab748` + 未跟踪|原始 zip 的重复解压目录|`INSIGHTS_REGISTER_20261220.md` §10.2|大量未跟踪|可归档（打包后移出现役树）|其上游 `.zip`（298.3 MiB）仍在同级目录，建议核对 SHA-256 后移出重复解压件。|
|`lean/纯粹数学模型/合卷/`（292.5 MiB / 2,199 文件）|2026-12-13 `ed4ab748` + 未跟踪|合卷文档与源码副本|无直接代码引用|部分未跟踪|可归档（打包后移出现役树）|历史合卷归档。|
|`D:/ib-project-temp/`（11.9 GiB / 32,204 文件）|外部临时目录|178 个历史临时运行目录|无|非 Git，外部最大占用|需用户判断|清理前建议抽查 `root-gpt-*`、`combined-*`、`contact*` 是否已有 `results/published/` 摘要。|
|`D:/ib-experiment-archive/`（5.4 GiB / 8,982 文件）|2026-12-15|外部归档目录（含 `ClaudeCleanupBackup`）|无|非 Git|只读保留（历史参照）|备份目录本身。|
|`.venv/`（868.5 MiB / 29,567 文件）|本地环境|CPU Python 虚拟环境|`CLAUDE.md` §六|未跟踪|现役保留|项目 CPU 环境，删后需联网重装（当前禁止）。|

---

## 七、建议汇总

> 为避免主仓总体积（9.6 GiB）与子目录重复计算，下表分别列出“分支引用数”与“目录/外部项占用”。

|建议类别|分支数（43）|主仓目录/文件组|仓外目录/工作树|主仓磁盘（近似去重）|仓外磁盘|
|---|---:|---:|---:|---:|---:|
|**现役保留**（含 Astra 进行中）|2|11 组（含 `scripts/exam/`、`lifecore_*`、2026-12-20 文档、考卷源语料、`lean/CGBAxioms/`、`information_boltzmann/`、`.venv/`）|2（主仓、`D:/mengli-oldhost-20261209`）|~1.8 GiB（含 `CGBAxioms`、`.venv`、考卷源）|~2.0 GiB（不含主仓本身，防双算）|
|**只读保留（历史参照）**|30（8 本地 + 19 `ib-repo` + 3 `origin`）|8 组（`mengli_harness/`、`lifecore_kernel/`、`v_gob/`、`lean/纯粹数学模型` 核心、`CGB_*`/`V_GOB_*`/`lifecore_assembly/`、`results/published/`、`fine_grain/`、`data/ib_owt_10000/`）|3（`lifecore-native-confluence`、`mengli-third-body`、`D:/ib-experiment-archive`）|~0.55 GiB|~6.4 GiB|
|**可归档（打包后移出现役树）**|0|15 组（`malecns_v1` 4.6 GiB、`解压/`+`合卷/` 0.95 GiB、`data/` 其余历史集 ~0.55 GiB、`scripts/` 旧脚本/`present`/`research` 等 ~0.27 GiB、`docs/` 旧 PDF/Adam/FLY ~0.02 GiB）|2（`D:/oldhost-before03-fna82lei`、`D:/oldhost-review-se41jlim`）|~6.4 GiB|~0.7 MiB|
|**可删除（可从远端或其他位置完整恢复）**|7（全部为本地已备份分支）|0（**严禁把未备份本地目录标可删除**）|0|0 B|0 B|
|**需用户判断**|4（本地 `claude/*` 无远端）|6 组（`data/gpt2_model.safetensors` 522.7 MiB、`scratch/` 105.2 MiB、`artifacts/` 43.5 MiB、`external/` 47.2 MiB、`heic0307a.tif` 147.9 MiB、未提交杂项/空目录/`results/` 旧日志）|4（`D:/视觉编码器测试` 5.3 GiB、detached worktree 3.6 GiB、`E:/ib_main_wt` 5.9 GiB、`D:/ib-project-temp` 11.9 GiB、`D:/tmp_lifecore` 32.5 MiB，共 5 项）|~0.88 GiB|~26.7 GiB|

---

## 八、风险项

1. **主仓存在 2 个未推送基线提交 + 759 项未提交改动**：`codex/cgb-stage123-samebase-freeze-20261127`（`cbbb181c`）超前 `ib-repo` 同名分支 `af105f1e` 2 个提交，且工作区包含 Astra 正在修改的 `lifecore_language_runtime.py`、`s1.life`、`s1.py`、已暂存的 `ASTRA_GENERATIVE_KERNEL_SPEC_20261220.md` 等。
2. **多条本地分支无远端备份**：`codex/mengli-blueprint-body-20261208`（+20，**被核心文档引用为 S0 起点**）、`codex/mengli-open-causal-body-20261207`（+9）、`codex/mengli-single-gdn-20261207`（+4）、以及 4 条 `claude/*` 果蝇脑分支均无远端引用。
3. **三代工作树有未推送提交与未提交改动**：`D:/ib-codex-worktrees/mengli-third-body/information-boltzmann-v1`（`63ccbfaa`）超前远端 `6d882781` 1 个提交，且有 2 项未提交改动（台账 + `oldhost_refactors/`）。
4. **Lifecore 研究工作树有 65 项未提交现场**：`D:/ib-codex-worktrees/lifecore-native-confluence/information-boltzmann-v1` 含 12-18/19 `DAY_ONE_*`、`lifecore_kernel/` 修改、`LifecoreLanguageUse.lean` 修改及实验 JSON，**不可随意清理或覆盖**。
5. **非梦漓工作树有大量脏改动**：`E:/ib_main_wt` 1,007 项未提交、`D:/视觉编码器测试` 187 项未提交；另 `D:/视觉编码器测试/.claude/worktrees/nostalgic-taussig-60b772` 虽干净但指向无远端提交 `475608cc`。
6. **`pyproject.toml` 与 `requirements.txt` 移除了 `scipy>=1.11`**：未提交改动中两文件均删除了 `scipy` 声明（但当前 GPU Python 环境装有 `scipy 1.15.3`），须核实是有意还是误改。
7. **`information_boltzmann/evaluation.py`（+75 行）与 7 个 `train_*` 脚本存在未提交修改**：归属不明，清理前须先核对 diff 内容与作者。
8. **被现役文档提及但建议归档的项**：`lean/纯粹数学模型/解压/`（660.6 MiB）被 `INSIGHTS_REGISTER_20261220.md` §10.2 提及为“按需回查原始源码”；归档移出时应确保同目录 200 份 `.zip` 原包完整保留且校验通过。
9. **外部大目录 `D:/ib-project-temp/`（11.9 GiB）无 Git 保护**：其中 `root-gpt-*`、`contact*`、`combined*` 可能含某些历史对比的唯一中间快照，删除前须核对 `results/published/` 摘要是否已覆盖。

---

## 九、需要用户拍板的问题（共 9 条）

1. **推送授权**：是否允许在核对后将当前主仓 `04c6afb7`/`cbbb181c`、三代本地超前提交 `63ccbfaa` 及仅本地存在的三条参考分支（`8bf4946b`、`bf4628fe`、`ca6e0b9a`）推送到 `ib-repo` 备份？
2. **主仓未提交改动拆包**：是否先由 Astra 提交其进行中的 `lifecore_*/s1.*/continuation.life/ASTRA_GENERATIVE_KERNEL_SPEC` 改动，再把 `TASK_BRIEF_GEMINI`、`RENEWAL_REVIEW`、4 个 `mengli_*` JSON 等文档/证据单独提交？
3. **7 个 `train_*` 脚本与 `evaluation.py` / `pyproject.toml` / `requirements.txt`**：这些未提交修改是要保留提交，还是回退恢复？
4. **`lean/纯粹数学模型/` 整理策略**：720 项未跟踪（`1.2 GiB`）占全仓脏项 94.9%——是否只将 14 份 `.md` 与 200 份原 `.zip` 外迁/入库，并移除已可由 `.zip` 重建的 `解压/`（660.6 MiB）与 `合卷/`（292.5 MiB）？
5. **7 条已远端备份本地分支**：是否确认删除表 1.1 中标记为“可删除（可从远端完整恢复）”的 7 条本地分支指针？
6. **4 条早期果蝇脑 `claude/*` 分支及两个旧工作树**（`E:/ib_main_wt` 5.9 GiB / `nostalgic-taussig-60b772` 3.6 GiB）：是否归档后移除？
7. **仓内大体积旧数据冷备**：是否将 `data/malecns_v1/`（4.6 GiB）、`data/gpt2_model.safetensors`（522.7 MiB）、`data/harness/`（264 MiB）、`data/sudoku-*`（125.8 MiB）移出主仓至冷存目录？
8. **`D:/ib-project-temp/`（11.9 GiB）与 `D:/tmp_lifecore/`（32.5 MiB）**：确认无唯一复现需求后是否批量清理？
9. **`external/`（`TinyRecursiveModels` 脏子模块 + `grh-lean-main/` 未跟踪）与根目录 `heic0307a.tif`（147.9 MiB）**：是否仍需保留在梦漓主仓内？

---

## 十、自查

|验收标准|状态|核对结果|
|---|---|---|
|1. 每个“可删除”都写明了恢复来源，且抽查属实|通过|全表共 7 项“可删除”（全部为本地 Git 分支指针），每一项均经 `git branch -r --contains/--points-at` 实测确认精确恢复引用（`ib-repo/*` 或 `origin/main`），无任何未备份目录/文件标为“可删除”。|
|2. 没有任何文件被修改、移动或删除|通过|盘点全程仅使用只读 git/文件系统命令，唯一新建文件为本报告 `docs/information_boltzmann/REPO_INVENTORY_20261220.md`；未碰任何受保护存档内容。|
|3. 被 `CLAUDE.md`、`AGENTS.md`、路线文件、考卷规格或思想谱系引用的路径，一律不得建议“可删除”|通过|已对 5 份核心文档做全量关键词核对（第 2.1 节脚本），所有被引用分支、工作树、代码与数据目录（包括 `data/ib_owt_10000/`）均标为“现役保留”或“只读保留（历史参照）”，零项标“可删除”。|
|4. 分支的“未合并独有内容”数字可用 `git rev-list --count` 复现|通过|表 1.1/1.2 全部 43 个引用的 `+A/-B` 均由 `git rev-list --count HEAD..<ref>` 与 `<ref>..HEAD` 直接输出生成，未做手工估算。|
|5. 补充要求：基线提交 `04c6afb7`/`cbbb181c` 文件“现役保留”；Astra 进行中工作标“现役保留（Astra 进行中）”；759 项未提交改动按目录归类并单列有价值研究产物|通过|已逐项标注，第 5.1 节覆盖全部 759 项，第 5.2 节单列有价值研究产物。|
