# 本轮收尾三审·审阅说明（Claude，12-25 / 系统日期 12-23）

## 本轮目标
施工第三步收尾 + 蜂群七路并行之后，按“先闭环，再分线”定位整圈第一个断点，并尽量推进到“第一次合法交付”。

## 改了什么、在哪里（自门 2 三审以来的新东西为重点）
1. **梦漓-N 修错分支** `fix-loop-20261225`（`E:/mengli-runs/mengli_n`，`a42f623`→`25e285d`→`c485bdf`）：门 2 已审，裁决“限额续验，必修三项已完成”。请核实必修项确已落地，以及“释放后迟到结局记带界删失”仍只改了说明文字。
2. **世界线 D1/g1 补丁**：梦漓-N 分支 `r006-d1` 提交 `9332338`（`mengli_n/platform/world/{d1_demo.py, dry_run.py, roster_g1.py, world_switches.py}`、`a2_life.py`），以及世界代理的结果目录 `E:/mengli-runs/world/d1_g1_fix_20261225/`（含 `checks/`、`results/calib.json`、`leak_check.json`）。门 2 对 D1 裁“限额续验”，列出 6 条必修，世界代理称已全部完成。
3. **R006 运行与结果**：台账后续三十三（开轮四件事，开跑前写定）与后续三十四（结果、归因、建议裁决）。原始数据 `E:/mengli-runs/mengli_n/runs/r006/{A_s7_on,B_s7_off,C_s6_on}/`（`ticks.jsonl`、`summary.json`、`world/ledger/ledger.jsonl` 与 `blobs/<前2位>/<余下>`），日志 `runs/r006_*.log`，运行源码导出 `runs/r006_src/`，Claude 的分析脚本 `runs/r006_analyse.py`。
4. **本轮其他实测（台账后续二十七至三十）**：保持归因试点（前提未满足）、H-Net 分块重放相容、笔记合并信用相容、选择与作用线 GPU 试跑（被截断污染）。Lean `lean/CGBAxioms/reviews/QuotientGrowth.lean`。
5. **规则改动**：CLAUDE.md“先闭环，再分线”、成本只计计算资源、C 盘水位 1 GB、CPU 准入改按负载。
6. **本轮报告中期稿** `docs/information_boltzmann/CGB_ROUND_REPORT_20261225.md`（第 13 节为 Astra/ChatGPT 第一轮审核与采纳）。终稿要并入 27–34 的结果和本次三审裁决。

## 本轮特别要看的
- **R006 的关键数字须从原始文件独立复算**（不要只读台账）：三臂合法交付数（应为 0）、过期任务数、`way.*` 定义数（21/3/17）、做法被选中签发次数（39/1/21）、池中含真实任务号 `#s-` 的候选数（应为 0）、三臂各一次“世界因做法改变”的回执。
- **断点归因是否成立**：Claude 认为断在环④，原因是 `ways.py:397–458` 的填词律——每个参数只取本拍新到世界行的词，按主干对整句的对数概率留前 3（`fillers=3`），组合截到 6（`max_candidates=6`），任务号输给 the/and/to。请核：真实任务号究竟是在“前 3”被截掉，还是在 `legal()` 检查、`_recent_words` 过滤或别处被排除？有没有更早的断点（例如环②：任务行被读到但主干是否处理）被误判？
- **建议裁决是否合规**：D1 “保留为世界开关（默认关，母流 A2 不变）”；假设“修错后做法路径能产生合法候选”淘汰；下一轮唯一目标是“参数位填什么”改为她可修订的定义（候选：内容寻址作用于参数位，即“在当前经历里找与示范中这一位相似的东西”的最小类比），并让悬而未决的任务行保持可寻址。这是不是又一个宿主替她决定的机制？能否迁移到读书、工具、自我编辑？
- **预算**：R006 实耗约 1.8 GPU 小时，超出开轮写的 1.5 小时单链上限（日预算内）。D1 开时每拍 9 秒 vs 关时 4 秒。
- R006 用旧钉住世界（照顾者小泄露未修），请评估对结论的影响。

## 守护条款（只读）
不碰 F 盘；不读任何 `sealed/` 目录（`E:/mengli-runs/a2_world_gemini/sealed/`、`.../src/sealed/`、`D:/mengli-exam-sealed`、钉住导出中的 `sealed/`）；不在 `D:/mengli-oldhost-20261209` 和 `oldbody_inventory_20261224` 源码树内启动 Python；不用 GPU；不写任何文件，除了你自己的报告；`E:/mengli-runs/a2_world_pins/94c48ef` 只读。CPU 作业单线程、峰值 ≤1.5 GiB。Python：`D:/conda_envs/vox/python.exe`，加 `CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1`，必要时 `-B`。
