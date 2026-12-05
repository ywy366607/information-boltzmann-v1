## 2026-12-04 自主生活中迟到表达反馈形成实际写入

本轮从上一轮 schema 24 终点 15623 继续，修改表达头的实际更新规则，删除重叠梯度汇聚池，并继续两段妈妈陪伴生活，最终保存到 15694。完整结果见 [迟到表达学习与持存报告](../../results/published/cgb_pairwise_expression_20261204.json)。

原固定幅度噪声系数估计替换为项目 CPD 已有的跨观测自能量分解，只作用于两个表达条件头。实现直接保存 `D=S-N`，按 `D+=beta² D+2 beta(1-beta) mean(m*g)` 稳定递推，门为 `clip(D/mean(m²),0,1)`。迁移 `D0=0`，原参数、Adam 动量、二阶矩和步钟保留；每个块新增一个标量状态，主干融合路径沿原规则。每条回信进入一次，16 域 × 4 梯度的额外汇聚池已移除。Lean 的 `ClosedLoopViability.pairwise_coherence_recurrence` 核验任意幅度下的精确递推。

- 同一条已存在的真实 `event:2366 -> action:1094` 在复制存档中重放，最终稳定版本使词表条件头位移 `2.10614e-6`，4,147 个参数改变；隐藏头保持关闭，解码器位移 0。此项为受控选听，新增外部调用 0。
- 自然第 15677 轮，梦漓自己选听 `event:2374`，反馈回到第 15596 轮的 `action:1097`（`may disorder b`）。跨 81 轮及两次保存恢复后，隐藏条件头位移 `1.86392e-5`、词表条件头 `1.70684e-6`，解码器 0。
- 自然第 15684 轮，`event:2389` 回到第 15617 轮的 `action:1101`（`He presents b`）。词表条件头位移 `0.0012377764`，隐藏头在该次方向下保持关闭，解码器 0。两次使用的收益与词内分配是现有原生学习进度及前缀归因代理。
- 两段生活累计 869.650 秒、92,601B，峰值约 2.54 GiB，最终终点 `D:/mengli-pairwise-expression-continue-15659-20261204/body/last.pt.gz`，SHA `4de773366a367807139fbf819d2616d63b8d25bc6f9c625de0d861f116596dc3`。重载 SHA 匹配、SQLite quick_check=ok，评估前后参数一致，两个表达头的一致性状态确已保存。64 事实 MSE 从该续跑来源 0.1650376210 经首段 0.1608145327 到终点 0.1592161368，数值同时包含其余正常学习贡献。
- 追踪真实选择发现检索回执同样会占满先选对象预算，已将预算预留从被动书页收拢为已选非空对象的共同规则，保留实际注意选择。此推广发生在第二段生活进程启动之后，相关回归及复制终点队列验证负责此项证据；上述自然写入来自进程加载的被动书页预留版本。
- 完整相关回归 85 项通过，16.46 秒，Lean 递推编译成功。当前证据落实跨时间表达写入、方向选择性和持存，语言质量与跨处境功能收益继续由真实交流承担。

---

## 2026-12-04 schema 24 接续实跑与界膜修复结果

已完成交接的 Check 1–4 记录、两臂正常英文妈妈环世界实跑、两份终点的零更新重载及结果发布。完整结果见 [实跑与审计报告](../../results/published/cgb_generative_discovery_s24_20261204.json)。

- 同源 15585，schema 23 终点 15616，生活 436.126 秒，51,023B，峰值 2.5593 GiB；schema 24 终点 15623，447.34 秒，44,067B，峰值 2.532 GiB。各臂检查点保存在 `D:/mengli-s24-pair-15585-20261204/<arm>/body/last.pt.gz`，源码体保留。妈妈采用 V3 英文、4096-token 输出预算，调用次数限制清零，各臂独立笔记。服务记录分别为 1 次 API / 2 次 API 加 1 次本地命中，失败均为 0。
- Check 1 参数摘要、零更新重存恢复与 64 事实完全一致。Check 2 的八条旧回信在 1600B / 480B 下分别经 3 / 13 拍完整读出。
- Check 3 已得到实际失败结果。三条构造同号反馈在真实 15623 上，潜表达与词表条件头位移均为 0，16 个潜表达门全关，旧事实读数和解码器保持。相反标量回报作用于不同梯度方向，数学上无需相消，修正原验证断言。`writes` 在当前实现中代表非零梯度触发优化器调用，物理位移须单列判断。
- Check 4 使用真实句子编码与人工构造后果，验证的是算法数值路径。三组反例切分均同时屏蔽正例，后续出现全关系撤销；带父关系与冷启动均在 6 条经历时准入，全部组合记录 `parent_ids=[]`。现有断言通过与预期的局部保持、组合省成本之间存在明确差距。
- 自然两臂终点 `discovered_relations` 表均为空，逐轮表达反馈学习列表均为空。两份终点 SHA 与报告一致，SQLite quick_check=ok，评估前后参数摘要一致。64 事实 MSE 分别为 0.1711818437 / 0.1650376210，同模式起点为 0.1656816028。两臂后续输入、母亲回应及累计字节不同，这组差异保留为实跑结果。
- 实盘查明被动书页已排入队列时仍占满读取预算。已将已排队与新取书页合并使用同一 `passive_book_budget`，按后续未读对象预留，真实搜索回复继续走原事件读取。两份终点的保存事件队列各 7 条未读妈妈事件，修复后均在 3 拍内完整消费。此项为保存队列的复制重放，使用惰性书页基底，保持原检查点；两臂实跑发生于修复前。
- 修复后七套回归 61 项通过，16.42 秒；5 条 Lean 声明重新编译成功。核验脚本修复 bytes/uint8 及原始状态/潜状态接口混用，并逐项保存实际结果。

接续技术对象已经明确。表达学习需从真实梯度方向与优化器历史尺度共同解释同号回报为何仍被门挡住；关系作用域需保存被支持的具体方向，使局部反例纠正同时保住正例；组合收益需由实际父关系执行和独立新关系学习成本共同成立。新一轮自然成长使用本次统一后的界膜，继续沿同一个未知、实际表达、完整回信与后续用途闭环推进。

---

# 梦漓研发交接（schema=24 生成式关系发现与潜表达可塑性） · 2026-12-04

## 一、接续原点与当前边界

本轮延续 [2026-12-04 前置交接书](CGB_RELATION_DISCOVERY_HANDOFF_20261204.md)，聚焦同一环世界主线：在真实普通英文共读与 `deepseek-flash` 妈妈环世界（不使用 `growth_world` 小游戏）中打通 **水蓄经历 → 金提炼残差结构 → 土预序验证与反例拆分 → 木生成未知与问法 → 火开口取证并收回表达信改权回到水** 的整圈认知生长。

所有代码与 Lean 4 形式化改动已落盘并通过 60 项单元回归及真实 `15585` 零更新一致性检验（Check 1）；因本次会话额度临近上限，离线验证脚本 `verify_s24_offline.py` 的 Check 2–4、真实妈妈环世界同源配对实跑（`control_s23` vs `discovery_s24`）以及最终结果发布留给下一棒接续完成。

### 保留的完整体与可用资源

- **同源基准体 `15585`**：`D:/mengli-conditioned-wood-15556-20261204/life/body/last.pt.gz`（SHA-256 `90a09d6ebfba9b34f662f54e3f4c0d45d36c7674babb147518db11f2f534ae21`）。
- **实验候选体 `15623`**：`F:/mengli-expression-feedback-r3-15585-20261204/life/body/last.pt.gz`（SHA-256 `5ab0b40869c0c3796d469c51ab56ff8fb542b17a6287cb44974f1f5ce6a9d0c7`）。
- **历史对照组 `14240` (`s23`)**：`E:/mengli-active-second-contact-s23-fixed-mother-14212-20261203/shared/life/body/last.pt.gz`（SHA-256 `554f36f4e2e5cabad40262f2dc59e6c0cefa137e8799f20f7fcda647d83b7fbd`）。
- **保留辅助工具与语料**：`C:/Users/85750/.codex/visualizations/2026/10/23/01a16868-701e-7813-8650-1e90545354c4/mengli-expression-development/read_waiting_reply.py` 与 `mengli-growth-pair-15585/ordinary.bin`。
- **磁盘空间（清理后余量）**：已清理退役中间产物 259 项共回收 **68.041 GiB**（35 份历史 JSON 摘要归档在 `results/published/cleanup_evidence_20261204/`，收据 `results/published/cgb_disk_cleanup_20261204.json`）。各盘当前余量：`C:` `9.899 GiB`、`D:` `25.562 GiB`、`E:` `16.488 GiB`、`F:` `18.973 GiB`。注：清理中仅 `F:/mengli-shared-mother-life-14553-20261203/bridge.err` 因工作台服务 `mengli_service.mjs` 占用跳过。

---

## 二、本轮已完成并验证的改动

### 1. 界膜多对象注意预算隔离（修掉书页饿死妈妈回信）

- **查明根因**：在 `15623` 中，梦漓的 `GazePointer` 实际以 0.9985 步选择概率选中 `selected_object_ids = ['book', 'tool:calculator', 'mother']`，但 [event_world_adapter.py](file:///D:/information-boltzmann-v1/scripts/ib_local/event_world_adapter.py#L583-L612) 原先在 `oid_s == 'book'` 且无定向未读事件时直接取用 `min(rem, int(budget))`，把 1600B 全吃在被动磁盘翻书上，导致排在后面的妈妈回信完全读不到。
- **已完成修复**：[event_world_adapter.py](file:///D:/information-boltzmann-v1/scripts/ib_local/event_world_adapter.py#L586-L604) 在被动翻书前扫描 `plan.selected_object_ids[idx + 1:]` 的未读事件字节（含 `envelope_prefix`），预留 `reserved_unread` 给后续待读对象，在 `rem <= reserved_unread + 64` 时把书页预算限制在 `min(256, max(8, rem // 2))`。[test_unified_world_port.py](file:///D:/information-boltzmann-v1/tests/test_unified_world_port.py#L946-L966) 的 `test_book_preceding_mother_preserves_budget_for_unread_reply` 已在 `budget=1600` 与 `budget=480` 下通过。

### 2. 跨处境一致潜空间表达可塑性（水 → 火 → 水）

- **查明根因（`15623` 优化器审计）**：
  - `model.question_to_logits.weight`（`[256, 128]`，step 17360）上 $S / (w E) = 0.8527 < 1.0$，8 个维纳门全为 `0.0`；`model.question_to_hidden.weight`（`[512, 128]`，step 17354）上 $S / (w E) = 0.8730 < 1.0$，16 个维纳门全为 `0.0`；而 `model.body.base.decoder.weight` 已有 13/16 块开启（0.09–0.41），直接打 REINFORCE 外积会破坏英文拼写。
  - 原 `expression_feedback.py` 忽略了 `question_to_hidden`，只向 `question_to_logits` 送入未按 `engine.precision()` 对齐的静态词表偏置梯度（范数小约 12 倍，被历史噪声底 `E` 压住）。
- **已完成修复（未改动 `information_boltzmann/budgeted_adamw.py`）**：
  - [latent_navigation.py](file:///D:/information-boltzmann-v1/scripts/ib_local/latent_navigation.py)、[language_navigation_turns_v3.py](file:///D:/information-boltzmann-v1/scripts/ib_local/language_navigation_turns_v3.py)、[variable_expression.py](file:///D:/information-boltzmann-v1/scripts/ib_local/variable_expression.py)：在 `torch.is_grad_enabled()` 为假（推理/起草采样）时记录 `condition_hidden` 之前的逐位置潜状态 `pre_question_hidden`。
  - [expression_feedback.py](file:///D:/information-boltzmann-v1/scripts/ib_local/expression_feedback.py)：通过冻结的 `decoder.weight.detach()` 将逐字节策略评分拉回潜条件门 `question_to_hidden.weight`（`gain` 与 `shift`），按 `eff_gain = engine.precision() * gain` 对齐尺度，并在 `event_participation['expression_coherence']` 中按 `concern_scope` 维护有界跨处境累积池（最多 16 域 × 每域 4 条）：反向矛盾回执严格相消置零（0 位移），跨处境一致回执以 $1/\sqrt{K}$ 汇聚，自然满足原维纳门 $S > wE$ 且保持 `body.base.decoder.weight` 零污染。[test_expression_feedback.py](file:///D:/information-boltzmann-v1/tests/test_expression_feedback.py#L52-L119) 已验证通过。

### 3. 零新增参数生成式关系发现 `Revision.GENERATIVE_DISCOVERY = 24`（金 → 土 → 木）

- **代码实现**：
  - 新增 [relation_discovery.py](file:///D:/information-boltzmann-v1/scripts/ib_local/relation_discovery.py)，并在 [revision_rules.py](file:///D:/information-boltzmann-v1/scripts/ib_local/revision_rules.py#L30)、[finite_use_value.py](file:///D:/information-boltzmann-v1/scripts/ib_local/finite_use_value.py)、[generative_relations.py](file:///D:/information-boltzmann-v1/scripts/ib_local/generative_relations.py)、[shared_unknown_bindings.py](file:///D:/information-boltzmann-v1/scripts/ib_local/shared_unknown_bindings.py)、[causal_relation_program.py](file:///D:/information-boltzmann-v1/scripts/ib_local/causal_relation_program.py) 完成整圈接线（`schema=24`）。
  - 机制要点：零神经参数增量（维持 `31,574,872` 参数）；在原身体 128 维潜表示及 SQLite `discovered_relations` 表（最多 32 条）上，构造零参数偶次切特征 $\zeta(h) = h(\sigma(h)-0.5)$（捕获一阶线性协方差消失的对称/二次规律）及已采纳父关系组合槽（`COMP_WIDTH = 16`，最多 8 槽 × 2 维）；对扣除原生底座及前序 `discovered_relations` 后的净残差做白化交叉协方差 SVD；用 `model.relation_basis.noise(mother=True)` 先验与 Student-$t$ `log_score` 做跨不同语义处境留出检验及 MDL 阈值判定；遇到真实后果反转时以局部半空间 `scope_cuts` 拆分作用域（保留原正域并局部屏蔽反例）；在 `shared_unknown_bindings.candidates()` 自动生成定向未知绑定并在 `commit()` 触发后果复核与新规律提议。
- **Lean 4 形式化**：[GenerativeRelationDiscovery.lean](file:///D:/information-boltzmann-v1/lean/CGBAxioms/reviews/GenerativeRelationDiscovery.lean) 编译退出码 0、0 `sorry`、0 警告（5 条定理：`even_feature_symmetric`、`linear_cov_zero_vs_even_positive`、`wiener_gate_coherent_vs_cancelling`、`deflated_residual_variance_reduction`、`counterexample_halfspace_cut_sound`，仅标准公理）。
- **回归测试（60/60 通过，17.76 秒）**：
  ```powershell
  D:\conda_envs\vox\python.exe -m pytest tests/test_generative_relation_discovery.py tests/test_expression_feedback.py tests/test_unified_world_port.py tests/test_mother_pedagogy_v3.py tests/test_joint_acquisition.py tests/test_boundary_intervention.py tests/test_hnet_chunking.py -v
  ```

### 4. 真实存档离线验证进展（Check 1 通过，Check 2 已定位细节）

- **已写好验证脚本**：[verify_s24_offline.py](file:///D:/information-boltzmann-v1/scratch/generative_discovery_s24_20261204/verify_s24_offline.py)（临时目录已清理干净）。
- **Check 1（`15585` `s23` vs `s24` vs 0 更新重存恢复）已通过**：
  - `n_params_s23 = n_params_s24 = 31574872`（零新增参数）
  - 三端参数 SHA-256 逐位一致：`861bc3c4e3c4d83d334b5d4ab0f0ef009688f6213251761c6090df40fff85352`
  - `discovered_relations` 表自动创建，`sqlite_quick_check = 'ok'`
  - 锁定 64 旧事实 `mean_mse = 0.16568160278256983`（`s23` / `s24` / 重存三者完全一致）。
- **Check 2 诊断结论（`task-24465` 实测输出）**：
  - 在真实 `15623` 上，[event_world_adapter.py](file:///D:/information-boltzmann-v1/scripts/ib_local/event_world_adapter.py#L583) 的修复**已经正常生效**：`AttentionPlan(('book', 'mother'))` 在 `budget=1600` 下仅消费书页 `event:2412` **256B**，随后把剩余 **1344B** 全部交给 `mother`，按 FIFO 连续读出了 `event:2250`（239B）、`event:2267`（381B）、`event:2305`（632B）与 `event:2327`（92B）。
  - 脚本原断言 `any(s['event_id'] == 'event:2366' ...)` 之所以失败，是因为 `15623` 在修复前已积压了 **8 条共 3,116 字节**的未读妈妈回信（`2250`, `2267`, `2305`, `2327`, `2355`, `2366`, `2377`, `2409`），`event:2366` 排在第 6 位，单次 `1600B` 窗口自然排不到第 6 条。只要在 `verify_s24_offline.py` Check 2 中改为在 `budget=1600`（或 `budget=480`）下循环调用 3 拍 / 8 拍 `adapter.consume`，断言书页每拍至多占 256B 且 `event:2366` 与全部 8 条妈妈回信最终均被完全消费即可。

---

## 三、下一步接手清单（按序 3 步）

### 第 1 步：修好 Check 2 多拍排空断言并跑通 Check 1–4（0 付费）

1. 编辑 [verify_s24_offline.py](file:///D:/information-boltzmann-v1/scratch/generative_discovery_s24_20261204/verify_s24_offline.py) 的 `run_check2`：用 `for step in range(4): ...`（`budget=1600`）和 `for step in range(12): ...`（`budget=480`）检查每拍 `book` 均不超过 256B、首拍即同步消费 `mother`，且多拍后 `event:2366` 被完整消费、`unread_events_for('mengli', 'mother')` 清零。
   - **可选补充检查**：若需防止“书页已先作为 `ambient_page` 写入 `store.events` 后走到 `if unread:` 分支时吃满 1600B”，检查 `event_world_adapter.py:570` 对 `oid_s == 'book'` 且 `not ev.reply_to_action_ids` 的未读被动书页是否也应适用同样预留策略（`15623` 首拍已证本次 `book` 走 `elif oid_s == 'book'` 时仅取 256B，但在 `replenish_ambient_book()` 场景下把保护同样加到 `if unread:` 更稳妥）。
2. 运行离线验证并确认输出 `scratch/generative_discovery_s24_20261204/offline_verification_summary.json`（预计耗时 ~5 分钟，Check 1 与 Check 4 可复用同一份 `15585` 加载以省 ~90 秒）：
   ```powershell
   D:\conda_envs\vox\python.exe D:\information-boltzmann-v1\scratch\generative_discovery_s24_20261204\verify_s24_offline.py
   ```
   核对输出包含：Check 3（`15623` 矛盾回执零位移 vs 跨处境一致回执自然打开 `question_to_hidden.weight` 维纳门、`decoder_max_diff == 0.0`、条件化草稿输出分布移动、`facts64` 保持）及 Check 4（`15585` 实机句子编码下同义句泛化、主客/否定/时序反例半空间拆分、`with_F1` 比 `cold_without_F1` 以更少样本与更低完整成本学会 $F_2 \circ F_1$）。

### 第 2 步：在正常妈妈环世界完成同源配对实盘（`15585` -> `s23` vs `s24`）

1. 先检查界膜桥 `http://127.0.0.1:8902/health`；若未监听，则启动 `scripts/ib_local/mengli_harness/run_mengli_umwelt.ps1` 并确认 HTTP 200（注意不要修改正在运行工作台 `data/harness/shared-mother-life-14553-20261203`）。
2. 严禁传入 `--growth-world`，两臂**串行**在 GPU 上执行（每臂 420 秒 / 请求预算 10 次，`deepseek-flash`）：
   ```powershell
   # 对照臂 (schema 23)
   D:\conda_envs\vox\python.exe scripts/run_unified_mengli_life.py --source D:\mengli-conditioned-wood-15556-20261204\life\body\last.pt.gz --work D:\mengli-s24-pair-15585-20261204\control_s23 --temp-root E:\mengli-s24-live-spool\control_s23 --report D:\mengli-s24-pair-15585-20261204\control_s23\report.json --shared-revision-learning-schema 23 --english-v21 --fresh-mother-session --mother-policy umwelt_mother_v3_en --mother-reply-tokens 240 --mother-request-budget 10 --expression-feedback --training-chunk-bytes 480 --gpu-act-mb 512 --budget-seconds 420 --skip-final-eval

   # 治疗臂 (schema 24)
   D:\conda_envs\vox\python.exe scripts/run_unified_mengli_life.py --source D:\mengli-conditioned-wood-15556-20261204\life\body\last.pt.gz --work D:\mengli-s24-pair-15585-20261204\discovery_s24 --temp-root E:\mengli-s24-live-spool\discovery_s24 --report D:\mengli-s24-pair-15585-20261204\discovery_s24\report.json --shared-revision-learning-schema 24 --english-v21 --fresh-mother-session --mother-policy umwelt_mother_v3_en --mother-reply-tokens 240 --mother-request-budget 10 --expression-feedback --training-chunk-bytes 480 --gpu-act-mb 512 --budget-seconds 420 --skip-final-eval
   ```
3. 跑完后停掉自己拉起的界膜桥进程并删除临时 spool `E:\mengli-s24-live-spool`。

### 第 3 步：审计发布与台账收口

1. 对 `control_s23` 与 `discovery_s24` 做 0 更新重载核验、`sqlite3` `PRAGMA quick_check`、锁定 64 旧事实保持、真实妈妈回信实读率、`expression_feedback` 维纳门/位移、`discovered_relations` 记录与反例拆分、`unknown_bindings` 生成及双方完整费用（墙钟/峰值显存/外部字节/DSH token 与请求数）对比。
2. 写入 `results/published/cgb_generative_discovery_s24_20261204.json`，并更新 [研究台账](CGB_CURRENT_STATE_AND_RESEARCH_LEDGER.md) 与 [2026-12-04 交接书](CGB_RELATION_DISCOVERY_HANDOFF_20261204.md)。

---

## 四、本轮改动与新增文件索引

| 文件 | 变更类型 | 说明 |
|---|---|---|
| [scripts/ib_local/event_world_adapter.py](file:///D:/information-boltzmann-v1/scripts/ib_local/event_world_adapter.py) | 修改 | 多对象 `AttentionPlan` 被动书页预算预留（避免饿死后续未读对话） |
| [scripts/ib_local/latent_navigation.py](file:///D:/information-boltzmann-v1/scripts/ib_local/latent_navigation.py) | 修改 | 非梯度前向记录 `pre_question_hidden` |
| [scripts/ib_local/language_navigation_turns_v3.py](file:///D:/information-boltzmann-v1/scripts/ib_local/language_navigation_turns_v3.py) | 修改 | `DecisionGraphV3` 标准图 / 3 段 H-Net 图 / 非图路径透出 `pre_question_hidden` |
| [scripts/ib_local/variable_expression.py](file:///D:/information-boltzmann-v1/scripts/ib_local/variable_expression.py) | 修改 | `film()` 同步采集 `pre_hiddens` |
| [scripts/ib_local/expression_feedback.py](file:///D:/information-boltzmann-v1/scripts/ib_local/expression_feedback.py) | 修改 | 冻结 `decoder.weight` 拉回 `question_to_hidden.weight` + `precision()` 定标 + 跨处境一致性汇聚（保留反向相消与维纳门 telemetry） |
| [scripts/ib_local/revision_rules.py](file:///D:/information-boltzmann-v1/scripts/ib_local/revision_rules.py) | 修改 | 新增 `Revision.GENERATIVE_DISCOVERY = 24` |
| [scripts/ib_local/finite_use_value.py](file:///D:/information-boltzmann-v1/scripts/ib_local/finite_use_value.py) | 修改 | 新增 `generative_relation_discovery` 配置描述 |
| [scripts/ib_local/relation_discovery.py](file:///D:/information-boltzmann-v1/scripts/ib_local/relation_discovery.py) | 新增 | 残差去炎、零参数偶次切特征、父关系组合槽、Student-$t$/MDL 预序准入、局部半空间反例拆分与未知提议 |
| [scripts/ib_local/generative_relations.py](file:///D:/information-boltzmann-v1/scripts/ib_local/generative_relations.py) | 修改 | `schema=24` 数据集构造同步扣除 `predict_discovered` |
| [scripts/ib_local/shared_unknown_bindings.py](file:///D:/information-boltzmann-v1/scripts/ib_local/shared_unknown_bindings.py) | 修改 | 接入 `propose_unknown_binding` 与 `observe_consequence`/`propose_and_validate` |
| [scripts/ib_local/causal_relation_program.py](file:///D:/information-boltzmann-v1/scripts/ib_local/causal_relation_program.py) | 修改 | `mechanism()` 与证据计算接入 `predict_discovered`（含 `inherited_model_revision` 导入） |
| [lean/CGBAxioms/reviews/GenerativeRelationDiscovery.lean](file:///D:/information-boltzmann-v1/lean/CGBAxioms/reviews/GenerativeRelationDiscovery.lean) | 新增 | 5 条 Lean 4 定理，编译 0 警告 0 `sorry` |
| [tests/test_generative_relation_discovery.py](file:///D:/information-boltzmann-v1/tests/test_generative_relation_discovery.py) | 新增 | 偶次对称关系发现、反例半空间拆分与 `F1 -> F2∘F1` 组合测试 |
| [tests/test_expression_feedback.py](file:///D:/information-boltzmann-v1/tests/test_expression_feedback.py) | 修改 | 补充 `BudgetedAdamW` 跨处境一致开闸 vs 矛盾相消测试 |
| [tests/test_unified_world_port.py](file:///D:/information-boltzmann-v1/tests/test_unified_world_port.py) | 修改 | 补充书页优先顺序下的 `book`+`mother` 预算预留测试 |
| [results/published/cgb_disk_cleanup_20261204.json](file:///D:/information-boltzmann-v1/results/published/cgb_disk_cleanup_20261204.json) | 新增 | 68.041 GiB 磁盘清理收据（35 份历史摘要存于 `cleanup_evidence_20261204/`） |
| [scratch/generative_discovery_s24_20261204/verify_s24_offline.py](file:///D:/information-boltzmann-v1/scratch/generative_discovery_s24_20261204/verify_s24_offline.py) | 新增 | 真实 `15585`/`15623` 离线 Check 1–4 验证脚本 |
