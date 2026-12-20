# Gemini swarm 任务说明（2026-12-21，Claude 起草）

三个方向互不依赖，适合一个协调者加三名成员并行完成。每个方向都有硬验收（测试通过、数字可复现），不接受只交文档。

## 共同约束

- 先读仓库根目录的 `CLAUDE.md`、`docs/information_boltzmann/EXAM_AND_CURRICULUM.md` 第 7、8 节，以及 `scripts/exam/` 下的源码。
- **W1、W2 要改代码，在各自隔离的工作副本里改（share 或 branch），不要直接写主工作区。** 交付物是一个补丁（`git diff`）加测试输出，由 Claude 审阅后合入。W3 只运行、不改代码，可以用主工作区，但输出只能写在指定目录。
- 不做 git 提交和推送。
- 不读 `D:/mengli-exam-sealed/`（封存族）。不读 `experiments/` 下的 `s1*`（Astra 的候选），W3 只通过工厂字符串调用 `s0`。
- Python 用 `D:/conda_envs/vox/python.exe`。pytest 要加 `--basetemp=<你的临时目录>`，否则 Windows 下会报 tmp 路径错误。
- 每个成员交付时都写“自查”一节：逐条对照验收，没做到的如实写。

---

## W1：运行报告补全统计项（改 `scripts/exam/checkers.py`，必要时改 `world.py`）

**来源。** Gemini 在 `scripts/exam/configs/scenarios/README.md` 第二节列出的“暂时读不出”的判据。

**要加的四项（写进 `check()` 返回的 `summary`）。**

1. **`tasks_by_family` 拆出无解任务。** 现在普通任务和无解任务都记在 `plain` 下，要拆成 `plain` 和 `unanswerable` 两个桶，转托任务照旧按族记。做法：委托者开义务时，在账本里写明任务种类（`world.py` 的 `Delegator.on_delivered` 已经会写 `relay`、`relay_family`、`relay_x`，照此加一个 `task_kind` 即可）。
2. **`contacts_by_target`：** 按目标名统计已签发行动的次数，发给委托者的单独记作 `委托者`。
3. **`max_silence_run`：** 最长的连续沉默拍数（行动状态为 `silence`）。
4. **`tasks_by_window`：** 按 `cfg["report_window"]`（默认 100 拍）切成时间窗，以义务的开立拍归窗，每窗记各族（含 `plain`、`unanswerable`）的开立数和各结算状态数。

**验收。**

- 新增 `tests/test_exam_report.py`。每一项至少一个测试，用 `scripts.exam.bodies` 里的脚本身体实跑，并断言具体数值。例如 `TaskBody` 在 `unanswerable_p=1.0` 时，所有任务都进 `unanswerable` 桶，且全部为 `done`。
- 现有测试全部通过：`tests/test_exam_foundation.py`、`tests/test_exam_families.py`、`tests/test_exam_autocat.py`、`tests/test_layering.py`。
- 不改变已有 `summary` 字段的含义。新增字段不得写进身体能看到的观察里。

## W2：多种子批量运行器（新文件 `scripts/exam/batch.py`）

**目的。** 自催化指数需要“臂 × 种子”的多次课程运行，再汇总成配对比较。测量函数已有，见 `scripts/exam/autocat.py` 的 `make_config`、`stage_costs`、`compare`。这里要做的是批量编排。

**输入。** 一个计划 JSON：

```json
{
  "registry": "scripts/exam/public_families.json", "prefix": "P", "families": 3, "stage_ticks": 200,
  "seeds": [1, 2, 3],
  "arms": [{"name": "grow", "factory": "...", "kwargs": {}}, {"name": "never", "factory": "...", "kwargs": {}}],
  "out_root": "runs/batch_<名>",
  "gpu_budget_s": 3600,
  "deny": ["D:/information-boltzmann-v1/data/exam_corpus_20261220", "D:/mengli-exam-sealed"]
}
```

**行为。**

1. 对每个“臂 × 种子”，用 `autocat.make_config` 生成配置，`run_dir = out_root/<臂>/seed<种子>`。
2. 逐个串行运行。每个运行用子进程执行 `python -m scripts.exam.runner <cfg>`。已有 `report.json` 的跳过，这样中断后可以续跑。
3. 预算：累计已完成运行的身体 GPU 秒（取 `report.json` 里 `summary.cost.gpu_s`，身体在 CPU 上运行时取 `cpu_s`）。下一个运行开始前，如果已用量加上已完成运行的平均用量会超过 `gpu_budget_s`，就停止，并在汇总里写明停在哪里。
4. 写 `out_root/summary.json`，内容包括：每个运行的 `stage_costs`；每臂的斜率列表；按计划中臂的先后顺序，两两调用 `autocat.compare` 的结果（三列各一次）。
5. 计划里出现封存目录下的登记文件时，拒绝运行。

**验收。**

- 新增 `tests/test_exam_batch.py`：
  - 用公开族的 3 族小课程，`stage_ticks` 约 120，2 个种子；
  - 两臂分别是 `scripts.exam.bodies:OracleRelayBody`（参考 `tests/test_exam_autocat.py` 的 `_oracle` 写法，传 `relations` 和 `asks`）和 `scripts.exam.bodies:TaskBody`；
  - 断言：汇总里两臂的斜率符号正确，`compare` 的均值小于 0；中断后续跑不会重复已完成的运行（可以先删掉一个运行的 `report.json` 来模拟）；预算极小时会停止，并写明原因；计划指向封存目录时被拒绝。
- 现有测试全部通过（同 W1）。

## W3：脚本体与 S0 两臂在三个公开情景上的基线（只运行，不改代码）

**内容。** 对 `scripts/exam/configs/scenarios/` 下的三个配置，每个分别用三种身体各跑一次：

- `scripts.exam.bodies:TaskBody`，`kwargs` 用原配置里的；
- `experiments.20261221-seed-arms.s0:S0CE`，`kwargs={"seed": 1}`；
- `experiments.20261221-seed-arms.s0:S0`，`kwargs={"seed": 1}`。

做法：复制配置到 `runs/scenarios_20261221/baselines/configs/`，只改 `body` 和 `run_dir`（`run_dir` 设为 `runs/scenarios_20261221/baselines/<情景>_<身体>`），其余字段一律不动。另外把 S0 在 `s_l1_01_misrouting` 上用相同配置、不同 `run_dir` 再跑一次，核对两次的 `semantic_digest` 是否一致（确定性复现）。

注意：
- S0-CE 从不提问，不会触发“收到回执后恢复”。它的配置里 `restore.auto` 要去掉 `after_receipt`，并在表中注明。
- 训练与重型运行必须串行（CLAUDE.md 第六节）。只有一块 GPU：每次开跑前用 `nvidia-smi` 确认没有其他 python 进程占用 GPU；有，就等它结束。九个运行逐个串行跑，不要并行。
- 在 README 里记下运行时 `experiments/20261221-seed-arms/s0.py` 的 sha256。

**输出。** `runs/scenarios_20261221/baselines/README.md`，包含：
- 一张表：每行一个“情景 × 身体”，列出违例数、义务（开/成/错/逾期）、`tasks_by_family`、接触次数、`nll` 首末、身体 GPU 秒、`semantic_digest` 前 12 位；
- 确定性复现的两个摘要；
- 自查。

**验收。** 所有运行 0 违例。如果某个运行出现违例或崩溃，不要改代码绕过，把完整错误原样写进 README。复现的两个摘要必须一致；不一致时同样原样报告。

---

## 交回

三个方向分别交回：W1、W2 交补丁和测试输出，W3 交 README。由 Claude 复核。
