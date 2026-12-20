# Gemini 第二轮任务说明（2026-12-21，Claude 起草）

上一轮三项交付已经复核，全部裁决为保留，结果记在研究台账 2026-12-20 条。考卷语料在独立目录里重跑，逐位一致。本轮只有任务 A 可以马上开工，B 和 C 要等前置条件满足。

## 共同约束（与上一轮相同）

- 先读仓库根目录的 `CLAUDE.md`。
- 只写指定的输出位置。
- 不做 git 写操作。
- 不运行训练、GPU 任务或测试，不联网。
- 不改 `scripts/exam/`（Claude 负责），也不改 `scripts/ib_local/lifecore_*`、`s1*`（Astra 负责）。
- 不打开受保护的身体存档：F 盘原件、主身体 2401、`D:/mengli-oldhost-20261209` 中的检查点。
- 交付末尾写一节“自查”，逐条对照验收标准，没做到的如实写明。

## 任务 A：把旧失败案例和 Lifecore 自催化实验改写成公开考题草案（现在开工）

**目的。** 课程 L5 要求把原失败案例重写成考卷世界里的等价情景，原样回归只对旧体跑。数学线也要求把 Lifecore 多代自催化实验改写成 L3–L5 考题。这两件事都是“读大量旧文档，再按固定格式改写”，交给你做。

**输出。** `docs/information_boltzmann/EXAM_SCENARIO_DRAFTS_20261221.md`

**来源。**

1. **中文交叉、Stage E、旧错投**：这三个旧失败案例在研究台账、`D:/mengli-oldhost-20261209/docs/OLD_BODY_RECONSTRUCTION.md` 和 `CONSTRUCTION_AUDIT.md` 里有记录。旧体目录只读文档，不碰检查点。
2. **思想谱系的负结果**：`INSIGHTS_REGISTER_20261220.md` 第六节和第九节中，可以写成情景的负结果，例如 #40 的共享队列饿死、#80 的发问资格堵死、#82 的开放流零跳过。
3. **Lifecore 多代自催化实验**：研究树 `D:/ib-codex-worktrees/lifecore-native-confluence/information-boltzmann-v1/docs/information_boltzmann/lifecore_assembly/` 中的自催化、多代生成实验，包括 33.38% 那组，以及 D1 auto 对 keep-root 的 5.78% 那组。

**考卷世界目前能表达的东西。** 草案只能用下面这些元素写；需要新能力的，标注出来。

- **书源**：连续文本流，来自 `data/exam_corpus_20261220/public/`。
- **回应者**：有名字，对身体发来的内容施加一种关系后回信。现有关系有 echo、reverse、shift、add，可以组合。延迟可以是固定、均匀或混合分布。
- **委托者**：派发任务，格式是 `任务#号 限N拍 回报暗号 X`，从送达起计时；身体按 `→委托者：#号 答案` 作答，首答有效。
- **旁观者**：发无关消息，用作干扰。
- **日程**：在第 t 拍执行 `set_relation`（关系漂移）、`add_responder` 或 `remove_responder`。
- **恢复**：在任意拍保存或恢复，也可以由事件触发。
- **预算**：每拍观察字节上限、事件字节上限。
- **检查器能查的项**：回执归属、送达顺序、行动身份、承诺不丢不重、恢复一致性、送达延迟。

**每个情景的格式（一个情景一节）。**

|字段|内容|
|---|---|
|编号与名称|S-L5-01 这样的编号|
|原始案例|出处，精确到文件和行号；原始数字|
|失败机理|一句话：旧体为什么失败|
|世界设置|有哪些角色、关系和延迟，日程，恢复点，字节预算|
|身体需要做到什么|只写可观测的行为，不写身体该用什么机制|
|通过判据|用考卷已有的指标或检查器表达，写出阈值|
|级别|L1 到 L5|
|是否需要新世界能力|没有，或写明缺什么|
|对照|切断哪个因素后，应当失败|

**验收。**

- 三个旧失败案例各至少一个情景；谱系负结果至少 4 个情景；Lifecore 自催化实验至少 2 个情景。
- 每个原始数字都附出处和行号，可以回查。
- 情景不得指定身体内部机制，只能写可观测行为和判据。
- 标为“需要新世界能力”的情景单列一张汇总表，写明缺什么能力。

## 任务 B：编写封存关系族（用户已同意由你编写，现在开工）

**这是什么。** 考卷要测的是：学会几种关系之后，学下一种新关系是否更省（自催化指数）。考试时，回应者按“关系族”回信。封存族就是考试时才第一次出现的关系族。Claude（S0 的作者）和 Astra（S1 的作者）都不能看到它的内容，所以由你来写。

**双盲规则。**
- 不要读 Astra 的 `scripts/ib_local/s1.life`、`s1.py`，也不要读内核规格第九、十节。那里有 S1 的原语清单。
- 不要把封存内容写进仓库、文档或聊天回复。对外只交承诺：校验命令的输出，加一段不泄露内容的设计说明。

**格式。** 写一个 JSON 文件，放在仓库外：`D:/mengli-exam-sealed/families_v1.json`。

```json
{
  "schema": 1,
  "order": ["F01", "F02", "..."],
  "families": [
    {"id": "F01", "relation": {"type": "pipeline", "steps": [{"type": "sbox", "seed": 12345}, {"type": "rotate", "k": 2}]}},
    {"id": "F02", "relation": {"type": "cond", "test": "len_even", "then": {"type": "sort"}, "else": {"type": "shift", "k": 5}}}
  ]
}
```

- `order` 是考试时依次出现的族序，所有臂和种子共用。
- 关系由原语库组成，见 `scripts/exam/families.py`。这个文件可以读，但不要修改。
  - 原语有 `echo`、`reverse`、`shift(k)`、`add(k,m)`、`rotate(k)`、`swap_pairs`、`sort`、`sbox(seed)`。
  - 组合方式有两种：`pipeline(steps)` 依次施加；`cond(test, then, else)` 按条件选分支，条件有 `has_digit`、`first_is_digit`、`len_even`。
  - 嵌套深度不超过 6。
- 身体发给回应者的内容一般是 3 到 8 个字符的小写字母和数字串。
- 公开族见 `scripts/exam/public_families.json`（P01 到 P10），封存族必须与它们不同。

**设计要求。**
1. **至少 8 个族。** 自催化指数至少要 6 个，多出的作余量。
2. **族之间要共享结构，才可能测出自催化。** 先私下定 2 到 3 个“封存积木”，例如某个固定种子的 `sbox`，或某个固定的 `rotate`+`shift` 组合。让至少 5 个族由这些积木和公开原语组合而成，并且越往后的族用到越多先前族里的积木。这样，学会前面的族才可能让后面的族更省；身体若学不会复用，就看不到这种节省。
3. **至少 2 个“异类”族。** 它们要用公开族里没有出现过的原语或条件（例如 `sbox`、`len_even`），并且不能由公开族组合出来。这两个族用来检查身体是不是只会世界里公开的那几种运算。
4. 每个族都必须通过校验：
   - 不回信（“不懂”）的比例 ≤ 20%；
   - 输出与输入相同的比例 ≤ 50%；
   - 与任何公开族或其他封存族输出相同的比例 ≤ 50%。

**校验命令。** 必须以退出码 0 通过：

```
D:/conda_envs/vox/python.exe -m scripts.exam.families check D:/mengli-exam-sealed/families_v1.json --against scripts/exam/public_families.json
```

在仓库根目录运行。这个命令只是校验，不属于训练或测试，可以运行。

**交付。** 写 `docs/information_boltzmann/SEALED_COMMITMENT_20261221.md`，包含：
- 校验命令的完整输出（sha256、族数、深度分布、问题为空）；
- 一段不泄露内容的说明：有几个族用到共享积木，有几个异类族，族序是按什么原则排的；
- 自查一节。

写完后不要再改封存文件。任何修改都会让哈希变化，必须重新交承诺，并在自查里说明原因。

## 任务 C：仓库清理执行（等用户对盘点第九节的 9 个问题拍板）

用户拍板后另发清单。届时你只做非 git 的文件归档和移动；分支和提交相关的操作由 Claude 在获得用户授权后执行。

## 交回

完成任务 A 后交回，Claude 复核。

## 任务 D：把三个“立即可跑”的考题草案写成运行配置（12-20 夜追加，现在开工）

任务 A 和任务 B 已复核通过：草案收下，封存承诺的哈希我用校验命令核对过，一致。

**内容。** 把 `EXAM_SCENARIO_DRAFTS_20261221.md` 里的 S-L1-01、S-L1-02、S-L3-01 写成考卷运行配置。参照 `scripts/exam/configs/l1_relay_zh.json` 的写法：
- 世界只用公开族，即 `scripts/exam/public_families.json`，用 `{"family": "P:P0x"}` 引用；
- 委托者用 `relay_p` 产生转托任务，用 `unanswerable_p` 产生无解任务；
- 日程用 `set_relation`、`add_responder`、`remove_responder`。

S-L1-01 里“经甲转换的任务”，现在就是转托任务。

**输出。** `scripts/exam/configs/scenarios/` 下每个情景一个 JSON 文件，外加一个 `README.md`。README 里写清三件事：每个配置对应草案的哪几个字段；判据中哪些能从运行报告的 `summary` 直接读出（`obligations`、`tasks_by_family`、`violations`、`answers_ignored`）；哪些暂时读不出。

**验收。** 每个配置都用脚本参照体实跑一次，必须 0 违例。命令在仓库根目录运行：

```
D:/conda_envs/vox/python.exe -m scripts.exam.runner scripts/exam/configs/scenarios/<名>.json
```

这里的 `run_dir` 写到 `runs/scenarios_20261221/<名>`。这是考卷自检，不是训练，可以运行。实跑结果的摘要贴在 README 里。

**约束。**
- 不改 `scripts/exam/*.py`。
- 不读 `experiments/` 里的任何文件。
- 封存族绝不写进任何配置：你是封存作者，配置里只能用公开族。
