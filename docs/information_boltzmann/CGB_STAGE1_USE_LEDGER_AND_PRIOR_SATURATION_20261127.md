# 阶段 I 细分设计：派生取用账本、先验饱和与前瞻用途合同

> 历史资料：本工程路线已于 2026-11-28 撤回，相关实现和审计设施已归档。当前身体接线见 [五行闭环回退记录](CGB_FIVE_PHASE_ROLLBACK_20261128.md)。本文保留原研究过程，代码位置不作为当前入口。

> 上级总装：[CGB_SCALING_CLOSED_LOOP_UNIFIED_20261126.md](./CGB_SCALING_CLOSED_LOOP_UNIFIED_20261126.md) · 前序基础：[v21 事件社会世界设计](./CGB_EVENT_DRIVEN_SOCIAL_WORLD_V21_20261126.md)

阶段 I 解决一个紧迫而具体的闭环断口：**让已经熟悉透的回应自动饱和到零边际营养，让每一条真实经验形成“触发修订 → 后续再取用 → 跨期实收后果”的可追溯链路**。只有把虚高的熟语捷径回报清零，并给延迟兑现的提问与新知识打开结算通道，高阶学习策略才不会退化为刷固定套话。

---

## 1. 实机运行病灶：单字捷径的账本真相

对 `mengli-v21-live-20261127-r2`（第 11706–12653 轮，共 238 次表达、230 次非空发声）逐轮核对后，发现单字输出（`1 字符`）在前半小时从 Q1 的 `5.4%` 压降到 Q2 的 `1.8%`，但后半小时在 Q3 与 Q4 陡然反弹至 `13.8%` 与 `13.3%`。第 12290–12653 轮之间的全部 15 次单字发声锁定在两个 1 字节符号上：`"I"`（10 次）与 `"\""`（5 次）。

拆开高回报样本 `#12291` 与 `#12562` 的底层结算记录（`body/metrics.jsonl` 与 `last.metadata.json`），病灶直接来自当前的局部评分作用域：

| 轮次 | 梦漓表达 | 收到外部响应 | `text_gain`（底座收益） | `unknown` 局部事实数 | 留一法评分跃迁（`before → after`） | `metal_g` / 优势 |
|---|---|---|---:|---:|---|---:|
| `#12291` | `"I"`（1 B） | `44 B` | `-0.0051` | `unknown:6820`（`n=1`） | `-0.2221 → -0.0014` | `+0.2207` / `+0.1891` |
| `#12332` | `"\""`（1 B） | `43 B` | `+0.0010` | `unknown:6797`（`n=2`） | `(-0.0251,-0.0293) → (+0.0983,+0.0999)` | `+0.1263` / `+0.1004` |
| `#12542` | `"\""`（1 B） | `43 B` | `+0.0010` | `unknown:6848`（`n=2`） | `(+0.0058,+0.0068) → (+0.1427,+0.1518)` | `+0.1409` / `+0.0662` |
| `#12562` | `"I"`（1 B） | `122 B` | `+0.0010` | `unknown:6851`（`n=1`） | `-0.2288 → -0.0431` | `+0.1857` / `+0.1035` |

同时，上述四轮的 `credit_results` 里均出现 `dec_in` 状态为 `missing_decision`（仅有发声决策 `dec_out` 记入实收）。问题根源清晰锁定在两点：
1. **局部口袋空先验失忆**：每开出新的 `unknown` 时，`score_scope` 对仅有的 1–2 条局部事实作留一法评分，退化为 `0` 证据的零先验。把“妈妈听到单字母/引号后的常规固定回复”放入该空口袋，立即从零先验跃迁出 `+0.14 ~ +0.22` 的虚高收益。
2. **缺新问题的前瞻结算与注意决策回流审计**：刚建立的新关切在当下几乎没有可用来评估的旧事实，必须通过后续新到达事件才能兑现真正预测价值；且入站注意决策 `dec_in` 与结算事件的匹配关系存在脱节。

---

## 2. 数学模型：先验饱和律与前瞻用途合同

### 2.1 先验饱和推论（从零先验到共享基线）

记身体已沉淀的跨情境共享先验参数与后验协方差为 $(\mu_{\text{shared}}, \Sigma_{\text{shared}})$。当新建局部问题 $q$ 继承父代/共享后验后再纳入行动 $u$ 带来的观察 $Y=G_u\Xi+\epsilon$（噪声 $R_u$）时，增量辨识价值为：

$$
\Sigma_q^-=\Sigma_{\text{shared}},\qquad
\Sigma_q^+=\bigl(\Sigma_{\text{shared}}^{-1}+G_u^\top R_u^{-1}G_u\bigr)^{-1},\qquad
\operatorname{VOI}_{\text{prior}}(u)=\operatorname{tr}\bigl[M_*(\Sigma_q^--\Sigma_q^+)\bigr].
$$

设目标读出残差在共享坐标下为 $r_e = Y_e - f_{\text{shared}}(H_e)$。对已彻底熟悉的交互模式（如 `"I"`/`"\""` → 常规接话），共享先验已学透其条件分布，既有 $r_e \approx 0$ 也有后验沿该方向协方差坍缩 $\Sigma_{\text{shared}} G_u^\top \to 0$。因此：
- 早期初次建立认知时，共享先验尚空（$\Sigma_{\text{shared}}\approx\Sigma_0$），用单音节探索母亲回应仍获得真实正收益；
- 彻底熟悉该回应模式后，$\operatorname{VOI}_{\text{prior}}(u)\to 0$ 且相对共享基线的评分差 $\log S(Y_e\mid R^{+j}) - \log S(Y_e\mid R_{\text{shared}})\to 0$，无需对任何具体词或标点编写硬惩罚规则，系统即自发把预算转移到高不确定性的澄清提问与书本检索。

### 2.2 前瞻用途测量合同 $B_j$

对任意真实修订事件 $j$，在修订触发瞬间冻结前提合约哈希 `premise_contract_hash`、角色绑定以及有/无本次修订的两套有界局部后验快照 $(R^{+j}, R^{-j})$（其中 $R^{-j}$ 包含继承自共享/父代先验的基线，不复制 32 层全模型）。后续真实外部事件 $e$ 到达时：

1. **防泄漏准入**：集合 $\mathcal{V}_j$ 仅依据结果 $Y_e$ 揭示前可知的前提条件（参与对象、主题/关切版本、操作前提）判定；禁止利用结果本身反选评估样本。
2. **同坐标系对比**：在结果揭示前，用当前统一编码器坐标分别由 $R^{-j}$ 与 $R^{+j}$ 给出前向预测分布，再与真值 $Y_e$ 结算：

$$
B_j=\sum_{e\in\mathcal{V}_j}w_e\Bigl[\ell\bigl(Q(R^{-j};H_e),Y_e\bigr)-\ell\bigl(Q(R^{+j};H_e),Y_e\bigr)\Bigr],\qquad w_e\ge 0,\quad\sum_{e\in\mathcal{V}_j}w_e=1.
$$

3. **去重与三态区分**：按 `event_id` 严格去重；超过观察时间窗仍无准入事件标记 `unmeasured`（严禁计为 `0`），实测无提升标记 `settled_zero`，造成预测恶化标记 `settled_neg`。
4. **防双倍计酬**：旁路稳定后接入正式用途时，严格拆开底座语言 `text_gain`、旧事实回看改善与前瞻迁移增益 $B_j$ 的统计范围，仅沿原决策的资格迹支付一次。

---

## 3. 具体工程实现方案

### 3.1 SQLite 派生账本 Schema（写入既有 `causal_archive_*.sqlite`）

在既有存档数据库增加两张轻量化外键表，不复制大文本原文：

```sql
CREATE TABLE IF NOT EXISTS use_ledger (
    use_id TEXT PRIMARY KEY,
    created_clock INTEGER NOT NULL,
    source_event_ids TEXT NOT NULL,      -- JSON list of event:xxx
    action_id TEXT,                      -- action:xxx
    reply_to_action_id TEXT,
    unknown_id TEXT NOT NULL,
    relation_id INTEGER NOT NULL,
    relation_version INTEGER NOT NULL,
    program_id TEXT,
    program_version INTEGER,
    premise_contract_hash TEXT NOT NULL,
    coordinate_version TEXT NOT NULL,
    used_at_decision TEXT NOT NULL,      -- dec_in:xxx / dec_out:xxx
    policy_version INTEGER NOT NULL,
    retrieved INTEGER NOT NULL,          -- 1=进入检索上下文
    altered_decision INTEGER NOT NULL,   -- 1=实际改变概率分布或预测均值
    prediction_before_norm REAL,
    prediction_after_norm REAL,
    observed_target_ids TEXT,
    settlement_id TEXT,
    measurement_status TEXT NOT NULL,    -- unmeasured / settled_pos / settled_zero / settled_neg
    compute_ms REAL NOT NULL DEFAULT 0.0,
    external_bytes INTEGER NOT NULL DEFAULT 0,
    replay_bytes INTEGER NOT NULL DEFAULT 0,
    provider_cost REAL NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS forward_utility_snapshots (
    revision_id TEXT PRIMARY KEY,
    unknown_id TEXT NOT NULL,
    premise_contract_hash TEXT NOT NULL,
    coordinate_version TEXT NOT NULL,
    expire_clock INTEGER NOT NULL,
    base_state_blob BLOB NOT NULL,       -- 有界局部 R^{-j} (含共享先验)
    revised_state_blob BLOB NOT NULL,    -- 有界局部 R^{+j}
    matched_event_ids TEXT NOT NULL DEFAULT '[]',
    accumulated_gain REAL NOT NULL DEFAULT 0.0,
    weight_sum REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL                 -- pending / unmeasured / settled_pos / settled_zero / settled_neg
);
```

### 3.2 核心代码接点与缺陷排查清单

1. **[finite_use_value.py](../../scripts/ib_local/finite_use_value.py)**：
   - 修改 `score_scope(engine, state, facts)`：当 `facts` 所属局部 `unknown` 证据少于安全阈值（如 `len(facts) <= 2`）且存在继承自父代/共享先验的条件均值与精密度时，留一法排除目标事实 `exclude_fact=fact.fact_id` 后不再跌回零先验，而是保留共享先验基线，从而消除新口袋的虚假落差。
   - 在 `observed` / `verify_commit` 增加前瞻快照创建与到达事件的旁路计分入口，先只写入 `forward_utility_snapshots` 与 `use_ledger` 而不改变现有奖励值。
2. **[causal_use_value.py](../../scripts/ib_local/causal_use_value.py)** & **[question_evidence_chain.py](../../scripts/ib_local/question_evidence_chain.py)**：
   - 在 `begin` / `settle` 把真实使用的检索证据、是否改变 `record['choice']` 以及 `premise_contract_hash` 写入 `use_ledger`，统一新问题初开（`new_concern_opening=True`）时的延迟挂账与跨周期唤醒逻辑。
3. **[gaze_pointer.py](../../scripts/ib_local/gaze_pointer.py)** & **[event_world_runtime.py](../../scripts/ib_local/event_world_runtime.py)**：
   - 保持 `kind == 'in'` 首步在 `has_unread=True` 下的策略停止上界保护（`P(STOP) <= 0.7503` 且 `behavior_logp == path_logp`），杜绝第 11706 轮式的未读队列饿死；
   - 排查并修复 `r2` 日志中出现的 `credit_results: [{'applied': False, 'application_status': 'missing_decision', 'decision_id': 'dec_in:...'}]`——核对入站注意决策 ID 写入 `_pending_ledger` 与 `deliver_credit` 结算时机或跨存档恢复后的生命周期对齐问题，确保非空消费对应的入站决策均能正确结算并从待结算账本安全释放。

---

## 4. 对应的 Lean 4 形式化任务（L8 基础合同）

在复用既有 [EventDrivenSocialWorldV21.lean](../../lean/CGBAxioms/reviews/EventDrivenSocialWorldV21.lean) 与 [NativeEventCreditTransition.lean](../../lean/CGBAxioms/reviews/NativeEventCreditTransition.lean) 的基础上，补充四条命题：
1. **先验饱和单调性**：若局部观测与共享先验完全一致（残差为零且共享精度非退化），按共享先验基线计分的边际效用严格小于零先验基线，且在共享收敛极限下趋于 `0`。
2. **前瞻准入非泄漏定理**：$\mathcal{V}_j$ 仅依赖于结果揭示前的历史事件前缀，因而期望前瞻差值保持行动策略的无偏性。
3. **跨事件去重幂等**：同一 `(revision_id, event_id, target_version)` 重复交付不会二次累加 $B_j$ 或重复发放梯度。
4. **注意策略防饿死有界性**：在存在未读事件时加施首步 `stop_logit` 上界后，单次采样概率之和仍严格为 `1`，且离线重放 `logp` 与采样时刻 `behavior_logp` 零偏差。

---

## 5. 测试、训练与阶段验收标准

1. **离线真实轨迹回放回归**：直接读取 `E:/mengli-v21-live-20261127-r2` 第 `#12291`、`#12332`、`#12542`、`#12562` 轮的真实状态和参数，对比“旧零先验留一法”与“继承共享先验基线”：验证彻底熟悉后的单字符固定回复边际得分显著回落至接近零，而母亲给出真实新澄清内容或新词释义时的边际得分保持明显为正。
2. **完整合同单元测试**：覆盖 `use_ledger` 外键对齐、前瞻快照 `unmeasured` 与 `settled_zero` 分离、`dec_in` 信用结算不再丢失、及带 `use_ledger` 状态的主存档精确往返恢复（`restore_exact=True`）。
3. **阶段 A 实机基线验收**：在单卡 4 GiB 上以旁路只记账模式运行 24 小时连续基线，核对无 `event_wait` 活锁、无 `missing_decision` 泄露，单字捷径占比随熟悉度上升自然回落，主动提问、翻书检索与多词连读比例上升。
