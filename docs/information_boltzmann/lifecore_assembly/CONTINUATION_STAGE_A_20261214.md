# Stage A：让已获支付保障的后续在付费精化中存活

2026-12-14 · 基于已发布基线 `44c14f59` 完成 **Stage A（A1–A5）**，并在同一 [UnifiedLifecoreBody](../../../scripts/witness/lifecore_kernel/unified_body.py) 上合流执行合同、不可逆燃费事前授权、回归报告与 Lean 证明（未开启 V22、未增设 LC 编号、未改动 `price='1/256' / reward=4 / rent=1`）。

## 1. 历史继承与本轮实际替换

- **历史继承**：V21.7 资源预留、`Step.pull` 基线回拉、V21.9 公开条件策略、V21.32 按需付费精化、GOB-13 共同后缀与 Phase 6 `IrreversibleBurnJournal`。
- **实际替换的路径与手写判断**：
  1. **消除 `f['reason'] != 'budget'` 隐式行动权限**（`unified_body.py` `_sign_program` / `reveal_future`）：`f['reason']` 退回纯诊断标签；每个 `_select_renewal` 与 `_select_future` 出口均签发统一 `f['program']`（`origin ∈ {'none','P0','P1'}`、`funded`、`wallet_at_sign`、`work_reserve`、`refine={status,fee}`、`branches` 叶子门槛、`verify_policy`）。`reveal_future` 仅依据 `prog['funded']` 与现时 `wallet >= reserve + contact_fees(late)` 决定晚读资格；真正无钱路径（`wallet=134`）仍写入 `late_refused='unfunded'` 并拒绝晚读，而观测落于签约分支之外时在钱包验资通过后记 `recertified=True`。
  2. **仅保护 `P0` 基线而非全候选最大门槛**（`unified_body.py` `_select_renewal`）：以 `p0 = max(baseline_feasible, value({}))` 的 `p0_reserve = p0.need` 替代 `max(p.need for p in baseline_feasible)`，释出本可支付的精化余量 `free_room`，并在 `renew_solve` 耗尽后直接以 funded `P0`（`refine.status='exhausted'`）进入 `reveal_future`。
  3. **求解与执行共享同一扣除求解上限后的公开条件程序**（[future_use.py](../../../scripts/witness/lifecore_kernel/future_use.py) `solve_renewal_cut`、`unified_body.py` `_select_renewal`）：调用前传入扣费下界 `wallet_post_bound = wallet_now - escrow`；`other_prefixes` 恒保留 `0`（零组织 `P0` 候选），无其余可行组合时返回显式 P0 回退而非 `assert best_plan is not None`；求解器输出完整公开菜单 `avail_idx`、各分支 `work_by_idx`、`branch_actions` 与最坏分支后继现金需求 `plan_need`；执行期删除旧有组织逐条挤压循环（原 `L1752–1771`）与 `feas_final/cand_f` 重选（原 `L1841–1857`），直接按实测验证结果 `known` 从 `avail_exec` 选取公开分支。

## 2. A4 不可逆燃费合同审计表

| A4 合同条目 | 实现机制 | 既有与新增验收入口 |
|---|---|---|
| 进程强制终止事前授权与已消耗工作持存 | `IrreversibleBurnJournal` 新增 `status/escrow`；`produce_metered_irreversible` 在 `emit_fn` 前写入 `status='authorized', fee=escrow`，`finally` 以 `finalize_burn` 转 `final` | [test_stageA_a4_burn_preauth_partial_and_failed_org](../../../tests/test_lifecore_future_use.py)（子进程 `os._exit(92)`） |
| 主事务提交后、燃费标记前中断 | 独立 autocommit `.burn.sqlite` 保留未对账行，重开校验 `lease` 后仅补标 `reconciled=1` | `test_real_exit_at_native_commit_boundary[commit-after]`、`test_renewal_cold_reopen_and_subprocess_crash_exit[commit-after]` |
| 重开幂等结算与多次重开不重复扣款 | `reconcile_unsettled_burns` 对未结算 `authorized` 行按 `escrow` 保守 finalize（`crash_conservative=True`），对照 `lease.step_id` 已付总额仅扣未付差额 | `test_stageA_a4_burn_preauth_partial_and_failed_org`、连续两次重开零双扣校验 |
| 余额不足时未结清燃费责任延后结算 | `debit = min(due, max(0, wallet - P.SAFE))`，仅当 `debit == due` 标 `reconciled=1`，后续 `grant()` 自动清偿 | `test_payment_residual_and_no_unearned_rights`、`test_stageA_a4_burn_preauth_partial_and_failed_org` (`wallet=P.SAFE+2`) |
| 组织生成失败后已烧费不消失、未完成组织不入账 | `BudgetExhausted` 或异常回滚主库时，`finally` 提交真实 `fee` 至 `.burn.sqlite`，且主库不发布未认证 `use_case / renewal_method` | `test_stageA_solver_meter_exhaustion_keeps_p0`、`test_stageA_a4_burn_preauth_partial_and_failed_org` (`_abort_org`) |

## 3. 回归验证与 Stage A 对照数据

- **全量回归与 Lean 证明**：8 份 canonical 套件（含 A1 复现与 A4/A5 全部 9 项新增合同单测）及 `test_v_gob_*.py` 共 **130 项全部通过**；[LifecoreFutureUse.lean](../../../lean/CGBAxioms/reviews/LifecoreFutureUse.lean) 新增 4 条 Stage A 定理（累计 **22 条**零 `sorryAx`：`escrow_preserves_p0`、`adopt_preserves_solvency`、`pull_max_funds_every_leaf`、`reveal_gate_reason_invariant`），全 8 份 `Lifecore*.lean` 在 `-DwarningAsError=true` 下零警告通过。
- **非续存零扰动验证**：[lifecore_continuation_stage_a_20261214.json](../../../results/published/lifecore_continuation_stage_a_20261214.json)（SHA-256 前缀 `39b1be76697b`，内含 9/9 源码及测试 SHA-256 校验通过，9 份历史 JSON 逐字节未改）实测 `never` 与 `cover` 在开发紧预算（`35/135/235`）全部 `counts / cost / realized_score / actions / stream / decision_gain` 与 `44c14f59` 逐字段全同；全 18 条紧预算流均保持 **`6/6` 原读出义务**，`late_refused_wallet = 0`，`p1_rejected_after_fee = 0`。

| 拆分 · 模式 | `44c14f59` 完成 / 总分 / 租 / `bstop` | Astra 隔离完成 / 总分 | **Stage A 完成 / 总费 / 总分 / 租 / `bstop`** | `late_after_exhausted` |
|---|---:|---:|---:|---:|
| 开发紧 · `renewal` | `85 / 230.53 / 106 / 11` | `91 / 254.52` | **`92 / 28041 / 258.46 / 64 / 3`** | `2` |
| 开发紧 · `renewal_once` | `88 / 242.92 / 59 / 9` | `91 / 254.96` | `90 / 27799 / 251.41 / 49 / 3` | `2` |
| 开发紧 · `renewal_direct` | `85 / 230.83 / 90 / 10` | `90 / 250.59` | **`91 / 28152 / 254.03 / 62 / 4`** | `3` |
| 留出紧 · `renewal` | `90 / 250.55 / 87 / 9` | `93 / 263.30` | **`93 / 27932 / 263.30 / 94 / 0`** | `0` |
| 留出紧 · `renewal_once` | `91 / 255.09 / 60 / 5` | `94 / 266.67` | `93 / 27949 / 263.02 / 61 / 1` | `0` |
| 留出紧 · `renewal_direct` | `87 / 239.20 / 108 / 12` | `93 / 262.65` | **`93 / 28058 / 262.74 / 90 / 2`** | `1` |
| 开发常规 · `renewal` | `103 / 285.92 / 128 / 0` | — | `103 / 32569 / 285.79 / 128 / 0` | `0` |
| 开发常规 · `renewal_once` | `103 / 287.27 / 101 / 0` | — | `103 / 32246 / 287.19 / 101 / 0` | `0` |
| 开发常规 · `renewal_direct` | `102 / 281.24 / 118 / 1` | — | **`103 / 32769 / 284.87 / 102 / 3`** | `2` |

- **差异与保留负结果说明**：
  1. 开发常规 `renewal` / `renewal_once` 外部动作序列与 `44c14f59` 零差异（`n_act_diffs = 0`），仅 `future-use` 因 `other_prefixes` 强制计入 `0` 与 `wallet_post_bound` 略增 `+24/+8/+1`（`renewal`）及 `+12/+6/+2`（`renewal_once`）；`renewal_direct` 种子 35 挽回原先被取消的晚读（`35 -> 36`）。
  2. 开发紧预算中，`p0_reserve`（释放非 `P0` 候选占用的余量）与 `wallet_post_bound = wallet_now - escrow` 同 `funded` 晚读共同改变种子 `35/135/235` 第 4、6、11 拍的可行组织集与租金轨迹，使 `renewal` 升至 `92 / 258.46`（超过 `renewal_direct` 与 `renewal_once`）、`renewal_once` 为 `90 / 251.41`（Astra 隔离仅修改原因标签，未改变 `baseline_reserve` 与 Squeezing）。
  3. **仍保留的开放负结果**：在未改 `price='1/256'` 前提下，`never` 仍在开发紧预算（`94 / 268.46`）与开发常规（`103 / 290.95`）居总分之首；开发紧预算三种续存模式在 `realized_score` 之外仍表现为 `decision_gain=0.0`。

## 4. Stage B/C 明确未改（待下一阶段）

- `solve_renewal_cut` 内仍保持**按分支即时 `max(avail_p, value(kn_br))`**、**新生/幸存/跨作用域独立残值相加**与 **`other_prefixes` SURPLUS 前缀启发式**（将在 Stage B 以联合公开状态 $z$ 与独立小规模精确枚举替换）。
- `surv_certs` 摘要与旧数值复用校验（Stage C）暂保持原样，未在本阶段扩大修复范围。
