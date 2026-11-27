# v21 事件世界：正式接线与恢复修复

日期：2026-11-26。对应用户授权“你直接给改好吧”。

## 这次修复解决什么

原实现拥有事件账本和独立测试入口，但正式高层执行仍会走旧路径。独立入口还把表达生成放在消费之前，使用文本增益替代原身体 finite-U 结算。单独测试能够通过，无法证明生产运行已经沿新因果顺序工作。

现在以 `event_world_runtime.py` 调度现有完整 `engine.step()`：

1. 选择并读取已经到达的事件，完成原身体学习。
2. 下一次表达前选择接收者，把对象摘要送入现有语言条件端口。
3. 原生成路径发声、自听一次，保存实际表达、原生 actor 资格和表达前冻结的因果查询。
4. 后续接收阶段用实际观测完成原经历写入、关系修订、finite-U 结算和后续用途链。
5. gaze 路由资格按事件中的 `reply_to_action_ids` 回到实际发送选择；注意选择使用本次真实结算。

生产开关仍为 `--event-world-v21`。`autonomous_cycle.dispatch`、`alif_executive.step_body` 与 `UnifiedWorldPort.take` 已接入该调度。旧 greenlet 的中途让出不嵌套在新事件阶段内，调用返回时阶段已完成，可以保存。

## 具体改动

| 问题 | 实现 |
|---|---|
| 独立简化循环绕过完整身体 | `world_learning_cycle.event_world_step` 只作为调度兼容入口，学习由原完整 mixin 栈执行 |
| 生成后才读输入、选对象 | 接收先完成；接收者摘要在 `_utter()` 前进入既有问题条件端口 |
| 回应到来时再次生成旧表达 | 接收阶段取保存的真实表达记录，原表达字节仅用于经历身份，已经自听的字节不再次写入 |
| 路由结算重新计算过去梯度 | 决策时保存包含 STOP 的 score 资格及决策前基线；后果到达时使用原资格 |
| 不可用证据占掉去重键 | 未测反馈保留重试机会；只有实际应用或明确过期才终结相应支付键 |
| 世界时间不推进 | 实时时钟推进；恢复重新绑定单调时钟起点，停机时间不冒充身体活动 |
| API 请求结束后才登记 job | 调用前登记并 fsync 请求日志，调用后记录结果；未知结果进入核对状态，禁止盲目重发 |
| 账本 raw bytes 无法写 JSON | 元数据使用十六进制载荷，往返保留原字节 |
| 短消息没有可用回应端点 | 接收最后一个字节后做只读单步端点计算，向原因果关系库提供真实观测向量，无须人工补书页 |
| 保存时遗留活动 greenlet | 事件阶段直接完成原身体事务后返回；回归覆盖启用旧节律配置的迁移情况 |

主干策略仍以原 `metal_g` / finite-U 为结算对象，文本前后 NLL 是诊断字段。空观察是未测调度边界；表达阶段的原内部巩固记录保留，等待实际外界后果时不提前按虚构外部收益支付。

## 运行证据

### 回归与恢复

以下九组共 **84 项通过**，24 条警告：v21、v20 对话/准入、问题链、延迟信用/基线、CPD/合同、UnifiedWorldPort、gaze、Mother checkpoint、joint world cycle。

新增完整磁盘恢复测试在“已表达、回应待消费”的中间边界保存，然后分别继续原身体和重载身体。比较下一次真实接收的 `metal_g`、关切修订、因果结算、完整模型参数、优化器状态、原生待回传资格以及事件账本，结果一致。另有请求超时日志/幂等、JSON 往返、UTF-8 短预算、实时时钟和正式 ALIF 入口检查。

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
D:\conda_envs\vox\python.exe -c "import pytest,sys; sys.path.extend(['scripts/ib_local','tests']); raise SystemExit(pytest.main(['scripts/ib_local/test_v21_event_driven_social_world.py','scripts/ib_local/test_v20_dialogue_and_admission.py','scripts/ib_local/test_question_evidence_chain.py','scripts/ib_local/test_delayed_credit_evidence_and_baseline.py','scripts/ib_local/test_cgb_cpd_optimizer_and_contract.py','tests/test_unified_world_port.py','tests/test_gaze_pointer.py','tests/test_mother_checkpoint.py','tests/test_joint_world_cycle.py','-q','--disable-warnings','--maxfail=1']))"
```

### 32 层实机检查

- 从原 v18 cycle 8742 独立分支启动；源 SHA256 `5b2075100e3aea8a844533d4234173513106b8e2a1ec9c1755e09b503e64c1b6`。
- 命令启用 `--event-world-v21 --no-mother --budget-seconds 35 --eval-every-seconds 0 --context-baseline`。
- 实际生活时间 **37.65 s**，摄入 **7,434 B**，峰值显存 **2.140 GiB**，输出 cycle **8770**。
- 实际经历两次完整接收：cycle 8750 的 1,034 B、cycle 8756 的 1,600 B；两者 `mother_boundary.stored=true`、`finite_U.committed=true`、`evidence_kind=measured_external`。后者原生 `metal_g=0.0937938690`。
- 输出停在表达已保存、后果待处理的边界，完整检查点成功保存；独立载入评测和 ALIF 计数核对 `restore_exact=true`。该报告中的 restore_exact 是计数核对；更强的逐参数下一步恢复由上面的完整磁盘测试承担。
- 英文 16 KB NLL **1.5482997**，64 旧事实 MSE **0.1491907**；这是接线检查的读数，后续成长效果由真实长期互动检验。
- 本次新增付费妈妈调用 **0**；报告中的累计妈妈轮数来自继承存档。
- 报告：[cgb_v21_repair_smoke_20261126.json](../../results/published/cgb_v21_repair_smoke_20261126.json)。检查点：`D:\mengli-v21-codex-repair-final-20261126\body\last.pt.gz`，SHA256 `a798b2006b98f581cfa02d884369b39655ca0a4c455a941831f6d5498a5d58e6`。

## Lean 对应范围

`lean/CGBAxioms/reviews/EventDrivenSocialWorldV21.lean` 已用 `E:\lean\elan\bin\lake.exe env lean reviews/EventDrivenSocialWorldV21.lean` 实际编译通过。

修正原先过强的声明：字节定理证明拼接长度守恒；幂等定理证明键记录幂等；对象扩展定理证明上下文固定时已有对象的共享评分保持；恢复定理以真实 codec 的完整 roundtrip 为前提。Python 测试承担字节/状态编解码与下一步恢复对应检查。冻结基线定理只涉及优势值，与顺序优化器更新的可交换性无关。

## 当前实现的执行范围

事件账本可保存多来源事件和多个路由决策；主干仍采用原身体的一份待结算表达记录，并在下一次所选实际观察后完成该主干转移。一个合并消费批次对应一个主干后果向量，各来源字节、掩码、事件和路由身份在账本中保留。以后扩展为多个同时悬挂的主干行动、逐来源独立后果向量时，需要同步扩展原生 actor/查询队列，不能只增加邮箱。

Provider 当前仍在 dispatch 内同步执行；outbox 已覆盖调用前登记、结果记录与未知结果核对。把网络等待与 GPU 阅读物理并行属于后续执行器工作。此次没有启动付费长期生活训练，原训练存档保留。
