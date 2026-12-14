# LC18/20/21 已付共同后继读数：候选接合

基线 af105f1e929569a88989b32f5c6e415d8947728e。继承 LC04/07/11/14/18/19/20/21；不新增 LC、V22 或身体，不改冻结价格、语料和历史 JSON。保留主账本验收层级，待原生结果后再凝结归档。

## 实际变化
原 scope_residual_value 的同切口 memo 已经生成多个可达子状态的精确层与包络，但 refine_tail 仅使用查询根。现在提取共同 _scope_memo_key，并在 refine_tail 接入可开关的 _read_paid_substate_bound。完整公共律、状态、精化深度与上界范围必须一致，读取已物化 env_cache，不共享可变 DP 生成器，不访问未来证据。每次 donor 探测先付 1 work unit；原根暖路优先，未命中保留原冷路径。默认 share_paid_substates=False，未将候选结果冒充正式身体能力。

## 已验证 / 待验证
ChatGPT 工作容器未能通过 git 访问 GitHub（DNS），使用 GitHub connector 读取和提交实际源码。独立有限 Bellman fixture 实际通过 162 个等值、324 个生成律维度改变拒绝、81 个缺层/零预算/原根暖路检查。Fixture 的 4536 个冷状态钟层备份与 162 次付费探测不是相同成本单位，也不包括 donor 的初始代价，不能宣称真实身体加速或 Tier2/3。新增原生回归和研究 driver 尚未运行；未升级 LC 验收层级。

## 接续
```bash
python -m pytest -q tests/test_lifecore_paid_substates.py
python -m scripts.witness.lifecore_kernel.paid_substate_study /tmp/paid_substates.json
python -m scripts.witness.lifecore_kernel.paid_substate_study /tmp/paid_substates_all.json --all
```
先做短配对；原生合同保持且确有信息增量才扩全种子。真实钱包、原义务、编辑收益、探测费用、停算、动作分化、总净值一同对照。拒绝无真实净收益的复杂化。此接合只检验同切口已付产物是否能成为后继生成条件，并非跨拍学习与持续自催化已闭合。接下来沿 CORE_COMPACT 继承有偿首用修订、高阶递归生成及 LC22 连续语言生活，不把缓存优化扩张为新的研究路线。
