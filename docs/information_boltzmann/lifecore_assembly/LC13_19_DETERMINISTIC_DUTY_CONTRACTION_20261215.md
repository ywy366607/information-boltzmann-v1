# LC13/14/19 确定性义务后继的生成压缩（2026-12-15）

当前运行线 b344b95d010a20d8fe7b2ce7787e0cfe63724ba8 不改，原生验收分支 research/lifecore-native-checkpoint-material-20261215 从24f0883f推进至 b39fbfb4fbed18907ad1b56d5b9a6cc6cf3e30eb；无新增运行模块/管理器/LC编号，不修改原计价，不提升验收等级。继承GOB Step.pull/Need.both，针对现行UnifiedLifecoreBody._duty_menu_builder 原递归中每层唯一动作、每轮恒定成本与补给差的实际合同。

设S=SAFE，x0=terminal_debit≥0，d=r_cost-grant_obs。每轮子树只有单一guard=S+x及debit=x，Step.pull(S) = S+x。原递归 x(k+1)=max(0,x(k)+d)。d≥0时不触边；d<0时首次触0后保持0，故精确闭式x(k)=max(0,x0+k*d)。保留k≤0的fulfill/奖励1，其余round/奖励0；保留原整个树与签名、外层认证/收费/fallback。两来源外层资源需求相同，至少一非零支持，充分求解的现金需求是max(current_guard,S+x(k))，与该模型的信念权重无关。非任意分支与任意实际未来的安全证明。

隔离原函数及原GOB Step运行：3050组（非真实生命流）原/新完整树、Fraction值、保护现金、直接标量公式全等。solve_public_menu 88705→8793，pull_tree 174360→14536；局部Python计时1.694→0.256s，非整流物理或钱包收益。另3000组完整菜单签名/树形/值/需求对照全等。原函数规范化（忽略空行/缩进与计数器）FNV-1a指纹：builder04435d77/pull3e5a9fc6/eval47dd4ecf/solve9a1e40f3，与远端源一致。未运行完整原生工厂；原生候选只更改子递归五行，并增225组实际工厂完整metered证书对照测试。

负结果：3050组以work_settled=work_bucket设参，旧无付费direct_bound比充分求解需求低2619、同431；广域参数含非可达情形，充分求解需求超过CAP 1846，不能静默截断。原duty:v7键漏horizon_work，构造同键duty:v7:1:0:34:2:15:100:50、horizon_work612/782、need1296/1636、菜单签名不同，非实际可达缓存错命中证据。保留当前证书外层，后续应在已知合同下直接反求整个保护资源，验证不必生产/驻留duty_plan；先验收候选、比较付费/无付费、lease/cut/原在途义务/不确定补给及不可逆burn，不把模型精确等价冒充整个经济轨迹等价。

包 Lifecore-deterministic-duty-contraction.zip SHA256 bf8a0156874e704a6dafcbdb45b6e972e0fd959a30798c6754b5acf12a11e2b7，含实际运行的两套脚本、原GOB helpers、JSON与manifest。容器git网络仍失败，Lean/XLSX未验/同步。原生复验: python -m pytest -q tests/test_lifecore_phase6_cumulative.py -k "certified_checkpoint_quote_single_read or single_action_duty_tail_closed_form"；再全量回归。未声称持续正自催化网络闭合。
