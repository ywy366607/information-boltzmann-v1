# LC06/12/15 原生共同质料候选 · 2026-12-15

基线 74ccb331316d1e67915a8266015d91876a62b294，原生候选 24f0883f47501006bba50157e6dcd1313abc33f4，研究验收分支 research/lifecore-native-checkpoint-material-20261215。候选直接采用单一Material路径，无双存储或默认开关；未合入原研究线，未提升LC等级。主线/现役/冻结原件不改。

原生 PaidProgram._bind_use 将报价和认证种子合一，plan_use保留三元组API，原生factored及dense恢复直接消费该事务种子。UnifiedLifecoreBody使用原Use初始化去archive后的schema，原Material事务内读出、可选出版。旧archive真实库通过一次迁移原子出版和DROP TABLE，拒绝双份或无效源，不擦除原件。检查点采用共同organization表内typed alpha_checkpoint；原生_prune_uneconomical_continuations按kind=continuation容量剪枝，不能把已经预付固定租期的检查点直接纳入另一个策略，亦避免全驻留组织读取。此类型保留旧寿命和收费，非新增独立管理器。保留来源义务/版本/S事件摘要/内部S+J hash和形状校验；不声称J有独立外部认证。

实际运行精确候选模块（Git blob baf6207a542070b88c4029bf4672fc94acb8b9ca与远端一致）接原历史One/Bound与原V21.35 Material。顺逆×checkpoint/cut/retain/replay/adaptive十配对流200回执、30/30读出、85首用信用、100重开、310重复、6命中16出版，浮点差0，独立oracle 2.6367796834847468e-15、读出5.412337245047638e-16；每流费用和工作量同。顺序五政策费用7936/8752/7568/8704/8124；逆序9295/10111/8937/10063/9483；每流导数工作340/748/0/748/442。另13边界实际通过：带pending义务的旧库迁移、重开无表、显式cut、租期边界、少1不计算、发布收费异常回滚、恰够读出一次绑定不出生、重复不读不扣、双份拒绝原库不丢、无效legacy保留、迁移publish异常回滚、重试。历史回滚不等于原生不可逆burn。旧收费不变，JSON/hex空间负结果未解决，不宣称物理或钱包收益。

包 Lifecore-native-checkpoint-material.zip SHA256 23360d4606d44491e397eda2181a46c26353e14bd061a299b07f08e74492cba7；native_checkpoint_result.json c36708b9964d2ac2498107a2f3838e85c1af458b834e0c7ccdb77876691b5aa4；native_checkpoint_boundary.json b161ad494fdff7efca5980feac70a4d6d07b997a3440ec59b35ce15862fac5d3。复现用校验ROOT三路+online，包README给出命令。容器git ls-remote无法解析github.com；本地未执行完整原生工厂。Dot先验收候选8组 python -m pytest -q tests/test_lifecore_phase6_cumulative.py -k certified_checkpoint_quote_single_read，然后原生全回归、共同Jet/共享词、真实义务与费用、旧库副本迁移、Lean。缺语料如实报告。XLSX未同步。通过再合回，不继续堆未验收候选。
