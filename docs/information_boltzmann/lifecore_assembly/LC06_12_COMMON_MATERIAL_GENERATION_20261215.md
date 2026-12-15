# LC06/12/13/15/19: 共同生成器与原 V21.35 Material

基线 9dfdebc5b645d00b244906cbac85ecfe090ddc1a。继承原 V21.32/33 Online+Use 的 one-generator 历史兼容性见证，直接使用原 V21.35 common-organization-material 和 paid-plan-regeneration 的 Material、Organization、Step.pull。两原档 SHA256 分别为 6127933cd7d9803216c4580ede834ae64e9907578246256ad6c74ba53d80af9b 与 4167d3bb1f404a9bc8a4884263ad307f38ac8e4b6c82949f7c290956bf062e41。原 Material 仅改文件名以避免与旧动力学 material 模块冲突。

在隔离历史身体中去掉专用 archive 表，检查点成为原 Material 中一个 continuation；保留模型、front、origin、内容哈希和原租期。原 readout 与可选检查点出生通过 Material.produce 和 Step.pull 准入，费用及事务不变。首用 enough 换成等价 Step.pull。并非发明新组织机制，也非现行 UnifiedLifecoreBody 的新原生实现。

原 witness_use 真实文件、历史 oracle、冻结预测与账本核验：顺序/逆序 × checkpoint/cut 四对流，grant2048，每臂20回执、3义务。候选共80回执、12义务、34实际首用观察、40重开、124重复检查（同样本复用切断对照）；配对费用7936/8752/9295/10111不变，checkpoint每流340再生工作单位/2命中，cut每流748单位/0命中；这些收益原基线已有，不是 Material 迁移新增。独立 oracle 最大1.2212453270876722e-15，读出最大4.718447854656915e-16，配对比较浮点字段最大差0；沿用原 compare 排除浮点哈希/误差字段，不宣称整库字节相等。候选无 archive 表，12次检查点出版。

边界脚本真实回执后验证：少1单位拒绝且不执行 recover_alpha；恰够读出不强制可选检查点出生；提交前注入异常回滚且重开快照一致；重复读出无二次扣款；错误front及损坏组织哈希拒绝。异常回滚非断电试验。负结果：原 Material body+digest 4460B 对原S/J BLOB合计2048B，非整库占用；未测物理租金或耗时，旧报价不变。语义统一不等于经济改善。

交接包 Lifecore-common-material-generation.zip SHA256 7ebfb435bf4f5a7bf18b54fabc5beedebe87745959254cbc56f4cd12354ab1c6，含脚本、原提取依赖、结果及日志。运行 material_generation.py ROOT result.json 与 boundary.py ROOT boundary.json（ROOT沿用 one-generator 原两包）。未改变现行源码、冻结JSON或LC等级，未跑现行原生候选/完整回归/Lean；不证明条件发现或高阶递归全面闭合。
