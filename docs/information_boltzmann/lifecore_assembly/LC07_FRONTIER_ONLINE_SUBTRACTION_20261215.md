# LC07/11/17：原 V21.32 在线身体内的前沿约化实证

基线 ffa8281f02f0b09d2652efcb83e4549ac03aa2be。直接继承原 Causal.refine 的 sealed-prefix 约化与 GOB production.Step.pull / derive。未修改现役 UnifiedLifecoreBody；不叠加新候选。独立解压原 Lifecore-threeway-assembly.zip（SHA256 7125fff9b676d8c49509f1f194c88ae196f3826e8a9b305728f26fb75650c675）及 Lifecore-online-assembly.zip（bb15f169be99b91f962347a10e6b369afc529a129ddabf955d67a1d9ee2aa21f），online/manifest.sha256 全部通过。原 V21.32 Online.run 的实际 SQLite 事务、端口与信用原样使用。隔离子类只在唯一 slot 是当前待结票据、seq=endseq=front+1、op=NULL 时直接逐原子应用 local_jet；核对 chain S/J 与现态一致。其他情况直接调用原 refine。没有增加持存组织；历史收费 work=2*n+1 保持不变，不把代理计量变成经济结论。

12 条原实验流（sequential/reverse × grant512/256 × base/sham/feedback），每臂32回执；384次配对实际提交（每臂384，共768次执行）。与原 archive summary/trace 及配对 summary/trace 递归核对，浮点容差3e-11、跳过数值序列化的 digest/jdigest 字段；每次实际提交直接比较两臂 S/J。192顺序回执1536B走直接路径，192逆序全保原路径。状态最大差1.0547118733938987e-15，Jet 9.992007221626409e-16，NLL差0，参数日程数值、信用决策、真实回执和账本一致。顺序原包编译192/复合1536/编码192/应用192，直接后0/0/0/1536；逆序原样不变。增加空回执、重复提交及原postuse后注入异常的完整事务回滚/重开检查，均通过。两次执行主12流通过，第二次增加回滚检查；没有宣称CPU稳定提速。

交接 ZIP Lifecore-frontier-online-subtraction.zip（SHA256 cf3b7c441b2a420e0a1a1f0d4f2d734c6401f425648b45222a80eddb51882284）含 study.py、逐流 result.json、run.log、README、manifest。复现：解压上述两个原包（online覆盖三路包根目录），运行 python study.py <三路包目录> result.json。本轮是原在线身体真实执行见证，不是当前 factored LC17 / LC22 实际验收。原生候选、当前累计回归/Lean尚未执行，不升级LC，不改变冻结JSON、现役主线或价格。
