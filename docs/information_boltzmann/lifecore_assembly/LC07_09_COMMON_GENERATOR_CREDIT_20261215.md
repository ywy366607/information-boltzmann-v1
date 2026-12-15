# LC07/09/11/12/17：同一生成器的有限干预读数

基线 8697690d55529b47a768291e11b1fcfe544ae169。承接上轮 Lifecore-common-body-generation.zip 的共同 advance（原在线前沿/按需α再生），继续继承 V21.32 Online 原 postuse_credit、V21.33 Use、V21.31 Arena/domain/certificates、GOB first-use 与整体后继反求。不重新立题，不新增持存组织。原三路包 SHA256 7125fff9b676d8c49509f1f194c88ae196f3826e8a9b305728f26fb75650c675，原 online 包 bb15f169be99b91f962347a10e6b369afc529a129ddabf955d67a1d9ee2aa21f；原 online manifest 通过。

本轮隔离副本保留原 cut、domain、certificate、修订选择、真实回执及费用，只替换 postuse_credit 的终态求值。事实分支直接消费 Paid.commit 的发起冻结预测 p，不从结算前状态冒充事实；反事实的认证作用词通过与在线和α再生相同的 advance（rank0）逐原子推进。若两词相同则无需替代生成。仍由原信用评价及准入决策。原 Arena 保留作用词身份及证书，不再构造其矩阵宏。原 witness_use 独立状态/Jet/预测/导数核验及账本核对原样使用。

两条原受控短混合流（顺/逆各20回执、每流3义务、grant2048）配对执行，17次实际首用观察信用、6/6后用义务；真实回执、信用决策、参数日程、钱包一致，总费7936/9295不变。配对收益差<=1.7763568394002505e-15，归一化价值差<=9.53265244518775e-14，独立oracle差<=1.2212453270876722e-15，后用导数误差<=4.718447854656915e-16，首字节NLL差0。配对比较排除浮点digest/error及原实现计数 compiled/compositions/parents，不排除收益或费用。两次结果JSON逐字节一致 SHA256 9c166924d26a3abac252f57f73c5a0f728f6eb309034e147cdd16e6629f2d3d3。

实际 Arena 包构造195→0、宏复合178→0；旧包字节构造1560，新直接作用171包1368字节（净少192，未重做完整事实词1368字节并非净节省，原Arena本已部分共享）。17次读取冻结事实。逆序live refine 20次fallback及170次compose保持。原收费未调，不能据此宣称完整经济或硬件提速。

交接ZIP Lifecore-one-generator-credit.zip SHA256 52b9ef5eeadcc09f91dcd81aad14c8b33cb7e8173652f7331d4c586b5271506b，含实际脚本、JSON、日志和manifest。用原两包解压覆盖得到ROOT后运行 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python credit_confluence.py ROOT result.json。两次同样本复现不计新增独立流。未修改现行 UnifiedLifecoreBody、冻结JSON、价格或验收等级；未跑现行四掩码联合信用/全量回归/Lean，尚待原生接合。不得将冻结首字节事实读数直接推广至其他cut、不同干预或任意全字节未来-use。
