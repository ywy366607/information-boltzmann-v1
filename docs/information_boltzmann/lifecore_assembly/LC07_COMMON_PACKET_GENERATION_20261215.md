# LC07/17/22: 共同局部 Jet 原子直接用于状态读数（2026-12-15）

基线 058f3fd7d1502f3ced21265d77c48e7d6ad84025。继承 V20.2 Jet、V21.31 threeway/temporal.py op/packet/apply 的状态块投影及 LC17 relational_local_q/compose/apply。不是新增理论或组织。原 refine 的 byte_losses 分支为每字节构造一次无方向 (A,B)，factored 包编译随后再次构造含同一 (A,B) 的 Jet 原子。约化：6e3ce83d7b6c1a164666d913bdebf33cb444ef77 在原 packet compiler 添加局部读数回调，将已生成的 (A,B) 直接用于同一原有逐字节评分；factored 不再进行独立无方向算子构造。dense 保留原行为。其他 compiler 调用无回调，既有计价及 native_compute_log 中包编译/应用计数口径不变。没有消去逐字节状态应用，也没有声称完整物理费用下降。回调在原 refine 预留事务中使用，不冒称任意回调被 compiler 的 meter 计价。

历史实际运行：原 V21.31 archive SHA256 3b106dfc3d83b6da9295046735edd23aecf0b0393a7ab7a4c0cd5c9e76a4daae；12 merged 流576回执12288B；每包 alpha/beta/full 三种方向（1728组，非独立流）；用原 temporal 算子比较独立无方向构造与块投影，局部矩阵、逐字节损失、投影终态、完整 packet 宏误差全为0。局部构造次数73728→36864（不计独立 oracle 检验自身的构造）。保留真实历史状态与冻结 theta；复现脚本、JSON、原 temporal/material 源码与原归档随交接包保存。这是原历史合同数值见证，不是新原生源码已跑。

旧合同边界：原 refine 的 byte_losses 从结算前状态出发；异步读数的首字节事件 loss 从发起时冻结状态出发。历史样本中576回执有84次两时点首字节损失不同，冻结 loss 与原 event loss 最大差1.7763568394002505e-15。不能把结算处评分当作发起时预测，亦不可因此重写原有信用或默默改历史指标。此次仅明确注释，保持现有读数口径；未来验收LC21/22须区分两者，按原 V21.31 冻结版本合同核对。不是新理论反例。

5d4e9194ca4428516a2a5cd015fbc58653f3d180 在原 phase6 测试文件增加实际 compiler 三方向×有无认证规则核验：一字节一次构造、损失/终态/序列化宏/原编译计数等价。尚未运行原生测试或 Lean，未改变冻结JSON、现役主线或验收层级。执行 python -m pytest -q tests/test_lifecore_phase6_cumulative.py -k common_jet_atom_state_readout，后续原累计回归仍必需。前轮共享词及消费者候选仍待原生验收。
