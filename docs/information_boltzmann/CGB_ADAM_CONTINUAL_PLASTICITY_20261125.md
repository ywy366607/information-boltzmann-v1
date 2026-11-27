# Adam 持续可塑性：当前代码与形式推导

2026-11-25。只读核对生产代码、CPU 优化器算术、Lean 推导；未改运行优化器。

## 当前判断

BudgetedAdamW 保留 Adam 的 m/v 与偏差校正，在执行写入处增加分配与 Wiener 门控。关门时 m/v 仍接收梯度；p.grad=None 时该参数全部状态跳过。当前 config 开启 allocation/cooling/wiener。消除全局年龄退火解决了一类写入压制；旧二阶矩滞后及表征可塑性仍需分别观察。

实际更新（逐元素）为：

`m'=b1*m+(1-b1)*g; v'=b2*v+(1-b2)*g²`

`delta=-lr*gate*(allocation*mhat/(sqrt(vhat)+eps)+decay*parameter)`。

Torch 与 Triton 两个实现都先更新 m/v，再算门和写入；分配相位使用门控前的 proposal 能量。门和 allocation 的可恢复性与分母尺度是三个独立条件。衰减项也受 gate 调节，因此不能直接移用持续无门控 L2 正则的可塑性结论。

## Lean 验证

`lean/CGBAxioms/reviews/AdamContinualPlasticity.lean`：10 条命题，`lake env lean reviews/AdamContinualPlasticity.lean` 退出码 0。

用精确有理数表达实际 EMA 的代数关系。证明常值新证据下 `x_n=g+b^n*(x_0-g)`、同输入的历史差按 b 缩放、二阶矩凸界的余量分解、关门时仍累计证据、相干 Wiener 分子与分母相等、正信号仍可能低于拒绝阈值的具体例子、分配极值恢复恒等式、零方向/零门写入为零及开门小步长例子。

已有 GenerationBudgetedPlasticity.lean 的精确实数契约已核对。当前机器缺少 Mathlib 编译缓存，本次使用已安装的 Lean Std 核验独立有理数命题。平方根分母、浮点舍入、随机梯度统计、网络秩和长程功能收益未被此代数模型证明。

## 实码算术核对

报告 `results/published/cgb_adam_plasticity_arithmetic_20261125.json`。
CPU FP64，真实 BudgetedAdamW，默认 betas，Wiener 开，allocation 关闭以隔离分母与门，weight_decay=0。先1000次恒定梯度，再1500次改变后的恒定梯度。属于数值机制检查，不属于能力任务。

- 方向由 +1 变 -1：第6/7次门关闭，第10次门0.449，第20次0.959，第100次约1。新方向可恢复。
- 幅度由100变1：第50次门0，第100次门0.9856，实际执行方向仅0.01067；第693次门1，方向0.01607。单位梯度稳定参考方向约1。
- b2=.999 的历史差半衰期为692.80次有梯度更新。参数无梯度期间其局部时钟停止；不能直接换算成所有参数共享的墙钟半衰期。

## 现有身体证据与决策

v14 7200.92秒/7267轮评测：英文1.5842088、中文1.2219529、64旧事实MSE0.1562423；相同起点评测1.6151464、1.2492565、0.1702033。整体学习继续改善。日志没有足够的逐模块梯度尺度/有效更新量与表征秩轨迹来确认局部可塑性损失。

优先在后续维护边界补低频逐模块记录：当前梯度均方与偏差校正v之比、m与新梯度夹角、门/分配/分母分别造成的实际步长变化、相同自然文本上的激活有效秩与失活比例。按自然语种/渠道转换观察恢复过程，复用已有数据。若确认v滞后，设计保留历史状态的局部自适应二阶矩时间尺度；若梯度方向本身持续失活，则处理表征可塑性。生产配置暂沿用，避免仅凭运行年龄整体重置。

## 文献

- Dohare et al., Loss of plasticity in deep continual learning, Nature 2024: https://www.nature.com/articles/s41586-024-07711-7 。Adam在所测持续学习任务中出现死单元增加及有效秩下降；文献观察与本项目诊断分别记录。
- Adam on Local Time: Addressing Nonstationarity, NeurIPS 2024: https://proceedings.neurips.cc/paper_files/paper/2024/file/f2733d3b0dde1d74995f35a9cf442d38-Paper-Conference.pdf 。非平稳梯度下的优化器时标问题，可作为后续候选参照。
