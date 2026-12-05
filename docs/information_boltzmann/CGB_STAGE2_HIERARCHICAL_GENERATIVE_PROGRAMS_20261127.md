# 阶段 II 细分设计：层级生成程序库与统一因果掩码

> 历史资料：本工程路线已于 2026-11-28 撤回，相关实现和审计设施已归档。当前身体接线见 [五行闭环回退记录](CGB_FIVE_PHASE_ROLLBACK_20261128.md)。本文保留原研究过程，代码位置不作为当前入口。

> 上级总装：[CGB_SCALING_CLOSED_LOOP_UNIFIED_20261126.md](./CGB_SCALING_CLOSED_LOOP_UNIFIED_20261126.md) · 前置阶段：[阶段 I](./CGB_STAGE1_USE_LEDGER_AND_PRIOR_SATURATION_20261127.md)

当阶段 I 保证每个实例的信用账本真实无误后，阶段 II 解决**学习维数**的根本问题：不再让梦漓把 $N$ 段相似经历当成 $N$ 个互相独立的局部关系从头学起，而是把重复出现的因果子图抽象成版本化的生成模板 $\mathcal{G}_\psi$，让大量不同经历共同约束少数共享未知量 $\xi\in\mathbb{R}^d\ (d\ll N)$，并使正向预测、逆向补全与规则发现共用同一个可执行程序核。

---

## 1. 数学模型与合同

### 1.1 固定信息预算下的维数上限与共享降维

设身体在单位资源内最多能获得的信息/更新算子为 $F\succeq 0$ 且总迹预算 $\operatorname{tr}F\le B$。对于 $N$ 个互相独立、等尺度的未知方向，最小特征值受限于：

$$
\lambda_{\min}(F)\le\frac{\operatorname{tr}F}{N}\le\frac{B}{N},\qquad
\lambda_{\min}(P^{1/2}FP^{1/2})\le\frac{p_{\max}B}{N}\quad(0\preceq P\preceq p_{\max}I).
$$

在独立假设下，无论预条件优化器如何局部调整，最慢方向都会被 $B/N$ 锁死。唯有用共享生成器矩阵/算子 $G$ 把多情境组织成共享坐标 $\xi\in\mathbb{R}^d\ (d\ll N)$ 与受控实例残差 $r^*$：

$$
y=G\xi^*+r^*,\qquad \widehat{y}=G\xi+\widehat{r},\qquad \delta=\xi-\xi^*,\qquad M=G^\top WG.
$$

固定正确结构与可辨识子空间上 $\dot\delta=-PM\delta$，加权误差能量 $\mathcal{E}=\tfrac{1}{2}\delta^\top M\delta$ 严格满足：

$$
\dot{\mathcal{E}}=-\delta^\top MPM\delta\le -2\lambda_{\min}(M^{1/2}PM^{1/2})\mathcal{E}.
$$

多实例的信息全部注入共同的 $G^\top WG$，使得罕见情境的未知参数能被高频或相关实例同时约束，从而在不突破单卡资源总迹预算的前提下打开有效谱隙。

### 1.2 迁移核 $\mathsf{T}_{ji}$ 与有用区别保护

设情境 $j$ 的局部预测为 $f_j(\vartheta)$、雅可比为 $J_j$、平方损失为 $\ell_j=\tfrac{1}{2}\|e_j\|^2$。在情境 $i$ 上做一次真实梯度更新 $\Delta\vartheta=-\eta PJ_i^\top e_i$，传播到情境 $j$ 的变化为：

$$
\Delta f_j=-\eta\underbrace{J_jPJ_i^\top}_{\mathsf{T}_{ji}}e_i+O(\eta^2),\qquad
\Delta\ell_j=-\eta\,e_j^\top\mathsf{T}_{ji}e_i+O(\eta^2).
$$

- **正向与负向迁移**：$\mathsf{T}_{ji}$ 是隐式由共享生成器和优化几何塑造的真实迁移算子。即使整体迁移核半正定，当传播方向与目标残差夹角为钝角（$e_j^\top\mathsf{T}_{ji}e_i<0$）时仍会发生局部负迁移。
- **动作条件化充分性**：为防止错误合并抹平有用区别，合并历史 $H_1,H_2$ 到同一模板绑定 $z=\pi(H)$ 须满足动作条件化充分性与忠实目标读出：

$$
\pi(H_1)=\pi(H_2)\Longrightarrow P\bigl(Y_{\mathrm{target}}\mid H_1,\operatorname{do}(a)\bigr)=P\bigl(Y_{\mathrm{target}}\mid H_2,\operatorname{do}(a)\bigr).
$$

直接对接已证的 `same_feature_error_floor`：一旦压缩丢掉了会反转合法行动后果差的特征方向，后续永远无法消除读出误差地板，必须拒绝合并且触发适用域分裂。

### 1.3 神经—程序混合生成核与六向条件推断

将离散程序的结构约束与连续神经生成器统一写为条件似然：

$$
P(Y\mid H,a)=\sum_{F,z}b_t(F,z\mid H,a)\,P_\vartheta\bigl(Y\mid\operatorname{Execute}(F,z,H,a)\bigr).
$$

在工程执行上把程序结构 $F=\mathcal{G}_\psi(z)$ 与局部经验绑定纳入联合生成模型 $p(\mathcal{G},F,z,X,Y,\text{学习轨迹}\mid H,a)$，分别遮蔽不同变量即可在同一个运行时内执行六种求解：
1. 掩 $Y$（已知 $X,F$）：正向预测后果；
2. 掩 $X$（已知 $Y,F$）：逆向追溯是谁、什么条件导致了当前结果（生成反问句的认知依据）；
3. 掩 $F$（已知 $X,Y$）：对比竞争机制并识别最贴合事实的局部因果程序；
4. 掩机制间关系（已知一族 $F_1,\dots,F_n$）：归纳抽象共同生成模板 $\mathcal{G}$；
5. 掩生成算子输入 $z$ 与新组合（已知 $\mathcal{G}$）：构造未见过情境的可检验假设 $F_{\text{new}}$；
6. 掩自身学习轨迹：在阶段 III 接管学习策略元预测。

---

## 2. 具体工程实现细节

### 2.1 `ProgramTemplate` 数据结构（改造 [generative_relations.py](../../scripts/ib_local/generative_relations.py)）

将原本硬编码的 `PROGRAMS = (('mother_response', 'ambient_transport', 'existing_continuation'), ('body_transition', 'existing_continuation'))` 升级为可增长的带类型模板库，每条对象保持纯外键与轻量配置以适配 4 GiB 设备：

```python
@dataclass(frozen=True)
class ProgramTemplate:
    template_id: str                  # 如 'tmpl:dialogue_clarify_v1'
    version: int
    parent_id: str | None             # 分裂或精炼来源
    role_ports: tuple[Port, ...]      # 抽象变量类型签名 (CONDITION, PARTICIPANT, ACTION, ...)
    calls: tuple[Call, ...]           # alpha-规范化后的共享操作子图
    scope_axes: tuple[str, ...]       # 适用域坐标轴
    scope_bounds: tuple[tuple[float, float], ...]
    shared_prior_ref: str             # 指向阶段 I 继承用的共享 NIG 先验键
    evidence_refs: tuple[str, ...]    # 支持该模板的真实 episode:xxx / event:xxx（不复制全文）
    dl_gain_nats: float               # 相比独立拟合的编码长度与留出边际似然净省
    active: bool                      # True=进入可执行混合，False=候选观察/已退化
```

关键原则：**对象实例（妈妈、爸爸、书本、新物体）是运行期动态传入的 `Variable` 绑定，不以新对象名字增加神经网络输出头**；各参与者的历史状态和可见线索直接进入 `Port.PARTICIPANT` 与 `Port.CONDITION` 张量输入，使同一句“你在找什么？”对不同对象产生不同预测后果。

### 2.2 低频 Calm 窗口的模板归纳、压缩与分裂算法

结构发现不阻塞实时交互界膜（Membrane），仅在无高优先级外部到达的 Calm 整理拍执行，并施加三重硬预算（每窗口最多评估 `max_candidates` 个子图、重放不超过 `max_replay_bytes`、耗时不超过 `budget_ms`），可随时中断并在下一 Calm 拍续接：

1. **规范化子图提取**：扫描 `use_ledger` 中已证实 `settled_pos` 的真实 `Call` 执行轨迹，对具体参与者编号与局部 `unknown_id` 做 $\alpha$-重命名，归并同构的角色连接图。
2. **显式编码长度与留出边际似然筛选**：只有使用显式可解码编码时才计入描述长度差 $\Delta\operatorname{DL}=L(\text{模板})+\sum_j L(z_j\mid\text{模板})+L(\text{留出}\mid\text{模板},z_j)-L(\text{独立拟合})$；结合 `generative_relations.py` 已有的共轭 NIG `marginal()`，在**跨人物/跨主题留出集**上验证 $\Delta\operatorname{DL}<0$。
3. **对立反例护栏与负迁移分裂**：专门检验“表面语境相似但行动后果相反”的反例对；若共享导致迁移核点积 $e_j^\top \mathsf{T}_{ji}e_i<0$ 压扁有用区别，直接沿区分轴触发既有 `organize()` 分裂路径，拆出子模板并调整 `scope_bounds`，同时绝不删除原证据外键。
4. **六类结构操作闭环**：覆盖实例抽象、机制组合、缺失变量发现、负迁移分裂、生成器修订以及高频固定子图的快速缓存编译。

### 2.3 六向统一求解器与可暂停推断栈（[causal_relation_program.py](../../scripts/ib_local/causal_relation_program.py)）

- 在 `execute(calls, bindings, generators)` 之外补充 `infer_missing_role(templates, partial_bindings, target_role, generators)`：
  - 当 `target_role == Port.RESPONSE/VALUE` 时复用现有前向执行与高斯混合输出；
  - 当 `target_role == Port.CONDITION/PARTICIPANT` 时（逆向推断“谁改了书页 / 对方不知道什么”），利用模板依赖图反向回溯前置变量，并在有限候选池或连续局部流形上求解最大后验绑定与竞争替代解释，把“仍不确定的关键缺失变量”标记为开放关切送回 `question_evidence_chain.py`；
  - 当 `target_role == 'template'` 时在兼容签名的 `ProgramTemplate` 候选上同时展开竞争后验，保留多个功能相近解释，不强行早早赢者通吃。
- **可暂停推断栈 $\mathcal{P}_t$**：把多步未完的假说比较写成可序列化的轻量状态写入检查点；外界一旦有新回复或新书页到达，立即恢复对应 `unknown_id` 上原本的假设对比，做到推理不阻塞听与说。

---

## 3. 对应的 Lean 4 形式化任务（L1 / L2 / L3）

| 定理组 | 形式化命题 | 代码检查与反例边界 |
|---|---|---|
| **L1：预算谱上限** | 证明 $F\succeq 0,\ \operatorname{tr}F\le B \implies \lambda_{\min}(F)\le B/N$ 及其预条件推广 $p_{\max}B/N$ | 绑定相同目标坐标系与归一化资源口径 |
| **L2：共享降维与迁移核** | 证明共享 $G$ 下能量严格指数界 $\dot{\mathcal{E}}\le -2\lambda_{\min}(M^{1/2}PM^{1/2})\mathcal{E}$，及一阶迁移核公式 $\Delta\ell_j=-\eta e_j^\top\mathsf{T}_{ji}e_i+O(\eta^2)$ | 纳入半正定迁移核下仍出现局部负迁移的反例 |
| **L3：动作条件充分与组合** | 在动作条件充分性、忠实读出和初始匹配下，证明有限时域轨迹一致性与近似组合误差界 | 纳入常量表示满足退化交换图却丢失全部区别的反例；绑定 `Call` 类型检查 |

---

## 4. 测试、训练与阶段验收标准

1. **四级留出评估数据集构建**（评估标签绝不进入身体训练）：
   - 不同文档与会话；
   - 不同人物与实体实例（如新对话对象出现时复用同一沟通模板）；
   - 不同主题与语料来源；
   - 已知因果操作的新组合与“条件相似但机制相反”的反例对。
2. **阶段 II 单元测试**：
   - 验证 Alpha-规范化能够合并跨对象同构子图，但拒绝对立反例合并且能正确分裂；
   - 验证六向求解器在同一模板与绑定下对缺失结果（正向）、缺失前提（逆向）与缺失模板（辨识）的一致性；
   - 验证可暂停推断栈 $\mathcal{P}_t$ 经历多轮对话穿插与存档重启后精确恢复原假设分布。
3. **阶段 B 单卡同源对照实验**：从阶段 A 同一完整检查点派生两臂——基准臂保持固定 2 词 `PROGRAMS`，候选臂启用可增长 `ProgramTemplate` 库＋六向求解器——在等资源预算下检验候选臂是否降低未见人物/主题/新组合留出集上的预测误差与适应更新次数。
