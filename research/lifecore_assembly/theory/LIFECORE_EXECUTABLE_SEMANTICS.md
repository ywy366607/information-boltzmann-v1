# 共同有限内核与执行见证

`material.py`：新代码不导入旧求解器。`contract(v,rows)` 是唯一共享算术核心。Map 的 push/pull/then 调用同一核心；Kernel 的 bind/observe/wp 基于 Map，额外处理非负性、归一、合法分支。Graph 的 DP、CPre、固定点、refine 调用这些运算。`recovery_family` 输出公共分支树；`guards` 用坏集合投影计算有限等式守卫；`dual_affine` 把一方向仿射Jet嵌入普通矩阵。所有模型、原语、费用和保护输入显式给定，非任意回调执行器。

`verify.py`：原代码作为 oracle，真实 V21.2/4/5 图生成与 V20.2 局部导数为声明输入。原生使用 Torch；GOB 独立进程使用原模型与树菜单，浮点 Map 只做期望，不作硬安全证明。所有有限预算比较使用 Fraction。`gob_guard_extract.json` 是从 GitHub 源文件抽取 rich/tail key [7,5] 的14条规则，读数与结果用整数索引编码，非完整文件副本；不声称所有4096读数组合在真实世界可出现。GOB13 比较12个原先验和2424棵原树，不是重新训练。

运行：Python 3.10+，numpy、torch。`bash check.sh`；输出 results.json、gob_effect_results.json。复验会覆盖本包自身结果，不改 oracle 原件。

本轮不追求性能：稀疏字典和完整矩阵展开可能比专用因子算法昂贵。`Map` 标签集类型检查不能代替高阶依赖类型；没有在线图生成、预算控制求解器、时间/票据事务、自主释放或神经学习主循环。条件反证完整域只用于有限证书。真实语言身体必须保留版本、物理身份与真实证据来源，不能从预览生成真实标记。
