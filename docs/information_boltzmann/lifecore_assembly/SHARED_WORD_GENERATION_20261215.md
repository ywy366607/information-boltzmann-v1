# LC07/09/11/19/20/21：已有生成词的有偿分叉，2026-12-15

## 继承，不重立题

基线 2bf274bcb2799e51d8b0e9009c65121ea8ea0507。前一轮 paid_credit_consumer 仍待 Dot 原生回执；不将其宣称成功。继承 V21.31 版本作用词、threeway/assembly.py 的 Program.word / Arena / domain、现有 paid_program.common_prefix / LC09 四掩码。Dot 的 4a6dda17 独立验收已否定 340/340 单终态线性叠加，并给出共同前缀精确分叉的正见证。当前 unified_body 的 post_build 仍在同一合法种子上逐支 _run_mask，重复生成可共享部分。

本轮消去该重复：已认证的三个替代作用词 (10,01,11) 从同一合法状态出发；每一步仅在共享父状态内按完整不可变 atom 身份分叉。分叉后即便后缀相同也不把不同状态合并。事实 00 仍取真实冻结读数。旧计算律、联合损失及信用读数不变。无需 donor 搜索、永久缓存、扫描所有知识、线性合成终态或新的组织类型。

## 历史复验

使用原 V21.31 archive SHA256 3b106dfc3d83b6da9295046735edd23aecf0b0393a7ab7a4c0cd5c9e76a4daae。和 Dot 相同 340 个两已暴露修订合法切口，非独立新增样本。按每流均匀选 8 个切口，共 64（8 个有编辑流），实际调用原 temporal.packet/apply 与独立 assembly.cold_reference；冷零与最佳合法事实前缀两种起点，128 个三终态组；最大误差 1.4432899320127035e-15；64/64 交互非零并保留。最佳前缀有历史真实快照且顺序、全掩码冻结词合法，但当前运行体不一定常驻该快照。

逻辑费按现有 post_build 1/包+2/字节，另在绑定前计 3/行，在每次 word 比较前计 1。64 切口冷零独立 214506 -> 91988（含 bind 4842、compare 3116）；最佳合法共同事实前缀 25056 -> 21568（含 bind 480、compare 208）。两个起点各 64/64 严格节省。原 Python 历史数值生成阶段 process CPU 分别 2.938 -> 1.169s、0.361 -> 0.292s，仅一次运行，不是全生命周期或真实 GPU 价格。完整 340 数值执行在当前容器超时两次；另外实际运行全 340 结构计数（不执行矩阵），冷零 1141932 -> 481664；最佳共同事实前缀 157884 -> 111648（bind 3900、compare 2116），340/340 逻辑计量严格下降，不将计数当数值执行。原三个隔离测试通过，含 512 组短词穷举，错长、零预算、异父同后缀不得合并。实际计量脚本、逐条 JSON、测试随 ZIP 交付。

## 正式候选接合和开放边界

在 paid_program.py 加共享词求值，unified_body.py 的原 _emit_build 直接消费 domain 已生成词，沿用 relational_compile_packet_for_q / relational_apply_q；只改 factored 的 joint 路径，默认 share_joint_words=False。每次原 cold quote 仍保留，额外 worst overhead=6*(cut-n) 事前有钱包余量才启用；实际绑定 3/行，比较最多 3/行；即使三词立即完全分叉也不超 escrow，若无余量直接原路。不得据此推断必然节省。此候选不能用已知未来或错误 mask，保留原 4-mask 评价，真实证据只由原 hook 写入。

原生验收命令（尚未运行）：
```bash
python -m pytest -q tests/test_lifecore_shared_word_replay.py
python -m scripts.witness.lifecore_kernel.paid_joint_generation_study paid_joint_generation.json
```
默认复用原 Phase4 seq512/rev512（--all 补 seq256），保留独立 oracle、真实钱包、原义务，按实际冻结词与干预历史配对；总流若分叉，不能把全部费用差归因于局部共享。上一轮 2bf274bc 的 consumer 五臂独立验收继续保留。当前仅是既有词生成的候选精化，不是新增生命机制。没有完成原生累计回归、完整物理内存/CPU 经济或 LC18 Tier2/3；LC 最高等级与累计覆盖不提升。
