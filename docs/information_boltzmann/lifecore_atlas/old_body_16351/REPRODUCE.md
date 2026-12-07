# 复核与制品取舍

本目录不包含对话正文、权重、原始档案、凭据和本地绝对路径。使用 [16351 Release](https://github.com/ywy366607/information-boltzmann-v1/releases/tag/checkpoint-old-body-16351-20261207) 原始数据及其公布的哈希，运行源码固定在 `731365146bdf95359a62cb24a5fd50581545a800`。本审阅分支的父提交不是这次实盘的执行源码。

| 证据 | 脚本 / 结果 | 能用于什么 | 不能用于什么 |
|---|---|---|---|
| 日志口径复核 | [较详细外部统计](tools/audit_metrics.py) / [整合时重跑 JSON](evidence/metrics_audit.json)；[独立核验](tools/verify_mengli_16351.py) | 固定分母、动作收件、回执日志、训练计数；后一脚本另核验 SQLite 结构、全程准入与终点留存 | 单次日志不是因果干预；缺值不是零作用 |
| 原生 CPU 槽位反事实 | [来源方原生脚本](tools/replay_slots.py) / [来源方提交的实际结果](evidence/slot_replay_native_supplied.json) | 加载发布身体模型、核验 3 个资产哈希，固定一切仅设失效规则槽为 -1；另测删除整条记录作为不同干预 | 终点回读不等于按历史状态重演，也不测 GPU 或端到端闭环 |
| 独立 CPU 张量反事实 | [本次整合张量复核](tools/replay_slots_tensor_only.py) / [复跑 JSON](evidence/slot_replay_tensor_only.json) | 受限载入张量，在固定输入上从锁定源码提取原求值入口，小块或整批比较，验证现象不依赖单一种恢复方式 | 不加载完整身体；不以两种运行方式逐样本相同为先验 |
| 统一交互提案原型 | [离线脚本](tools/mengli_contact_cut_16351.py) / [实盘日志复跑摘要](evidence/contact_shadow.json) | 精确整组对象匹配、固定历史路由，区分已有匹配草稿与必须重拟；验证作用域和回执身份的单元测试 | 没有反事实路由分数，没有重发行动，也没有学会新的证据估价；不属于默认执行路径 |
| 求证与事实修订补充 | [原生脚本](tools/inquiry_followup_native.py) / [来源结果](evidence/inquiry_followup_native_supplied.json)；[独立张量脚本](tools/replay_inquiry_tensor_only.py) / [复跑结果](evidence/inquiry_followup_tensor_only.json) | 匹配相同的 `(s,s)` 输入，以写入守卫消除门控未通过时的清槽，比较逐规律轨迹及首选规律；在内存副本重放 `episode:24` 的事实更新 | 不同于仅屏蔽十条失效规则的实验；不改变身体，不派发求证，不解决有效规则共享槽 |

此前的 DynaYaRN 是留存和读取的机制探针，不能证明实盘首因是 GDN 衰减；AGOM/自编辑有限见证是候选质料的研究支线，并非旧存档上的接入；若干影子补丁和本地微基准只用于缩小问题，不随这次审阅并入运行代码。这里收录的是能改变改造决策的证据，而非把未采用实验全部翻成默认实现。

## 1. 日志与 SQLite

Python ≥ 3.11。使用临时输出目录；脚本只读发布数据，不连接服务。

```bash
python tools/audit_metrics.py /path/to/mengli_16351_logs_and_metadata.zip /tmp/mengli_metrics.json
python tools/verify_mengli_16351.py /path/to/mengli_16351_logs_and_metadata.zip /path/to/archive.sqlite
python tools/mengli_contact_cut_16351.py /path/to/mengli_16351_logs_and_metadata.zip
```

## 2. CPU 张量反事实

另需 NumPy 和 PyTorch CPU（本次用 2.8 CPU）。核对发布目录原始 `last.pt.gz` 哈希再解压；脚本复查解压文件与 SQLite 哈希。另建干净工作目录，放且只放一个发布 SQLite，并从锁定源码的 `scripts/ib_local/` 复制 `relation_discovery.py`、`causal_relation_program.py`、`shared_relation_basis.py` 到那里。脚本仅提取已经核查的这些源码函数，请勿替换为不明版本。它不需要本地语料、CUDA 或旧训练进程。

```bash
cd /path/to/replay-inputs
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" MENGLI_THREADS=2 MENGLI_CHECKPOINT=/path/to/last.pt \
    python /path/to/old_body_16351/tools/replay_slots_tensor_only.py
```

## 3. 原生交叉复核

在锁定源码根目录安装其 CPU 依赖。来源方路线用本地真实存档重建测试引擎，含旧项目的检查点对象：它逐项验证 3 个硬编码的精确发布哈希，然后才使用 PyTorch 完整反序列化。**只在你信任这份固定发布检查点和锁定源码时运行**；若只复核结构反例，优先用上面的受限张量路线。本次整合不把来源方提供的原生执行冒称为新跑了一遍。

```bash
PYTHONPATH=. python /path/to/old_body_16351/tools/replay_slots.py \
    --checkpoint /path/to/last.pt --archive /path/to/archive.sqlite \
    --logs /path/to/mengli_16351_logs_and_metadata.zip --out /tmp/mengli_native.json
```

## 4. 补充：同一轨迹跨越预测、求证和事实修订

原生路线与第 3 节的参数相同，只把脚本换成 `tools/inquiry_followup_native.py`，输出换为 `inquiry_followup.json`。仅对经过该脚本三项固定哈希核对且你信任的发布制品使用原生完整反序列化。

张量路线沿用第 2 节的目录、锁定源码和受限载入；脚本从同目录的 `replay_slots_tensor_only.py` 复用载入与哈希核验。

```bash
cd /path/to/replay-inputs
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" MENGLI_CHECKPOINT=/path/to/last.pt \
  python /path/to/old_body_16351/tools/replay_inquiry_tensor_only.py /path/to/archive.sqlite
```

复算对照：8,100 条 / 2,917 作用域差异 / 2,917 逐规律偏移差异 / 148 首选差异 / 103 原求证入口点验；事实见证分别核对写入 ID、切域事件与收益容差，而不是只比一个事件列表。张量复算的慢预测头按照锁定源码 [LatentNavigationV2](https://github.com/ywy366607/information-boltzmann-v1/blob/731365146bdf95359a62cb24a5fd50581545a800/scripts/ib_local/latent_navigation_v2.py#L234-L247) 恢复线性→SiLU→线性。副本时钟仅填入本地切域记录，不纳入跨实现比较。

## 5. 参与者标签与未知来路的反例

另开空目录，从上述锁定版本的 `scripts/ib_local/` 复制 `causal_relation_program.py`、`relation_discovery.py` 和 `shared_unknown_bindings.py`。脚本先校验这三个文件的 SHA-256，再抽取实际源码函数；依赖 CPU PyTorch，不用权重、不接通信环境。反例只写隔离的内存 SQLite。

```bash
python /path/to/old_body_16351/tools/verify_identity_16351.py \
  --archive /path/to/archive.sqlite --logs /path/to/mengli_16351_logs_and_metadata.zip
```

不传两个参数即可只运行受控反例；同时传入则连同只读历史扫描一起运行。摘要见 [identity_provenance.json](evidence/identity_provenance.json)；不能从历史数据的缺项判断没有发生碰撞。


## 6. 信用生命周期与数值门收尾复核

沿用第 2 节的精确解压检查点、CPU PyTorch、NumPy 和源码目录，再从锁定提交复制 `gaze_pointer.py`。脚本依赖同目录的 `replay_slots_tensor_only.py`，后者以受限方式加载检查点；不执行模型训练或实际接触，从中读取视线账本。还用原局部函数分别做满账本驱逐、退休父级、近零硬门三个受控小反例；写入只发生在内存夹具。

```bash
cd /path/to/replay-inputs
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" MENGLI_CHECKPOINT=/path/to/last.pt \
  python /path/to/old_body_16351/tools/verify_lifecycle_16351.py /path/to/logs.zip /path/to/archive.sqlite
```

[evidence/lifecycle_review.json](evidence/lifecycle_review.json) 不含原始对话或权重。注意决策序号不是物理时间；检查点的留存组成也不是整个运行的逐事件驱逐历史。

精度支线复现：沿用第 2 节的命令和环境，在 `replay_slots_tensor_only.py` 前分别设置 `MENGLI_SLOT_CASE=float64` 或 `MENGLI_SLOT_CASE=source_axis_plus_1e-6`，并设 `MENGLI_THREADS=1`。第二种只改 source 编码第 0 坐标，action 不动。这两项是敏感性探针，不是对 3,409 / 3,420 差异样本的归因。
