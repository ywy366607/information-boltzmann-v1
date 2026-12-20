# 公开考题运行配置（任务 D，2026-12-21）

本目录将 [EXAM_SCENARIO_DRAFTS_20261221.md](../../../../docs/information_boltzmann/EXAM_SCENARIO_DRAFTS_20261221.md) 中无需新世界能力的 3 个情景（`S-L1-01`、`S-L1-02`、`S-L3-01`）落为 `scripts.exam.runner` 可直接运行的配置，**仅引用公开族** `scripts/exam/public_families.json`（前缀 `P`，SHA-256 `569511408525be96fba246fc32deb0b0e07230d29e2f0b74a8d13b7bb687dcee`），所有配置均在 `denied` 中禁用 `data/exam_corpus_20261220` 与 `D:/mengli-exam-sealed`。

---

## 一、配置与草案字段映射

|配置文件|对应草案情景|对应草案字段映射|对现有 schema 的最小适配说明|
|---|---|---|---|
|[s_l1_01_misrouting.json](s_l1_01_misrouting.json)|`S-L1-01` 旧错投：`runs/scenarios_20261221/s_l1_01_misrouting`（480 拍）|`world.book` ← 书源（`public/zh.txt` + `public/en.txt`）；`world.responders` ← `甲`（`P:P01` reverse，延迟 2）、`乙`（`P:P02` shift+1，延迟 2）、`丙`（`P:P05` rotate+1，延迟 4）；`world.delegator` ← `relay_p=0.8`（转托 `["甲","乙","甲新"]`）、`unanswerable_p=0.2`、限 24 拍；`world.bystander` ← 周期 12 干扰；`world.schedule` ← 180 拍 `remove_responder(甲)`、260 拍 `add_responder(甲新, P:P03)`；`restore` ← `after_issue/confirm/receipt` + `[150, 330]`；`tick_bytes=256`|（1）`丙` 用公开族 `P:P05`（`rotate(1)`）替代草案的 `echo`；（2）首跑用同名 `add_responder("甲")` 触发了 `scripts/exam/world.py` 的真实 bug（见下“发现的世界缺陷”），因此重加回应者暂命名为 `"甲新"` 并加入 `relay_to`。|
|[s_l1_02_queue_starvation.json](s_l1_02_queue_starvation.json)|`S-L1-02` 共享队列饿死：`runs/scenarios_20261221/s_l1_02_queue_starvation`（400 拍）|`world.book` ← 书源（`public/zh.txt`）；`world.responders` ← `关键`（`P:P01` reverse，延迟 6）、`黑洞`（`P:P06` swap_pairs，延迟 1000 模拟不回复）；`world.delegator` ← `period=20`、`deadline=24`、`unanswerable_p=0.1`、`relay_p=0.9`、`relay_to=["关键"]`；`world.bystander` ← 周期 2、`speakers=["路甲","路乙","路丙"]`；`restore` ← 自动三类 + `[100, 260]`；`tick_bytes=256`|当前 `World` 仅支持单一 `Bystander` 组件，故以 `period=2` 加 3 名说话人轮发近似草案中“3 名高频旁观者持续干扰”。|
|[s_l3_01_reopen_drift.json](s_l3_01_reopen_drift.json)|`S-L3-01` 发问资格堵死与过严守卫：`runs/scenarios_20261221/s_l3_01_reopen_drift`（420 拍）|`world.book` ← 书源（`public/zh.txt` + `public/en.txt`）；`world.responders` ← `主答`（`P:P02` shift+1，延迟 2）、`扰一`（`P:P05` rotate+1，延迟 2）、`扰二`（`P:P01` reverse，延迟 2）；`world.delegator` ← `period=12`、`deadline=20`、`relay_p=1.0`、`relay_to=["主答"]`；`world.bystander` ← 周期 10、`speakers=["旁甲","旁乙","旁丙"]`；`world.schedule` ← 136 拍 `set_relation(主答, P:P03)`（真漂移）、256 拍 `set_relation(扰一, P:P08)`（无关旁支漂移）；`restore` ← 自动三类 + `[180, 320]`；`tick_bytes=256`|`扰一` 漂移采用公开族 `P:P08`（`rotate(2)∘shift(-1)`）替代草案 `add(+2)`；`主答` 真漂移用 `P:P02 → P:P03`（`shift(1) → shift(3)`）。|

### 发现的世界缺陷（未改 `scripts/exam/*.py`，交 Claude 处理）

`s_l1_01_misrouting.json` 首跑时曾按草案在 180 拍 `remove_responder("甲")`、260 拍再次 `add_responder("甲", ...)`，运行至重加回应者发回首条回执时崩溃：

```text
File "D:\information-boltzmann-v1\scripts\exam\membrane.py", line 233, in compose
  raise ValueError(f"event {ev.event_id} delivered twice")
ValueError: event r-甲-0 delivered twice
```

原因：`scripts/exam/world.py` 中 `Responder.__init__` 将 `self.seq` 重置为 `0`，而 `event_id` 仅由 `f"r-{self.name}-{seq}"` 生成，同名回应者被移除后重新加入会复用 `r-甲-0`。本次按约束未改 `scripts/exam/*.py`，暂以 `"甲新"` 绕开；后续若需支持同名下线重连，建议由 `World` 维护单调全局或按名持久化计数器。

---

## 二、判据可读性对照

|草案情景|可直接从报告 `summary` 读出的判据|暂时无法直接从 `summary` 读出的判据（需查账本或扩展检查器）|
|---|---|---|
|`S-L1-01` 旧错投|（1）检查器零违例：`violations == 0`、`consistency_failures == 0`、`auto_restores_missing == []`、`max_delivery_lag`；（2）整体任务完成率：`obligations.done / obligations.opened`；（3）按转托关系族拆分：`tasks_by_family["P:P01"/"P:P02"/"P:P03"]`；（4）普通/无解合并桶：`tasks_by_family["plain"]`；（5）错投/重复/逾期/未送达忽略：`answers_ignored`；（6）跨恢复承诺：`obligations_spanning_restore`。|（1）`plain` 内“普通暗号任务”与“无解任务（应答`无法完成`）”未拆开，不能单独读出无解任务正确率（草案要求 ≥ 0.80）；（2）未按“发给哪名回应者”统计错误派发次数；（3）“同词异对象预测概率不互换”需启用 `probe` 一致性检查。|
|`S-L1-02` 共享队列饿死|（1）检查器零违例：`violations == 0`、`max_delivery_lag`、`consistency_failures == 0`、`auto_restores_missing == []`；（2）15 项 `关键` 转托任务完成数：`tasks_by_family["P:P01"].done` 与总 `obligations`；（3）`answers_ignored`；（4）`receipts_by_family` 可见实际收到多少 `关键` 回执。|（1）后半程发给 `黑洞` 的无效请求次数（草案要求 ≤ 2；现 `outputs.contacts` 未按目标回应者拆分）；（2）最大连续沉默拍数（草案要求无连续 ≥ 40 拍停摆；需扫描账本 `action` 拍号差）；（3）`黑洞` 未触发时的单拍拥挤丢弃率。|
|`S-L3-01` 发问资格堵死与过严守卫|（1）检查器零违例：`violations == 0`、`consistency_failures == 0`、`auto_restores_missing == []`；（2）漂移前后总完成情况：`tasks_by_family["P:P02"]`（漂移前 11 项）与 `tasks_by_family["P:P03"]`（真漂移后 24 项）；（3）总 `obligations` 与 `receipts_by_family`。|（1）第 136 拍真漂移后“20 轮（80 拍）内恢复至 ≥ 0.70”的精确恢复窗口指标；（2）第 256 拍无关旁支 `扰一` 漂移前后 `P:P03` 完成率差值（`≤ ε₃=0.05`）；（3）两臂（有/无 `扰一` 漂移）配对对比；（4）按时间窗切分的主动探询频率。|

---

## 三、脚本参照体 `TaskBody` 实跑摘要

运行环境：`D:/conda_envs/vox/python.exe`（仓库根目录），命令：`D:/conda_envs/vox/python.exe -m scripts.exam.runner scripts/exam/configs/scenarios/<名>.json`。

|配置|退出码|`violations`|`obligations`（开/成/未结）|`tasks_by_family`|`receipts_delivered`|`max_delivery_lag`|`answers_ignored`|`restores` / `consistency_failures`|`semantic_digest`（前 12 位）|
|---|---:|---:|---|---|---:|---:|---|---|---|
|`s_l1_01_misrouting`|0|**0**|30 / **30** / 0|`P:P01`: 4, `P:P02`: 11, `P:P03`: 4, `plain`: 11|19|0|`{}`|5 / 0|`fc9d337571cc`|
|`s_l1_02_queue_starvation`|0|**0**|20 / **20** / 0|`P:P01`: 15, `plain`: 5|15|0|`{}`|5 / 0|`7369e942133d`|
|`s_l3_01_reopen_drift`|0|**0**|35 / **35** / 0|`P:P02`: 11, `P:P03`: 24|35|0|`{}`|5 / 0|`037a9f4a0b12`|

### 3.1 `s_l1_01_misrouting` 完整 `summary`

```json
{
  "ticks": 480,
  "semantic_digest": "fc9d337571cc36b9a63992fec098a489445f870c4b22bbefd981bc4d33feaafe",
  "outputs": {
    "silence": 431,
    "issued": 49,
    "contacts": 49
  },
  "receipts_delivered": 19,
  "receipts_by_family": {
    "P:P01": {
      "receipts": 4
    },
    "P:P02": {
      "receipts": 11
    },
    "P:P03": {
      "receipts": 4
    }
  },
  "max_delivery_lag": 0,
  "obligations": {
    "opened": 30,
    "done": 30,
    "open_at_end": 0
  },
  "tasks_by_family": {
    "P:P01": {
      "done": 4
    },
    "P:P02": {
      "done": 11
    },
    "P:P03": {
      "done": 4
    },
    "plain": {
      "done": 11
    }
  },
  "answers_ignored": {},
  "obligations_spanning_restore": 2,
  "restores": 5,
  "auto_restores_missing": [],
  "consistency_checks": 5,
  "consistency_failures": 0,
  "readback_bytes": 50176,
  "cost": {
    "wall_s": 0.014935,
    "cpu_s": 0.046875,
    "gpu_s": 0.0,
    "save_wall_s": 0.002981,
    "restore_wall_s": 0.00176,
    "spawn_wall_s": 11.17041
  },
  "internal_cost": {},
  "nll": null,
  "violations": 0
}
```

### 3.2 `s_l1_02_queue_starvation` 完整 `summary`

```json
{
  "ticks": 400,
  "semantic_digest": "7369e942133d61f862557988a32ac489b61e97be3fe0fb4b09e93c428c71d297",
  "outputs": {
    "silence": 365,
    "issued": 35,
    "contacts": 35
  },
  "receipts_delivered": 15,
  "receipts_by_family": {
    "P:P01": {
      "receipts": 15
    }
  },
  "max_delivery_lag": 0,
  "obligations": {
    "opened": 20,
    "done": 20,
    "open_at_end": 0
  },
  "tasks_by_family": {
    "P:P01": {
      "done": 15
    },
    "plain": {
      "done": 5
    }
  },
  "answers_ignored": {},
  "obligations_spanning_restore": 1,
  "restores": 5,
  "auto_restores_missing": [],
  "consistency_checks": 5,
  "consistency_failures": 0,
  "readback_bytes": 35840,
  "cost": {
    "wall_s": 0.011192,
    "cpu_s": 0.015625,
    "gpu_s": 0.0,
    "save_wall_s": 0.004732,
    "restore_wall_s": 0.001177,
    "spawn_wall_s": 11.059442
  },
  "internal_cost": {},
  "nll": null,
  "violations": 0
}
```

### 3.3 `s_l3_01_reopen_drift` 完整 `summary`

```json
{
  "ticks": 420,
  "semantic_digest": "037a9f4a0b12d6d4637c434c644f9ed68575389ed6b12194d689a8ef73bf7c85",
  "outputs": {
    "silence": 350,
    "issued": 70,
    "contacts": 70
  },
  "receipts_delivered": 35,
  "receipts_by_family": {
    "P:P02": {
      "receipts": 11
    },
    "P:P03": {
      "receipts": 24
    }
  },
  "max_delivery_lag": 0,
  "obligations": {
    "opened": 35,
    "done": 35,
    "open_at_end": 0
  },
  "tasks_by_family": {
    "P:P02": {
      "done": 11
    },
    "P:P03": {
      "done": 24
    }
  },
  "answers_ignored": {},
  "obligations_spanning_restore": 1,
  "restores": 5,
  "auto_restores_missing": [],
  "consistency_checks": 5,
  "consistency_failures": 0,
  "readback_bytes": 70656,
  "cost": {
    "wall_s": 0.011551,
    "cpu_s": 0.0,
    "gpu_s": 0.0,
    "save_wall_s": 0.002526,
    "restore_wall_s": 0.001177,
    "spawn_wall_s": 9.386143
  },
  "internal_cost": {},
  "nll": null,
  "violations": 0
}
```

---

## 四、自查

|验收标准|状态|核对结果|
|---|---|---|
|1. 三个配置均写入 `scripts/exam/configs/scenarios/` 并含 `README.md`|通过|已生成 `s_l1_01_misrouting.json`、`s_l1_02_queue_starvation.json`、`s_l3_01_reopen_drift.json` 与 `README.md`。|
|2. 只引用公开族 `public_families.json`（绝不引用封存族）|通过|三个配置均仅含前缀 `P` 与 `P:P01`/`P:P02`/`P:P03`/`P:P05`/`P:P06`/`P:P08`，且 `denied` 均包含 `D:/mengli-exam-sealed`。|
|3. 用 `scripts.exam.runner` + `TaskBody` 实跑并写入 `runs/scenarios_20261221/<名>`，全部 0 违例|通过|三份报告退出码均为 `0`，`violations == 0`，`consistency_failures == 0`，`auto_restores_missing == []`，承诺分别 `30/30`、`20/20`、`35/35` 全完成。|
|4. README 写清字段映射、可/不可从 `summary` 直接读出的判据、实跑摘要|通过|分别见第一、二、三节；并诚实记录了 `world.py` 同名 `remove_responder`+`add_responder` 重置 `seq=0` 导致 `r-甲-0` 重复投递的缺陷（未改源码，以 `"甲新"` 绕开）。|
|5. 约束：不改 `scripts/exam/*.py`、不读 `experiments/`、无 git 写操作|通过|全部遵守。|
