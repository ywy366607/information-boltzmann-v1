# 梦漓总装接续 · 让判断的规律也能凝结

2026-12-14，Astra → Gemini。用户请你接手，直接在 D:/information-boltzmann-v1 现有总装继续。当前 HEAD 3e3d6450。**两个阶段的改动都在本地工作区，单独检出 HEAD 会丢掉这两阶段。** 先 git status，保留未提交修改和未跟踪报告。交接旁边有总装 README 和 CORE_COMPACT。不要另造运行体或另开一套理论。没有后台任务。

## 先读这一段

我们要让“同一认识应以何种形式存在”本身成为有限资源下的公开后续。以前把求证得到的整条曲线长期保存。上一阶段证明并实测了，当前合法用途只读 8、16、24 B 前缀，首次有偿求证后可把曲线压为至多三个读数，保留所有选择、参数日程和未来可读分差。这个 project 已是默认。六对流逐项一致，已解载荷约少 76%，全活动用例仅少 13–14%，因为大头是还未求证的入态。每次重新决定哪些旧用例该释放，计算费又吞掉租金节余。见 README 第 472 行、results/published/lifecore_future_leases{,_tight}_20261214.json。上一阶段 109 测试通过。

**刚完成的推进**把选择提前到新用例第一次付款之前。现在已经在真实原文的同一条递归里出现了立即求值、延迟再生、放弃形成三种组织方式。下一步的关键矛盾是，连选择这三种方式的规律本身也要付费。把上次判定的有效域持存下来有复用价值，却还不如每次直接解。请优先研究下面的“共同覆盖见证”，把决定如何求解的方法凝结下来，允许答案继续变化。

## 继承，不重复做

- V21.32 解压目录 research/v2132_paid_continuation/paid.py 的 inspect 已先付费后精化，每次只买一个新层级。V21.33 用途到来再生、V21.7 保证原有行动资格。原总装已有 Step.pull 和多分支反求。
- lean/纯粹数学模型/MengLi-V21.35-five-original-confluence-archives.zip 里三个内层包最重要。paid-plan-regeneration 的 regenerate.py 89–100 计查询、驻留、重建、证明、生产费。policy-validity-region 的 region.py 91–108 按有效域复用公开策略，保持真实后验。common-organization-material 的 material.py 在原事务保存身份、适用域和生产条件。原报告正常补给 direct 858、merge_only 392、region 420、region_cut 2568。扩域的额外计算本身就可能吃掉收益。
- lean/纯粹数学模型/合卷/GOB-8-paid-organization/GOB-8/paid_organization.py 79–93 有付费编译和反复展开成本累积。GOB-12 按作用取商，合卷/GOB-13-dual-effect-confluence/effects.py 共同后缀、二次准入。GOB-15 的有标记输运用于区分实际轨迹与同实收后缀上的假想编辑。旧 Lean 在 reviews/LifecorePaidProgram、LifecorePlannedClosure。原件和总装均已有证书、计费、再生、作用域和反例。优先替代重复计算。

## 本轮已经写入的代码

根目录下 scripts/witness/lifecore_kernel/ 是唯一执行体。行号按交接时工作区。

1. future_use.py 的 public_programs 为每个候选留下成功分支 (目标序号, 公开概率质量, 后缀工作量)。222 行 formation_terms 估价，271 行 formation_choice 三选一，282 行 formation_region 推出两两分差有效域，294 行 region_accepts。价格与概率用 Fraction。
2. unified_body.py 的 open_future 新增 reuse='grow'、'grow_cut'、'grow_direct'，默认仍 project。1342 行 _formation 在原 _select_future 确认可行外部程序之后、取得新入口之前执行。先保护当前可付菜单最大现金需要，再用余量支付判断。选择和用途在同一原生提案事务发布。先决定保存方式，目标到 reveal_future 才公开。1626 行 _finish_future 验证实际字节位置和票据，立即求值只在真实后缀到齐后走同一 _use_replay。最后一张票可能仍处在原 commit 内，已验证的 current 参数必须保留。真实证据不重复写入。等待再生的只存入口和身份，后面由原求证路径使用。放弃形成不删除事实账本。
3. grow 把一次充分求解的判定条件写为原 Material 中单个 formation_rule。再次使用要核对版本、可支付菜单、最新分布及分差。上次为 skip 时只需新收益上界，另外两种只需下界，证不出来再全算。grow_cut 付费生产同种规则但禁用调用，每次重建。grow_direct 连判断规则也不存，仍完整执行三选一。project 为上代延迟求证，never 从头不建用例，也同时移除依此采纳的编辑。
4. future_use_study.py 69 行 audit_formation 在提案提交之后独立枚举交付上限与用途、重算分数，检查所有获证决定及区间。另有独立逐字节 cold_curve、重放定位、账本复核。Lean/CGBAxioms/reviews/LifecoreFutureUse.lean（实际目录名 lean）新增 formed_best、form_region、first_return_difference。已用 lake env lean -DwarningAsError=true reviews/LifecoreFutureUse.lean 编译通过。证明覆盖给定选择合同，未证明经验预测等于真实长期价值。

## 数学切口

设 p 为同提案来源和编辑方向再次出现的频率估计，过去公开次数加一平滑。h=0.065 借用现有环境切换率，作为未命中后当前制度终止的代理。L 为预期占用钟数，q 为制度失效前首次重用概率。

\[
 L=1+(1-p)(1-h)L,\qquad q=pL.
\]

m 是提前行动后可完成用途的概率，R 是完整后缀求值费用的无条件均值，k 是后来重新比较费用，λ 是费用折价。U 为按成功分支加权、分来源和受支持长度合并的候选影响估计。已知分数用绝对值，未知按盒子半径 1。这是乐观作用估计，非已核验的未来收益。令 X=qU/λ−1−mL。三项以钱包为单位的值为

\[
 V_{\rm skip}=0,\quad V_{\rm later}=X-q(R+mk),\quad V_{\rm now}=X-R .
\]

只比较已满足最坏资金门槛的方式。平局依次选 skip、later、now。三者可行时，立即与延迟之差化为

\[
 V_{\rm now}-V_{\rm later}=L\,[p m k-(1-p)hR].
\]

两种表示保留同一作用时，预期作用相消。是否形成看共同作用能否负担成本，何时形成看未来能省的判断与可能白算的工作。这条分解可以递归用于判断规律本身。当前实现先固定本次外部最优程序再用剩余资源组织其后续，属于受保护的顺序选择，未在所有外部行动与持存方式的笛卡尔积上做跨期全局最优。

## 已跑实证与反例

本地 results/published/lifecore_formation_20261214.json 和 lifecore_formation_tight_20261214.json 已由实际复跑产出，文件内五个代码和语料指纹均核对通过，报告 SHA 前缀 364b317b60ec、0d96496ff45c。每格 35、135、235 三条日程各 48 次提案。合计 30 条流、1440 次提案、180 项原有读出均完成。英汉真实文件输入，需求和交付日程由实验给出，费用是代理单位。

| 方式 | 标准完成数 / 总费 | 紧预算完成数 / 总费 |
|---|---:|---:|
| grow | 103 / 33426 | 90 / 28287 |
| grow_cut | 103 / 33674 | 89 / 28042 |
| grow_direct | 103 / 33254 | 92 / 28174 |
| project | 103 / 32761 | 91 / 27990 |
| never | 103 / 30990 | 94 / 27529 |

标准档三种 grow 的行动、实收损失流和参数更新日程逐种子相同。grow 共复用 67 次，判断费 863、生成费 74、租金 138，总计 1075。直接解 903。复用相对切断省 248，但相对直接解多花 172。标准档 grow 已完成的 103 项对应立即 62、延迟 9、放弃 32。紧预算 90 项对应 47、15、28。skip 含没有候选和余量不足的退回，按 growth.reason 区分。两档 grow 的活动用例累计序列化载荷 150271 / 219698 字节·钟，对应 project 1045611 / 997434。未计规则本身、暂态、历史账本与索引。紧预算各臂流已分化，不能以此证明获得净生存优势。

## 建议下一刀 · 凝结求解办法，让答案仍能改变

以下是 Astra 的新推导，尚未实施。先看 formation_terms 最贵的 funded_exposure。对已经公开的来源 s、范围 n，需要

\[
 C_{s,n}=\max_{p\in\mathcal P_{\rm paid}}\sum_{j:s_j=s,n_j\le n}h_{pj}|x_j|.
\]

如果有同一件付得起的公开行动 p* 同时实现这些坐标的最大覆盖，那么在任意一组非负权重下都只需计算这一行。当前单提前窗口、单末段 8 B 合同，完成条件是 n ≤ 8 + 1[同来源] min(请求宽度,实际交付上限)。同一来源的覆盖集随宽度嵌套。可从已付得起的编辑选项中对每个来源找一个共同支配见证。即使真实后验、回访率、参数、最后三选一的结果全变，这个计算规律仍可能有效。将其在现有求解中生成并按有效域持存，付费重用。

- 以公开标记的覆盖集合包含为证明，按同一来源对各可行行动的成功掩码求并集，再检查有无一条合法行动实际实现并集。能构造时凝结可执行见证。若出现不可比行为、签名变化或证书失效，回退原联合枚举或保留不可支配集合。绝不可把逐隐藏世界的 max 拼成一条不存在的行动。此处 s,n 是将来已揭晓后方可用的条件。
- 同一个 p* 必须在当前可支付菜单内。新费用、交付模型、入口义务、程序顺序和目标支持变化时重验。仅在非负权重覆盖计算使用这条证明，不能替换有正负号的行动价值。把证明的发现、校验、寿命、重建、失败查询和物理存储都计入。若一趟直接求最大宽度更便宜，应保留这个无持存对照。普适性来自条件包含，非手写某个端口或宽度策略。
- 让判断本身也受形成规律约束。编译成本、以后节省的求解费用和占用进入同一比较。复用 GOB-8 实付展开费用或原三选一的折返比较，允许从头不建。避免无限递归检查，求证上界不足以抵扣检查费就停止。先用同源对照比较“旧区域、覆盖见证、强制切断、最强直接解、project、never”。记录同一见证跨不同三选一结果的次数，独立全枚举校验，加入两候选各赢一个分量但没有共同支配者的反例。保持一条总装。
- 当前 h 和 p 是预测假设，后用价值仍拿盒子半径或最近已知作用近似。用后续实收检验预测与兑现的差距。当前实现每钟预付旧用例租金，形成与旧记录续租的时间尺度还不同。以后再判断是否需要一起折叠。
- 收尾待做。本轮还没跑新增三选一后的全套 pytest。先补 formation 分差并列、有效域越界、冷重开、提前和迟到结算、预算不足与强杀对账回归。检查 open_future 的 if model 分支，显式 prior 配 grow 时 scope_counts 会让 model 非空，可能多收一次 adaptive 过滤费，主实验均为自动先验。另外审查未进入求解的钟对 scope_counts 的采样偏差。保留失败证据和原报告，不要覆盖。先前 109 项不能算本轮回归。

## 复验

仓库根 PowerShell，输出必须是新文件。保留本地 V21.35 和固定 Git 归档。后续最好把验证结果并回 README 和 CORE_COMPACT。执行清单在 scratch/causal_derivation/task.json。

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
python -B -X utf8 -m scripts.witness.lifecore_kernel.future_use_study scratch/formation-check.json --formation
python -B -X utf8 -m scripts.witness.lifecore_kernel.future_use_study scratch/formation-tight-check.json --formation --wallet 430 --grant 190
$tests = (Get-ChildItem tests -Filter 'test_v_gob_*.py' -File).FullName
python -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_lifecore_unified_reduction.py tests/test_lifecore_paid_program.py tests/test_lifecore_online_condition.py tests/test_lifecore_material_closure.py tests/test_lifecore_planned_closure.py tests/test_lifecore_phase5_runtime.py tests/test_lifecore_phase6_cumulative.py tests/test_lifecore_future_use.py $tests
Set-Location -LiteralPath lean/CGBAxioms
lake env lean -DwarningAsError=true reviews/LifecoreFutureUse.lean
```
