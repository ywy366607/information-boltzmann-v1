# LC10/12 共同质料的适用域与 Dot 原生验收回收 · 2026-12-15

基线 83e1f6ea1fb6b309da40a2246bcbe33968c32edd。本轮仅提交审计与LC账本；未修改正式运行源码、默认开关、主线、Lean或XLSX，未提升LC等级。

## 回收已经存在的三个原生包
从文件库恢复原包并读取 VERIFY、日志及JSON；本窗口未复跑其原生程序。
- Lifecore-fc550138-shared-word-native-acceptance.zip SHA256 ceea3417740f7a8b04c72d2ab2c0a872345821a723284d0b395287b686d60b7b。3/3；16个匹配联合切口三替代态、gain/Shapley/γ差0。post_build 7956→5338（-32.9%），32/32调用实际ledger=lease=meter。共享成本绑定468/比较229/包头273/字节4368；三整流21141→20916、20950→20950、12338→12338，额外普通信用+4/+4/+3，逐臂5/5职责。未覆盖冷可付而共享额外报价不足的端到端切口。默认开关仍关闭；2bf274bc单掩码另计：五臂受控真实消费者，合法替代态差4.44e-16，相对付费冷路径省40、相对旧策略省33，错误臂/词冷退，仍是rejected见证。
- Lifecore-1de25c5-jet-native-acceptance.zip SHA256 8022f70eb22829bcaa5f78eb768a16818992ab20440ace50e6d1961f6b086825。定向1/1；顺逆Phase4各72回执576B，local_q构造合计2304→1152，票据、信用、损失、钱包均相同，各5/5。全文件5/6，缺官方early_reader.bin；不是完整回归。
- Lifecore-ffa8281f-frontier-native-audit.zip SHA256 0fabe3c0a9eb60f9c30403975af26c3c3692ec6a5eb8e63b36e218f9de71d587。定向2/2；全文件6/7同缺件。72真正顺序切口旁路S/J误差7.772e-16/4.996e-16、loss差0，实际认证乘法代理4248→1728。逆序36个front+1且有已结尾部的弱门36/36不等价，最大状态差1.1222516。旁路不回写，尚未安装。保持发起冻结读数与结算局部读数两义。

## 本窗口实际重跑历史身体
恢复并校验三路、online及共同质料原包，核对原V21.35 common material、policy region源码与当前 paid_program.py / unified_material.py。沿原 CommonMaterial，把 V21.33 plan_use 的租期条件移动到 V21.35 Organization.domain + matches/admits；发布时由实际front与原LEASE=32生成闭区间。保留精确恢复起点、原hash、origin、rank、政策/切断、资源和事务。未建立管理器。
四配对流（旧样本再跑）80回执、12/12义务、34实际信用、40重开；费用7936/8752/9295/10111原样，checkpoint/cut每流340/748导数工作，比较浮点字段差0。重跑原七项边界均过。
对24次有检查点的真实规划调用（含重复调用）逐一干预公开age与cut：37×2×24=1776只读配对，396准入、1380拒绝。直接继承threeway/astra_guard.py的GOB discover（原condition_discovery.py摘录，blob 1689d74a915e6920f57c453f0cb5a502f1f0a9a2），只扩测试字母表至实际年龄范围。24次有限发现，24个单项反证，0联合反证；12个可复用调用需age/cut，固定cut政策的12次目标恒为无复用。超真实前沿仅内部规划询问，不执行义务或制造回执。区间来自已有租期合同，而非自主发现；离线干预不计在线学习成本，无新经济收益。仍有域完整性一致性校验，不把移位等同于彻底消除独立语义。当前原生paid_program.archive_row校验已完成义务origin/front/version、hash与事件状态摘要，原生plan_use又进入旧U.Use.plan_use；历史候选不覆盖这些额外证据守卫。下一步应把原生生产出版和这些真实读取接入同一合同，非另造搜索器或直接覆盖。

本轮包 Lifecore-material-condition-confluence.zip SHA256 5b7957f2577f542e7038817365e7e1718b8507f6f0def3b95f6370c343afb520。condition_result.json SHA256 d80a1a73090c4c2ef32cf70ca40a685ab0feb660535ce23ee16a25538d604853；condition_boundary.json SHA256 f3cfc1cd53cf245a2611468712b10632da41d14e35a5183434aa57e5486201a2。原历史包SHA见compact及包内manifest。复现：恢复ROOT，运行 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python condition_confluence.py ROOT condition_result.json 及同环境 condition_boundary.py ROOT condition_boundary.json。
