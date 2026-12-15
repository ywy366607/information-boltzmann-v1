# LC14/19 首用终端后继消元
2026-12-15。同一原生候选 e7e69fd554ec1284296c4661a2d29fd5474d4537 → ebce961278f341054e89542696054a1d18eed3ea → 21b2e495b2b92d9f4a8c85bd8840378e225b0945。查原Stage D/E/F、HISTORICAL_CONFLUENCE、GEMINI_RENEWAL_HANDOFF、V_GOB_WHEN_TO_ACT与现有首访格点源码，不新增身体或持久结构。
 
## 事后经济诊断
上轮floor商后，once 48拍中29拍返回零上界却付求解费168，36拍返回上界不超过已付求解费共222；repeat 17拍零上界付135，38拍上界不超过已付费共459。这是原有限公开代理求解器的报告与真实收费，不是事前可证全世界收益，也不能直接当成可节省额。启动前经济停算仍需付费、可信上界和完整机会成本。

## 消元
原once残值求解严格只取一访深度，但build_post_reveal_terms仍区分2/3访尾键，构造无用visit_upper_envelope。沿用同一_post_reveal_step与scope_residual_value，once的非空未来访问限取min(1,surv_k)，repeat不变。固定根一访只依赖立即收益、租与匹配概率，子集及后继图不进入首访递推；仅在once、允许折叠且请求一访固定根时使用terminal_root_only；其他原完整格点、多个子集选择与多深度诊断保留。21b2e495把终端投影纳入原有事务内memo身份，避免后续完整诊断复用不全格点，不新增缓存。语义等价只限当前已实现的once深度合同，不宣称一般反复再生都应取一次。

## 实际原生证据
CI49490076243对ebce9612：never/repeat/once三臂，均原38轮前缀续48主动拍、117新回执/193累计、35目标、48 funded、4/4新增义务/9/9总义务、无未核销费，独立神谕≤3.56e-15。原11项绑定/反求和4项覆盖/终端测试均过；新增216组两组织/配方/预算/概率/负分等旧全格点精确值对照。CI49490363737对21b2e495复验once，11项旧定向+5项覆盖/终端/memo守卫全过，仍35408。三模式各自48/48原before/edit/complete相同，历史摘要同；部分跨runner浮点摘要差异，非一般逐位等价。
once原visit_upper_envelope 352→0，visit_first仍731，求解费303→256（少47），post-scan 3775→3797（多22），真实总费35433→35408（净省25），编辑分.003513031不变（浮点误差范围），续接分86.870701→86.968357。never仍35272/87.496094，repeat仍35712/85.780857。once仍比never贵136；不声称Tier3。原完整再生干预、资源、收费、LEASE32不动；未装自主再生或统一advance_future双反求。

下一步优先回到历史GOB-8/V21.7的付费上界与作用域，处理付费启动本身的经济资格：现有方法的节省只有在确实需要计算时才有价值，不能将方法相对于直接求解的收益无条件视为相对于P0不求解的收益。必要时先证明公共代理下无收益区域，而不是事后删费或把zero轨迹写成硬编码。保留原bounded探索、在途、冷替代和资源保护。完整自然语言、Lean、再生crash retry、长期经济均待验，稳定研究ref/main/现役未改。
原生CI原包、复核脚本、JSON与哈希清单：Lifecore-terminal-continuation-confluence.zip SHA256 0e268443a71385c7909b5ac43ae80c68e88e2f125c8d4dbed1230e15fdb25867；comparison.json SHA256 c8a9cc53a7e1b4cb2e2092ec9c67b9f38778ba2b845f3ceb37e89f00d397d261。
