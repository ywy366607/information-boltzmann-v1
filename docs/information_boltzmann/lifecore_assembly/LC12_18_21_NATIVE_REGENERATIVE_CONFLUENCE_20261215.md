# LC12/18/21 原生检查点接力再生（2026-12-15）

唯一研究身体 faa362b2570c66946081f2864777c6b65624cc16 → 1cecd44e5e8aaaba95bb7c824a17d9620768eef0 → 4d5c7b1761b3b65a992d47398138bd5ec09708e4。继承原V21.33 Use/plan_use/recover_alpha/LEASE32、V21.28真实成本、GOB Step.pull/first_use/可选催化、V19.11 internal_no_new_distinction及V19收束记录。直接读原V21.33源码、V21.28 README、GOB production/catalytic_reuse、V19.11 Lean草稿；V19.7–13其余部分仅查原历史摘要/继承索引，未全量复验。没有再造载体。

## 原生改动
checkpoint_material.py 抽取共同recover和condense，实际外部读出及内部再生共享同一物料和出版合同。出版archive收据绑定真实产品SHA与生成来源、work/start/parent及生成费用。use仍保持外部已完成义务认证，历史无新收据的迁移兼容旧规则；regen使用真实付费生成收据，不伪造义务。显式regenerate_checkpoint仅在sealed、无active future、无pending duty且压缩checkpoint模式可执行；Step.pull反求恢复+出版+保底/keep，全额预检后再以原metered irreversible合同授权2work逻辑费用，调用同一恢复器，出版仍16。父代冷替代合法；同front已存在合法组织返回unchanged；拒付无状态/费用变化。没有新数据库、管理器或默认刷新策略。phase6累计账本增加regen核销项。

## 实测
Actions 49486066865，考卷提交1ed5d6a5be3343991b1d8207a674b1538516e31b，四臂成功输出见证，各11项原定向回归通过。原Phase4 grant512 reverse38轮/76回执/5义务，在原数据库上续原seed35的48主动拍；每主动拍360、每12拍固定360+普通读出+新义务，与失败考卷同日程同源文件（非缺失双语原件）。受控生产规则只看公开sealed front及old lease，若front+3>expiry而旧种子仍有效，调用显式再生，keep=P.reserve(8)=32。cut只禁用这次再生的父代，保留冷替代和其他合法路径。未改原advance_future的局部覆盖。两个mode分别对照，实际前9拍、front100全快照完全一致（原始JSON复核）。

front100：parent use:35/front70；work638，恢复1276+出版16=1292，入口1340。never wallet2075→783，renewal1875→583。cut冷work1828/fee3672/need3720，均拒付无扣款；后101/102冷替代仍拒。真实新组织regen:100通过独立S/alpha神谕、无虚假义务/票据/信用/证据、重复不扣费、重开后合法。后续行动发生分化而非强制固定历史。

保留两臂均48主动拍、48 funded、35实际目标完成、0已保障晚接触钱包拒绝、117新增回执/193累计回执、4/4新增义务/9/9总义务、9次重开。实际义务前沿109/136/162/193，quote work201/523/442/687，消费来源regen:100→block-duty:12→24→36。切断两臂停在12拍，9 funded、8完成、28新回执，front104冷work1896/fee3794/need3810，wallet2931/2728，首新增义务pending。前缀未重置；独立全历史及主动曲线最大误差1.7763568394002505e-15；四臂未核销0、无旧archive表、无duty_plan。Tier1/2为此受控生产入口的真实出生与下游行动/履约因果，不是自主发现或一般可持续性证明。never指future-use不复用case，不禁用checkpoint。完整保留两臂总费35272/36111（renewal多839），目标完成相同，Tier3未闭合。切断臂提前停止，不直接比较全程总费。

## 下一道消元及真实风险
当前仍需要将可选生产接入原公开后继价值与硬义务反求，不将未知义务当必然、不窥视未来。新认证以lease查询回收据，有随历史增长的查找成本，应绑定真实结算行身份，避免再造索引或管理器。再生中断回滚后已核销失败记录可能与同front重试成功记录重复匹配，故不能宣称崩溃重试闭合；下一步用真实进程退出复验，沿同一生成收据身份解决。原不可逆burn用全逻辑tariff预授权，并非物理工作量逐步收费。全量原生/Lean/原自然语言语料/四类生命周期尚未验。候选分支保留直接继承，稳定研究ref仍faa362b2，不修改main或现役，不提高LC等级。

原始 artifact 16853047800 never-intact, 16852679716 never-cut, 16853483693 renewal-intact, 16853981113 renewal-cut。核验包 Lifecore-native-regenerative-confluence.zip SHA256 0e334e73dd2d4c994100d97041bbb14dd5611d99c0d56ba40d3d72c68d9bb84f，内含四份原始ZIP、comparison.json与README。