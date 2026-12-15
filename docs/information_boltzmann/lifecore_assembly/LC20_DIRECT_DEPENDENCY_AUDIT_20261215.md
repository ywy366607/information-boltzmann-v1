# LC20：生成依赖不能由驻留关系替代（2026-12-15）

基线 b8da44678cff76ba7a0bdbb8ccce6909b767abab。继承 GOB production.first_use（实际数据流及不可变版本）、residual.value/enter（旧tail实际参与新生成）和 V21.35 common-organization-material 原 material.py（证书不是证据、领域生产者负责payload证明、事务内出版）。核对原归档与现行 unified_body.py / unified_material.py / phase6_cumulative_study.py / test_lifecore_phase6_cumulative.py。不是新LC或新器官。

源级反例：_update_edit_policies_metered 读取所有当前alt_state并将key/digest加入新策略consumes_refs；实际 _emit_compile 从 observed evidence 的按源/前字节类别/方向统计、旧反例与旧策略证书生成策略。alt_orgs仅有定义和上述元数据列表两个引用，S_alt没有进入该生成过程。即使某旧状态曾产生证据，也是经证据的历史贡献，不等于新策略直接消费全部当前驻留状态。与 _emit_suffix_replay 真读 o.payload['S_alt'] 并生成后继状态的直接依赖有明确区别。

Phase6 的 lc20_consumes_links = sum(len(o.payload.get('consumes', [])) ...) 是元数据计数，不能单独证明真实高阶生成、自催化或省算。历史7条记录保留为记录数，不再当7条独立因果见证。其他候选列表、布尔依赖、反例热启动与证书合并需按实际用途分别核验，不宣称已完全修正。

实际约化 d6679f61738998f7eac985fe66f88ff1126ac9d7：移除该驻留alt_state枚举与序列化哈希，仅保留旧策略来源列表和原证据版本绑定。精确比对 _emit_compile及其有偿调用文本逐字节不变，未修改决策规则、信用计算、收费或外部动作。元数据digest可能改变，不能宣称完整运行轨迹已验证。fd0058116f0e4b80d48f5eb4717403a7e8ef0de7 在原Phase4累计测试的真实publish点增加断言，必须实际产生edit_policy且无此直接alt_state链接。保留旧测试和冻结结果，新增断言尚未在原生环境运行；若旧links>0失败，应审计真正依赖而非补造标签。

不因代码中存在标签宣告新机制成立。现有2bf274bc消费者与fc550138共享词仍待原生验收。没有重新执行完整pytest/Lean或当前身体；不改变验收层级、旧身体、现役分支。优先直接继承旧合同，停止继续堆积未验收经济候选。
