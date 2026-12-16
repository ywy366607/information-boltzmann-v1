# 同一原生身体累计收束（2026-12-15）

运行体严格锁定22d74130b89d0ad48315810bf34ad6d7ac53df13。e5e7ad1a467c24d0969bd0cdde610aa72e55b01e仅修正测试：cut非合法init policy，保留显式plan_use(cut=True)干预并验拒绝无效配置。此次两研究分支以真实双亲合并保存同一运行源码与唯一CSV，沿既有共同祖先74ccb331；不改主线、现役，不将研究候选合并等同正式验收。不提升LC等级。

## 完成的原生证据
Actions 49478311793（JUnit artifact 16850415481, SHA256 2977285563fea2dbd23cdf59acb1de4d4bcc4aaa64ba647edb454478e96b4e3e）：Phase6 17过/2未过，Future-use 28过/30未过，Paid Program 5过。原Phase4全部断言先通过；30项缺early_reader.bin（含4崩溃子进程未达预定切口）、1缺V21.9 contract.py（本地折叠DP与独立枚举分数仍零误差）、1非法cut测试入口。原两份语料和contract不在该Git树；修正测试尚未复验，不替换成合成语料。

Actions 49478801114（artifact 16848894835, SHA256 f63d8bfe158401338e8af7709e97fb813502f7c6115ec5ad1220939ea6e9f38a）：原Phase4日程38轮，逆序、2048/4096补给、默认/共享词、单来源use:30调用权切断；8臂608回执、40/40义务、无等待、无archive表/无duty_plan、17次非加性联合/臂、5次alpha恢复2440乘积/臂、独立神谕误差≤1.77636e-15，收费与不可逆burn对账，未核销0。四对共享词相对于默认各节4647 post-build实际费，末状态/Jet/参数/历史/信用摘要/钱包一致，补给少4647，不能称物理耗时或长期余额积累。

单来源干预：两臂use:30前缀严格相同；两档两模式父代真实使用6/0，下一代use:35均出版，后代真实使用2/2。历史替身2048出生差未复现，保留失败的因果命题。2048默认保留/切断总费54140/55714，共享49493/51067；父代被切断后3个冷生成完成、3个预算中止且实际收费，shadow observed 24/20，末钱包1499/1503。4096默认55729/61849，共享51082/57202，节省6120全部被补给吸收，末钱包3347均同。原生可支付阈值不应从历史替身直接迁移。

Actions 49480283446 默认矩阵（artifact 16850892691, SHA256 748b30b7dcff4a83a1f5be67a4d9127bb337159107747b1bc40f54b53721006d）：256/512/768/1024/1536各单来源切断配对，共10臂760回执50/50义务、无等待、无archive表/无duty_plan，最小钱包46，最大神谕误差1.77636e-15，2062 burn记录、358中止、未核销0。父代及后代均0实际跨用途消费但均出版；同档切断/保留总费相同，默认总费分别12402/21831/29768/37423/50899。不是低资源持续自催化证据。共享模式低补给仍在运行，未列入通过。18完成臂共1368回执90义务；同一固定历史的预算/消融组合，非18独立世界。

## 收束边界
保留默认share_joint_words=False；前沿免宏尚未启用。完整原生future-use原语料、Lean、自然语言、开放目标、代际出生因果/Tier3及完整经济闭环待验。优先同一DB的普通真实证据→主动future-use→普通读出联合，不另造身体。后续验收分支只承载测试，不成为第二个身体。
## Inherited acceptance recovery audit (2026-12-16)

CI 49575765506 failures (read actual logs): phase5_runtime 1 failed/4 passed, LC22 requires both corpus files to exist; phase6_cumulative 1/29, original English corpus absent; future_use 30/36, original corpus absent, including all four subprocess crash-boundary tests (captured stderr shows failure at register/read_bytes before the intended exit), and historical V21.9 contract not found (the independent fold/direct/DP values agreed before v219_contract_verified=False); unified_reduction 1/3, original V21.32 sequential.json absent. These results do not demonstrate a new dynamical regression, nor establish that all tests would pass after restoration. Pin c04a8c76 and default branch direct contents requests returned 404 for original corpus paths and V21.9/V21.32 files; not merely a sparse-checkout omission. V19.7 expected audit path likewise absent on pin; later oracle dependency, not yet reached in failed test.

Retrieved actual Library originals (not reconstructions), verified two archive hashes against Compact-V21.33-20261212:
- MengLi-V21.9-theory-closure-delta.zip SHA256 3475cc61fb807259a1222869f5be7453586ab7923ddeff5f44d6cdb4b570ca52; exact research/v219_closure/contract.py SHA256 092495a5d33622084504f8a32ebfcdc85b57e1933e4ebffae1999b20a2b80ad8, 3571 bytes. Executed original test_contract.py in isolated temp checkout, 8 passed.
- MengLi-V21.32-paid-future-continuation-delta.zip SHA256 0287d969b697039ee30a4f383e710b8a27895f32978fb53818ead8aeda78e125; exact research/v2132_paid_continuation/sequential.json SHA256 dfb5b575eae71994191304c6f02daea75656364da9ec50f497f97d6cbf08c7bc, 7175 bytes.
- MengLi-V19.7-autocatalysis-delta.zip recovered SHA256 bdbb11d817e047caede6ea14008de817afdf39d1d0603a0810f9a7c1d9cdf392; research/v197_autocatalysis/audit.json SHA256 872790b6cd06928a467d140c38f724f8fa0ca27f95a814fb3897c97899fc164b, 251060 bytes. Earlier independent archive hash not located in this turn.

Recovery ZIP Lifecore-historical-oracle-recovery.zip (19136 bytes, SHA256 c11acec3edca3aec2af413e156caa8ba248dfb44ae2cfc85692c606e90f0e457) contains the three unchanged files at expected repository-relative paths and a manifest; all members verified after packaging. Delivered as local attachment, not uploaded into Git or used to change the runtime pin. Exact original data/cgb_early_english_reader_20261204/early_reader.bin and data/cgb_chinese_gentle_prose_20261126/validation.bin remain unavailable in checked sources. Do not substitute text or disable assertions. Restore assets in an isolated pinned checkout, reject differing existing files, rerun inherited suites and only then classify real regressions. No new body, no runtime change, no new CI result or formal grade promotion.

## Exact restoration and native re-entry (2026-12-16)

Restored two original Library archive members to the existing acceptance branch (not the body pin, not main):
- e2fabb2c2b7a63dea2694ec3376aac583d574b2c: V21.9 contract.py, remote blob fe1774f21fecd6e8ebeefd6090cd4276fb605ef0 matches independently computed original Git blob, SHA256 092495a5d33622084504f8a32ebfcdc85b57e1933e4ebffae1999b20a2b80ad8.
- e4bff09bd6f494ffddeacfb32c7dd5839f193677: V21.32 sequential.json, remote blob 1e55b7eba2da5fea521d4c185dc22a45b78f41e5 matches original, SHA256 dfb5b575eae71994191304c6f02daea75656364da9ec50f497f97d6cbf08c7bc.

Workflow f42ff577fb98354d75c7a16cd5142c5dee64d54b uses original body pin c04a8c76, restores contract only after SHA256 and rejects unequal pre-existing content. CI 49696963409 job 153084515138 completed success: /tmp/v219-contract.py: OK; original unchanged test_renewal_folding_matches_v219_clock_by_clock_dp 1 passed in 3.40s. This closes one concrete inherited cross-oracle regression: old V21.9 contract validates the native renewal information graph and exact dynamic programming/evaluation agrees with the existing oracle. Not a new learning result, full future_use pass or general theorem. Post-job cleanup warning git128 did not affect test result.

Workflow a5d97d329c8c41687e8d76b0c08711c49a0ddbdc additionally restores exact V21.32 asset and calls unchanged verify_oracle_4_release_vs_regeneration; run 49697104755 has passed both restoration steps, test pending at observation. V19.7 still local recovery ZIP only; original corpora missing; cumulative workflow not yet wired to recovered assets. No runtime changes, assertion edits, replacement inputs, grade promotion or total regression success claimed.

## Historical acceptance integrated into the cumulative suite (2026-12-16)

CI 49697104755 job 153084999997 completed success. Both original file SHA256 checks passed. Unchanged V21.9 renewal folding cross-oracle test: 1 passed in 2.93s. Unchanged verify_oracle_4_release_vs_regeneration: passed=true, GOB normal/omitted keep [1,2]/[0,2], cert10/9, cost130/122; V21.32 full3550, rank12686, interval5088; stock_economy_safe=true, stock_economy_profitable=false. This is the original oracle, not a new life-flow or proof of full economic closure. Cleanup git128 warning did not affect executed steps.

Acceptance branch 962cc4085b88f805345e83c27413d1c4ce902986 integrates the two exact recovered assets in the existing pinned cumulative workflow's entire future_use and unified_reduction jobs. SHA256 checked before write, unequal preexisting data rejected, native pin c04a8c76 and original test commands unchanged, no tests excluded. Other jobs unchanged. Await actual complete run results; corpus and remote V19.7 audit remain absent.

V19.7 original local archive: all 23 member hashes checked against its internal manifest.json; audit.json matches recorded SHA256 872790b6cd06928a467d140c38f724f8fa0ca27f95a814fb3897c97899fc164b, Git blob f686645963eb56b98f3a7c6f5ac37da1612fe720. Original test_network.py executed in isolated extraction: 13 passed in 0.39s; original probability_witness.py output byte-identical to archive. No full historical replay, no native oracle5 or cumulative pass claimed. Exact original remote blob request 404, known archive path probes 404; no replacement subset written. Archive manifest is internal verification, not independent external archive fingerprint. Keep existing recovery ZIP for exact import. No formal grade promotion, new runtime organ, or body change.
