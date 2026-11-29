# 转移约束水印外部对照阶段记录

工作分支 `baldoni-二维对照审计-20261129`。研究基准继续沿用此前 frozen W5 与第一篇论文；本文记录Baldoni文献验收、W5开发筛查及待执行确认步骤。

## 本轮完成

- 从Zotero取得Baldoni 2021 PDF。Pendubot的8个二维signed permutations按原文可行谓词筛选，与原文六矩阵逐项相符。Table 2 110个 p-ramp 数值全部复现。
- W5 unstable六个sender均保留六矩阵。W5 stable没有不稳定模态，来源方法假设不成立，不纳入C主比较。
- W5旧路径开发筛查显示A−C早检+3.440pp [3.185,3.695]，攻击窗MSE差−0.000836 [−0.000980,−0.000718]。A−D早检+2.919pp [2.680,3.163]，MSE差−0.081270 [−0.139531,−0.032987]。D有26/3072首报后大幅误接纳和16/3072登记尾事件，A/C在这些旧开发路径中均为0。均为事后W5开发结果。
- 各方法旧健康FWER约4.7%–5.2%，均各自重新校准、旧holdout估计，不是新留出。
- Pendubot原文矩阵/表2和W5全部比较详见 `watermark_research/BALDONI_W5_DEV_RESULTS.md`。
- 新确认候选协议固定 A−C 为唯一主比较，D为机制次要，确认运行分裂为健康校准、健康留出、新攻击namespace。协议和runner哈希待提交锁定。

## 研究解释边界

C是“Pendubot可行signed-permutation码本 + p-Fibonacci调度 + sender-local二维本地适配 + 共同W5匹配接收器”，不等于原论文集中式输出编码整体复现。原文给可行集合但未规定唯一排序，本地按Pendubot展示次序冻结。原文未规定n支持，本地适配取离散均匀[0,999]。这两项都作为本比较条件明确报告。

W5物理/噪声/攻击路径已解封。所有A−C、A−D读数均为开发；只有新split31 namespace、协议和程序lock提交以后生成的数据才列入确认。A旧W5回归端点三项逐值误差均为0。主确认候选为A−C不稳定六格早检，19个独立32路径批次/格；健康各4096校准及4096留出。split30 曾运行但路径标签错误，已存档并排除，不做统计解读。其原始文件哈希见 FAILED_NAMESPACE30_RECEIPT.json。runner v2已修正path_id与batch映射，A端点回归为0误差。split31尚待协议v2、runner/summary/audit和lock提交后执行。


## Split30执行失败及v2重锁

split30首轮runner在路径行错误写入batch末尾ID。检测发生在统计解封前，原始文件保存在watermark_research/confirm_20261129_failed_path_index，manifest为watermark_research/FAILED_NAMESPACE30_RECEIPT.json，此namespace永久排除。修正版对path_id和schedule_batch增加一对一验证，旧W5 A端点仍逐值为0误差。v2协议使用全新split31、19×32路径批次/格；当前还未生成v2 lock，确认目录为空。

## Confirmation execution audit update (2026-11-29)

- Namespace 30 was generated once, then rejected before endpoint analysis because the runner wrote the last batch base ID on every path row. Raw files and SHA-256 manifest are preserved under `watermark_research/confirm_20261129_failed_path_index/` and `FAILED_NAMESPACE30_RECEIPT.json`.
- The corrected split-31 runner fixed path IDs, but the post-run summary audit found that it reused the final comparison's batch differences for all contrasts. The split-31 raw data and invalid summaries are preserved under `watermark_research/confirm_20261129_failed_summary_v2/` with `FAILED_NAMESPACE31_RECEIPT.json`. No split-31 effect estimate is used.
- Version 3 assigns a fresh split-32 seed namespace. Its summary retains each contrast's own scene-by-batch differences, and it verifies all path IDs and schedule batch labels before reading endpoint results. A/B/iid endpoint regression on old W5 paths remains exact for the required A endpoints.
- The split-32 runner has not started. The v3 protocol, code, two failure receipts, and regression audit must be committed first, then `BALDONI_CONFIRM_LOCK_V3.json` must be generated and committed before execution.

## Confirmation v3/v4 validation checkpoint (2026-11-29)

Namespace 33 is reserved for a new run. Namespace 32 is preserved in `confirm_20261129_failed_analysis_v3/` with `FAILED_NAMESPACE32_RECEIPT.json`; its raw output failed summary validation and is excluded. No output from namespace 33 exists yet.

The v4 confirmation protocol, runner, summarizer, audit gate, and lock builder are prepared as separate versioned files. The runner rechecks SHA-256s for all three failed namespace manifests and their preserved raw files. The summarizer holds one scene-batch-difference map per comparison, checks that the paired scene-weighted point estimate equals the marginal arm-mean difference, and verifies all path IDs and batch labels before endpoint analysis. The old-W5 A endpoint regression is exact for early-link mask, attack MSE, and recovery MSE. After those checks pass, commit/push the v4 code and protocol, then build and commit the one-time v4 lock before running namespace 33.
