# 第一篇论文水印对照与确认阶段进度

日期为 2026-11-29。工作分支 `baldoni-二维对照审计-20261129`。Baldoni Zotero PDF 已验收，原文Pendubot矩阵和Table 2复现通过，W5旧路径开发比较完成。split30、31、32、33四次确认执行尝试均经不同的审计关卡判失败，原始输出保留并排除。当前拟用的split36仍未生成，也没有split36 lock。

## 文献与W5开发结果

- Pendubot全部8个2×2 signed permutation按原文可行性谓词筛选，得到同一组六矩阵；Table 2的110个p-ramp值逐项一致。原文每5拍刷新p、每拍抽n，但没有指定n范围。W5适配n∈[0,999]，并采用Pendubot展示次序的6矩阵排序。这两个选择均为本地适配。
- W5不稳定模型六个sender都保留六矩阵，可作为C本地二维适配工况。稳定模型没有不稳定特征，不满足来源设计前提，不放入C方法主比较。
- 已查看W5旧路径开发试跑中，A−C早检差 +3.440个百分点 [+3.185,+3.695]，攻击窗MSE差 −0.000836 [−0.000980,−0.000718]。A−D早检差 +2.919个百分点 [+2.680,+3.163]，攻击窗MSE差 −0.081270 [−0.139531,−0.032987]。D有26/3072条首报后大幅误接纳和16/3072条登记尾事件。以上均为开发结果。

详见 [Baldoni原文与W5开发报告](watermark_research/BALDONI_W5_DEV_RESULTS.md)、[原文矩阵/Table 2验收](watermark_research/BALDONI_PENDUBOT_VERIFICATION.json)、[确认协议v6候选](watermark_research/BALDONI_W5_CONFIRM_PROTOCOL_V6_20261129.md)。

## 失败执行留档

| namespace | 失败关卡 | 处理 |
|---:|---|---|
| 30 | 每个scene/arm的path_id误写为batch base offset，逐路径ID审计失败 | 原始CSV和RUN收据保存在 `confirm_20261129_failed_path_index`，由SHA清单核对，排除 |
| 31 | summary把最后一个比较的batch-difference数组复用于其他比较 | 原始路径与无效summary保存在 `confirm_20261129_failed_summary_v2`，排除 |
| 32 | summary代码hash与v3 lock不一致，summary完整性门失败 | 原始输出保存在 `confirm_20261129_failed_analysis_v3`，排除 |
| 33 | summary完整性/hash门失败 | 原始输出保存在 `confirm_20261129_failed_summary_v4`，排除 |

namespace 34/35在当前工作区没有对应原始确认输出目录和RUN收据，故记为保留/未使用，不算执行失败。此前误建的namespace34失败收据已经撤回。失败运行入口见 [FAILED_CONFIRMATION_RUNS.md](watermark_research/FAILED_CONFIRMATION_RUNS.md)。各namespace文件SHA-256清单均保留。

## 当前v6执行前状态

split36采用新seed root `[20261129,558017,36]`，计划为不稳定六格，每格608条攻击路径、19个32路径批次；A/C/D/N共享物理CRN，方法密钥使用分流。健康校准和留出各4096条/方法。v6 runner在写出攻击CSV之前逐scene/arm检查path_id唯一覆盖0…607、batch_id一致及调度seed namespace。v6 summary为每个比较分别保存scene×batch配对差，另验证cluster bootstrap点估计与边际均值差一致。

旧W5 A端点回归的early mask、attack MSE、recovery MSE误差均为0。split36目前尚未生成。协议、runner、summary、audit和lock builder需要先通过review、提交并推送，再写一次性`BALDONI_CONFIRM_LOCK_V6.json`。lock必须记录协议/代码hash、4个实际失败namespace的receipt hash、两项保留namespace、数据源hash、样本与阈值设置。lock提交后才执行split36。


## Split 36 preparation correction (2026-11-29)

The split-32 validator had inadvertently been cloned with a runner reference to the split-33 implementation; this was detected in code review. Split 32 raw outputs remain failed/excluded. Splits 34 and 35 have no raw output directories or run receipts in the workspace, so they are recorded as reserved/unused, not executed failures. The v6 runner uses split 36 and now checks unique global path IDs, batch IDs, seed namespaces, and all preserved failed-run manifests before writing confirmation tables. Its A old-W5 regression gate passes with zero endpoint differences. Split 36 has not been generated.
