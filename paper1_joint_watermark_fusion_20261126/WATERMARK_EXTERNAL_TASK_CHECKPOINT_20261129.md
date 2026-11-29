# 第一篇论文水印外部对照与确认进度

日期 2026-11-29。工作分支 `baldoni-二维对照审计-20261129`。Baldoni 原文、Pendubot筛选和p-ramp表已验收；W5旧路径开发对照已完成。新的独立确认尚未生成有效结果。

## 文献验收及旧路径开发结果

- Pendubot全部8个二维signed-permutation按原文谓词筛选，所得六码与原文逐项相同；Table 2共110个p-ramp值逐项复现。
- W5不稳定动力学的六sender均保留同一六码，来源条件满足；稳定动力学没有不稳定特征，C不应用到稳定格。
- W5解封路径上的事后开发比较显示A−C前三报文早检差+3.440个百分点[+3.185,+3.695]，攻击MSE差−0.000836[−0.000980,−0.000718]。A−D早检差+2.919个百分点[+2.680,+3.163]，攻击MSE差−0.081270[−0.139531,−0.032987]。这些不是独立确认。
- 确认计划的唯一主比较为不稳定六格A−C。D是同四态字母表机制次要对照。协议冻结每格608条受扰路径、19个32路径批次、每方法4096校准及4096健康留出。确认前要求提交协议和代码、锁定哈希及seed，再生成新样本。

完整开发结果见 [Baldoni原文验收与W5结果](watermark_research/BALDONI_W5_DEV_RESULTS.md)，条件协议见 [split-36协议草案](watermark_research/BALDONI_W5_CONFIRM_PROTOCOL_V6_20261129.md)。

## 确认执行尝试的审计

namespace30–33均有原始输出和SHA清单，但分别因path ID、批次配对汇总、summary源码锁不符而失败，全部永久排除。记录见 [FAILED_CONFIRMATION_RUNS.md](watermark_research/FAILED_CONFIRMATION_RUNS.md)。namespace34、35没有可核验的原始输出，记为预留未使用。namespace36在启动时被lock-parent检查拒绝，确认随机流没有开始，因此也记为未运行，不当作性能失败。

namespace36启动拒绝暴露了lock流程的检查定义：锁中freeze commit是锁提交的父提交，而runner旧校验曾要求HEAD等于父提交。我将v7 runner改为验证当前HEAD的直接父提交与锁定freeze commit一致，同时验证锁blob已提交、分支匹配、工作树干净。v7拟使用新的split37。

W5旧路径A路径端点回归仍逐项精确，前三报文mask、攻击MSE和恢复MSE最大差均为0。v7 runner的路径ID映射已设为 `path_id = batch_id*32 + local_path_id`，在写表前检查每个scene/arm唯一覆盖0…607及正确的schedule batch和seed namespace。v7 summary将每个比较的scene×batch配对差单独存放，并检查配对点估计等于两臂边际均值差。

## 当前状态

v7协议/runner/summary/锁生成器和旧路径回归审计正在最后冻结。namespace37尚未生成；只有v7源码和协议提交推送、一次性lock写入并提交后才启动确认。失败namespace30–33的输出与哈希均已保留。namespace34–36为未使用或未进入随机生成的空间，不纳入失败次数。
