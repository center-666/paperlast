# 转移约束水印外部对照任务进度

基准分支：

- 上一研究提交：`5b9678fdf7bdd66cbf5995564a03599a70324ee1`
- 本工作分支：`baldoni-二维对照审计-20261129`
- W5 原确认 RUN：SHA-256 `6ade9eb2c7c664f2d77844c1d8036776714ef9fcb954f9126038fd05ba7f2c80`

本轮仅作原文审计前置、W5 旧路径回放和协议设计。没有生成新的确认样本。

## 已完成

### W5 sender/动力学表

[W5_SENDER_APPLICABILITY.csv](watermark_research/W5_SENDER_APPLICABILITY.csv) 记录两种动力学下六条边各 sender 的 A/H、维数、H 秩和不稳定特征投影支撑。两个模型的发送包均是二维，所有 H 满行秩。不稳定模型 A 的特征值为 1.09193、1.03807，各 sender 的不稳定特征投影坐标并集均为 {1,2}。稳定模型特征值 0.93764、0.98236，没有不稳定特征。

原文可行谓词没有取得，故表中的可行性和剩余码本字段保持待核，稳定模型也未被错误宣称适用或不适用。二维 signed permutation 共8个的枚举表已生成，但没有据此猜出原文六元素集合。

### 11条 iid 独有首报后误接纳路径

[W5_LATE_EVENT_RESULTS.md](watermark_research/W5_LATE_EVENT_RESULTS.md) 和逐拍文件列出11条 iid 独有路径、每场景一个双方无事件路径、逐边首报时刻、大幅报文接受时刻、报警门控及五节点误差。所有目标路径的 MSE 在 `3e-10` 内匹配旧端点，大幅误接纳计数逐路径完全相等。

11条误接纳事件路径中，8条同时符合原登记的大损失规则，另外3条没有达到该规则。原大损失判据还依赖同路径固定负耦合 MSE。新的比较应把首报后接受大幅量测的路径率作为关键次要端点，并按计划报告四格配对事件计数。

机器可读逐路径与逐拍结果见 [W5_LATE_EVENT_PATHS.csv](watermark_research/W5_LATE_EVENT_PATHS.csv)、[W5_LATE_EVENT_TICKS.csv](watermark_research/W5_LATE_EVENT_TICKS.csv)、[W5_LATE_EVENT_CLASSIFICATION.csv](watermark_research/W5_LATE_EVENT_CLASSIFICATION.csv)。运行身份、W5归档哈希和代码哈希见相应 JSON 收据。

### W5 precision 先导

[W5_CONFIRM_PRECISION.json](watermark_research/W5_CONFIRM_PRECISION.json) 从旧 no-repeat−iid 路径差估算了若干配对区间半宽下的路径数量。它尚未计入 Baldoni 或同四态文献调度的独立密钥批次方差，因此仅作开发资源估算，不冻结确认样本量。

## 未完成的原文关卡

需要 Baldoni、Battisti、Carli、Pascucci 2021 IEEE Access 原文全文，以逐项核对 Pendubot 的六个可行 signed permutation、表2 的 p-Fibonacci 序列与取模、随机调度每5拍刷新 p/每拍抽 n 的完整索引和矩阵选取次序。用户提供的两条机构 PDF 链接当前均返回 HTTP 403，IEEE Xplore PDF 返回 HTTP 418。摘要和出版元数据不足以复现这些定义。

在原文关卡完成前，C 的 feasibility/codebook、D 的文献索引调度及其随机调度频率尚未实现。A−C 或 A−D 不称为预注册，未做性能对比，未启动新确认。

## 目前可冻结的协议部分

- 候选主端点为每条物理路径对六条受扰边的前三报文至少报警指示取均值，再在符合共同适用条件的场景等权平均。
- 若 C 有共同适用、非退化场景，则 A−C 是完整适配比较的候选主比较。D 作为同四态索引调度控制。若 C 无 W5 合理非退化实现，才考虑将 A−D 预先升为主比较，并明确它只比较四态字母表内的调度差异。
- A 与 C/D 共用物理噪声、输入、匹配器结构、报警门控和时序。每种编码独立健康校准到相同全路径 FWER 目标，再在独立健康留出报告实测 FWER。
- 每个方法具有多个独立密钥日程批次。置信区间对路径和日程批次分层/成组抽样。单一固定日程只能支持条件于该日程的推断。
- 关键次要端点为首报后大幅量测误接纳路径率。原大损失指标只有在每路径保留其规定的负耦合参照时使用，否则报告受扰MSE均值、中位数、P99、最大值与恢复MSE。
- 新确认样本数、p/n范围、种子 namespace、阈值算法和统计脚本均待原文实现及开发集验证后冻结。

此候选协议不是预注册文本。完整设计状态和文献待核项目见 [Baldoni 原文验收记录](watermark_research/BALDONI_PENDING_SOURCE_AUDIT.md)。


PDF获取链接已发给用户，待用户下载并上传原文后继续矩阵/表2逐项验收。