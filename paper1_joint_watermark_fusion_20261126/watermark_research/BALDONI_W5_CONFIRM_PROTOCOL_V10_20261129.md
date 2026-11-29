# W5 外部水印独立确认协议（v10）

版本 10，2026-11-29。split30–33 验收失败，保留并排除。namespace34–37 按原记录保留。split38 因锁文件换行差异在随机数生成前退出。split39 已消耗随机流，但在输出文件生成前因汇总路径变量错误中止，失败收据随本协议一并冻结并排除。v10 保留锁 blob 的 LF 规范化校验，并修正该汇总路径索引。split40 是新的确认随机流空间。

协议、runner、统计器和source/failed-run manifests在生成split40任何随机数前提交并写入 `BALDONI_CONFIRM_LOCK_V10.json`。lock提交后runner要求HEAD必须为lock commit、HEAD^必须是代码/协议freeze commit，当前分支匹配且工作树干净，并验证git索引中的lock blob与运行目录lock hash相同。任一检查失败则在生成任何split40确认随机数前退出。

## 方法范围

A为冻结no-repeat四态旋转，C为Baldoni Pendubot六矩阵及p-Fibonacci调度的sender-local二维本地适配，D为相同四态字母表的p-Fibonacci mod-4调度，N为旧登记固定负耦合MSE参照。主比较是W5 unstable模型六格的A−C前三报文逐边检出路径平均。C只在六个来源可行unstable格运行。D为次要机制对照。Stable没有不稳定模态，仅作D工程描述。

Baldoni原文没有唯一规定feasible-set排序。本地约定使用Pendubot处展示的六矩阵顺序。原文每5拍刷新p、每拍抽n，p∈[1,1000]均匀。原文未规定n的值域，本地adapter固定n∈[0,999]均匀。A/C/D共享每格物理噪声CRN。每个路径/sender独立密钥日程，C与D共享其本地sender级p/n流后分别mod6/mod4。

## 样本和健康阈值

W5 unstable 六个 direction×onset 格，每格608条攻击路径，19个独立32路径批次。健康calibration与独立holdout每方法各4096条/模型。全路径max-score健康阈值取 `ceil((4096+1)*0.95)` 顺序统计量，报警条件严格为score>threshold。另报Clopper–Pearson精确FWER区间。公平标准为A/C健康留出FWER各自4%–6%，且绝对差≤1 pp。失败时仍报告性能但不作同误报水平优势结论，不重校阈。

攻击早检端点先在物理路径内对六条受扰边的前三份受扰报文至少报警一次比例求均值，再对六格等权。A−C为唯一主比较，20,000次cluster bootstrap按场景等权重抽完整32路径schedule/CRN批次，批次内配对方法、边和指标。攻击MSE是按gatekeeping次序的关键次要端点，之后才检验首报后接受范数≥100解码注入路径率。原大损失定义为MSE>1且≥10×同路径N参照MSE。还报告攻击MSE均值/中位数/P99/最大值、恢复MSE、健康MSE和调度单态/转移频率、熵、最长重复段。零事件给Clopper–Pearson单侧上限及paired McNemar exact，不用零方差bootstrap声称无风险。

## 样本量依据和失败执行身份

已解封W5 A−C旧路径方差仅作为精度设计代理。32路径批次为最外层单位，每格19批预期早检差95%半宽约0.247 pp。此代理不代表确认效果。

split30、31、32、33 的逐文件失败收据分别为 `FAILED_NAMESPACE30_RECEIPT.json` 至 `FAILED_NAMESPACE33_RECEIPT.json`。split30是path_id错误，split31是contrast数组复用，split32是代码hash门失败，split33是summary hash门失败。split34–37均不作为已执行的失败实验，保留/未运行状态见 `RESERVED_NAMESPACE_NOTE_20261129.json`。

lock需固定本协议、split40 runner和summary代码、A旧W5回归收据、Pendubot PDF及矩阵验收、W5 codebook适用性表、原W5 RUN及所有失败/保留执行清单hash、Python版本和随机stream定义。split30–33失败目录及split39失败收据必须在执行前核验。新split40 confirm目录必须为空。
