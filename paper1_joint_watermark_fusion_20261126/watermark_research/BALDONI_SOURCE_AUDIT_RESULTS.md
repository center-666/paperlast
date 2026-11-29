# Baldoni 原文验收与 W5 适配审计结果

已取得 Zotero 附件原文，SHA-256 `1efbcc5536b451bfc705baeaf7d552c5372ef4ead65ac76ad6510002baf139b2`。

## Pendubot 原文实现验收

Pendubot输出维度为2，状态维度4，A有两个不稳定特征模态。对二维全部8个signed permutation按原文的方向内积判据逐一筛选，得到原文展示的相同6矩阵及顺序。逐个矩阵通过判据值复算，健康编解码为转置逆，正交误差和能量误差均为0。

式(10) p-Fibonacci递推加mod-m映射实现后，Table 2的p=1…10、m=44、n=0…10共110个值逐项一致。每五拍更新p、每拍抽n依Pendubot §VII-A复现，原文展示了20个p值。原文没有指定n的support，因此W5 adapter预先固定n∈{0,…,999}均匀抽样。p均匀取[1,1000]。tick0启动，tick5、10…刷新。

## W5 sender及码本

W5 unstable模型六个sender均有二维满秩H，两个不稳定特征方向投影到二维输出均支撑{0,1}。原文可行矩阵谓词逐sender应用后每条边皆留下同六矩阵。W5 stable模型没有不稳定模态，原文构造前提不成立，不参与C主比较。R/U是接收拓扑，不改变发送端本地A/H。发送端矩阵在同一sender的所有出边共享，保持当前分布式接口。

原文说排序可行集合，但没有规定唯一排序。本比较采用Pendubot段落列出的六矩阵显示顺序作为本地适配约定，并已在确认协议中公开冻结。C是“Baldoni可行码本+文献Fibonacci调度的sender-local二维适配+共同匹配接收器”，不是原论文整体系统复现。D仅为同四旋转态的索引控制。

## 数据和结果限制

W5健康校准/留出、攻击物理路径均已查看。当前FWER、早检和MSE读数全部是开发重放，禁止写成确认。

- Pendubot六矩阵、Table 2及随机时间表见 `BALDONI_PENDUBOT_VERIFICATION.json`。
- W5逐sender可行性见 `W5_BALDONI_CODEBOOK_BY_SENDER.csv`。
- W5旧路径开发读数见 `BALDONI_W5_DEV_RESULTS.md`。
- 确认方法、样本量、阈值与统计冻结见 `BALDONI_W5_CONFIRM_PROTOCOL_20261129.md`。
