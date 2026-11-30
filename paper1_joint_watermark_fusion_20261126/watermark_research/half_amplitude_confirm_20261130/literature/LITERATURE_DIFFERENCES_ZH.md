# A3 文献差异核读

本次比较的数学目标是固定四态字母表下的最坏两拍、未白化最小奇异值。系统类为偶数报文维数、输出闭合 HA=DH、sym(D) >= alpha I。策略对系统类共用，要求平稳、单拍边缘均匀且熵率严格为正。待论证目标为禁相邻重复规则达到 sqrt(2) alpha 的极大极小值。本表比较定理对象及量词，不比较不同论文在不同时延、误报率下的性能排名。

| 来源与核读范围 | 通信对象与编码位置 | 目标与定理量词 | 与本目标重合 | 明确差异与证据边界 |
|---|---|---|---|---|
| Zhou、Yang、Ding、Zheng、Xu，Watermarking-Based Protection Strategy Against Stealthy Integrity Attack on Distributed State Estimation，IEEE TAC 68(1), 628–635 (2023)，DOI 10.1109/TAC.2022.3171422。本轮复用既有唯一库 INTRO06 PDF 核读记录，SHA256 97d2a8e5acf8d7d6795be8249b2dbdc12240730bd22ec7a993f704d0173e597d。 | 分布式共识估计交换节点估计值；接收端由本地量测生成创新/残差。采用 M_k=lambda I+beta_k beta_k^T 类随机乘性变换及逆变换。 | 已核式(21)–(24)、Theorems 2–3、Information Leakage/Corollary 1，讨论原文模型一致攻击下残差/KL检测及攻击者统计参数和秘密实现知识。未报告本研究四态平稳策略类上的两拍最坏奇异值极大极小。 | 均使用合法编码改变攻击到接收端残差的映射，也区分秘密参数与统计知识。 | Gaussian随机乘性编码及分布分析已有，不能列为新颖性。原文估计值通信与本研究原始量测链路不同。本次未重开该PDF，使用先前记录的定向核读范围，不宣称重新审查全部证明。 |
| Baldoni、Battisti、Carli、Pascucci，On the Use of Fibonacci Sequences for Detecting Injection Attacks in Cyber Physical Systems，IEEE Access 9, 41787–41798 (2021)，DOI 10.1109/ACCESS.2021.3065228。本次读取Zotero 12页PDF，SHA256 1efbcc5536b451bfc705baeaf7d552c5372ef4ead65ac76ad6510002baf139b2。 | 传感器测量输出在通信链路上乘签名置换矩阵，监控端逆变换后以Kalman残差加权能量 sk 做chi-square检测。按攻击输出方向筛选可行码本，再用p-Fibonacci序列按码本大小索引。 | PDF第4页式(1)–(4)给LTI模型、观测器和残差。第5页式(8)–(10)给量测注入、签名置换与p-Fibonacci递推。第6–7页式(11)–(13)分析原点移动与ramp。攻击者假设知系统、观察输入输出，并可能逐拍识别已用矩阵，论文分析其获知码本排序及p、n的时长。第9页Pendubot例中p每5拍更新、n逐拍抽样，码本大小6。第10页Discussion/Table 3比较所提调度、最佳固定矩阵与理想逐时选矩阵。 | 同样逐拍编码物理输出，报警信号依赖密钥和系统动力学。 | 目标是特定攻击者知识下的Fibonacci索引与加权残差报警时刻，不是对全部D及所有正熵平稳四态策略优化未白化两拍sigma_min。Pendubot二维实验不等于本系统类定理。签名置换、时变Fibonacci调度及残差检测已经存在，不能泛称首次时变正交水印。 |
| Gallo、Anand、Teixeira、Ferrari，Switching multiplicative watermark design against covert attacks，Automatica 177, 112301 (2025)，DOI 10.1016/j.automatica.2025.112301。本次核读Zotero保存的7页出版社版PDF，SHA256 9cf67495c0cdf663349294e7d90bc6820f85d4f1dfa2ceae9631689b4ab1b988。 | CPS不安全双向通信间插入动态乘性滤波器对 W,Q 与 G,H，逆滤波恢复标称信号。水印参数分段常数，切换后更新。 | PDF第3页Definition 2.4、Problem 1、式(9)–(12)对匹配系统参数的covert attacker施加攻击输入能量与残差能量约束，优化闭环性能AEC-OOG。第4页Lemma 3.1、Theorem 3.2与Algorithm 1固定部分矩阵并枚举受限对角A_sigma网格。第5页Theorem 3.3讨论参数随机化。 | 同时关注密钥、残差检测与下游损害。 | 既有动态乘性滤波器和最坏性能损害设计不是本研究目标；有界covert攻击下闭环l2输出增益不同于系统类共同策略下未白化两拍奇异值。 |
| Ji、Li、Li、Ding、Yang，A time-varying orthogonal projection system-based approach for attack detection in uncertain CPSs，Automatica 190, 113094 (2026-08)，DOI 10.1016/j.automatica.2026.113094。本次核对出版社公开文章预览的摘要和Introduction贡献列表，未取得全文。 | 公开摘要称采用时变正交投影，物理层通过反向计算获得latent variable并传到网络层，用有限区间输入输出重构残差检测攻击。 | 摘要描述模型不确定、由gap metric驱动的自适应阈值，以及periodic、on-demand、moving-window三种处理方式。未获得可核的公式号、定理量词或页码。 | 与本研究在时变正交变换、有限窗残差和攻击检测主题直接相邻。 | 证据不足以确定其投影是否等价 R_b D-D R_a，亦不足以判断是否包含本极大极小值。正文应列为待全文核读的直接近邻，不能声称已排重。 |

## 可发表主张的边界

本轮候选贡献的准确表述是：对固定四态字母表和整类系统共用的平稳策略，在偶数维闭合输出系统类 sym(D)>=alpha I 上，禁重复以正熵率实现最坏两拍未白化奇异值的极大极小值 sqrt(2) alpha。Zhou、Baldoni、Gallo已经覆盖随机乘性残差检测、签名置换/Fibonacci调度、动态逆滤波及最坏covert损害设计等相邻机制，不能据此声称这些设计思想原创。

Ji等工作使用时变正交投影和有限窗残差，概念上可能与更一般的有限窗理论交叠。公开摘要不足以进行公式/定理排重，因此第一篇的主张宜限定在本次极大极小量词和明确的系统类，且继续标记该来源的全文对照待完成。

该表只对四篇指定工作的可核证部分进行对象对照，不是全领域查新结论，也不比较性能数字。

## 来源定位

- Zhou：印刷页628–635。使用的定向核读范围为PDF页1–6、式(21)–(24)、Theorems 2–3及Information Leakage段。具体版本与哈希见 LITERATURE_SOURCES.json。本次复用前序核读，未重开全文。
- Baldoni：Zotero本机PDF第4页式(1)–(4)，第5页式(8)–(10)，第6–7页式(11)–(13)，第9页Pendubot实验，第10页Discussion/Table 3。
- Gallo：Zotero本机出版社PDF第2–5页；重点PDF第3页Definition 2.4/Problem 1/式(9)–(12)，第4页Lemma 3.1/Theorem 3.2/Algorithm 1，第5页Theorem 3.3。
- Ji：ScienceDirect公开预览的摘要与Introduction贡献段，以及Crossref出版社元数据。具体公式、定理页码未知。
