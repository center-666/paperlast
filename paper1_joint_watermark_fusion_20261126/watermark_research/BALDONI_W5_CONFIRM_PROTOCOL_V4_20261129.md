# W5 转移约束旋转水印外部对照：独立确认协议

Version 4, 2026-11-29. Splits 30, 31 and 32 all failed validation and are permanently excluded; original files and SHA-256 manifests remain preserved. Split 32 generated raw outputs but failed its summary-validation gate; no endpoint metrics from any failed namespace are interpreted. Split 33 is a fresh RNG namespace. Freeze protocol and all runner/analysis hashes in BALDONI_CONFIRM_LOCK_V4.json before generating split-33 paths.

## 1. 原文验收与适用范围

Baldoni 等，*On the Use of Fibonacci Sequences for Detecting Injection Attacks in Cyber Physical Systems*, IEEE Access 9 (2021), 41787–41798, DOI 10.1109/ACCESS.2021.3065228。Zotero PDF SHA-256 为 `1efbcc5536b451bfc705baeaf7d552c5372ef4ead65ac76ad6510002baf139b2`。

Pendubot 4维状态/2维输出例中，对全部8个二维带符号置换矩阵按原文可行性判据筛选，得到同一组六矩阵；Table 2中 (m=44,p=1…10,n=0…10) 的110个值逐项复现。原文Pendubot按每5个时刻更新p，每个时刻另抽n。原文未规定n的取值域，因此W5本地适配预先锁定 (n\sim U\{0,…,999\})。Pendubot实验明确给出 (p\sim U\{1,…,1000\})。tick 0开始第一个p块，tick 5、10等刷新。

W5每个sender产生二维报文，同一sender的同拍密钥供其出边共享。C采用原文六矩阵排序的sender-local二维适配，D采用A相同的四个旋转态、按同一Fibonacci p-ramp值模4。C与D在每条路径、sender上共享同一p/n序列，再分别模6和模4。该分布式sender-local实现不是Baldoni原单一输出向量系统的原样复现。

已核验的W5不稳定模型有两个不稳定特征值1.09193、1.03807，六个sender均保留同组六矩阵。稳定模型没有不稳定特征，来源构造的理论前提不成立。C只在不稳定六格有来源适用性。稳定A/D结果只作工程饱和描述，不归入来源方法主比较。

## 2. 方法与估计器

| 组 | 编码 | 接收端 | 用途 |
|---|---|---|---|
| A | 冻结的no-repeat四态旋转 | W5因果匹配GLRT与原common-G门控 | 主方法 |
| C | Baldoni Pendubot六矩阵排序、本地二维适配、模6索引 | 同一匹配GLRT与估计器 | 外部编码比较 |
| D | A相同四态矩阵、模4文献索引 | 同一匹配GLRT与估计器 | 固定四态字母表的调度控制 |
| N | 原固定负耦合矩阵 | 同一匹配GLRT与估计器 | 仅作原登记尾事件MSE参照 |

C矩阵顺序固定为 `[[0,1],[1,0]]`, `[[0,-1],[-1,0]]`, `[[0,1],[-1,0]]`, `[[0,-1],[1,0]]`, `[[1,0],[0,-1]]`, `[[-1,0],[0,1]]`。原文给出可行集合和 Fibonacci 调度，但没有唯一规定集合排序。本比较以Pendubot结果展示的六矩阵顺序作本地索引适配，不声称它是原文唯一的排序。D字母表/顺序固定为W5 `[I, R90, −I, R−90]`。

矩阵顺序固定为 `[[0,1],[1,0]]`, `[[0,-1],[-1,0]]`, `[[0,1],[-1,0]]`, `[[0,-1],[1,0]]`, `[[1,0],[0,-1]]`, `[[-1,0],[0,1]]`。每种编码逐包保能，无新增载荷或等待。在线端只使用合法报文、密钥和冻结估计历史。真实攻击开始/方向/停止只用于生成输入与离线分层。

## 3. 比较与端点

唯一主比较为不稳定六场景、等权的 A−C。差值为正表示A在前三份受扰报文内逐边检出更高。每条路径先对六条受扰边的前三报文至少报警一次指示取均值，再跨场景等权。

主要次要端点为五节点攻击窗MSE差A−C。第二关键次要端点为首报后至少一次接受范数≥100解码注入的路径率，报告A/C独有、双方共有、双方皆无四格路径数以及McNemar exact检验。另报恢复MSE、健康MSE、每边检出和攻击MSE均值/中位数/P99/最大值。原登记大损失事件用同路径N参照计算 `MSE > 1` 且 `MSE >= 10 * N_MSE`。A−D是机制次要比较，C−D为描述性。所有端点均报告绝对值和配对差。

确认解释顺序固定如下。主早检95%区间下界全正且健康误报公平标准满足，才报告A在本地二维W5共同接收器下早检优于C。若主区间跨零，不以次要端点替代主结论。D结果只解释固定四态字母表的索引调度，不能称为等熵控制，因为单态访问和转移分布可能不同。

## 4. 样本量、随机流与批次推断

只运行不稳定模型六格，三方向0°、−45°、+45° × onset 50、65。每格608条受扰物理路径，19个32路径批次。A/C/D/N共享每格物理噪声CRN与登记输入。每个path/sender独立抽p/n日程，A密钥独立；C与D在同一sender共享p/n后分别模6和模4。Population tag分别为健康校准0、健康留出1、攻击2。seed root 固定为 `[20261129,558017,33]。每个路径CSV的path_id为batch_id*32+local_path_id，schedule_batch=path_id//32；每个scene/arm需唯一覆盖0..607，19个batch每个恰32行。若失败，该run作废，文件保留但不解封统计。`。子流编号冻结为0=物理噪声、1=A的W5四态均匀数、2=negative-reference三组key draws、3=C/D的p/n日程。Population tag分别为健康校准0、健康留出1、攻击2。

样本量先导使用已解封W5路径。按32路径批次作外层单位，W5 A−C方差代理下每格19批对应早检差95%区间半宽约0.247个百分点，因此冻结为19批×32路径。该开发方差仅作精度计划，不作为确认效果估计。确认区间按场景等权、每场景重抽19个完整批次，批次内保持方法、边、端点配对，20,000次bootstrap。若实际区间较宽，如实报告。

## 5. 健康阈值与公平标准

每个动力学×编码各自使用4096条全健康校准路径，按每路径跨全部监测边及合法报警时刻的最大匹配分数，取 `ceil((4096+1)*0.95)` 顺序统计量，alarm iff `score > threshold`。另用新的4096条健康留出路径报告全路径FWER和Clopper–Pearson精确95%区间。N亦校准自身阈值，供尾事件参照。

健康公平标准预先冻结为A/C留出FWER点估计均落在4%–6%，且A−C绝对差≤1个百分点。有限样本精确区间不要求必须包含5%。若点估计标准不满足，仍报告主效应区间，但不得写“同误报水平下优于”；禁止事后重校准。

## 6. 码本/日程与代价

按确认日程报告单态访问率、完整转移矩阵、条件转移熵、相邻重复率和最长重复段。名义p/n取值、刷新间隔、sender共享范围、逐包能量比、载荷、等待另表报告。`log2(1000)`只是p/n单个整数的名义取值信息，不称为密钥熵率或密码学安全度。硬件时间/能耗未测则标记未测，不估算。

## 7. 推断与停止规则

健康FWER用精确二项区间。早检/MSE使用场景内批次成组配对重抽。首报后误接纳报告四格路径事件和McNemar exact检验；零事件组给单侧95% Clopper–Pearson上界，不以零非参数bootstrap方差证明风险为零。主检验为A−C早检，A−C攻击MSE按预定gatekeeping作为首个关键次要检验。其余为描述性。

## 8. 冻结基准和执行锁

- 分支 `baldoni-二维对照审计-20261129`
- Baldoni PDF SHA-256 `1efbcc5536b451bfc705baeaf7d552c5372ef4ead65ac76ad6510002baf139b2`
- W5 frozen physics commit `da7a6c7d92b4bbf3514e86dbe51cca15e84660a5`
- W5开发归档RUN SHA-256 `6ade9eb2c7c664f2d77844c1d8036776714ef9fcb954f9126038fd05ba7f2c80`
- 六矩阵/Table 2 验收 `BALDONI_PENDUBOT_VERIFICATION.json`
- W5来源适用性 `W5_BALDONI_CODEBOOK_RECEIPT.json`
- W5开发试跑收据 `BALDONI_W5_DEV_RECEIPT.json`

本协议及runner/summary程序先提交；随后写入 `BALDONI_CONFIRM_LOCK_V4.json`，锁定协议、代码哈希、样本量、namespace、阈值算法、数据源哈希、A回归检查。lock状态必须为 `LOCKED_preconfirmation` 才允许运行确认脚本。W5旧路径均不是确认样本。
