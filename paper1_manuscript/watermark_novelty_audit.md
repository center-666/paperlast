# 水印核心创新性专项审查

## 判断

**B。理论增量存在，但依赖较强假设，需要收紧论文贡献及投稿定位。**

审查基准为分支 `jfi-review-20261210`、提交 `73fe9d4` 和母本 `main_2_3_8.pdf`。本轮已取得并核读指定的八篇直接竞争文献全文，并补充核读 Huang et al. 2026 全文。没有一篇同时给出本文的有序对残差映射、四态 proper-rotation 集合、全部十二条非自环转移、指定非交换动力学类和对应唯一极小极大结论。该判断限于已核文献及当前检索范围，不构成对所有相关领域的绝对首次性证明。

当前可辩护的增量集中于明确的编码集合、转移支撑与动力学类约束下的两拍残差几何，以及从未白化裕度到有限窗白化信息的推导。条件熵给出设计随机性约束，不是密码学安全保证。Markov 配权应定位为保持几何裕度的早检增强。几何验证显示轴向裕度优势并不推出所有动力学范围内更高的平均检测率。

## 逐篇核读

| 文献与证据位置 | 矩阵形式与切换机制 | 问题与理论结果 | 对本文增量的影响 |
|---|---|---|---|
| Miao et al., TCNS 2017。作者稿 PDF pp. 4–9，Theorems 1–2、Lemma 3、Algorithms 1–3、式 (8)–(19)、(30) | 可逆测量编码与逆解码。Algorithm 1 用 Givens 旋转构造编码，Algorithm 3 根据攻击者学习过程更新编码 | 编码改变不稳定攻击方向，得到残差最终增长与可行编码条件，研究编码学习和更新间隔 | 旋转编码、私有编码、标称恢复和更新机制已有先例。未发现其研究本文指定四旋转集合上的全十二边两拍类上极小极大与唯一性 |
| Ferrari and Teixeira, TAC 2021。正式版 PDF pp. 6–14，印刷 pp. 2561–2569，Lemma 1、Theorems 1–5、式 (8)、(19)、(27)–(33) | 动态可逆滤波器对、状态重置、隐式同步与事件触发切换 | 标称闭环轨迹保持、匹配及失配滤波稳定性、滤波攻击超过不确定性包络的充分检测条件 | 正常性能保持、切换与同步均已有系统理论。本文差异限于逐包正交映射的两拍残差和统一奇异值设计 |
| Baldoni et al., IEEE Access 2021。正式版 PDF pp. 5–10，印刷 pp. 41791–41796，Sections IV–VIII、式 (9)–(13)、六矩阵算例 | 全 signed-permutation 群及依系统方向筛出的子集。Fibonacci 序列选矩阵，参数定期更新，序列索引另行共享 | 检测注入攻击，分析参数被推知时间，比较首检与持续检出，并以最大残差编码作参照 | 二维全群包含本文轴向四态。其“without repetitions”出现在攻击者推断矩阵排序的分析情形，不是本文的 Markov 非自环裕度设计 |
| Zhou et al., TAC 2023。全文 8 页，Section IV，式 (21)–(25)、Theorems 2–3，PDF pp. 5–7 | 发送端对估计施加 $M_k=\lambda I+\beta_k\beta_k^T$，接收端逆变换还原；$\beta_k$ 为独立高斯向量。矩阵为逐时随机乘性编码 | Theorem 2 证明特定攻击下 KL divergence 随水印方差增大而发散；Theorem 3 讨论水印参数泄露后的受限攻击。检测比较受扰与名义残差分布 | 与本文同属分布式估计乘性水印和隐蔽攻击检测，是直接问题邻近文献。其矩阵不是正交能量保持矩阵，也未给出本文两拍奇异值或四旋转极小极大结论 |
| Ding et al., IJRNLC 2024。全文 13 页，Section 4.1–4.2，式 (30)–(44)、Theorem 2，PDF pp. 6–9 | 准备阶段递推生成 $N+1$ 个估计编码样本，随后周期复用；接收端递推解码。假设攻击只在准备阶段之后发生 | Theorem 2 以不稳定编码矩阵 $\Gamma$ 推出检测准则趋于无穷，使用该文分布式估计差和 $\chi^2$ 检测器 | 是周期动态估计编码的直接检测先例。准备期假设和增长型准则不同于逐包正交矩阵乘法、无重复 Markov 转移及本文非交换两拍裕度。本文确定性周期控制只是适配消融，不代表 Ding 全方法复现 |
| Gallo et al., Automatica 2025。正式版 PDF pp. 2–5，Definitions 2.1–2.4、Problem 1、Lemma 3.1、Theorems 3.2–3.3、Algorithm 1 | 输入输出动态滤波器对。每次切换设计后继参数，随机化 feedthrough matrices | 最小化 attack-energy-constrained output-to-output gain；Theorem 3.3 给出不同时刻参数不同的充分条件 | 最坏攻击影响优化和随机切换已有理论。本文的有限集合两拍奇异值极小极大及白化检测桥接使用不同变量、目标和量词 |
| Wang et al., L-CSS 2025。全文 6 页，Definition 1、式 (5)–(16)、Theorems 1–2，PDF pp. 2–4 | 按 Markov 状态对 Kalman 创新 $z_k$ 选择 $\phi_k=\eta_{r_k}z_k$，其中 $\eta_{r_k}\in\{+1,-1\}$；合法端预置相同转移概率与随机种子解码 | 目标是使窃听端误差协方差高于合法用户，并给出编码创新发送概率下界；不是完整性攻击检测 | Markov 随机编码已有先例，不能宣称首次使用 Markov 编码。其二态符号作用于创新、服务保密目标，未覆盖二维四态残差几何 |
| Ji et al., Automatica 2026。全文 9 页，Sections 2.2–3.4，式 (10)–(61)、Theorems 1–3，PDF pp. 2–7 | 基于有限区间输入输出图像子空间的时变正交投影。通过反向 co-state 计算和 Riccati 方程生成物理层潜变量，接收端计算批量数据到名义子空间的距离 | Theorem 3 以 gap metric 和有界模型不确定性给阈值，研究不确定 CPS 的图像攻击、重放攻击及检测时延/误报折中 | 与本文共享时变正交结构辅助检测的高层主题，是直接邻近先例。其正交对象是信号空间投影算子，不是有限维逐包旋转编码；没有四态 Markov 非自环支撑或两拍矩阵极小极大裕度 |
| Huang et al., Automatica 2026。arXiv v1 全文 15 页，Sections 2–4，Theorem 4–5，式 (16)–(18)，PDF pp. 8–10 | 分布式共识估计中对选定通信边使用可逆 $n\times n$ 编码矩阵，接收端用同一矩阵解码。部分通道 FDI，另配 Euclidean-distance 残差和 $\chi^2$ 检测器；时变矩阵由共享种子同步 | Theorem 4 要求 $\operatorname{rank}(I-M_{ij})=n$ 使源攻击下的附加残差随攻击幅值发散。Theorem 5 说明攻击者使用错误时变矩阵时不能保证严格隐蔽 | 这是直接的分布式共识编码先例，覆盖可逆同步编码、部分通道保护和时变密钥的宽泛机制。它不研究 $R_bD-DR_a$ 的两拍奇异值类上界、四旋转唯一极小极大或白化信息桥接。详见 [Huang 比较报告](HUANG2026_COMPARISON_REPORT.md) |

### 全文定位记录

- Zhou，PDF p. 5 式 (21)–(25) 定义发送估计 $\Gamma_{j,k}=M_k^{-1}\hat x_{j,k}$ 和 $M_k=\lambda I+\beta_k\beta_k^T$；p. 6 Theorem 2 给出 KL divergence 发散结果；p. 7 区分参数未泄露与泄露场景。
- Ding，PDF pp. 6–7 式 (30)–(33) 定义准备阶段递推编码、解码和周期复用；p. 8 Theorem 2 要求 $\Gamma$ 不稳定，并推出检测准则随时间发散。
- Wang，PDF pp. 2–3 式 (5)–(16) 定义 Markov 状态控制的创新符号反转、合法端同步解码和窃听端误差协方差；Theorems 1–2 约束编码创新发送概率。
- Ji，PDF pp. 3–4 式 (36)–(49) 构造有限窗输入输出子空间投影及潜变量传输；pp. 6–7 式 (52)–(61) 和 Theorem 3 给出批量距离检测与 gap-metric 阈值。
- Miao、Ferrari、Baldoni、Gallo 的详细定位和原始文献链接沿用此前核读记录。Miao 使用 arXiv:1605.08962v1 作者稿，排重结论限定于该版本。

九篇全文的 SHA-256、页数和提取文本位置分别记录在 [原四篇全文清单](watermark_novelty_20261210/fulltext_inventory.json)、[新增四篇全文清单](watermark_novelty_20261210/new_fulltext_inventory.json) 和 `review_audit_20261210/sources/Huang2026_arxiv.pdf`。用户 Zotero 下载件的逐页文本分别为 [Zhou](watermark_novelty_20261210/sources/Zhou2023_pages.txt)、[Ding](watermark_novelty_20261210/sources/Ding2024_pages.txt)、[Wang](watermark_novelty_20261210/sources/Wang2025_pages.txt) 和 [Ji](watermark_novelty_20261210/sources/Ji2026_pages.txt)。此前公开入口的访问限制不再构成全文缺失。历史访问收据仍保留在 [source_access.json](watermark_novelty_20261210/source_access.json) 和 [final_public_access.json](watermark_novelty_20261210/final_public_access.json)。

## 六项排重结论

| 审查问题 | 当前证据支持的判断 |
|---|---|
| 四态轴向矩阵或等价集合 | 二维 signed-permutation 全群已包含这些矩阵，矩阵形式有直接先例 |
| 禁重复正交切换 | 不重复编码、切换滤波和 Markov 随机编码均已有邻近先例；八篇全文未发现本文的有限四态 Markov 非自环支撑与指定熵约束、最坏两拍裕度结合的同题结果 |
| 非交换动力学残差映射 | 既有工作分析编码后攻击或动态滤波影响。当前核读文献未发现对 $R_bD-DR_a$ 的本文类上统一奇异值结论 |
| 最小奇异值统一两拍裕度 | 八篇全文未发现同类下界。本文须写全“每条正概率边、每个 $D\in\mathcal D_\alpha$、每个攻击方向”的适用量词 |
| 同一极小极大及唯一性 | 八篇全文未发现相同结论。本文限定 $SO(2)$ 中四个不同旋转、全部十二条非自环有向边、$\operatorname{sym}D\succeq\alpha I$ 且各向异性无上界，不能扩写为所有状态数或有界工程动力学类上的全局最优 |
| 随机性约束下状态数与检测信息优化 | Markov 编码和随机化优化已有先例。$h\leq\log_2(M-1)$ 是支持数熵界的直接应用。三组信息模型的优化都选择可行上端点，配权宜表述为保持裕度的性能增强 |

直接文献：[Miao](https://doi.org/10.1109/TCNS.2016.2573039)、[Ferrari](https://doi.org/10.1109/TAC.2020.3013850)、[Baldoni](https://doi.org/10.1109/ACCESS.2021.3065228)、[Zhou](https://doi.org/10.1109/TAC.2022.3171422)、[Ding](https://doi.org/10.1002/rnc.7688)、[Gallo](https://doi.org/10.1016/j.automatica.2025.112301)、[Wang](https://doi.org/10.1109/LCSYS.2025.3597918)、[Ji](https://doi.org/10.1016/j.automatica.2026.113094)。

定向检索覆盖 orthogonal watermarking、rotation matrix coding、signed permutation encoding、non-repeating multiplicative watermarking、Markov switching watermarking 和 worst-case detectability margin，并结合 distributed state estimation、CPS 及两条 Baldoni 引用链进行筛选。查询结果和访问记录保存在 `watermark_novelty_20261210/`。Battisti et al. 2018 的全文进一步确认 signed-permutation 群已有逐拍测量编码先例；Battisti 2017 的机构仓储全文仍未取得。该缺口不改变矩阵家族已有先例的结论，但限制了对该引用链的逐定理核读范围。

## 修订稿可保留的创新表述

> We study the minimum singular value of the ordered-pair residual map over an output-dynamics class. Under a prescribed conditional randomness requirement, four states are the minimum for no-repeat Markov switching. Within four proper planar rotations supporting all twelve non-self transitions, the axial set has a unique class-wide minimax property. A two-block extraction connects this margin to matched whitened information and statistical detection bounds. Markov weighting preserves the margin and improves early detection in the evaluated systems.

“首次四态正交水印”“首次随机切换”“首次非重复水印”“一般最优水印”等宽泛优先权表述超过证据。八篇全文没有显示实质相同的完整定理，但新的相关先例仍可能改变判断，投稿前应继续更新引用链检索。几何平均性能也必须按实际验证范围表述，不能从类上最坏保证推出平均检测率处处更高。
