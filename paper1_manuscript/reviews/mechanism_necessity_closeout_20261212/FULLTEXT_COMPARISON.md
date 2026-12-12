# 四篇直接先例全文比较

核查日期为 2026-12-12。本次复用现有 Zhou 适配审计和稿件审查线索，并直接核对本地 Zotero 四篇全文。统一四篇全文核查报告在当前工作树中未定位到，以下页码由实际 PDF 重新核定。PDF 页码从文件第一页起计，Zhou 同时给出期刊印刷页码。来源以文末 SHA-256 定位。

## Zhou 等，TAC 2023

《Watermarking-Based Protection Strategy Against Stealthy Integrity Attack on Distributed State Estimation》，IEEE TAC 68(1)，628–635。讨论估计值共享下的完整性攻击，发送对象为邻居状态估计。[论文 DOI](https://doi.org/10.1109/TAC.2022.3171422)

**机制与权限。** PDF 第 3–4 页，印刷页 630–631，定理 1 将原检测盲区联系到 `H_i Ψ_ij,k=0` 的非平凡方向，攻击构造利用系统参数与拦截篡改通信能力。PDF 第 4 页，印刷页 631，式 (21)–(24) 采用 `Γ_j,k=M_k^{-1} x̂_j,k`，接收端乘以 `M_k`，攻击成为 `M_k α_ij,k` 并进入本地残差。这已经包含随机可逆乘性编码及暴露空间盲区的基本机制。[论文 DOI](https://doi.org/10.1109/TAC.2022.3171422)

**保证范围。** PDF 第 5 页，印刷页 632，式 (25) 为 `M_k=λI+β_kβ_kᵀ`，分量独立高斯，正文说明可逆性与共享伪随机种子同步。定理 2 位于第 5 页，研究指定 Algorithm 1 隐蔽攻击在水印方差趋大时的 KL 变化。第 6 页，印刷页 633，定理 3、式 (35) 讨论其设定下参数趋大时可行隐蔽攻击趋零。有限参数下的噪声检测功效仍须通过实际统计与实验评价。[论文 DOI](https://doi.org/10.1109/TAC.2022.3171422)

**本稿可主张的差别。** 限定为逐次能量保持、有限四态，以及指定设计类和动力学条件下的两拍耦合结果。随机乘性编码与空间盲区暴露属于已有机制。两拍几何性质的适用类须随结论一起保留。[机制决策](MECHANISM_DECISION.md)

**已有适配。** 当前归档已有 Zhou 编码适配，参数 `λ=2`、`β∼N(0,100I₂)`，采用各向同性 RMS 攻击尺度归一化，接入共同因果 GLRT 和量测共享 common-G 接口。该归档准确命名为 **Zhou 编码机制适配**，其原生估计值共享、KL 检测及攻击闭环保证仍应单独引用原文。该适配的 6,144 攻击路径属于既有统一基准，与本次双残差新确认样本分别记录。[适配协议](../../review_audit_20261210/zhou_multiplicative_adaptation/protocol_and_results.json) · [矩阵尺度审计](../../review_audit_20261210/zhou_multiplicative_adaptation/matrix_scale_audit.json)

## Niu 等，Automatica 2023

《Innovation-based stealthy attack against distributed state estimation over sensor networks》，Automatica 152，110962，PDF 共 9 页。[论文 DOI](https://doi.org/10.1016/j.automatica.2023.110962)

**估计器与观测条件。** PDF 第 2 页式 (3) 已采用可信本地原量测项和邻居原量测聚合项，同一 `G_i,k` 乘所有邻居创新之和。第 4 页定理 1、式 (9)–(13) 给出相应增益设计。第 4 页假设 2 仅要求区域对 `(A,Ĥ_i)` 可观，`Ĥ_i` 堆叠 `H_i` 与 `Σ_j H_j`，因此包含本地秩亏量测，区域可观性可由邻居补足。本稿 common-G 原量测共享及允许秩亏量测的模型基础，应明确引用该先例。[论文 DOI](https://doi.org/10.1016/j.automatica.2023.110962)

**在线攻击权限。** PDF 第 3 页 §2.2 首个无编号显示式为

\[
y^j_{a,k}=T^{ij}_k y^j_k+(I-T^{ij}_k)H_j\hat x^{i-}_{a,k}+b^{ij}_k.
\]

构造使用当前邻居量测和受攻接收器预测。式 (4) 是受攻估计器，式 (5)–(7) 区分受攻与正常预测下的创新。第 4 页假设 3 列出系统参数与正常协方差信息，正文备注讨论收敛后协方差的使用条件。当前稿件固定开环模型一致注入与此在线构造应分别说明其信息集。[论文 DOI](https://doi.org/10.1016/j.automatica.2023.110962)

**μ 两个分支。** PDF 第 3 页定义 1、式 (8) 设置受攻创新协方差为 `μ_i Θ_i,k`。紧接式 (8) 的段落说明，使用可变协方差尺度维持其检测隐蔽性时，攻击者需把检测器协方差参数改为 `μ_i Θ_i,k`；检测器参数不可篡改时取 **μ_i=1**。μ=1 分支仍使用上述在线量测与受攻预测信息。μ≠1 分支额外涉及检测器参数篡改。论文研究攻击及性能退化，本轮比较将其用于估计器来源和攻击权限定位。[论文 DOI](https://doi.org/10.1016/j.automatica.2023.110962)

## Zhang–Yang，Neurocomputing 2026

《Distributed collaborative detection for cyber-physical systems against false data injection attacks》，Neurocomputing 695，134053，PDF 共 12 页。[论文 DOI](https://doi.org/10.1016/j.neucom.2026.134053)

**通信与同源条件。** PDF 第 3 页式 (2) 使用估计值共享共识更新，§2.3 式 (3) 令受损源节点 `j` 向邻居提供 `x̂_j,k+a_k`；式 (4)–(8) 定义各本地量测对该源报告的残差与隐蔽条件。第 5 页 Algorithm 1–2、式 (41)–(45) 选择 `v_ij⊆N_j∩N_i^det` 的验证者，针对同一源节点报告交换二值告警并融合。各验证者的局部观测矩阵作用于共同的攻击偏移 `a_k`。[论文 DOI](https://doi.org/10.1016/j.neucom.2026.134053)

**保证及边界。** PDF 第 6 页定理 2、式 (46)–(48) 将所有共同非零攻击方向可见，等价于 `∩_{l∈v_ij} ker(H_l)={0}`。第 6–7 页定理 3、式 (52)–(54) 另外使用验证门限、持续攻击幅值下界以及给定攻击序列时不同验证时刻告警条件独立等条件，得到漏检概率的指数上界。该结论的共同攻击变量来自源报告的一致性。[论文 DOI](https://doi.org/10.1016/j.neucom.2026.134053)

**对本稿的作用。** 当前链路攻击允许不同边具有各自伪造值。若目标边收到 `a_ji`，其他验证者看到干净报告或另一 `a_jl`，它们的告警对应各自接收记录。迁移共同方向覆盖结论前，需要补充同源内容一致性核验及相应通信假设。现有单源验证保证的适用域止于这些前提。[论文 DOI](https://doi.org/10.1016/j.neucom.2026.134053)

## Zhang–Yang，JFI 2026

《Distributed secure state estimation for cyber-physical systems: A residual-exchanging approach under FDI attacks》，Journal of the Franklin Institute 363，108914，PDF 共 13 页。[论文 DOI](https://doi.org/10.1016/j.jfranklin.2026.108914)

**通信对象与更新。** PDF 第 3 页式 (2) 定义本地残差，式 (3) 用正则化映射支持矩形或秩亏量测，式 (4) 构造残差交换估计器。式 (5)–(6) 引入残差链路攻击和窗口统计，第 4 页式 (7) 按报警门控残差融合。第 6–7 页定理 2 的均方有界结论依赖其闭环 Lyapunov、增益等条件。该方法的通信载荷与估计递推均有相应专属定义。[论文 DOI](https://doi.org/10.1016/j.jfranklin.2026.108914)

**攻击权限与加性水印。** PDF 第 7 页 §4.1、定理 3、式 (35) 对缺乏实时残差访问、独立于残差的注入，给出期望统计量增加。第 8 页 §4.2 式 (36)–(39) 在发送残差上加入私有高斯水印，接收端减去水印。定理 4、式 (40) 指定攻击为 `β_ij,k=−2 z̄_j,k`，攻击者能看到带水印残差且无法分离私有水印，得到期望统计量增加 `4L Tr(Ω_j^{-1}Σ_ξ,j)>0`。此处保证针对指定反射攻击的期望检测证据。[论文 DOI](https://doi.org/10.1016/j.jfranklin.2026.108914)

**对当前固定开环注入的核查。** 直接在量测上加掩码并扣除，有

\[
(y_k+\xi_k+\alpha_k)-\xi_k=y_k+\alpha_k.
\]

固定 `α_k` 的解码攻击项保持为 `α_k`。JFI 指定反射攻击的变化来自攻击本身依赖被观察的带水印载荷。迁移该机制需要同时核查攻击信息依赖、残差通信对象和状态递推。本稿原攻击、原 common-G 的核查据此收口。[论文 DOI](https://doi.org/10.1016/j.jfranklin.2026.108914) · [机制决策](MECHANISM_DECISION.md)

## 全文来源与复核定位

下表为本地 Zotero 原 PDF 的字节哈希。Zotero 存储根目录为 `C:\Users\zhongxin\Zotero\storage`，其中 Niu 全文文件名为 `main.pdf`。全文临时文本位于 `D:\temp\p1_closeout_fulltexts_20261212`，页码核查以对应 PDF 为准。

| 全文 | Zotero 子目录 | PDF 页数 | SHA-256 |
| --- | --- | ---: | --- |
| Zhou TAC | SW6N84GB | 8 | `19f2a3a4f6d6d07b9348262e7b003b8b89c699d14de5c6ea5cd1decef7ea8661` |
| Niu Automatica | WYGTA4KC | 9 | `7e5ec3b0d3706f5e16085db14255ae4cb61920924ad0446db84023cc93ad7f42` |
| Zhang–Yang Neurocomputing | T4NIN5BQ | 12 | `462c2df45401eb0f56141542a74e4c680c151ebc6a0f6d9fa72bb0ceb0dc05f9` |
| Zhang–Yang JFI | TY5TECE2 | 13 | `bbf5a768122407fffc7431a03a04e2cdc450047c783ff6336dc75f7a49f31ee1` |

维护时先核对版本哈希，再按上述页码、定理及公式定位。已有 Zhou 适配归档提供编码机制的公共平台证据，其历史阈值与样本使用各自协议。本轮双残差确认使用 `79e35a2` 下的独立协议及统计。[结果与证据](CLAIMS_AND_EVIDENCE.md)
