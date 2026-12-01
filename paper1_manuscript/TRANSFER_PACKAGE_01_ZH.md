# 第 1 批回传资料包

此包供主笔撰写 Introduction、Problem and Detectability、Scanner Interface。公式和定理按冻结来源摘录，定理身份和边界注明。通用量测噪声协方差使用 \(R_j^{\mathrm{noise}}\)，四态旋转使用 \(R_a\)，避免同一符号混用。

## 1 仓库与 LaTeX 工程

- 完整 Git 树在本任务开始前已有 7 个属于其他工作的 .tex 文件，具体路径和稿件性质见本文件第 4.2 节后说明。新工程没有覆盖这些文件。完整 Git 树没有已跟踪 .bib 或 IEEEtran.cls。MiKTeX 25.12 的 IEEEtran.cls 由 kpsewhich 定位到 D:/Applications/MiKTeX/tex/latex/ieeetran/IEEEtran.cls。稀疏工作树初始未显示这些旧 TeX 路径。
- paper1_manuscript/main.tex 为 IEEEtran journal 双栏空骨架，作者为普通 Author Name(s) 占位。pdflatex -interaction=nonstopmode -halt-on-error -file-line-error main.tex 成功输出 1 页。所需数学、表格、图片、引用和超链接宏包均加载。subcaption 有 IEEEtran 类识别 warning。
- latexmk 包装器因缺 Perl 不可用。Makefile 调用 build.ps1 直接运行 pdflatex，并在引用存在时运行 bibtex。
- 结果脚本 scripts/generate_results.py 只读 confirm_split42、split42 锁及 split42 运行/汇总回执。锁根必须为 [20261130, 883701, 42]，并校验锁 SHA、回执 SHA、六个源 CSV 的汇总 SHA。输入逐路径表 76,032 行。代码没有读取 namespace41。
- 已生成 LaTeX 主表、健康 FWER 表、分方向累计表、估计尾部表、方向 CSV、PDF/PNG 图与 GENERATION_MANIFEST.json。复算命令为 uv run --python 3.15 --with matplotlib==3.10.8 python -B scripts/generate_results.py。

## 2 一般模型、攻击族与有效输入

### 2.1 系统与链路

对固定有向链路 e=(j to i)，冻结一般模型为
\[
x_{t+1}=Ax_t+w_t,\quad
y_{j,t}=H_jx_t+\epsilon_{j,t},\quad
A\in\mathbb R^{n\times n},\quad H_j\in\mathbb R^{m_j\times n}.
\]
n,m_j 为正整数。H_j 可矩形且允许局部不可观测，A,H_j 可奇异。过程噪声 w_t 和量测噪声 epsilon_{j,t} 为零均值、跨拍独立高斯，二者相互独立，协方差 Q⪰0、R_j^noise⪰0 固定。初态独立于后续噪声。不同发送端可共享状态噪声而相关。每条边用本边正确跨拍协方差。

合法编码矩阵 M_{j,t}∈O(m_j)，发送包 q_{j,t}=M_{j,t}^{-1}y_{j,t}。编码域边注入 a_{e,t} 经解码后
\[
\widetilde y_{e,t}=M_{j,t}(q_{j,t}+a_{e,t})
=y_{j,t}+M_{j,t}a_{e,t}.
\]
同一发送端同拍向其全部出边复用密钥态，篡改可逐边不同。在线检测信息限于有序解码包、合法密钥、公开模型、冻结阈值和因果报警历史。

### 2.2 模型一致型有限持续输入

固定起点 t_a、持续长度 d_a、攻击支持 S、参数 theta∈R^q、逐边线性映射 B_e∈R^{n×q}：
\[
a_{e,t}(\theta)=
\mathbf1_{\{e\in S,\ t_a\le t<t_a+d_a\}}
H_jA^{t-t_a}B_e\theta.
\]
B_e 可表达边独立参数或共享虚拟状态。主概率条件是输入预选，且与合法密钥和名义物理噪声独立。

对窗口 I=(s,...,s+L−1)，T_{e,I} 的第 r 个块定义为
\[
[T_{e,I}]_r=
\begin{cases}
H_jA^{s+r-t_a}B_e,&e\in S,\ 0\le s+r-t_a<d_a,\\
0_{m_j\times q},&\text{otherwise}.
\end{cases}
\]
只允许非负幂。令 M_omega=diag(M_{j,s},...,M_{j,s+L−1})，则
\[
a_{e,I}=T_{e,I}\theta,\quad
F_{\omega,e,I}=M_\omega T_{e,I},\quad
\delta Y_{e,I}=F_{\omega,e,I}\theta.
\]
窗口参数等价关系是 theta~_I theta' 当且仅当 T_{e,I}(theta−theta')=0。有效空间为 R^q/ker(T_{e,I})，等价于报文空间 im(T_{e,I})。正交编码下实际窗口报文能量为
\[
E_I(\theta)=\|T_{e,I}\theta\|^2=\|F_{\omega,e,I}\theta\|^2.
\]
全方向裕量以该能量作分母，不用参数范数。

### 2.3 奇偶空间与噪声协方差

令
\[
p=Lm_j,\quad
O_L=\operatorname{col}(H_j,H_jA,\ldots,H_jA^{L-1}),\quad
r_L=\operatorname{rank}O_L,\quad p_\perp=p-r_L.
\]
取完整左零空间行正交基 Z_L∈R^{p_perp×p}，满足 Z_LO_L=0、Z_LZ_L^T=I。健康堆叠 Y_I=O_Lx_s+eta_I。窗口协方差块为
\[
[\Sigma_L]_{rs}=
\sum_{\ell=0}^{\min(r,s)-1}
H_jA^{r-1-\ell}Q(A^{s-1-\ell})^TH_j^T
+\mathbf1_{\{r=s\}}R_j^{noise},
\quad r,s=0,\ldots,L-1.
\]
空和为零，故 [Sigma_L]_{00}=R_j^noise。过程项和量测项之间的加号已经审阅更正。令 Theta_L=Z_L Sigma_L Z_L^T。若 p_perp>0 且 Theta_L≻0，
\[
W_L=\Theta_L^{-1/2}Z_L,\quad
W_L\Sigma_LW_L^T=I_{p_\perp},\quad
\ker W_L=\operatorname{im}O_L.
\]
R_j^noise≻0 是非退化的充分条件。若实际接收器删减了非冗余奇偶方向，必须以 W_act 的实际秩和核重算。

## 3 有限窗可检测性定理

### 3.1 正裕量充要条件

固定窗口、链路、输入族、协方差、密钥日程。令 F=F_omega、k=rank(F)>0，U 为 im(F) 的标准正交基。完整左零空间白化满足 ker(W)=im(O_L)。实际报文能量归一的裕量定义为
\[
g(\omega)=\inf_{F\theta\ne0}
\frac{\|WF\theta\|^2}{\|F\theta\|^2}
=\lambda_{\min}(U^TW^TWU)\ge0.
\]

**定理 B1。** 在这些假设下，以下条件等价：
1. g(omega)>0；
2. im(F)∩im(O_L)={0}；
3. rank[O_L F]=rank(O_L)+rank(F)；
4. ker(WF)=ker(F)。

必要维数条件是
\[
\operatorname{rank}F\le p-\operatorname{rank}O_L
=Lm_j-\operatorname{rank}O_L.
\]
这不充分。rank(F)=0 记为无有效输入，不称为正裕量。若 p−rank(O_L)=0 且 rank(F)>0，则 g=0。

对有限允许序列集合 Omega，
\[
\min_{\omega\in\Omega}g(\omega)>0
\Longleftrightarrow
\forall\omega\in\Omega,\quad
\operatorname{im}F_\omega\cap\operatorname{im}O_L=\{0\}.
\]
非空序列集合缩小只保证最坏值不下降，严格改善须另外证明。

### 3.2 启动、内部和停止窗

- 启动窗：前 h 份报文健康，1≤h<L，F 前 hm_j 行为零。若 rank(O_h)=rank(O_L)，则 ker(O_h)=ker(O_L)，每个非零有效位移不属于健康轨迹空间；rank(F)>0 时 g>0。此证明允许局部不可观测隐藏状态。
- 完整活动内部窗：窗口全部报文受扰。通用判据仍是按实际 F 使用 B1。输出闭合和专门水印构造另有条件，不能把启动判据代替内部窗计算。
- 攻击起点已离窗后的持续窗：D 定理针对模型一致型不间断输入及同一登记输入族。令当前窗口首份编码域输入为自由参数 (v_k)，偏移零的持续模板定义为
\[
F_{k,\omega}=\operatorname{col}(R_kH_jv_k,\ R_{k+1}H_jAv_k,\ldots,
R_{k+L-1}H_jA^{L-1}v_k).
\]
输出闭合时可写为
\[
\operatorname{col}(R_kv_k,\ldots,R_{k+L-1}D_j^{L-1}v_k).
\]
接收扫描须实际包含窗口偏移 0 模板，并按当前窗口真实输入像构造该设计矩阵。若输入可达像随时间变化或幅值受限，不假定上一窗口参数可逆映射到当前参数。
- 停止过渡窗：尾部 h 份报文健康，定义 O_tail=col(H_j A^{L−h},...,H_j A^{L−1})。若 rank(O_tail)=rank(O_L) 且 F 尾块为零，则 g>0。一般奇异 A 下该秩可下降，停止窗不自动继承启动窗结果。

### 3.3 任意状态维数下二维闭合输出

H∈R^{2×n} 满行秩时，存在 D 使 HA=DH 当且仅当 ker(H) 对 A 不变。此时 D 唯一且
\[
D=HAH^\dagger,\quad H^\dagger=H^T(HH^T)^{-1}.
\]
状态维数 n≥2 任意，A 可奇异。满行秩本身不足以保证闭合，须检查 HA−(HAH^\dagger)H=0。

二维两拍白化结果另假设连续两拍输入满足 a_{t+1}=Da_t，det(D)>0、tr(D)>0、V_2=HQH^T+R^noise+DR^noiseD^T≻0。定义 N_ab=R_bD−DR_a。全部 a≠b 的 12 种 N_ab 可逆，
\[
\gamma=\min_{a\ne b}\lambda_{\min}
\left(N_{ab}^TV_2^{-1}N_{ab},I+D^TD\right)>0
\]
且
\[
(N_{ab}v)^TV_2^{-1}(N_{ab}v)
\ge\gamma(\|v\|^2+\|Dv\|^2)>0
\]
对非零两拍输入成立。此 gamma 是全输出空间最坏值；受限边输入子空间的精确值需另算。det/tr 正条件是充分而未声称必要。

## 4 第 3 节符号对接

| 符号 | 一般模型对应 | 条件 |
|---|---|---|
| m=2d | m_j=m | C2 显式构造要求偶数报文维数 |
| H | H_j∈R^{m×n} | 满行秩且闭合 |
| A | 状态矩阵 | 可奇异 |
| D | D_j | HA=DH，D=HAH^\dagger |
| J | 结构矩阵 | J^T=−J，J^TJ=I_m，J²=−I_m |
| R | 𝓡={I,J,−I,−J} | 正交编码字母表 |
| R_a | 𝓡 中旋转态 | 不是噪声协方差 |
| R_j^noise | 一般稿的 R_j | 量测噪声协方差 |
| 𝓓_alpha | 闭合输出系统类 | {D:sym(D)⪰alpha I}, alpha>0 |
| N_ab(D) | 两拍输入映射 | R_bD−DR_a |
| pi | 平稳四态策略 | 单拍边缘均匀、熵率正 |

第 3 节 \(m,H,A,D,J,\mathcal R,\mathcal D_\alpha\) 与一般模型兼容。主稿宜把测量噪声明确记为 \(R_j^{noise}\)，旋转态记为 \(R_a\) 或 \(R_a^{wm}\)。

## 5 第 4 节接收器概率接口

### 5.1 去旋转与时序

\[
q_{j,t}=M_{j,t}^{-1}y_{j,t},\quad
\widetilde y_{e,t}=M_{j,t}(q_{j,t}+a_{e,t})
=y_{j,t}+M_{j,t}a_{e,t}.
\]
当前拍先收到报文，再更新窗口、计算白化候选分数最大值、比较冻结阈值，再把本拍报警交给门控和估计更新。在线评分只读当前与过去报文和合法密钥。真实起点、活动掩码、停止时刻和攻击支持仅供离线评估。

### 5.2 W5 冻结扫描器

每边最近至多 8 份解码报文。普通八报文窗有效维数 14，满足
\[
W_{j,k}\mathcal O_j=0,\quad
W_{j,k}\Sigma_{j,k}W_{j,k}^T=I_{14},\quad
u_{ij,k}=W_{j,k}Y_{ij,k}.
\]
扫描起点偏移 0 至 7。候选起点 r 的模板起点前为零、起点后各块为 M_{j,t}D_j^{t−r}。以实际列空间正交基 U_{j,r,k} 计分：
\[
S_{ij,k}=\max_r\|U_{j,r,k}^Tu_{ij,k}\|^2.
\]
实际数值秩由冻结内核准则决定。W5 起点 50/65 越过启动期，前三份报文健康前史 7/6/5，真实模板偏移 7/6/5。第三拍登记真实模板秩为 2。

### 5.3 一般概率定理 D

固定完整有效窗口 I_k、协方差 Sigma_k 和实际白化 W_k。条件于预选有限持续输入 theta 和合法密钥窗口 omega_k，物理噪声保持冻结名义模型且与输入、密钥独立：
\[
Z_k=W_kY_k=\mu_{k,\omega_k}+\xi_k,\quad
\mu_{k,\omega_k}=W_kF_{k,\omega_k}\theta,\quad
\xi_k\sim N(0,I).
\]
阈值 tau_k 已冻结，概率条件于该阈值实现。该结论不要求窗口或链路之间独立。

对实际扫描器中候选 c，令
\[
X_{c,k,\omega_k}=W_kF_{c,k,\omega_k},\quad
P_{c,k,\omega_k}=X_{c,k,\omega_k}X_{c,k,\omega_k}^{\dagger},
\]
\[
r_{c,k,\omega_k}=\operatorname{rank}X_{c,k,\omega_k},\quad
\lambda_{c,k,\omega_k}=\|P_{c,k,\omega_k}\mu_{k,\omega_k}\|^2.
\]
固定输入和密钥时
\[
\|P_{c,k,\omega_k}Z_k\|^2
\sim\chi'^2_{r_{c,k,\omega_k}}(\lambda_{c,k,\omega_k}).
\]
扫描分数是实际候选投影分数的最大值，故
\[
\Pr(S_k>\tau_k\mid\omega_k,\theta)\ge
\max_{c\in\mathcal C_k(\omega_k)}
\operatorname{sf}_{\chi'^2_{r_{c,k,\omega_k}}(\lambda_{c,k,\omega_k})}(\tau_k).
\]
若真实均值在某扫描模板的列空间，则其 lambda 为完整白化均值范数平方。自由度使用实际模板秩。

多拍同阈值早检使用事件包含：
\[
\Pr\{\max_{1\le i\le s}S_{k_i}>\tau\mid\omega,\theta\}
\ge
\max_{1\le i\le s}\max_{c\in\mathcal C_{k_i}(\omega)}
\operatorname{sf}_{\chi'^2_{r_{c,i}}(\lambda_{c,i})}(\tau).
\]
不假设逐拍统计量独立，不累计相加各拍概率。定理覆盖真实起点仍在窗内的启动早检，也覆盖起点已离开窗后的持续攻击窗口，但持续窗模板必须对应当前实际输入像和扫描候选。定理不条件于此前未报警。物理协方差/白化失配需要另推。窗口无有效输入、秩零模板不产生正信号保证。边间共享状态噪声不影响逐边期望的线性平均；联合边集合检出需额外处理误报和相关性。

## 6 文献定位与已引参考资料

| 工作 | 已核机制与差异 |
|---|---|
| Zhou et al. 2023, “Watermarking-Based Protection Strategy Against Stealthy Integrity Attack on Distributed State Estimation,” IEEE TAC 68(1), 628–635. DOI 10.1109/TAC.2022.3171422 | 分布式共识估计值通信，随机乘性 M_k=lambda I+beta_k beta_k^T；分析攻击下残差/KL 和攻击者知识。已覆盖随机乘性编码。与原始量测链路、固定四态相邻转移极大极小不同。复用前序 INTRO06 指定页核读。 |
| Baldoni et al. 2021, “On the Use of Fibonacci Sequences for Detecting Injection Attacks in Cyber Physical Systems,” IEEE Access 9, 41787–41798. DOI 10.1109/ACCESS.2021.3065228 | 可行签名置换码本和 p-Fibonacci 索引，残差能量卡方检测。目标是特定攻击者知识下报警延迟，不是对全 D 系统类的未白化两拍最小奇异值优化。Pendubot 二维实例不等于本文系统类定理。 |
| Gallo et al. 2025, “Switching multiplicative watermark design against covert attacks,” Automatica 177, 112301. DOI 10.1016/j.automatica.2025.112301 | 动态乘性滤波器对及逆滤波，优化有界 covert 攻击下闭环 AEC-OOG/l2 损害，与本文两拍信号裕量目标不同。 |
| Ji et al. 2026, “A time-varying orthogonal projection system-based approach for attack detection in uncertain CPSs,” Automatica 190, 113094. DOI 10.1016/j.automatica.2026.113094 | 摘要涉及时变正交投影、有限区间重构残差、gap-metric 阈值和周期/按需/移动窗。全文和定理页未得，不判断排重。 |
| Ferrari and Teixeira 2021, “A Switching Multiplicative Watermarking Scheme for Detection of Stealthy Cyber-Attacks,” IEEE TAC 66(6), 2558–2573. DOI 10.1109/TAC.2020.3013850 | 切换乘性水印、同步和检测充分条件。引用为经典切换水印背景。 |
| Satchidanandan and Kumar 2017, “Dynamic Watermarking: Active Defense of Networked Cyber-Physical Systems,” Proceedings of the IEEE, 105(2), 219–240. DOI 10.1109/JPROC.2016.2575064 | 经典加性/控制输入动态水印，扰动控制输入，不是报文端四态正交编码。本轮未逐式核读全文。 |
| Mo and Sinopoli 2009, “Secure Control Against Replay Attacks,” 2009 47th Annual Allerton Conference on Communication, Control, and Computing, pp. 911–918. DOI 10.1109/ALLERTON.2009.5394956 | 早期 replay attack watermark 参考。 |
| Weerakkody, Mo, and Sinopoli 2014, “Detecting Integrity Attacks on Control Systems Using Robust Physical Watermarking,” 53rd IEEE Conference on Decision and Control, pp. 3757–3764. DOI 10.1109/CDC.2014.7039974 | Robust physical watermarking 参考，作为控制输入激励与报文编码的机制区分背景。 |
| Ding et al. 2024, “A Periodic Dynamic Encoding Mechanism for Stealthy Attack Detection in Distributed State Estimation,” International Journal of Robust and Nonlinear Control, article rnc.7688. DOI 10.1002/rnc.7688 | 周期历史编码，和当前相邻自环转移极大极小分类不同。 |
| Khazraei and Pajic 2022, “Attack-resilient state estimation with intermittent data authentication,” Automatica 138, article 110035. DOI 10.1016/j.automatica.2021.110035 | 间歇认证，噪声和攻击假设不可与本高斯早检界混同。 |
| Wei et al. 2025, “Integrity attacks on state estimation with varying data access: From visibility to full restriction,” Automatica 174, article 112162. DOI 10.1016/j.automatica.2025.112162 | 攻击信息访问权限背景。 |
| Wang et al. 2025, “Information-based stealthy attacks against distributed state estimation over sensor networks,” Neurocomputing 618, article 129087. DOI 10.1016/j.neucom.2024.129087 | 信息型隐蔽攻击背景。 |
| Zhou et al. 2026, “Stealthy integrity attacks and optimal selective protection for distributed state estimation,” Science China Information Sciences 69(4), article 142108. DOI 10.1007/s11432-025-4567-3 | 选择性保护背景，注意受保护量测不可注入假设。 |
| Dworkin 2005, Recommendation for Block Cipher Modes of Operation: The CMAC Mode for Authentication, NIST SP 800-38B. DOI 10.6028/NIST.SP.800-38B | CMAC、标签预算与抗重放标准背景。 |
| Kent 2005, IP Encapsulating Security Payload (ESP), RFC 4303. DOI 10.17487/RFC4303 | 序号、抗重放与完整性失败拒收背景。 |

### 4.2 完整参考文献元数据

1. Zhou, Jiayu; Yang, Wen; Ding, Wenjie; Zheng, Wei Xing; Xu, Yong. “Watermarking-Based Protection Strategy Against Stealthy Integrity Attack on Distributed State Estimation.” *IEEE Transactions on Automatic Control*, vol. 68, no. 1, pp. 628–635, 2023. DOI 10.1109/TAC.2022.3171422。
2. Baldoni, Sara; Battisti, Federica; Carli, Marco; Pascucci, Federica. “On the Use of Fibonacci Sequences for Detecting Injection Attacks in Cyber Physical Systems.” *IEEE Access*, vol. 9, pp. 41787–41798, 2021. DOI 10.1109/ACCESS.2021.3065228。
3. Gallo, Alexander J.; Anand, Sribalaji C.; Teixeira, Andre M. H.; Ferrari, Riccardo M. G. “Switching Multiplicative Watermark Design Against Covert Attacks.” *Automatica*, vol. 177, article 112301, 2025. DOI 10.1016/j.automatica.2025.112301。
4. Ji, Hanqi; Li, Linlin; Li, Zhuyuan; Ding, Steven X.; Yang, Ying. “A Time-Varying Orthogonal Projection System-Based Approach for Attack Detection in Uncertain CPSs.” *Automatica*, vol. 190, article 113094, 2026. DOI 10.1016/j.automatica.2026.113094。只有摘要/引言公开预览，全文待得。
5. Ferrari, Riccardo M. G.; Teixeira, Andre M. H. “A Switching Multiplicative Watermarking Scheme for Detection of Stealthy Cyber-Attacks.” *IEEE Transactions on Automatic Control*, vol. 66, no. 6, pp. 2558–2573, 2021. DOI 10.1109/TAC.2020.3013850。
6. Satchidanandan, Bharadwaj; Kumar, P. R. “Dynamic Watermarking: Active Defense of Networked Cyber-Physical Systems.” *Proceedings of the IEEE*, vol. 105, no. 2, pp. 219–240, 2017. DOI 10.1109/JPROC.2016.2575064。
7. Mo, Yilin; Sinopoli, Bruno. “Secure Control Against Replay Attacks.” *2009 47th Annual Allerton Conference on Communication, Control, and Computing*, pp. 911–918. DOI 10.1109/ALLERTON.2009.5394956。
8. Weerakkody, Sean; Mo, Yilin; Sinopoli, Bruno. “Detecting Integrity Attacks on Control Systems Using Robust Physical Watermarking.” *53rd IEEE Conference on Decision and Control*, pp. 3757–3764, 2014. DOI 10.1109/CDC.2014.7039974。
9. Ding, Kun; Yang, Wen; Liu, Yun; Luo, Yue; Chen, Jialing. “A Periodic Dynamic Encoding Mechanism for Stealthy Attack Detection in Distributed State Estimation.” *International Journal of Robust and Nonlinear Control*, article rnc.7688, 2024. DOI 10.1002/rnc.7688。
10. Khazraei, Amir; Pajic, Miroslav. “Attack-Resilient State Estimation with Intermittent Data Authentication.” *Automatica*, vol. 138, article 110035, 2022. DOI 10.1016/j.automatica.2021.110035。
11. Wei, Jinyuan; Zhou, Jing; Chen, Tongwen. “Integrity Attacks on State Estimation with Varying Data Access: From Visibility to Full Restriction.” *Automatica*, vol. 174, article 112162, 2025. DOI 10.1016/j.automatica.2025.112162。
12. Wang, Yichao; Jin, Kaijing; Ye, Dan. “Information-Based Stealthy Attacks Against Distributed State Estimation over Sensor Networks.” *Neurocomputing*, vol. 618, article 129087, 2025. DOI 10.1016/j.neucom.2024.129087。
13. Zhou, Jiayu; Qiao, Cheng; Sun, Yanbin; Yang, Wen; Tian, Zhihong. “Stealthy Integrity Attacks and Optimal Selective Protection for Distributed State Estimation.” *Science China Information Sciences*, vol. 69, no. 4, article 142108, 2026. DOI 10.1007/s11432-025-4567-3。
14. Dworkin, Morris. *Recommendation for Block Cipher Modes of Operation: The CMAC Mode for Authentication*. NIST Special Publication 800-38B, 2005. DOI 10.6028/NIST.SP.800-38B。
15. Kent, Stephen. *IP Encapsulating Security Payload (ESP)*. RFC 4303, 2005. DOI 10.17487/RFC4303。

完整 Git 树有其他工作的 TeX 文件：JFI_paper_pre_submission_audit/manuscript/manuscript.tex 及其 sections/*.tex、references.tex，以及 common_g_reference_revision_20261115/theory_review.tex。前者标题为 “An Exact Pre-Alarm Safety-Accuracy Boundary for Constant-Radius State Saturation”，后者为 common-G 参考估计器的 review-only 理论摘录，均不是本第一篇水印稿。新工程单独位于 paper1_manuscript，没有覆盖它们。完整 Git 树没有已跟踪 .bib 或 IEEEtran.cls。当前可访问工作树未找到 01_HANDOVER_ZH.md 或 文献定位与排重.md。来源核读范围见 general_dimension_theory_20261129/SOURCES.json、half_amplitude_confirm_20261130/literature/LITERATURE_SOURCES.json、LITERATURE_DIFFERENCES_ZH.md、PRIOR_ZHOU_FULLTEXT_REVIEW.json。

## 7. IEEEtran 工程与结果生成入口

- 项目：D:\paperlast-d3-theory-sparse\paper1_manuscript。main.tex 为双栏 IEEEtran journal 骨架。章节文件有 00_abstract 至 07_conclusion，共八个空分节文件。作者占位为 Author Name(s)。
- 编译检查：pdflatex 成功生成 1 页骨架。IEEEtran.cls 由 MiKTeX 本机提供。latexmk wrapper 因缺 Perl 不可启动，Makefile 的 build.ps1 直接运行 pdflatex。
- 图表脚本：scripts/generate_results.py。唯一确认根为 split42，读取 76,032 行路径表，校验 lock、run receipt、summary receipt 和源 CSV SHA。失败 namespace41 不在输入清单中。
- 输出：主比较、健康误报、分方向累计检测、估计尾部 LaTeX 表；累计检测 CSV；PDF/PNG 方向图；GENERATION_MANIFEST.json。
- split42 来源身份：锁前代码 8b07906443178b54aea2def8b3b8ba5016a8da9d；锁 c30594c27f4b6065323fa52475631f51e9a72ce9；结果和独立路径重建 31bf5e317fd23bb1b7184cb409149dd32c36ee51。生成脚本仅读取并转换冻结结果，不生成新仿真样本。
