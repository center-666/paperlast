# 一般维数有限窗判据与二维闭合输出水印

第一批交付覆盖任务 A、B、C1。模型与量词固定于 MODEL_ZH.md。每条命题的证据身份按 CLAIMS.csv 记录。一般线性代数工具、历史原命题和本轮扩展分别注明，命题整理状态保留为研究数学稿。

第二批已按用户审阅更正模型协方差、补充C1b受限输入量词，并加强C1c。CLAIMS.csv与RESULTS_ZH.md保留569887d时的第一批身份和读数；当前审阅状态、加强证明和后续构造见 [第二批结果](batch2_20261129/RESULTS_ZH.md) 与 [独立审阅记录](batch2_20261129/PROOF_REVIEW_ZH.md)。

## A1　完整奇偶白化的零空间

**身份**　从已有原命题直接推出。原稿 S1 命题A已给出 \(\ker Z=\operatorname{im}O\)，本节明确非退化白化条件。

**假设**　固定链路与有效窗口，\(O\in\mathbb R^{p\times n}\) 秩为 \(r\)。\(Z\in\mathbb R^{(p-r)\times p}\) 的行构成完整左零空间基。令 \(\Theta=Z\Sigma Z^{\mathsf T}\)，并假设 \(p-r>0,\Theta\succ0\)。

**结论**

\[
W=\Theta^{-1/2}Z,\qquad
W\Sigma W^{\mathsf T}=I_{p-r},\qquad
\ker W=\ker Z=\operatorname{im}O.
\]

**证明**　\(ZO=0\)，且 \(\dim\ker Z=p-(p-r)=r=\dim\operatorname{im}O\)，故两空间相等。左乘可逆的 \(\Theta^{-1/2}\) 保持零空间，并给出单位协方差。所有步骤允许 \(r<n\)。

**适用范围**　任意 \(n,m_j,L\)，允许 \(H_j,A\) 奇异及局部不可观测。正定条件只要求噪声在完整奇偶空间上非退化。

**退化边界**　若 \(p-r=0\)，没有奇偶自由度。若 \(\Theta\) 奇异，将正特征值记为 \(\Lambda_+\)、特征向量为 \(V_+\)，实际截断白化为 \(W_+=\Lambda_+^{-1/2}V_+^{\mathsf T}Z\)。设保留秩为 \(d_+<p-r\)，则

\[
\dim\ker W_+=p-d_+>r,
\]

故完整零空间等式不再成立。被丢弃的零噪声方向若受扰均值非零，会产生确定性分布变化，单独保留这些检验坐标可以利用该信息。只保留正噪声支撑的接收器须对实际 \(W_+\) 重算判据。

对重叠奇偶实现 \(Z'=BZ\)，若 \(B\) 满列秩，则只剔除线性冗余后仍可得到相同的 Mahalanobis 二次型。设 \(C=B\Theta^{1/2}\)，\(C\) 满列秩使
\(C^{\mathsf T}(CC^{\mathsf T})^\dagger C=I\)。因此

\[
(Z')^{\mathsf T}(Z'\Sigma(Z')^{\mathsf T})^\dagger Z'
=Z^{\mathsf T}\Theta^{-1}Z=W^{\mathsf T}W .
\]

这说明完整重叠实现中的支撑压缩与丢掉非冗余奇偶方向有不同的数学条件。

## A2　有效输入与报文能量

**身份**　从已有原命题直接推出。有限事件映射和有效注入区分沿用 S1 命题B。

**假设**　固定窗口、支持和起止族，\(T\in\mathbb R^{p\times q}\)，\(\mathcal M_\omega\) 可逆，\(F_\omega=\mathcal M_\omega T\)。

**结论与证明**

\[
\ker F_\omega=\ker T,\qquad
\theta\sim\theta'\Longleftrightarrow T(\theta-\theta')=0.
\]

第一式直接由 \(\mathcal M_\omega\) 可逆得到。商空间消去产生相同实际报文的参数冗余。若编码正交，

\[
\|F_\omega\theta\|^2=\|T\theta\|^2.
\]

若存在 \(0\ne\theta\in\ker T\)，以完整参数范数 \(\|\theta\|\) 为分母的全方向严格正界必然失败，即使每个非零实际报文都能检测。所有全方向能量结论以 \(\|F_\omega\theta\|^2\) 为分母。

**适用范围**　一般矩形、秩亏 \(T\)，包含共享虚拟状态和经线性支持约束后的参数。\(T=0\) 的窗口没有有效输入，单列为“无有效输入”。

## B1　有限窗正裕量的等价条件

**身份**　新命题待独立审查。本轮将标准有限维子空间与 Rayleigh 商工具整理成具体防御判据，未将工具本身列为创新。

**假设**　满足 A1，固定 \(F=F_\omega\)，\(k=\operatorname{rank}F>0\)。\(U\in\mathbb R^{p\times k}\) 为 \(\operatorname{im}F\) 的标准正交基。

**结论**

\[
g(\omega)=\inf_{F\theta\ne0}
\frac{\|WF\theta\|^2}{\|F\theta\|^2}
=\lambda_{\min}(U^{\mathsf T}W^{\mathsf T}WU)\ge0 .
\]

下列四条等价。

1. \(g(\omega)>0\)。
2. \(\operatorname{im}F\cap\operatorname{im}O=\{0\}\)。
3. \(\operatorname{rank}[O\ F]=\operatorname{rank}O+\operatorname{rank}F\)。
4. \(\ker(WF)=\ker F\)。

**证明**　每个有效报文唯一写成 \(F\theta=Uz\)，其中 \(z\ne0\)，而 \(\|Uz\|=\|z\|\)。所有 \(z\in\mathbb R^k\) 都能由某个参数实现，因此所求为正半定矩阵 \(U^{\mathsf T}W^{\mathsf T}WU\) 的最小 Rayleigh 商。\(g>0\) 等价于 \(WU\) 单射，也等价于 \(\operatorname{im}F\cap\ker W=\{0\}\)。由 A1 得到第二条。秩拼接公式

\[
\operatorname{rank}[O\ F]=
\operatorname{rank}O+\operatorname{rank}F-
\dim(\operatorname{im}O\cap\operatorname{im}F)
\]

给出第二、三条等价。\(WF\theta=0\) 仅在 \(F\theta=0\) 时发生，恰好给出第四条。另一种正性表述是在 \(\operatorname{im}F\) 的单位球面上取连续函数 \(\|Wv\|^2\) 的最小值，紧致性确保全方向非零等价于严格正的统一常数。

必要维数条件为

\[
\operatorname{rank}F\le p-\operatorname{rank}O=Lm_j-\operatorname{rank}O_L .
\]

这是 \(WU\) 单射时列秩不能超过行数的直接结果。该条件仅是必要条件，相等时两个子空间仍可能相交。

**适用范围**　任意状态与报文维数、固定有限窗口、固定线性输入空间。正交性用于跨调度的报文能量同口径比较，固定 \(F\) 的等价性本身只使用 A1。

**实际支撑较小时**　对任意实际 \(W_{\rm act}\)，Rayleigh 商公式仍成立，但第二条须改为 \(\operatorname{im}F\cap\ker W_{\rm act}=\{0\}\)，必要条件改为 \(\operatorname{rank}F\le\operatorname{rank}W_{\rm act}\)。只有核等式仍成立时才可继续使用原 \(O_L\) 的秩拼接条件。

**空集处理**　\(\operatorname{rank}F=0\) 时该下确界的定义域为空，本报告标为“无有效输入”，不把它作为正裕量或检测成功。若 \(p-r=0\) 而 \(\operatorname{rank}F>0\)，\(g=0\)。

## B2　有限允许序列与最坏裕量

**身份**　从已有原命题直接推出，依据 B1 和有限集合最小值。

**假设**　窗口、输入族与协方差固定，\(T\ne0\)，\(\Omega\) 是非空有限调度集合，所有 \(\mathcal M_\omega\) 可逆。

**结论**

\[
g_*=\min_{\omega\in\Omega}g(\omega)>0
\quad\Longleftrightarrow\quad
\forall\omega\in\Omega,\
\operatorname{im}F_\omega\cap\operatorname{im}O=\{0\}.
\]

**证明**　若每个 \(g(\omega)>0\)，有限个正数的最小值为正。反之 \(g_*>0\) 推出每一项为正，再应用 B1。

若 \(\varnothing\ne\Omega_{\rm res}\subseteq\Omega_{\rm full}\)，则

\[
\min_{\Omega_{\rm res}}g\ge\min_{\Omega_{\rm full}}g .
\]

集合缩小只直接保证最坏裕量不下降，严格不等号需要排除所有达到原最小值的序列，或另给结构证明。无限字母表与连续参数集合需要额外紧致性和连续性条件，不能只逐点验证正性。

**适用范围**　为给定有限调度族提供窗口证书。窗口允许序列集合自身尚未说明在线规则是否可以无限续接，此问题在后续 C3 处理。

## B3　健康前缀的启动窗充分条件

**身份**　新命题待独立审查。S1 命题B包含有限边界与一类零前史例子，S4 第3节证明了可逆 \(H\) 的前三拍特例，本节解除局部可观测要求。

**假设**　满足 A1，当前连续有效窗口长 \(L\)，前 \(h\) 份报文健康，\(1\le h<L\)。\(F\) 的前 \(hm_j\) 行为零，且

\[
\operatorname{rank}O_h=\operatorname{rank}O_L .
\]

**结论**　每个非零有效报文位移满足 \(WF\theta\ne0\)。若 \(\operatorname{rank}F>0\)，则 \(g(\omega)>0\)。

**证明**　\(O_h\) 是 \(O_L\) 的前部行块，故
\(\ker O_L\subseteq\ker O_h\)。秩相等给出相同零空间维数，因而
\(\ker O_h=\ker O_L\)。若 \(F\theta=O_Lx\)，健康前缀要求 \(O_hx=0\)，遂得 \(O_Lx=0\)，所以交集只能包含零向量。应用 B1。

证明没有要求该 \(x\) 本身为零。局部不可见的状态仍可存在，但其整个窗口输出为零。

**适用范围**　任何逐拍可逆编码都保持零前缀，因此该充分条件适用于全部此类调度。它保证启动边界上的可识别性，禁重复带来的额外定量收益仍由不同允许集合的 \(g_*\) 比较给出。若相同输出空间已在前 \(h\) 拍确定，则增加状态维数或加入隐藏模态并不破坏此结论。

**条件失败的含义**　秩不相等时结论未被该判据保证，应直接检查 B1。它既不是不可检测的充分条件，也不是启动可检测的必要条件。

## B4　完整受扰窗与停止过渡窗

**身份**　从已有原命题直接推出，沿用 S1 有限嵌入与 B1。

**假设和结论**　各类窗口均先用真实起止规则构造 \(T_{e,I}\)，再使用 B1。完整受扰窗中，模型一致型输入往往与健康输出空间重合，水印如何改变该空间须另行计算。启动窗按 B3 检查健康前缀。

停止过渡窗含末尾 \(h\) 份健康报文时，令
\(O_{\rm tail}=\operatorname{col}(H_jA^{L-h},\ldots,H_jA^{L-1})\)。如果
\(\operatorname{rank}O_{\rm tail}=\operatorname{rank}O_L\)，且 \(F\) 在这些末尾块为零，则 \(g>0\) 对每个有效输入成立。

**证明**　尾部行的核包含 \(\ker O_L\)，秩相等使核相同。交集向量 \(F\theta=O_Lx\) 在尾部为零，故 \(O_{\rm tail}x=0\)，继而 \(O_Lx=0\)。这也是 B3 的同一核论证，应用于尾部选择。

一般奇异 \(A\) 下，前缀与后缀的秩可能不同。例如 \(A=0,H=1,L=2\)，则 \(O_L=(1,0)^{\mathsf T}\)。停止窗口内位移 \((c,0)^{\mathsf T}\) 可非零且被完整奇偶投影消去。停止过渡不自动继承启动前缀的结论。窗口内活动输入为零时继续标记为无有效输入。

## C1a　二维输出闭合与状态维数

**身份**　新命题待独立审查。输出闭合的线性代数性质与旧二维转移结果在本节连接，尚未进行第二批独立证明审查。

**假设**　\(H\in\mathbb R^{2\times n}\) 满行秩，\(A\in\mathbb R^{n\times n}\) 任意。

**结论**　存在 \(D\in\mathbb R^{2\times2}\) 使 \(HA=DH\)，当且仅当 \(\ker H\) 是 \(A\) 的不变子空间。存在时 \(D\) 唯一，且

\[
D=HAH^\dagger,\qquad
H^\dagger=H^{\mathsf T}(HH^{\mathsf T})^{-1}.
\]

**证明**

若 \(HA=DH\)，对 \(z\in\ker H\) 有 \(HAz=DHz=0\)，故 \(Az\in\ker H\)。

反之，满行秩使 \(HH^\dagger=I_2\)，且 \(I-H^\dagger H\) 的像包含于 \(\ker H\)。不变性给出
\(HA(I-H^\dagger H)=0\)，于是
\(HA=HAH^\dagger H=DH\)。若另有 \(D'H=HA\)，则右乘 \(H^\dagger\) 得 \(D'=D\)。

归纳得到 \(HA^r=D^rH\)，\(r\ge0\)。因此对活动输入 \(a_t=HA^{t-t_a}\xi\) 有
\(a_{t+1}=Da_t\)。对所有 \(L\ge1\)，\(\operatorname{rank}O_L=2\)，因为 \(O_L=\operatorname{col}(I,D,\ldots,D^{L-1})H\)，其首块为满行秩的 \(H\)。

**适用范围**　状态维数任意 \(n\ge2\)，局部可观测秩保持2，隐藏模态允许存在且 \(A\) 本身可以奇异。二维可逆 \(H\) 是 \(n=2\) 的特例。

**边界**　满行秩单独不保证输出闭合。一般矩形 \(H\) 得到 \(HAH^\dagger\) 后必须核对 \(HA-(HAH^\dagger)H=0\)。闭合失败时，B1 仍能用真实的 \(HA^r\) 窗口映射判定。

## C1b　任意状态维数下的禁重复二维报文推论

**身份**　从已有原命题直接推出。把 C1a 的闭合输出 \(D\) 代入 S2 的原二阶行列式证明。

**假设**　满足 C1a，输入在所取两拍均活动并服从 \(a_{t+1}=Da_t\)，且
\(\det D>0,\operatorname{tr}D>0\)。两拍残差协方差为

\[
V_2=HQH^{\mathsf T}+R+DRD^{\mathsf T}\succ0 .
\]

使用 \(R_0=I,R_1=J,R_2=-I,R_3=-J\)，其中
\(J=\left[\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right]\)。每个合法转移满足 \(a\ne b\)，均值映射为

\[
N_{ab}=R_bD-DR_a .
\]

**结论**　所有12种合法转移的 \(N_{ab}\) 可逆。定义

\[
\gamma=\min_{a\ne b}\lambda_{\min}
\left(N_{ab}^{\mathsf T}V_2^{-1}N_{ab},\,I+D^{\mathsf T}D\right)>0 .
\]

则对每个非零实际两拍输入

\[
(N_{ab}v)^{\mathsf T}V_2^{-1}(N_{ab}v)
\ge \gamma\left(\|v\|^2+\|Dv\|^2\right)>0 .
\]

**逐类证明**

1. 标量态 \(I,-I\) 之间有 \(N=\pm2D\)，所以 \(\det N=4\det D>0\)。
2. 一个态为 \(\pm I\)，另一个为 \(\pm J\)。从标量到四分之一圈时 \(N=(\pm J\mp I)D\)；反向时 \(N=D(\pm I\mp J)\)。四个符号组合都满足 \(\det(\pm I\pm J)=2\)，因此 \(\det N=2\det D>0\)。两方向合计8种转移。
3. \(J,-J\) 之间有 \(N=\pm(JD+DJ)\)。写 \(D=\left[\begin{smallmatrix}u&v\\w&z\end{smallmatrix}\right]\)，则

\[
JD+DJ=
\begin{bmatrix}v-w&-(u+z)\\u+z&v-w\end{bmatrix},
\quad
\det N=(\operatorname{tr}D)^2+(D_{12}-D_{21})^2>0 .
\]

这覆盖剩余2种转移。每个 \(N^{\mathsf T}V_2^{-1}N\) 正定，\(I+D^{\mathsf T}D\) 正定，有限个广义最小特征值的最小值为正，得到能量式。

**与 B1 的一致性**　两拍 \(O_2=\operatorname{col}(H,HA)=\operatorname{col}(I,D)H\)，左零空间由 \([-D\ I]\) 张成且维数为2。其非正交行基经 \(V_2^{-1/2}\) 白化，与 A1 的完整正交基给出相同信息二次型。对 \(Fv=\operatorname{col}(R_av,R_bDv)\)，报文能量正是 \(\|v\|^2+\|Dv\|^2\)，因此每个转移的 B1 裕量就是上述对应广义特征值。

这里的精确最坏值取 \(v\) 遍历整个二维输出空间。若实际边参数映射限制当前输入到非零子空间 \(\mathcal S_t=\operatorname{im}(HA^{t-t_a}B_e)\)，则该转移的精确裕量须在 \(\mathcal S_t\) 上求广义最小值；全输出空间的常数仍是下界。若 \(U_t\) 是 \(\mathcal S_t\) 的正交基，该受限值为
\(\lambda_{\min}(U_t^{\mathsf T}N_{ab}^{\mathsf T}V_2^{-1}N_{ab}U_t,\,
U_t^{\mathsf T}(I+D^{\mathsf T}D)U_t)\)。
长窗内 \(\mathcal S_t=D^{t-t_0}\mathcal S_{t_0}\) 可能变化。初始子空间的受限常数只有在子空间对 \(D\) 不变，或已对窗口内所有可达子空间取最小值时才能统一用于所有相邻对。C1c 采用全输出空间的 \(\gamma\)，故不要求额外不变性。

**严格比较的对象**　iid 四态支持含 \(I\to I\) 及 \(-I\to-I\)，对应 \(N=0\)，其两拍最坏裕量为0。禁重复集合的两拍最坏裕量为 \(\gamma>0\)，由结构得到严格改善。该结论仅比较同一模型一致型内部两拍窗的最坏信号。报警阈值、随机序列分布和下游门控另行决定实际性能。

**充分条件的边界**　\(\det D>0,\operatorname{tr}D>0\) 足以推出结论，但未声称必要。例 \(D=-I_2\) 的迹为负，全部合法转移仍可逆。四维平台的恒定输入活动相邻对使用 \(R_b-DR_a\)，须按实际输入族分析。标量编码、奇数维报文与非闭合输出继续使用 B1 的实际映射，本推论不作覆盖。

## C1c　完整受扰长窗中的报文能量界

**身份**　第一批的粗界从已有原命题直接推出。第二批按用户审阅提出的不重叠配对推论加强为与窗口长度无关的下界，并保留原证明。独立证明审查和协方差核验见 batch2_20261129。

**假设**　满足 C1b，窗口内 \(L\ge2\) 份报文全部受扰，输入为 \(\operatorname{col}(v,Dv,\ldots,D^{L-1}v)\)，窗口每对相邻态都不同。完整奇偶白化满足 A1。

**结论**　任意合法完整序列的所有非零有效输入均可识别，且

\[
g_L(\omega)\ge\frac{\gamma}{L-1}>0 .
\]

在本模型已采用的跨拍独立噪声与过程／量测独立假设下，进一步有

\[
g_L(\omega)\ge
\begin{cases}
\gamma,&L\text{ 为偶数},\\
\gamma/2,&L\text{ 为奇数且 }L\ge3 .
\end{cases}
\]

**证明**　记 \(a_r=D^rv\)。每个相邻对的均值 Mahalanobis 能量至少为
\(\gamma(\|a_r\|^2+\|a_{r+1}\|^2)\)。任一对差分残差是完整窗口奇偶残差的线性压缩，故其能量不超过完整白化能量 \(\lambda_L\)。因此

\[
\lambda_L\ge\gamma\max_{0\le r<L-1}
(\|a_r\|^2+\|a_{r+1}\|^2)
\ge\frac{\gamma}{L-1}\sum_{r=0}^{L-1}\|a_r\|^2 .
\]

最后一步使用相邻对能量总和为
\(\|a_0\|^2+2\sum_{r=1}^{L-2}\|a_r\|^2+\|a_{L-1}\|^2\)，至少等于窗口总能量。正交编码保持分母。共享噪声允许相邻对相关，此处只分别比较每对与完整窗的能量，未把相邻对统计量相加当成独立量。

对压缩能量单调性，若完整白化记录为 \(z\)、某对残差为 \(Cz\)，则
\(C^{\mathsf T}(CC^{\mathsf T})^{-1}C\) 是正交投影，谱不超过1。对均值代入即可。

**加强证明**　健康差分为
\(y_{t+1}-Dy_t=Hw_t+\epsilon_{t+1}-D\epsilon_t\)。
只取报文对 \((0,1),(2,3),\ldots\) 时，其所用的过程与量测噪声随机元两两不重合，联合差分协方差为以 \(V_2\) 为块的对角矩阵。闭合消去了状态项，因此状态跨拍相关不影响此结论。

把该组差分作为完整奇偶记录的联合线性压缩，其联合 Mahalanobis 能量等于各对能量之和，并且不超过完整记录的能量。偶数 \(L\) 的配对覆盖全部报文，故 \(\lambda_L\ge\gamma\sum_t\|D^tv\|^2\)。

奇数 \(L\) 分别使用上述偶起点配对，以及 \((1,2),(3,4),\ldots\) 的奇起点配对。每一组内部仍为块对角，两组之间允许相关且无需联合相加。若全窗输入能量为 \(E\)，两组覆盖能量分别为 \(E-\|D^{L-1}v\|^2\) 与 \(E-\|v\|^2\)，其中较大值至少为 \(E/2\)。完整能量分别不小于两组能量，故 \(\lambda_L\ge\gamma E/2\)。正交编码保持分母。

同一模型一致型完整窗中，iid 支持包含全 \(I\) 序列，此时 \(F_\omega\theta\in\operatorname{im}O_L\)，最坏裕量为0。加强界在整个 \(L\ge2\) 范围具有统一正下界 \(\gamma/2\)。若噪声有额外时间相关性，块对角条件须重新验证；只有使用单对压缩的原粗界不需要该不重叠独立性。

**启动与停止的适用性**　C1a 下任何 \(h\ge1\) 都有 \(\operatorname{rank}O_h=\operatorname{rank}O_L=2\)，故含健康前缀的有效启动窗可直接使用 B3。由 C1b 的 \(\det D>0\)，\(D\) 可逆，任意非空健康尾部也有秩2，停止过渡可用 B4。完整受扰长窗的定量常数不直接移用于这些边界窗口，边界能量仍由实际 \(F_{\omega,I}\) 计算。

## 第一批适用性结论

A1、A2、B1–B4 允许任意状态与报文维数，依赖固定的真实窗口、输入族、完整或实际残差支撑。C1a–C1c 把原状态维数2的限制解除为任意 \(n\ge2\)，保留二维满行秩闭合输出、指定动态输入和两拍噪声正定等条件。

后续 C2、C3、D、E 的结论按任务书批次另行验收。本批所有符号核验与确定性实例用来检查推导及实现，新命题的独立证明审查状态在 CLAIMS.csv 保留。

## 冻结依据

S1 为 3446174 的 revision_control_20261112/理论衔接与检测定义_待审补充.md。

S2 为 4653505 的二维两拍 MECHANISM_AND_THEORY_ZH.md。

S3 为 b5d2bb9 的 transfer_validation/THEORY.md。

S4 为 3446174 的 first3_receiver_theory_20261129/THEORY_ZH.md。

S5 为 599a250 的四维 RESULTS_ZH.md，并与该版本 INTERFACE_CONTRACT.md 联合核读。

完整 Git 对象、路径、字节哈希和源章节记录在 SOURCES.json。新编号与各原命题的逐项对应见 CLAIMS.csv。
