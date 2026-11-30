# 四态禁重复调度的最坏两拍奇异值最优性

## 1. 问题与策略类

固定偶数报文维数 \(m=2d\)。令 \(J\in\mathbb R^{m\times m}\) 满足

\[
J^\top=-J,\qquad J^\top J=I.
\]

于是 \(J^2=-I\)。四态编码为 \(\mathcal R=\{I,J,-I,-J\}\)。闭合输出满足 \(HA=DH\)，并假设整个系统类为

\[
\mathcal D_\alpha=\{D:\operatorname{sym}(D)\succeq\alpha I\},\qquad \alpha>0.
\]

对转移 \(a\to b\)，定义两拍未白化输入映射

\[
N_{ab}(D)=R_bD-DR_a.
\]

设 \(\pi\) 是在四态上平稳且单拍边缘均匀的过程。支持只包含平稳联合分布下概率为正的有序相邻态：

\[
\operatorname{supp}_2(\pi)
=\{(a,b):\Pr_\pi(R_t=R_a,R_{t+1}=R_b)>0\}.
\]

优化目标为

\[
\Gamma_\alpha(\pi)
=\inf_{D\in\mathcal D_\alpha}
\min_{(a,b)\in\operatorname{supp}_2(\pi)}
\sigma_{\min}(N_{ab}(D)).
\]

在额外要求熵率严格为正时，

\[
\boxed{\sup_{\pi:\,\text{平稳、均匀边缘、}h(\pi)>0}
\Gamma_\alpha(\pi)=\sqrt2\,\alpha.}
\]

上确界可达，但最优过程不唯一。正熵率条件不能省略。若允许零熵，确定的只取相反态过程其系统类最坏裕量为 \(2\alpha\)，大于正熵类的上界。

## 2. 固定动力学的精确公式

记标量态为 \(sI\)，四分之一圈态为 \(qJ\)，其中 \(s,q\in\{-1,1\}\)。

标量相反态共两种转移。若两态为 \(sI,-sI\)，则

\[
N=(-sI)D-D(sI)=-2sD,\qquad
\sigma_{\min}(N)=2\sigma_{\min}(D).
\]

混合态共八种转移。从 \(sI\) 到 \(qJ\)，

\[
N=qJD-D(sI)=(qJ-sI)D.
\]

由 \(J^\top=-J\)、\(J^\top J=I\)，可得
\((qJ-sI)^\top(qJ-sI)=2I\)，所以
\(\sigma_{\min}(N)=\sqrt2\,\sigma_{\min}(D)\)。反向转移为

\[
N=sD-D(qJ)=D(sI-qJ),
\]

右乘因子满足 \((sI-qJ)(sI-qJ)^\top=2I\)，故同样有精确奇异值 \(\sqrt2\,\sigma_{\min}(D)\)。

四分之一圈相反态有两种转移，映射为

\[
N=\pm(JD+DJ).
\]

所以对任意 \(D\)，包括奇异 \(D\)，

\[
\boxed{
\min_{a\ne b}\sigma_{\min}(N_{ab}(D))
=\min\{\sqrt2\,\sigma_{\min}(D),\ \sigma_{\min}(JD+DJ)\}.
}
\]

标量相反项 \(2\sigma_{\min}(D)\) 不会成为最小项。C2 的对称部条件用于下节统一定界，不是本固定 \(D\) 等式所需的条件。

## 3. 系统类下界和可达性

若 \(S=\operatorname{sym}(D)\succeq\alpha I\)，则

\[
\|Dx\|\|x\|\ge x^\top Dx=x^\top Sx\ge\alpha\|x\|^2,
\]

故 \(\sigma_{\min}(D)\ge\alpha\)。同时

\[
-J(JD+DJ)=D-JDJ=D+J^\top DJ=:K.
\]

\(J^\top DJ\) 的对称部为 \(J^\top S J\succeq\alpha I\)，于是
\(\operatorname{sym}(K)=S+J^\top SJ\succeq2\alpha I\)，给出
\(\sigma_{\min}(JD+DJ)\ge2\alpha\)。因此标量相反态及四分之一圈相反态下界均为 \(2\alpha\)，八种混合态下界为 \(\sqrt2\alpha\)，全部不同态转移统一满足

\[
\sigma_{\min}(R_bD-DR_a)\ge\sqrt2\,\alpha.
\]

此常数可取等。令 \(D=\alpha I\)，混合态转移的奇异值恰为 \(\sqrt2\alpha\)，两种相反类均恰为 \(2\alpha\)。故任一支持包含至少一个混合转移时，取该 \(D\) 可将最坏值压到 \(\sqrt2\alpha\)。

## 4. 正熵率策略类的最优性

若平稳支持包含任何重复转移 \(a\to a\)，令 \(D=\alpha I\)，则 \(N_{aa}=0\)，故 \(\Gamma_\alpha(\pi)=0\)。

现取严格无重复的平稳过程。熵率定义为

\[
h(\pi)=H(R_{t+1}\mid R_{-\infty:t}).
\]

若 \(h(\pi)>0\)，至少在正概率历史上存在两个不同的后继，故平稳相邻支持含两个不同后继。给定任一当前态，其唯一纯标量后继是相反标量态，或其唯一纯四分之一圈后继是相反四分之一圈态。因而两个后继中至少一个是混合转移。

取 \(D=\alpha I\)，混合转移的奇异值为 \(\sqrt2\alpha\)，其他无重复转移为 \(2\alpha\)，因此任一正熵无重复策略满足 \(\Gamma_\alpha(\pi)\le\sqrt2\alpha\)。第三节又给出全部无重复转移的统一下界，故等号成立。均匀三择 Markov 策略和仅在两个四分之一圈态之间作均匀两择的平稳策略都达到等号，但转移律和熵率不同。因此最优策略不唯一。

## 5. 最优性和最大熵率不是同一个问题

在所有具有均匀单拍边缘的平稳四态过程中，熵率至多为2 bit，由 iid 均匀过程达到。但该过程支持重复转移，在 \(D=\alpha I\) 时最坏信号裕量为零。

在最坏裕量最优的无重复策略中，

\[
h(\pi)\le H(R_{t+1}\mid R_t)\le\log_2 3.
\]

均匀三择的一阶 Markov 过程使每个当前态下的三个允许后继等概率，达到 \(\log_2 3\) bit。熵率取等还要求给定当前态后与更早历史条件独立。因此在平稳概率律意义下，最大熵率的过程唯一为均匀三择 Markov 律。该唯一性不同于最坏裕量最优策略的不唯一性。

只知道 \(H(R_{t+1}\mid R_t)=\log_2 3\) 并不足以推出熵率取等。取四态无自环有向完全图的一条12边 Euler 回路，对其12个相位均匀随机启动而后确定运行。此过程单拍边缘均匀，且每个当前态的三个后继在两时刻联合分布中均匀，所以 \(H(R_{t+1}\mid R_t)=\log_2 3\)。但序列只依赖有限随机初始相位，熵率为零。精确回路保存在 PAIR_ENTROPY_VS_ENTROPY_RATE.json。

W5 原有 transfer validation/THEORY.md 的“禁重复约束下的最大条件熵”证明了给定当前态的熵至多 \(\log_2 3\)，均匀三择取等，并指出其一阶 Markov 实现使全历史条件熵达到同一数值。本稿进一步区分一般高阶过程的成对条件熵与全历史熵率。

## 6. 边界例

- \(D=\alpha I\) 达到正熵率类上界，是最优性证书。
- 对任意非交换例，令 \(m=4\)、\(J=\operatorname{diag}(J_2,J_2)\)，\(B=\operatorname{diag}(1,-1)\)，
  \(K=\left[\begin{smallmatrix}0&B\\-B&0\end{smallmatrix}\right]\)，\(D=I+3K\)。有 \(\operatorname{sym}(D)=I\)，但 \(DJ\ne JD\)。其中 \(\sigma_{\min}(D)=\sqrt{10}\)，\(\sigma_{\min}(JD+DJ)=2\)，\(\sqrt2\sigma_{\min}(D)=\sqrt{20}\)，固定 \(D\) 的最小值由四分之一圈相反态控制，为2。
- 只在相反态间确定交替、初态均匀的过程具有均匀单拍边缘及零熵率。两种相反类转移对全系统类的下界均为 \(2\alpha\)，取 \(D=\alpha I\) 时达到该值。它展示了正熵率约束为什么影响最优值。

## 7. 数值检查与来源身份

脚本 check_optimality.py 对四态一般符号矩阵逐项核对12种因式恒等式，以精确有理矩阵核验 \(D=\alpha I\) 及上述非交换边界例。另在 \(m=2,4,6,8\) 复核具体耦合矩阵的12种转移 SVD。它们只检查推导和实现，没有生成物理路径。

已有四态熵结论来自 W5 冻结提交 b5d2bb9db633dc30a607a493ff4964fc30b9f5c3 的 transfer_validation/THEORY.md “禁重复约束下的最大条件熵”与 METHOD_FREEZE.md “发送端规则”。整合版本 e6c9322f147b4bbf3514e86dbe51cca15e84660a5 的文件和Git blob身份列于 SOURCES.json。
