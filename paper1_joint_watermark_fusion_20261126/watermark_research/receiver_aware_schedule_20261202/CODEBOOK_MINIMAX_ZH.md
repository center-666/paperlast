# 二维四旋转码本的两拍极大极小裕量

## 问题与结论

令 \(\alpha>0\)，取输出闭合系统类 \(\mathcal D_\alpha=\{D\in\mathbb R^{2\times2}:\operatorname{sym}(D)\succeq\alpha I_2\}\)。任取四个互异的二维正旋转 \(\mathcal R=\{R(\theta_1),\ldots,R(\theta_4)\}\subset SO(2)\)，其中 \(R(\theta)\) 对应逆时针旋转 \(\theta\)，角度按 \(2\pi\) 识别。令 \(E\) 是具有正概率的相邻两拍转移集合。两拍未白化裕量沿用原稿的定义

\[
\Gamma_\alpha(\mathcal R,E)
=\inf_{D\in\mathcal D_\alpha}\min_{(a,b)\in E}
  \sigma_{\min}\bigl(R(\theta_b)D-DR(\theta_a)\bigr).
\]

**定理（全支持的最优码本）。** 若 \(E\) 包含全部 \(12\) 个有向非重复转移且不含自环，则 \(\Gamma_\alpha(\mathcal R,E)>0\) 当且仅当码本包含 \(I_2,-I_2\)，且其余两个转角分别落在 \((0,\pi)\) 和 \((\pi,2\pi)\)。在这些码本上，令 \(\delta_{\min}\) 为四个转角沿圆周排序后的最小相邻间隔（包括最后一个转角到第一个转角的间隔），则

\[
\Gamma_\alpha(\mathcal R,E)=2\alpha\sin(\delta_{\min}/2).
\]

因此任意四旋转全支持码本的最优值为 \(\sqrt2\,\alpha\)，当且仅当 \(\mathcal R=\{I_2,J,-I_2,-J\}\) 时取等，允许重命名码字，其中 \(J=R(\pi/2)\)。非平凡的整体角度平移（偏移量不是 \(\pi/2\) 的整数倍）会使正方形码本在该系统类上的全支持裕量降为零。

## 逐边精确解

将 \(\mathbb R^2\) 等距识别为 \(\mathbb C\)。每个实线性 \(D\) 唯一写成 \(Dz=dz+e\bar z\)，其中 \(d,e\in\mathbb C\)。对单位向量 \(z=e^{i\varphi}\)，有 \(\operatorname{Re}(\bar z Dz)=\operatorname{Re}d+\operatorname{Re}(e e^{-2i\varphi})\)，故

\[
D\in\mathcal D_\alpha \iff \operatorname{Re}d-|e|\ge\alpha.
\]

对从角 \(\theta_a\) 到角 \(\theta_b\) 的转移，有

\[
\bigl(R(\theta_b)D-DR(\theta_a)\bigr)z
  =d(e^{i\theta_b}-e^{i\theta_a})z
  +e(e^{i\theta_b}-e^{-i\theta_a})\bar z.
\]

任意实线性算子 \(z\mapsto uz+v\bar z\) 的最小奇异值为 \(\bigl||u|-|v|\bigr|\)。单位向量上由反三角不等式得到下界，再取一相位令两项反向便可取等；若一项为零，则对全部单位向量取等。因此，记

\[
c=2\bigl|\sin((\theta_b-\theta_a)/2)\bigr|,\qquad
s=2\bigl|\sin((\theta_b+\theta_a)/2)\bigr|,
\]

则该转移的最小奇异值为 \(\bigl|c|d|-s|e|\bigr|\)。分两种情形取下确界。

- 若 \(c\ge s\)，由 \(|d|\ge\operatorname{Re}d\ge\alpha+|e|\) 得到 \(c|d|-s|e|\ge c\alpha+(c-s)|e|\ge c\alpha\)。取 \(D=\alpha I_2\) 即达下界。
- 若 \(c<s\)，取 \(q=c\alpha/(s-c)\)、\(d=\alpha+q\)、\(e=q\)。这对应 \(D=\operatorname{diag}(\alpha+2q,\alpha)\in\mathcal D_\alpha\)，且 \(c|d|-s|e|=0\)。

由 \(c^2-s^2=-4\sin\theta_a\sin\theta_b\)，得到每条非重复转移的精确裕量

\[
\gamma_{\alpha,ab}
=\inf_{D\in\mathcal D_\alpha}\sigma_{\min}\bigl(R(\theta_b)D-DR(\theta_a)\bigr)
=\begin{cases}
2\alpha\bigl|\sin((\theta_b-\theta_a)/2)\bigr|,
&\sin\theta_a\sin\theta_b\le0,\\
0,&\sin\theta_a\sin\theta_b>0.
\end{cases}
\]

任何自环的裕量均为零，因为取 \(D=\alpha I_2\) 就使该边的残差映射为零。有限集合上的最小值可与这里的下确界交换，即 \(\Gamma_\alpha(\mathcal R,E)=\min_{(a,b)\in E}\gamma_{\alpha,ab}\)。

## 全支持定理证明

由逐边公式，同一开半圆内的两个不同角必形成零裕量边。故全支持且裕量为正时，每个开半圆至多有一个码字。四个码字互异，便必须包含实轴上的两个旋转，并在两个开半圆各有一个。反过来，这一构型使每条有向非重复边均满足 \(\sin\theta_a\sin\theta_b\le0\)，其裕量为正并等于 \(\alpha\) 乘相应的圆上弦长。

任意两个角之间的较短圆弧由至少一个相邻间隔构成，弧长至少为 \(\delta_{\min}\)。四个相邻间隔之和为 \(2\pi\)，故 \(\delta_{\min}\le\pi/2\)，最小间隔两端正好达到最短弦。弦长 \(2\sin(\delta/2)\) 在 \([0,\pi]\) 上严格递增，因此最短弦长至多为 \(\sqrt2\)。等号要求四个间隔全部等于 \(\pi/2\)，再结合正裕量要求含 \(I_2,-I_2\)，便得到唯一的轴向正方形。该正方形所有非重复转移的最小弦长确为 \(\sqrt2\)，从而达到最优值。

## 调度删边后的范围

上述唯一性依赖全部非重复边均有正概率。允许删边时，采用两组角 \(\pi/2\pm\varepsilon\) 与 \(3\pi/2\pm\varepsilon\)，其中 \(0<\varepsilon<\pi/4\)，每拍只在对侧一组的两个旋转中均匀抽样。此链具有均匀平稳边际和 \(1\) bit/步熵率。按逐边公式，其裕量恰为 \(2\alpha\cos\varepsilon\)，可严格超过 \(\sqrt2\,\alpha\) 并趋近 \(2\alpha\)。任何正熵率调度必有至少一个状态有两个受支持后继，而每个状态至多有一个对跖后继。在 \(D=\alpha I_2\) 处，另一个后继给出严格小于 \(2\alpha\) 的裕量。因此在允许删边且仅要求熵率为正时，\(2\alpha\) 是上确界，四个互异旋转无法达到。

这里的裕量取最不利系统和最不利受支持转移，并以未白化奇偶残差的最小奇异值度量。接收器感知调度所优化的固定链路、三拍平均白化信息使用另一组量词和度量。两种指标的区别见 [接收器感知调度理论](THEORY_ZH.md) 与 [角度筛查](RESULTS_PHI_ZH.md)。原论文的偶数维固定码本结果见[调度章节](../../../paper1_manuscript/sections/03_scheduling_optimality.tex)。
