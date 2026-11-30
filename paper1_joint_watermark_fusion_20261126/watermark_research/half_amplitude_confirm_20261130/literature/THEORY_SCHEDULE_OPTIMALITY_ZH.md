# A2 固定四态字母表下的最坏两拍奇异值最优性

## 定理

固定偶数输出维数 \(m=2d\)，正交反对称矩阵 \(J^\top=-J,\ J^\top J=I_m\)。四态为 \(R_0=I,R_1=J,R_2=-I,R_3=-J\)。系统类含所有满足 \(\operatorname{sym}(D)\succeq\alpha I_m,\ \alpha>0\) 的闭合输出动力学。策略 \(\pi\) 是该系统类共用的平稳四态过程，单拍边缘均匀且熵率 \(h(\pi)>0\)。支持是平稳分布下正概率的有序相邻态集合 \(E_\pi\)。定义

\[
\Gamma(\pi)=\inf_{D:\operatorname{sym}(D)\succeq\alpha I_m}
\min_{(a,b)\in E_\pi}\sigma_{\min}(R_bD-DR_a).
\]

则
\[
\sup_{\pi\ \mathrm{平稳、均匀边缘、正熵率}}\Gamma(\pi)=\sqrt2\,\alpha.
\]

均匀初态、下一态在另外三态均匀抽取的禁重复 Markov 过程达到该值。最优策略不唯一。熵率定义为 \(h=\lim_{T\to\infty}H(R_0,\ldots,R_{T-1})/T\)，不把随机初态的有限熵算作正熵率。

## 固定 D 的精确转移最小值

记 \(s=\sigma_{\min}(D)\)、\(q=\sigma_{\min}(JD+DJ)\)。12种有向不同态转移分类如下。

- 标量态 \(I\leftrightarrow-I\) 共2种，\(N_{ab}=\pm2D\)，类内最小值 \(2s\)。
- 标量态 \(\pm I\) 与 \(J,-J\) 之间共8种。从 \(s_0I\) 到 \(q_0J\)，\(N=(q_0J-s_0I)D\)。反方向 \(N=D(s_0I-q_0J)\)。每个 \(s_0,q_0\in\{-1,1\}\) 对应的左／右因子 \(K=\pm I\pm J\) 满足 \(K^\top K=2I\)，类内最小值恰为 \(\sqrt2s\)。
- \(J\leftrightarrow-J\) 共2种，\(N_{ab}=\pm(JD+DJ)\)，类内最小值 \(q\)。

所以固定 \(D\) 时的精确最坏值为
\[
\min\{\sqrt2\,\sigma_{\min}(D),\sigma_{\min}(JD+DJ)\}.
\]

## 全系统类的上下界

由 \(\operatorname{sym}(D)\succeq\alpha I\)，
\(\|Dx\|\|x\|\ge x^\top Dx\ge\alpha\|x\|^2\)，故
\(\sigma_{\min}(D)\ge\alpha\)。令 \(S=\operatorname{sym}(D)\)，则
\[
(-J)(JD+DJ)=D-JDJ=D+J^\top DJ,
\]
\[
\operatorname{sym}(D+J^\top DJ)=S+J^\top SJ\succeq2\alpha I.
\]

正交左乘保持奇异值，故 \(\sigma_{\min}(JD+DJ)\ge2\alpha\)。全部不同态转移因此满足至少 \(\sqrt2\alpha\)，禁重复策略达到 \(\Gamma\ge\sqrt2\alpha\)。

取类内见证 \(D_\star=\alpha I\)，则 \(N_{ab}=\alpha(R_b-R_a)\)。自环为零；标量反向或四分之一圈反向的奇异值为 \(2\alpha\)；混合转移奇异值恰为 \(\sqrt2\alpha\)。

若策略支持中含自环，\(\Gamma=0\)。若无自环但只支持 \(0\leftrightarrow2\)、\(1\leftrightarrow3\) 四种反向转移，则给定当前态后继唯一，熵率为零。因此任何无自环的正熵率策略都含一条混合转移，在 \(D_\star\) 上最小值不超过 \(\sqrt2\alpha\)。极小极大值遂等于 \(\sqrt2\alpha\)。此上界使用同一策略适用于整个 D 类的量词。若策略可依赖具体 D，这是另一个问题。

## 最优裕量不唯一，最大熵条件不同

任一平稳均匀边缘、正熵率且无自环的策略都达到最坏裕量 \(\sqrt2\alpha\)，故最优调度不唯一。

严格禁重复过程的每一拍至多有三个后继，故全历史熵率 \(h\le\log_2 3\)。取等要求对每个正概率完整历史，下一态在另外三态均匀。相应转移矩阵 \(P=(\mathbf1\mathbf1^\top-I)/3\) 双随机，均匀边缘平稳。最大熵结果已见 b5d2bb9 的 transfer_validation/THEORY.md。最大熵 Markov 实现唯一，不表示最坏裕量最优策略唯一。

## 边界例

### \(D=\alpha I\)

它给出全类上界。自环零裕量，混合转移恰好达到 \(\sqrt2\alpha\)，反向转移为 \(2\alpha\)。

### D 不与 J 交换

令 \(m=4,J=\operatorname{diag}(J_2,J_2)\)，且 B 仅 \(B_{1,4}=1\)，取 \(D=2I+B-B^\top\)。则 \(\operatorname{sym}(D)=2I\)，而 \(DJ\ne JD\)。batch2 的有理证书逐项覆盖全部12转移。

### 仅在相反态之间交替

只用 \(0\leftrightarrow2\) 或 \(1\leftrightarrow3\) 可以有均匀边缘平稳分布，但给定当前态后继唯一、熵率为零。该过程在 \(D_\star\) 上裕量为 \(2\alpha\)，但不属于正熵率策略类。

## 证据身份

C2 的转移结构及其 \(\sqrt2\alpha\) 下界是任务书候选命题，经过解析推导、只读独立第二推导及 batch2 有理矩阵证书核验。SVD 仅核对数值。最大熵命题是仓库已有结果。本证明不覆盖实际报警概率、闭环损失或被动窃听隐私。
