# 四态调度最坏两拍信号裕量：A2结果

**数学判断**

在偶数报文维数、正交反对称 \(J\)、对称部满足
\(\operatorname{sym}(D)\succeq\alpha I\) 的全系统类上，若策略是平稳、单拍边缘均匀且熵率严格为正，则

\[
\max_{\pi}\inf_D\min_{(a,b)\in\mathrm{supp}_2(\pi)}
\sigma_{\min}(R_bD-DR_a)=\sqrt2\alpha.
\]

均匀初态、每拍从其余三态等概率选择的禁重复规则达到该最优值。它是最优策略之一，不是唯一最优策略。固定 \(D\) 时，

\[
\min_{a\ne b}\sigma_{\min}(R_bD-DR_a)
=\min\{\sqrt2\,\sigma_{\min}(D),\sigma_{\min}(JD+DJ)\}.
\]

非白化奇异值的全类最小值由\(D=\alpha I\)达到，取值为\(\sqrt2\alpha\)。

**熵率边界**

均匀三择在无重复类中以 \(\log_2 3\) bit达到最大熵率。全策略类的最大熵率是2 bit，由iid均匀策略达到，但它允许重复转移，在最坏系统 \(D=\alpha I\) 下裕量为零。只满足相邻态熵最大不保证熵率最大，确定性Euler环给出反例。

**核验**

- 对一般2×2符号矩阵精确检查12个有向转移因式。
- 对m=2、4、6、8任务矩阵及一个非交换m=4边界例枚举12种SVD。
- 最大数值公式误差为 \(1.33\times10^{-15}\)。
- 未生成随机数、物理路径或检测评分。

详细论证见 [最优性定理](THEORY_OPTIMALITY_ZH.md)，独立审查见 [PROOF_REVIEW_ZH.md](PROOF_REVIEW_ZH.md)，数据身份见 [SOURCES.json](SOURCES.json)。复算入口为 [check_optimality.py](check_optimality.py)，机器收据见 [REVIEW.json](REVIEW.json)。
