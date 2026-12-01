# Transition-Constrained Orthogonal Watermarking for Early Detection of Model-Consistent Link Attacks

## Abstract

This paper studies finite-window detection of model-consistent false-data injection on measurement links. The sender uses a fixed four-state orthogonal alphabet that preserves each packet norm and has a uniform single-time marginal. We ask how restricting only the allowed transitions between consecutive watermark states changes the worst-case two-report signal and the detection performance of a causal receiver. For an even-dimensional closed-output system class satisfying \(HA=DH\) and \(\operatorname{sym}(D)\succeq\alpha I\), we give an exact classification over stationary four-state processes with a uniform marginal and positive entropy rate. Any positive probability of a self-transition makes the worst-case unwhitened two-report minimum singular value zero. Excluding all self-transitions yields \(\sqrt{2}\alpha\), so the no-repeat constraint is necessary and sufficient for attaining the minimax value in this strategy class. Among the optimal no-repeat processes, the uniform three-choice Markov law uniquely maximizes the entropy rate at \(\log_2 3\) bits per report. We then connect this signal result to the actual receiver through the noncentral chi-square bound for its true-onset template and an independent path confirmation. On the W5 unstable model with the registered attack input scaled by one half, the causal scanner detects at least one of six attacked links within the first three attacked reports on 82.428% of paths under no-repeat scheduling and 71.979% under iid scheduling. The paired difference is 10.450 percentage points, with a 95% interval of [10.187, 10.716]. Both methods pass the preregistered point-estimate health false-alarm screen. Common-G estimation results show that the mean error difference accompanies fewer registered severe-loss events. Theoretical and empirical conclusions are limited to their stated system class, attack family, receiver, and W5 confirmation setting.

**Keywords** orthogonal watermarking, link attack, finite-window detection, transition constraints, minimax signal margin, early detection

## 1. Introduction

Networked state estimators update their states using measurements received from neighboring sensors. An attacker who can inject a signal consistent with the system dynamics may produce reports that remain close to healthy output trajectories over a short observation window. Secret coding shared by senders and receivers can alter how an injected signal appears after decoding. Prior work has used multiplicative watermarks, signed measurement permutations, switching watermarks, and time-varying orthogonal projections for attack detection [1–4].

We study a controlled design question. The four orthogonal encoding matrices, per-packet energy, and one-time state distribution are fixed. Only the set of allowed consecutive watermark states changes. We ask how much worst-case signal this transition rule preserves over a pair of attacked reports, and how much earlier a practical receiver detects the attack. The first question is described by the minimum singular value of an unwhitened two-report map. The second also depends on healthy reports in the window, whitening, unknown-onset scanning, and thresholding. The two quantities therefore require separate analyses.

For a closed-output system, the two-report map associated with the transition from \(R_a\) to \(R_b\) is \(R_bD-DR_a\). If self-transitions are allowed, choosing \(D=\alpha I\) makes this map zero. When all self-transitions are excluded, each of the 12 directed transitions between distinct states has a uniform positive lower bound. We prove that this is an exact classification, rather than only a lower bound for the no-repeat rule. We then relate the two-report result to the receiver by deriving a true-onset template probability bound and reporting an independent confirmation with the complete causal scanner.

The contributions are as follows.

1. For a fixed four-state orthogonal alphabet, we give an exact classification of the worst-case unwhitened two-report singular value over stationary, uniform-marginal, positive-entropy policies. A positive probability of a self-transition gives zero, while excluding all self-transitions gives \(\sqrt{2}\alpha\). No-repeat scheduling is therefore necessary and sufficient for attaining the minimax value.
2. We separate minimax optimality from entropy maximization. The optimal no-repeat policy is not unique, while the uniform three-choice Markov law uniquely maximizes entropy rate within the no-repeat class.
3. We connect the signal analysis to an implementable receiver. The W5 true-onset template at the third attacked report provides an intermediate probability calculation, and the split42 study confirms the performance of the complete causal scanner on new physical paths.
4. We report downstream common-G estimation outcomes, including both central error statistics and registered tail events, while treating fusion weights as a downstream design.

## 2. System, Watermark, and Attack Model

### 2.1. Closed output and orthogonal coding

Consider a discrete-time linear system
\[
x_{k+1}=Ax_k+w_k,\qquad y_{j,k}=H_jx_k+\varepsilon_{j,k},
\]
where the state dimension is \(n\) and sender \(j\)'s measurement dimension is \(m\). The explicit watermark theorem assumes an even measurement dimension \(m=2d\) and a matrix \(D_j\) satisfying
\[
H_jA=D_jH_j.
\]
Thus, in the noise-free healthy model, \(y_{j,k+1}=D_jy_{j,k}\). The state dimension may exceed the report dimension, \(H_j\) need not be square, and the theorem does not require \(A\) to be invertible. The W5 numerical platform uses a two-dimensional state and an invertible two-dimensional measurement matrix.

Let \(J\in\mathbb R^{m\times m}\) satisfy
\[
J^\top=-J,\qquad J^\top J=I_m.
\]
Then \(J^2=-I_m\), and the fixed alphabet is
\[
\mathcal R=\{I_m,J,-I_m,-J\}.
\]
Each sender initializes its watermark state uniformly over the four states. Under the no-repeat policy, each subsequent state is selected uniformly from the other three. Since every coding matrix is orthogonal, coding and decoding preserve the Euclidean norm of each packet. The frozen W5 implementation encodes measurements using the shared watermark state and scores decoded reports using the legitimate key history.

The no-repeat state recursion uses offsets drawn independently across senders and reports:
\[
z_{j,k}=(z_{j,k-1}+B_{j,k})\bmod 4,\qquad
B_{j,k}\sim\operatorname{Unif}\{1,2,3\}.
\]
If \(M_{j,k}=R_{z_{j,k}}\), the transmitted coded report is \(c_{j,k}=M_{j,k}^{-1}y_{j,k}=M_{j,k}^{\top}y_{j,k}\). A coded-domain additive injection \(a_{ij,k}\) is decoded as
\[
\widetilde y_{ij,k}
=M_{j,k}(c_{j,k}+a_{ij,k})
=y_{j,k}+M_{j,k}a_{ij,k}.
\]
Each sender shares its same-time key state with its receivers. The key schedule covers healthy, attacked, and recovery periods.

For the W5 two-dimensional implementation,
\[
R_0=I_2,\quad R_1=J,\quad R_2=-I_2,\quad R_3=-J,\qquad
J=\begin{bmatrix}0&-1\\1&0\end{bmatrix}.
\]
If \(M_{j,k}=R_{z_{j,k}}\), the transmitted coded report is \(c_{j,k}=M_{j,k}^{-1}y_{j,k}=M_{j,k}^{\top}y_{j,k}\). A coded-domain additive injection \(a_{ij,k}\) is decoded as
\[
\widetilde y_{ij,k}
=M_{j,k}(c_{j,k}+a_{ij,k})
=y_{j,k}+M_{j,k}a_{ij,k}.
\]
Each sender shares its same-time key state with its receivers. The key schedule covers healthy, attacked, and recovery periods.

### 2.2. Model-consistent link injection

An attack starts at time \(t_a\). During its finite active interval, the attacker injects a coded-domain vector \(v_r\) evolving as
\[
v_{r+1}=D_jv_r.
\]
The mean displacement in the decoded report is
\[
\delta y_{t_a+r}=R_{a_r}D_j^rv_0.
\]
The input is zero before its onset and after it stops. The probability statements condition on the prescribed input, legitimate key, and frozen threshold. Physical noise follows the nominal Gaussian model and is independent of the prescribed input and key. Different senders may share state noise, so the edgewise probability statement does not require independence across links.

For two consecutive attacked reports, applying the healthy closed-output difference operator to the attack mean gives
\[
\mu_2=(R_bD_j-D_jR_a)v.
\]
The ordered pair of consecutive watermark states therefore determines the two-report signal.

We distinguish three objects throughout the paper. A change in the finite-window report distribution, the probability that a thresholded receiver alarms, and the resulting state-estimation loss are different quantities.

### 2.3. Finite windows and startup reports

The length-\(L\) healthy output trajectory matrix is
\[
\mathcal O_L=\operatorname{col}(H_j,H_jA,\ldots,H_jA^{L-1}).
\]
Let \(W\) be a nondegenerate whitening map on the complete left-null space of \(\mathcal O_L\), so that
\[
W\mathcal O_L=0,\qquad W\Sigma_LW^\top=I_r,
\]
where \(r=Lm-\operatorname{rank}(\mathcal O_L)\). For a key schedule \(\omega\), let \(F_\omega\theta\) denote the report-mean displacement generated by attack parameter \(\theta\). The finite-window distribution changes exactly when \(WF_\omega\theta\ne0\). A full-direction signal margin can be written as
\[
g_L(\omega)=
\inf_{F_\omega\theta\ne0}
\frac{\|WF_\omega\theta\|^2}{\|F_\omega\theta\|^2}.
\]
The denominator is the energy of the actual report displacement, which avoids counting multiple attack parameters that generate the same report twice.

A startup window contains healthy history and an unknown attack onset. For W5, the first three attacked reports are scored at \(t_a,t_a+1,t_a+2\), for either registered onset \(t_a=50\) or \(65\). The length-eight windows contain 7, 6, and 5 healthy reports, and the true onset offsets are 7, 6, and 5. At the third attacked report, the window is \([t_a-5,t_a+2]\), and its last two reports form a consecutive attacked pair.

## 3. Exact Minimax Classification for the Four-State Alphabet

### 3.1. Transition decomposition for fixed dynamics

Write a scalar state as \(sI\) and a quarter-turn state as \(qJ\), where \(s,q\in\{-1,1\}\). The two directed transitions between opposite scalar states have map \(\pm2D\), with minimum singular value \(2\sigma_{\min}(D)\). The eight mixed transitions are
\[
N_{sI\to qJ}=(qJ-sI)D,\qquad
N_{qJ\to sI}=D(sI-qJ).
\]
The left and right factors are \(\sqrt{2}\) times orthogonal matrices, so every mixed transition has minimum singular value exactly \(\sqrt{2}\sigma_{\min}(D)\). The two directed transitions between opposite quarter-turn states have map \(\pm(JD+DJ)\). Thus, for every fixed \(D\),
\[
\min_{a\ne b}\sigma_{\min}(N_{ab}(D))
=
\min\{\sqrt{2}\,\sigma_{\min}(D),\ \sigma_{\min}(JD+DJ)\}.
\tag{1}
\]

Define the system class for the closed-output relation \(HA=DH\) as
\[
\mathcal D_\alpha=\{D:\operatorname{sym}(D)\succeq\alpha I\},\qquad \alpha>0.
\]
For a stationary policy \(\pi\), define its positive-probability ordered transition support by
\[
\operatorname{supp}_2(\pi)
=\{(a,b):\Pr_\pi(R_t=R_a,R_{t+1}=R_b)>0\}
\]
and its worst-case unwhitened two-report margin by
\[
\Gamma_\alpha(\pi)=
\inf_{D\in\mathcal D_\alpha}
\min_{(a,b)\in\operatorname{supp}_2(\pi)}
\sigma_{\min}(R_bD-DR_a).
\]

### 3.2. Main theorem

**Theorem 1.** Fix an even report dimension \(m=2d\), a skew-symmetric orthogonal complex structure satisfying \(J^\top=-J\) and \(J^\top J=I_m\), and the alphabet \(\mathcal R=\{I_m,J,-I_m,-J\}\). For every stationary four-state process \(\pi\) with a uniform one-time marginal and strictly positive entropy rate,
\[
\boxed{
\Gamma_\alpha(\pi)=
\begin{cases}
0,&\Pr_\pi(R_{t+1}=R_t)>0,\\[1mm]
\sqrt{2}\,\alpha,&\Pr_\pi(R_{t+1}=R_t)=0.
\end{cases}}
\tag{2}
\]
Hence, within the stated policy class, forbidding adjacent repeats is necessary and sufficient for attaining the minimax value. The optimal process is not unique. Among optimal no-repeat processes, the maximum entropy rate is \(\log_2 3\) bits and is attained uniquely by the first-order Markov law that selects each of the other three states uniformly.

**Proof.** Suppose first that the stationary support contains any self-transition \(a\to a\). Taking \(D=\alpha I\) gives \(N_{aa}(\alpha I)=0\), and hence \(\Gamma_\alpha(\pi)=0\).

Now suppose there is no self-transition. For every \(D\in\mathcal D_\alpha\),
\[
\|Dx\|\|x\|\ge x^\top Dx
=x^\top\operatorname{sym}(D)x
\ge\alpha\|x\|^2,
\]
so \(\sigma_{\min}(D)\ge\alpha\). Moreover,
\[
-J(JD+DJ)=D+J^\top DJ.
\]
The symmetric part of the right-hand side is \(\operatorname{sym}(D)+J^\top\operatorname{sym}(D)J\succeq2\alpha I\), which implies \(\sigma_{\min}(JD+DJ)\ge2\alpha\). Equation (1) therefore gives the uniform lower bound \(\sqrt{2}\alpha\) for all 12 transitions between distinct states.

If the support contained only transitions between opposite scalar states and opposite quarter-turn states, each state would have a unique successor. The entropy rate would then be zero. Thus a positive-entropy no-self-transition policy has at least one mixed transition in its support. At \(D=\alpha I\), that mixed transition has singular value \(\sqrt{2}\alpha\), while opposite-state transitions have singular value \(2\alpha\). Therefore \(\Gamma_\alpha(\pi)\le\sqrt{2}\alpha\). The lower and upper bounds coincide, proving (2).

Finally, for every no-repeat process,
\[
h(\pi)=H(R_{t+1}\mid R_{-\infty:t})
\le H(R_{t+1}\mid R_t)
\le\log_2 3.
\]
Equality requires a uniform distribution over the three allowed successors at every state and conditional independence of the next state from the earlier history given the current state. The unique stationary law meeting both conditions is the uniform three-choice first-order Markov process. \(\square\)

The theorem gives separate answers to two design questions. Removing self-transitions determines the minimax margin. Uniform three-choice scheduling maximizes entropy among the optimal no-repeat policies. If zero entropy is permitted, deterministic alternation between opposite states achieves the larger margin \(2\alpha\), outside the theorem's positive-entropy class.

## 4. Connecting the Two-Report Margin to the Receiver

### 4.1. True-onset template probability

Stack the eight raw two-dimensional reports on one W5 edge into \(Y\in\mathbb R^{16}\). The frozen receiver removes healthy trajectories and whitens the rank-14 effective noise support. Denote the combined map by \(W_j\), with
\[
W_j\mathcal O_j=0,\qquad W_j\Sigma_jW_j^\top=I_{14}.
\]
For a candidate onset offset \(\ell\), let \(F_\ell\) be its report template, \(X_\ell=W_jF_\ell\), and \(P_\ell=X_\ell X_\ell^\dagger\). The complete causal scanner computes
\[
S_k=\max_{\ell=0,\ldots,7}\|P_\ell W_jY\|^2.
\tag{3}
\]

Condition on a frozen threshold \(\tau\), a legitimate key, and a prescribed input. Suppose the true-onset template has rank \(r_0>0\), its whitened mean is \(\mu\), and \(\mu\) lies in the true template column space. Then
\[
\|P_{\ell_0}W_jY\|^2
\sim\chi'^2_{r_0}(\lambda),\qquad \lambda=\|\mu\|^2.
\]
Since the scanner includes the true-onset candidate,
\[
\Pr(S_k>\tau)\ge
1-F_{\chi'^2_{r_0}(\lambda)}(\tau).
\tag{4}
\]
This event-containment argument does not assume independence between overlapping windows. Let \(S_1,S_2,S_3\) be the scanner scores at the first three attacked reports. Then
\[
\Pr\{\max(S_1,S_2,S_3)>\tau\}
\ge \Pr(S_3>\tau)
\ge1-F_{\chi'^2_{r_0}(\lambda_3)}(\tau).
\tag{5}
\]

The true-onset offset at the third W5 attacked report is 5. The corresponding template has rank 2 for every registered sender and legal three-state word. With half-amplitude input, the true-onset single-template power, averaged over the registered directions, key law, and each arm's frozen threshold, is 80.75% for no-repeat, 69.94% for iid, and 58.27% for no-opposite scheduling. These are single-template probabilities, not the principal full-scanner endpoint.

### 4.2. Three levels of evidence

| Level | No-repeat | iid | Quantity |
|---|---:|---:|---|
| Worst unwhitened singular value for a fully attacked pair | \(\sqrt{2}\alpha\) | 0 | Analytic worst case over \(\mathcal D_\alpha\) |
| W5 true-onset template power at report three | 80.75% | 69.94% | Half-amplitude input, rank-two template, frozen threshold |
| W5 cumulative detection by the full scanner in the first three reports | 82.428% | 71.979% | New split42 physical paths, six scenes equally weighted |

The template-power difference is 10.81 percentage points, while the confirmed full-scanner difference is 10.450 points. These quantities address different events and cannot be subtracted to estimate a net scanner contribution. Their agreement in scale shows that the transition-level signal advantage remains visible in the W5 startup geometry and is reflected in the independent complete-scanner result.

## 5. Independent W5 Confirmation at Half Amplitude

### 5.1. Design and analysis

The study uses the 50-node W5 unstable model, the six registered attacked links, three registered directions \(0^\circ,-45^\circ,+45^\circ\), and onsets 50 and 65, giving six equally weighted scenes. After the registered normalization, the complete active input is multiplied by 0.5. Its norm is halved and its squared energy is reduced to one quarter. The three arms are no-repeat A, iid B, and no-opposite C. Arm B independently draws each report state uniformly from all four states. Arm C selects uniformly among the three states other than the state opposite the current one, so repeats remain possible. The arms share each paired path's physical state, process noise, measurement noise, and coupled key random variables. Each arm uses its own legitimate key and its own split22 threshold calibrated to a target 5% pathwise family-wise error rate. The thresholds are 22.402829 for A, 22.191841 for B, and 22.198068 for C. An alarm occurs only when the score is strictly greater than its threshold.

Each scene contains 4,224 attack paths in 132 independent batches of 32 paths, for 25,344 paths per arm. The study also generates 4,096 independent full-health holdout paths for each of the two dynamics. For each physical path, the endpoint is the fraction of the six attacked links that alarm at least once within the first three attacked reports. The primary contrast is A minus B, first averaged over paths within scene and then averaged equally over the six scenes. Its interval uses 20,000 paired bootstrap resamples of complete 32-path batches within each scene. The primary interval is conditional on the split22 frozen thresholds.

For health control, each arm's false-alarm event is any alarm on any monitored edge at any registered decision time from report 5 through 149 on a full-health path. The new holdout reports each arm's realized full-path false-alarm rate and an exact binomial interval. The preregistered fairness screen compares the A and B point estimates. Downstream common-G updates use the frozen link gate and gain table.

The split42 protocol and threshold source are recorded in the locked analysis package. The lock was committed as c30594c27f4b6065323fa52475631f51e9a72ce9. The complete result archive and independent pathwise reconstruction were committed as 31bf5e317fd23bb1b7184cb409149dd32c36ee51.

### 5.2. Primary result and health screen

| Method | Equal-scene first-three-report edge detection | Attack paths |
|---|---:|---:|
| No-repeat A | 82.428% | 25,344 |
| iid B | 71.979% | 25,344 |
| No-opposite C | 60.371% | 25,344 |

The sole confirmatory contrast is
\[
\widehat\Delta_{A-B}=+10.450\text{ percentage points},\qquad
95\%\ \mathrm{CI}=[+10.187,+10.716].
\]
On the unstable full-health holdout, A produces 189 false-alarm paths out of 4,096, or 4.614%. B produces 183 out of 4,096, or 4.468%. Both pass the preregistered point-estimate screen: each lies between 4% and 6%, and their absolute difference is below one percentage point. This screen checks point-estimate comparability and is not a one-sided guarantee that the false-alarm probability is at most 5%.

The direction-stratified cumulative rates are:

| Registered direction | Report 1 cumulative, A / B | Reports 1–2, A / B | Reports 1–3, A / B |
|---:|---:|---:|---:|
| \(0^\circ\) | 1.454% / 1.515% | 36.233% / 28.007% | 78.930% / 62.912% |
| \(-45^\circ\) | 100.000% / 100.000% | 100.000% / 100.000% | 100.000% / 100.000% |
| \(+45^\circ\) | 0.801% / 0.882% | 25.442% / 20.015% | 68.355% / 53.024% |

Subtracting the published direction-level point estimates gives:

| Registered direction | Report 1 | Reports 1–2 | Reports 1–3 |
|---:|---:|---:|---:|
| \(0^\circ\) | −0.061 pp | +8.226 pp | +16.018 pp |
| \(-45^\circ\) | 0.000 pp | 0.000 pp | 0.000 pp |
| \(+45^\circ\) | −0.081 pp | +5.427 pp | +15.331 pp |

In the two unsaturated directions, the first-report point estimates are close. The methods separate after the second attacked report and the difference grows by the third report. The second report is the first time the window contains two consecutive attacked reports. This timing agrees with the transition mechanism, although timing alone does not establish that transition structure is the only mediator of the detection difference. Both methods reach 100% in the two \(-45^\circ\) scenes. Those scenes remain in the preregistered six-scene average.

No-opposite C detects 60.371% of attacked links within three reports. A and C have the same three-choice entropy rate. This descriptive control illustrates that the particular allowed-transition set matters, while the confirmatory inference remains the paired A-minus-B comparison.

### 5.3. Downstream estimation and tail events

The common-G estimator gives the following attack-window MSEs over the five directly affected nodes:

| Method | Attack-window mean | Median | P99 | Maximum | Recovery-window mean |
|---|---:|---:|---:|---:|---:|
| No-repeat A | 0.05674 | 0.05661 | 0.06731 | 0.07540 | 0.05044 |
| iid B | 0.06896 | 0.05715 | 0.06944 | 33.42123 | 0.05046 |
| No-opposite C | 0.10960 | 0.05806 | 0.98440 | 37.63940 | 0.05047 |

The A and B medians are close, while their means and extreme values differ more. Among the 25,344 paired paths, the registered post-alarm large-acceptance event occurs on 0 A paths and 73 B paths. The registered large-loss event occurs on 0 A paths and 42 B paths. The large-loss definition uses the same-path negative-coupling reference. These zero counts describe this sample and do not imply a zero population risk. The recovery-window mean difference is small.

The four-dimensional fusion-table \(T\) results provide a separate downstream application showing how the estimator can retain useful information from a suspicious link. They use a different evidence source and are not included in the W5 watermark contrast.

## 6. Related Work and Scope of the Contribution

Zhou et al. introduce a time-varying multiplicative watermark for distributed state estimation and analyze attacker information, residual changes, and detection statistics [1]. Baldoni et al. use feasible signed permutation matrices and Fibonacci-index scheduling on sensor measurements [2]. Gallo et al. study switching multiplicative watermarks and closed-loop performance under covert-attack constraints [3]. Ji et al. study time-varying orthogonal projections for attack detection in uncertain CPSs. Their public abstract also describes finite-interval input-output reconstruction residuals, a gap-metric adaptive threshold, and periodic, on-demand, and moving-window processing [4].

The present design variable is the allowed transition set for a fixed four-state alphabet. Its objective is the worst unwhitened two-report minimum singular value over a common system class. Existing work has introduced related multiplicative coding, Fibonacci scheduling, switching watermarks, and time-varying projection mechanisms. Our contribution claim is limited to the system-class minimax classification in (2) and its W5 complete-receiver confirmation.

A previously completed Baldoni local-adaptation comparison provides an empirical reference for an outside coding scheme. Denote this arm by \(C_{\mathrm{Bal}}\). It pairs no-repeat A against a local two-dimensional adaptation of the feasible codebook and Fibonacci scheduler on six W5 unstable scenes, with 608 paths per scene and separately calibrated health thresholds for each arm. The three-report detection rates are 100.000% for A and 97.067% for \(C_{\mathrm{Bal}}\). The paired difference is +2.933 percentage points, with a 95% interval of [+2.723,+3.139]. This is a separate namespace40 dataset with a different sample size, execution version, and key schedule from split42. \(C_{\mathrm{Bal}}\) is a W5 local adaptation of the published mechanism and does not represent an end-to-end ranking of the authors' original system. It is reported separately and is not combined with the split42 A-minus-B effect.

| Method | Equal-scene first-three-report detection | Paths per scene | Paired difference and 95% interval |
|---|---:|---:|---:|
| No-repeat A | 100.000% | 608 | — |
| Baldoni feasible codebook with Fibonacci local adaptation \(C_{\mathrm{Bal}}\) | 97.067% | 608 | A−\(C_{\mathrm{Bal}}\) = +2.933 pp [2.723, 3.139] |

The full text of Ji et al. [4] was not available during preparation of this draft. We describe that work from the public abstract and introduction preview and make no claim about theorem-level overlap with (2). Before submission, the optimization variable, system quantifiers, projection and communication locations, and any fixed-alphabet adjacent-transition margin should be checked against the full text.

## 7. Discussion and Scope

Theorem 1 assumes an even report dimension, a fixed four-state orthogonal complex structure, closed output, and the lower bound \(\operatorname{sym}(D)\succeq\alpha I\). The last condition defines a specific system class and should not be described as generic dynamical stability. Odd report dimensions, non-closed outputs, and locally unobservable output structures require model-specific finite-window tests.

The two-report minimax result concerns a fully attacked pair and an unwhitened map. Startup-window statistics also depend on healthy history, whitening covariance, true-template rank, and the frozen threshold. We report the true-template probability bound and the empirical full-scanner rate as distinct results. The empirical findings apply to the W5 unstable model, registered directions and onsets, half-amplitude input, frozen thresholds, and the existing common-G interface.

## 8. Conclusion

For a fixed four-state orthogonal alphabet, we have classified the minimax margin of stationary, uniform-marginal, positive-entropy transition policies. Any positive probability of a self-transition reduces the worst-case unwhitened two-report singular value over the stated system class to zero. Excluding all self-transitions attains \(\sqrt{2}\alpha\). The uniform three-choice Markov law uniquely maximizes entropy rate among these optimal policies. In the W5 half-amplitude confirmation, the complete causal scanner improves first-three-report edge detection by 10.450 percentage points and passes the preregistered point-estimate health screen. Downstream estimation differences appear in the mean and in a small number of severe-loss paths. The theoretical and empirical conclusions remain specific to their stated classes and confirmation setting.

## References

[1] J. Zhou, W. Yang, W. Ding, W. X. Zheng, and Y. Xu, “Watermarking-Based Protection Strategy Against Stealthy Integrity Attack on Distributed State Estimation,” *IEEE Transactions on Automatic Control*, vol. 68, no. 1, pp. 628–635, 2023. doi: 10.1109/TAC.2022.3171422.

[2] S. Baldoni, F. Battisti, M. Carli, and F. Pascucci, “On the Use of Fibonacci Sequences for Detecting Injection Attacks in Cyber Physical Systems,” *IEEE Access*, vol. 9, pp. 41787–41798, 2021. doi: 10.1109/ACCESS.2021.3065228.

[3] A. J. Gallo, S. C. Anand, A. M. H. Teixeira, and R. M. G. Ferrari, “Switching multiplicative watermark design against covert attacks,” *Automatica*, vol. 177, art. 112301, 2025. doi: 10.1016/j.automatica.2025.112301.

[4] H. Ji, L. Li, Z. Li, S. X. Ding, and Y. Yang, “A time-varying orthogonal projection system-based approach for attack detection in uncertain CPSs,” *Automatica*, vol. 190, art. 113094, 2026. doi: 10.1016/j.automatica.2026.113094.
