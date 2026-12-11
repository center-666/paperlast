# JFI 水印创新性意见逐条回应草稿

## 使用范围

本稿针对原审稿意见 R1.2、R2.2、R3.5、R5.3。原文来自 `jfi_reviewer_driven_research_20261115/review_items.json`，原附件 SHA-256 为 `7d102ac814cf740fa6049a506cb89fb12b54e36959467704d45c7828e3d3ad2a`，四条定位行号分别为 51、69、86、113。下列英文内容对应当前修订稿，供作者审阅。本轮已核读九篇直接相关全文，新增 Huang 2026 定理级比较见 HUANG2026_COMPARISON_REPORT.md。[文献审查](watermark_novelty_audit.md)

## R1.2

> The proposed defense uses a random multiplicative watermarking matrix to disrupt the parity-space alignment of the attack. Multiplicative and switching watermarking schemes have already been extensively studied for secure and distributed state estimation. The manuscript does not clearly distinguish the proposed method from these approaches, and a direct comparison with closely related watermarking-based methods is missing.

**Response**

We have revised the Introduction and Section 3 to identify the design problem addressed by the watermark. Measurement coding, orthogonal rotations, signed permutations, synchronized decoding and switching have established precedents. Miao et al. construct Givens-rotation encoders, Baldoni et al. use signed permutations, Zhou et al. use random positive-definite multiplicative matrices, and Ferrari and Teixeira develop switching invertible filter pairs. Ding et al. study a two-stage periodic estimate encoding scheme, while Ji et al. use finite-window time-varying orthogonal projections. Gallo et al. optimize switching filter parameters against worst-case attack impact. Wang et al. use Markov sign changes for eavesdropping confidentiality. These mechanisms and objectives are now distinguished explicitly.

The present design objective is the smallest singular value of the ordered-pair residual map

\[
N_{ab}(D)=R_bD-DR_a.
\]

Theorem 1(a) gives a uniform lower bound for axial no-repeat transitions when the symmetric part of the output dynamics has a prescribed positive lower bound. Part (b) solves the corresponding minimax problem among four distinct proper planar rotations supporting all twelve directed non-self transitions. Its uniqueness statement uses a dynamics class with unrestricted anisotropy. Section 3 now also explains why a prescribed one-step conditional entropy in ​\((1,\log_2 3]\) makes four the minimum feasible number of no-repeat states.

The numerical comparison uses a common detector to examine encoding effects. The manuscript now states each comparator's signal interface and the extent of its encoder adaptation. The periodic control uses a four-step cycle with sender-specific random initial phases. A separate Fibonacci control retains the source method's innovation detector. The diagonal-sign and Haar controls are defined directly. Ding's complete two-stage method is not claimed as reproduced, and the description of Wang's Markov reverse multi-encoding is limited to its eavesdropping-confidentiality setting.

We evaluated the positive-definite multiplicative matrix family used by Zhou et al. under the unified half-amplitude protocol, with 8,192 calibration paths, 8,192 independent validation paths, and 6,144 paired attack paths. The sampled matrix singular values ranged from 0.00995 to 16.96, and the decoded attack energy was 0.9996 times the orthogonal control on average. This is an encoder adaptation under the common causal GLRT and gated estimator, not a reproduction of Zhou's KL detector or estimate-sharing algorithm. Three-packet cumulative detection was 48.67% for the adaptation and 85.89% for weighted orthogonal switching. The paired difference in favor of weighted switching was 37.23 percentage points, with a 95% interval of [36.68, 37.73]. The attack-window mean-MSE difference was 0.00096, with interval [0.00091, 0.00100].

We also audited Huang et al. (Automatica, 2026). Their Theorem 4 is a rank condition on an invertible matrix used on a selected consensus channel, and Theorem 5 concerns the inability of an attacker using an incorrect time-varying matrix to guarantee strict stealthiness. The communication object, two residual families, partial-channel attack model, and theorem objectives differ from the ordered-pair residual map and fixed-link parity information bound in this manuscript. We now cite this work as a direct boundary for broad coding claims and do not claim that invertible channel coding or synchronized time variation is new.

The revised geometric checks also delimit practical implications. Axial and rotated switching have statistically unresolved average detection differences on the main network. In the targeted synthetic check, separately calibrated thresholds give a higher rotated average, while the common-threshold difference is unresolved. We therefore interpret Theorem 1 as a guarantee over its stated uncertainty class.

## R2.2

> Compared with the existing results with the watermarking, what are the main difficulties and advantages of this paper?

**Response**

The first difficulty is the dependence of the two-packet residual on the ordered key pair and the intervening output dynamics. When the keys and dynamics commute, relative rotation describes the residual. General output dynamics introduce dependence on the set's absolute orientation. Excluding repeated keys from a rotated four-state set can still leave a singular transition. The revised proof constructs this loss of rank through a determinant sign change and then establishes the axial set's minimax property under the stated four-rotation and transition-support constraints.

The second difficulty is transferring an unwhitened residual margin to the detector's information matrix. Section 4.2 uses the full parity whitener and a two-block extractor. Under fixed temporally white noise, the extracted residual covariance has the explicit form

\\[
\\Omega_j=H_jQH_j^\\top+R_j^{\\mathrm{noise}}+D_jR_j^{\\mathrm{noise}}D_j^\\top.
\\]

The extractor satisfies $B_\\ell B_\\ell^\\top=\\Omega_j$, which yields both a fixed-link matrix lower bound and the class-based scalar bound. The identity

\[
C_\ell=C_\ell W_L^\dagger W_L,
\qquad N_{ab}(D_j)=(C_\ell W_L^\dagger)X_{\ell,\omega}
\]

gives a positive information bound for a complete window with at least two affected suffix packets. The noncentral chi-square argument then bounds matched-template power and cumulative scan power over overlapping windows through event inclusion.

The resulting advantages are an explicit short-window guarantee for every supported transition and an information-based explanation of the detector's power under the specified Gaussian model. Markov weighting preserves this guarantee and raises three-packet detection by 2.85 percentage points in the main study, with a paired 95% interval of [2.41, 3.30]. Its attack-window average MSE gain is small. The manuscript states these separate effects and the conditions required for each.

## R3.5

> Watermarking novelty. The differences between the proposed multiplicative watermarking and existing schemes are not sufficiently emphasized. A clear comparison is needed.

**Response**

We have organized the comparison by matrix family, temporal mechanism, design objective and theoretical conclusion. The axial matrices belong to the existing signed-permutation family. The design addressed here is their orientation and transition support for a uniform residual margin over noncommuting output dynamics. Theorem 1(b) specifies four proper planar rotations, all twelve non-self transitions and the output-dynamics uncertainty class. Theorem 2 then connects the resulting margin to whitened information for the realized key sequence.

The revised contribution list follows these statements. It presents residual geometry and worst-case margin design, the finite-window information and detection link, and margin-preserving weighting with distributed-estimation validation. The text describes the conditional entropy as a scheduler design quantity and states the separate assumptions on the attacker's information. The simulation section includes orientation comparisons that show the limits of average-performance interpretations.

## R5.3

> This paper provides many derived formulas, some of which appear very similar to existing methods. What are the specific difficulties in the derivations?

**Response**

The revised presentation attributes the parity projection, least-squares GLRT and noncentral chi-square calculation to established detection theory. The principal algebraic derivation is the class-wide minimax and uniqueness argument for the map ​\(R_bD-DR_a\). It first identifies rank loss for rotations with sine values of the same sign using an anisotropic dynamics family. The scalar member of the class then supplies the circular-gap upper bound, with equality determining the axial set. The proof explicitly records the role of unrestricted anisotropy.

The information derivation requires an additional row-space argument. Output closure makes the two-block extractor annihilate the observability matrix. The complete parity whitener has the corresponding kernel, yielding the Moore–Penrose identity used above. This transfers the singular-value bound into a matched information bound. The overlap calculation uses the inclusion of each candidate exceedance in the cumulative scan event and therefore accommodates shared observations across windows.

Section 3's state-count calculation is presented as a short design explanation based on the finite-support entropy bound. The probability weighting also has a narrower empirical role. In each of the three tested information models the criterion increases throughout its feasible interval and selects the upper endpoint. The revised text presents that outcome directly.

## 投稿前仍需关闭的证据项

八篇全文已完成机制与定理级核对。当前仍需持续关注新发表的直接相关结果，并在正式投稿前更新检索。现有基线中，周期四态循环是对照编码，不等同于 Ding 的准备阶段加周期编码全方法；Fibonacci 对照保留来源检测器，其余统一检测对照是为隔离编码效应而构造。该边界已在修订稿中说明。综合判断为 B，即存在可辩护但依赖明确条件的理论增量。[逐篇全文状态及审查表](watermark_novelty_audit.md)

本轮未找到原始 Associate Editor 信和完整 reviewer package，只能逐条闭环此前留存的 R1.2、R2.2、R3.5、R5.3 四条意见。REVIEW_CLOSURE_MATRIX.md 将其他审稿意见覆盖标为未闭合，避免把缺失的原始材料当成已核对。
