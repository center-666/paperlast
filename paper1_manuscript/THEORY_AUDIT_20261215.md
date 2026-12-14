# Control-theoretic gate and estimation audit

## Scope and disposition

This audit checks the supplied 2026-12-15 note against the frozen 50-node model and its archived Monte Carlo results. Its linked six-page PDF was not present in the local attachments, so the note's event-symmetry lower bound and the associated numerical MSE intervals could not be checked line by line. The raw model, gain tables, threshold records, key-word archive, and trial summaries were available.

The archived alternating-sign sample means do fall within the numerical intervals quoted in the note. This is a consistency check only. Without the missing event construction, interval derivation, and node-17 calculation, it does not validate those bounds or the strict ordering inferred from them.

The following results were independently derived and reproduced without generating Monte Carlo trials:

1. A one-step GLRT admission bound for the frozen axial codebook.
2. A product bound across distinct scoring updates, under a fresh-key conditional-law assumption.
3. An admitted-channel-energy bound from the one-step probability.
4. A conservative finite-time mean-square estimation-error upper bound using the frozen gain tables and the error recursion.
5. Exact enumeration of legal 8-packet key words and comparison with the archived trial means.

No estimation-error lower bound or universal ranking of the policies is asserted. In particular, the note's proposed lower MSE bounds require a proof that handles the gate's dependence on the current and historical noise. The identity $\bigl(\|f+n\|^2+\|f-n\|^2\bigr)/2=\|f\|^2+\|n\|^2$ alone does not establish such a result for this sliding-window detector.

## One-step admission probability

Let $E_s$ select the last packet of the current window and set
\[
B_s=\Theta_s^{-1/2}Z_sE_s,\qquad c_s=\sigma_{\min}(B_s).
\]
For the last-onset candidate, the GLRT projects onto the range of $B_sM_{j,k}$. Since the key is invertible, this range does not depend on the current key. For a fixed background $h$ in the window and a possible current key $M_b$, the projected last-packet residual is
\[
z_b=h+B_sM_b\delta_k^{ij}.
\]
If two distinct axial keys $M_b,M_c$ both pass the GLRT, then $\|z_b\|,\|z_c\|\le\sqrt\tau$. Also, direct calculation gives
\[
(M_b-M_c)^\top(M_b-M_c)\succeq2I_2.
\]
Consequently,
\[
\sqrt2c_s\|\delta_k^{ij}\|
\le \|B_s(M_b-M_c)\delta_k^{ij}\|
=\|z_b-z_c\|
\le2\sqrt\tau.
\]
Thus, if $\|\delta_k^{ij}\|>\sqrt{2\tau}/c_s$, at most one allowed next key can pass. Conditional on the preceding key, the current physical terms, and the fresh-key law, its admission probability is no greater than the largest transition probability in that row.

The complete-window output-closure assumption makes $c_s>0$ for every $s\ge1$. If $Z_sE_su=0$, then the stacked output with a zero first block and last block $u$ lies in $\operatorname{im}(H_{0,s})$. Output closure and invariance of $\ker H_j$ imply that every block of this output is zero, including $u$. Therefore, $Z_sE_s$ has full column rank.

The conclusion assumes the receiver's current score contains no additional same-sender report that reveals the fresh key. If the current key is observed through another report, the stated row-probability bound need not hold. In the frozen test, an attack fixed independently of the keys meets the stated requirement.

## Repeated updates and admitted channel energy

Suppose there are $m$ distinct scoring updates and, at each update, the current attack and score background are fixed before the corresponding fresh key is drawn, conditional on the preceding history. Applying the one-step result successively gives
\[
\Pr(\text{all $m$ updates admit})\le p_{\mathrm{tr}}^m,
\]
where $p_{\mathrm{tr}}$ is the largest allowed one-step transition probability. Overlapping windows do not invalidate conditioning on the preceding history. Here $m$ counts separate detector updates. It does not count the seven key changes contained inside one eight-packet scoring window.

For a link with perturbation fixed before the fresh-key transition, let $a_{\rm th}=\sqrt{2\tau}/c_s$. Below this amplitude, bound the admission probability by one. Above it, use $p_{\mathrm{tr}}$. Splitting the expectation at this threshold yields
\[
\mathbb E[\varphi_{ij,k}\|\delta_k^{ij}\|^2]
\le p_{\mathrm{tr}}\mathbb E\|\delta_k^{ij}\|^2
+(1-p_{\mathrm{tr}})a_{\rm th}^2.
\]
This is an upper bound on admitted channel energy. It can grow with the attack energy.

## Mean-square estimation-error upper bound

For each retained-neighbor mask $\mathcal N$, write the estimator recursion as
\[
e_k^i=F_{i,\mathcal N}e_{k-1}^i+n_{i,k}(\mathcal N)+f_{i,k}(\mathcal N),
\]
where $n_{i,k}$ contains the process and sensor noise, and $f_{i,k}$ is the accepted attack input. Set
\[
\rho_i=\max_{\mathcal N}\|F_{i,\mathcal N}\|_2<1.
\]
For the fixed Gaussian noise model, define
\[
\eta_i^2=\sum_{\mathcal N}\mathbb E\|n_{i,k}(\mathcal N)\|^2.
\]
The mask is selected using current noisy data, so it can be correlated with $n_{i,k}$. Pointwise,
\[
\|n_{i,k}(\mathcal N_k)\|^2\le\sum_{\mathcal N}\|n_{i,k}(\mathcal N)\|^2,
\]
which gives $\|n_{i,k}(\mathcal N_k)\|_{L_2}\le\eta_i$ without an independence assumption.

For one attacked incoming link, use the maximum singular value of its neighbor gain and the admitted-energy bound above. For receiver 17, which has two attacked inputs, bound their joint admission probability by the Fréchet inequality
\[
\Pr(\varphi_1=1,\varphi_2=1)\le\min\{\Pr(\varphi_1=1),\Pr(\varphi_2=1)\}.
\]
This retains their shared physical process noise and avoids multiplying the two marginal probabilities. These estimates give a computable upper bound $a_{i,k}$ on $\mathbb E\|f_{i,k}\|^2$. Minkowski's inequality then yields
\[
\sqrt{\mathbb E\|e_k^i\|^2}
\le \rho_i\sqrt{\mathbb E\|e_{k-1}^i\|^2}+\eta_i+\sqrt{a_{i,k}}.
\]
Iteration gives a finite-time mean-square upper bound. A uniform bound follows when the attack energy is uniformly bounded. This argument gives no uniform long-term guarantee for an attack whose energy grows without bound.

## Deterministic enumeration on the frozen model

The independent script `scripts/verify_gate_mse_20261215.py` performs the following checks:

- Verifies hashes of the frozen platform and every archived confirmation array.
- Confirms that all 384 three-state and 8,748 four-state legal 8-packet words have a rank-two candidate template for each sender.
- Computes each candidate noncentrality from the full 8-packet whitening matrix. It bounds admission from above with one candidate's noncentral $\chi^2$ probability and from below with a union bound across the eight candidates, then averages over the exact stationary word probabilities.
- Combines the admission bounds with the actual gain tables, the covariance $Q=I_2$, $R_j=0.5I_2$, and the estimator recursion.
- Checks all six archived onset/direction cells against the resulting MSE upper bound.

No physical trajectory or key sequence was generated by this script. The archived evaluation contains 6,144 paired physical trials and is only used as a comparison. Its empirical means are not treated as theoretical guarantees.

| Policy | Admitted channel energy upper, model waveform | Admitted channel energy upper, alternating waveform | MSE upper, model waveform | MSE upper, alternating waveform | Archived alternating MSE mean |
|---|---:|---:|---:|---:|---:|
| Q0 | 0.3382 | 1.0621 | 0.1513 | 0.1714 | 0.0603 |
| T | 0.2534 | 2.1183 | 0.1487 | 0.1939 | 0.0658 |
| A10 | 0.3192 | 2.0573 | 0.1508 | 0.2111 | 0.0646 |
| U | 0.2826 | 16.2139 | 0.1497 | 0.5218 | 0.1368 |
| F | 0.2663 | 89.6552 | 0.1493 | 1.4697 | 0.6680 |

All 60 direction-onset cell means are below their corresponding upper bound in `results/gate_admission_bound_20261215/scenario_consistency.csv`. The bounds are conservative and do not establish that Q0, T, A10, U, or F is uniformly better than another policy. The alternating waveform increases the calculated admitted-energy upper bound for U and F substantially, while their archived sample means remain below those bounds.

## Reproduction and deliverables

From `paper1_manuscript`, run:

```powershell
uv run --python 3.13 --with-requirements reviews/rotation_frontier_50/requirements.txt python scripts/verify_gate_admission_bound_20261215.py
uv run --python 3.13 --with-requirements reviews/rotation_frontier_50/requirements.txt python scripts/verify_gate_mse_20261215.py
```

The outputs are stored in `results/gate_admission_bound_20261215/`, including per-link/per-time admission bounds, per-receiver/direction MSE upper bounds, archived-data consistency checks, and SHA-256 input/output records. The linked six-page note was not available locally, so its proposed MSE lower bounds and strict rankings remain unaudited and are not included in the manuscript.

The manuscript was rebuilt as `main_2_3_19.pdf`, with 14 pages, 34 bibliography entries, no unresolved references, and no overfull boxes. The build log still has eight `hyperref` author-metadata warnings and two underfull paragraph boxes. The final audit and reproducible outputs are saved on the branch `paper1-notation-revision-20261214` at `https://github.com/center-666/paperlast/tree/paper1-notation-revision-20261214`.
