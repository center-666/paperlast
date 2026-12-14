# Theory audit for the gate and estimation claims

## Scope

This audit checks the claims in the 2026-12-15 note against the frozen manuscript model and the available local platform records. The linked six-page PDF and its calculation script were not present in the local workspace. The numerical MSE intervals quoted in the pasted note therefore could not be independently reproduced.

## Results that follow from the current model

### One-step admission probability

For a valid full window, the last-onset GLRT template has range
\[
\operatorname{im}(\Theta_s^{-1/2}Z_sE_{\rm last}M_{j,k})
=\operatorname{im}(\Theta_s^{-1/2}Z_sE_{\rm last}),
\]
because the current key is invertible. Set
\[
c_s=\sigma_{\min}(\Theta_s^{-1/2}Z_sE_{\rm last}).
\]
When $c_s>0$, two distinct axial keys satisfy
\[
\|\Theta_s^{-1/2}Z_sE_{\rm last}(M_b-M_c)\delta\|
\ge \sqrt{2}c_s\|\delta\|.
\]
If both keys pass a score threshold $\tau$, their last-candidate projected residuals are each at most $\sqrt{\tau}$ apart from the common background. The triangle inequality bounds their separation by $2\sqrt{\tau}$. Hence, for
\[
\|\delta\|>\sqrt{2\tau}/c_s,
\]
at most one allowed next key can pass. Conditional on the previous key, the physical terms, and an attack chosen independently of the current key, the admission probability is at most the largest transition probability in that row. The full-rank condition follows from the manuscript's output-closure assumption when the window has at least two packets.

The local platform audit reports $\lambda_{\min}(J_L^\top J_L)$ between 0.312903 and 0.491509 and a frozen threshold of 22.1261807146. The corresponding strict threshold for an admission bound below one half is 9.48861 to 11.89224 in the audited channel-amplitude normalization. On the frozen 50-node waveform, this threshold is reached in packet 1 for $-45^\circ$, packets 13--16 for $0^\circ$, and packets 15--17 for $+45^\circ$. The resulting one-step bound is therefore informative early only in the strong $-45^\circ$ direction. These values are recorded in `reviews/rotation_frontier_50/PLATFORM_AUDIT.md`.

### Product bound across detector updates

The one-step conditional bound can be multiplied across distinct scoring times. If every one of $m$ scoring updates satisfies the amplitude threshold and the conditional transition law remains valid given the past, repeated conditioning gives
\[
\Pr(\text{all }m\text{ updates admit})\le p_{\rm tr}^{m},
\]
where $p_{\rm tr}$ is the largest one-step transition probability. Overlapping windows do not prevent this argument because each step is conditioned on the preceding history.

This exponent counts detector updates in a temporal sequence. It does not count the seven key switches contained in one eight-packet window. The pasted claim using an internal-window count $m_k$ needs an additional proof that the current acceptance event imposes a separate conditional constraint at each internal switch. The single terminal-candidate argument does not establish that implication.

### Admitted perturbation second moment

Let $a_{\rm th}=\sqrt{2\tau}/c_s$ and suppose the current channel perturbation is independent of the next key. Below the threshold, use the trivial admission bound one. Above it, use $p_{\rm tr}$. Splitting the expectation at $a_{\rm th}$ yields
\[
\mathbb E[\varphi\|\delta\|^2]
\le p_{\rm tr}\mathbb E\|\delta\|^2+(1-p_{\rm tr})a_{\rm th}^2.
\]
This is an upper bound on admitted channel energy. It does not provide a lower bound or a universal ranking of watermarks.

The archived alternating-sign experiment reports mean 60-step MSEs of 0.060305 for Q0, 0.065810 for T, 0.064626 for A10, 0.136832 for U, and 0.667976 for F. Each falls inside the corresponding interval quoted in the note.

| Policy | Proposed interval | Archived mean MSE |
|---|---:|---:|
| Q0 | 0.05326--0.07432 | 0.060305 |
| T | 0.05319--0.08950 | 0.065810 |
| A10 | 0.05345--0.09143 | 0.064626 |
| U | 0.10092--0.26778 | 0.136832 |
| F | 0.43936--1.06758 | 0.667976 |

This is a consistency check against existing data, not a verification of the interval derivation. The frozen review package passed its `run.py verify` check, and no new Monte Carlo trials were run.

## Claims withheld pending the missing derivation

1. The pasted table of per-link admitted-energy intervals and the strict ordering among A10, U, and F are not included in the local records and cannot be reproduced from the pasted summary alone.
2. The pasted lower MSE bound requires a derivation that handles the gate's dependence on the same measurement noise, the state-error history, and the receiver-17 sum of two attacked links. The identity for $\|f+n\|^2+\|f-n\|^2$ alone does not establish this bound.
3. The numerical separation of the proposed MSE intervals, and the resulting strict method rankings, remain unverified until the six-page derivation and its exact matrices or calculation script are available.
4. A finite-time MSE upper bound follows by combining the admitted-energy result with the finite gain table and the existing common-contraction recursion. A uniform bound still requires uniformly bounded attack second moments. The admission-energy inequality does not provide this for an attack whose amplitude grows without bound.

## Manuscript treatment

The revised manuscript includes the matrix-separation admission result, its conditional transition-probability bound, the correctly indexed repeated-update product bound, the admitted-energy upper bound, and a finite-time MSE upper bound through the estimator recursion. It does not include the unverified within-window exponent, the claimed MSE lower bound, or the strict numerical rankings from the unavailable note.

## Build check

`main.tex` compiled as `main_2_3_17.pdf` with `pdflatex`, `bibtex`, and three final `pdflatex` passes. The PDF has 14 pages, 34 bibliography entries, and no unresolved `??` references. The remaining log messages are author-metadata warnings from `hyperref` and underfull paragraph boxes; there are no overfull boxes or compilation errors.
