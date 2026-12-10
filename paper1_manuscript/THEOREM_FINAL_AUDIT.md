# Theorem 1 and Theorem 2 final technical audit

## Theorem 1

The planar uniqueness claim is valid under the theorem's stated restrictions:

- The comparison set contains four distinct matrices in $SO(2)$.
- Every directed non-self transition is assigned positive probability.
- The dynamics class is $\mathcal D_\alpha=\{D:\operatorname{sym}(D)\succeq\alpha I\}$ with no upper bound on anisotropy.
- The maximized quantity is the minimum singular value of $R_bD-DR_a$, minimized over the dynamics class and supported transitions.

For the axial set, the transition classes reduce to $\pm2D$, mixed products whose singular values are $\sqrt2\,\sigma_{\min}(D)$, and $\pm(JD+DJ)$. The symmetric-part assumption gives $\sigma_{\min}(D)\ge\alpha$ and $\sigma_{\min}(JD+DJ)\ge2\alpha$. The scalar member $D=\alpha I$ attains $\sqrt2\alpha$ on mixed transitions. A self-transition has zero margin at this same scalar matrix.

For uniqueness, the determinant witness $D_t=\alpha\operatorname{diag}(1,t)$ becomes singular for an allowed ordered pair when two nonzero rotation sines have the same sign. Positive margin therefore requires both $I$ and $-I$. At $D=\alpha I$, the minimum pair margin is bounded by twice the sine of the smallest half-gap between four angles. The circular-gap bound gives $\sqrt2\alpha$, with equality only at four equal quarter-circle gaps. Since the set contains $I$, equality identifies the axial set up to relabeling.

This does not prove optimality among arbitrary orthogonal matrices, improper rotations, other cardinalities, restricted transition graphs, or a dynamics class with bounded anisotropy. Theorem 1(a)'s even-dimensional sufficient guarantee and part (b)'s two-dimensional uniqueness are distinct statements.

For an $M$-state no-self-transition chain, each conditional distribution has support at most $M-1$, so $h\le\log_2(M-1)$. A requirement $h_{\min}\in(1,\log_2 3]$ excludes $M\le3$ and is feasible with four uniformly selected successors excluding the current state. With the manuscript's symmetric four-state chain, transition probabilities $p$ and $(1-p)/2$ make the transition matrix doubly stochastic, hence the stationary key distribution is uniform. The probability floor on both successor types preserves all twelve directed edges. Conditional entropy is a scheduler randomness criterion and does not imply cryptographic secrecy against an observer with side information.

## Theorem 2

For an output-closed link with temporally white, independent process and measurement noise, define the one-step parity residual

$$r_t=H_jw_t+\epsilon_{j,t+1}-D_j\epsilon_{j,t}.$$

Its covariance is

$$\Omega_j=H_jQH_j^\top+R_j^{\mathrm{noise}}+D_jR_j^{\mathrm{noise}}D_j^\top.$$

For the selector $C_\ell=[-D_j,I]$ on adjacent output blocks, $C_\ell O_L=0$. With the complete whitener $W_L=\Theta_L^{-1/2}Z_L$, orthonormal parity basis $Z_L$, and $W_L\Sigma_LW_L^\top=I$, the Moore--Penrose identities give

$$B_\ell=C_\ell W_L^\dagger,\qquad B_\ell B_\ell^\top=C_\ell\Sigma_LC_\ell^\top=\Omega_j.$$

Therefore $\|B_\ell\|_2^2=\lambda_{\max}(\Omega_j)$ for every candidate onset. Since $N_{ab}(D_j)=B_\ell X_{\ell,\omega}$ and $B_\ell^\top(B_\ell B_\ell^\top)^{-1}B_\ell$ is an orthogonal projector,

$$X_{\ell,\omega}^\top X_{\ell,\omega}\succeq N_{ab}(D_j)^\top\Omega_j^{-1}N_{ab}(D_j).$$

Combining this fixed-link matrix inequality with Theorem 1 gives

$$\lambda_{\min}(X_{\ell,\omega}^\top X_{\ell,\omega})\ge 2\alpha^2/\lambda_{\max}(\Omega_j).$$

The proof uses the full parity space, exact noise whitening, output closure, fixed noise covariance, and at least two affected suffix packets. If noises are temporally correlated, time-varying, or mismatched by the receiver, the displayed $\Omega_j$ formula and exact identity must be replaced with the covariance induced by the actual residual operator.

## Independent numerical validation

The validator enumerates all $4\cdot3^7=8{,}748$ eight-packet axial no-repeat words and all seven candidate onsets per word. It checks the covariance identity, the equality $\kappa_L^2=\lambda_{\max}(\Omega_j)$, positive semidefiniteness of the information matrix minus its matrix lower bound, and the minimum actual information eigenvalue.

| Model | Old scalar bound | Matrix bound | Minimum enumerated information |
|---|---:|---:|---:|
| 50-node link 1 to 0 | 0.719 | 0.724 | 0.999 |
| 50-node link 3 to 2 | 0.691 | 0.695 | 1.032 |
| 50-node link 16 to 15 | 0.666 | 0.669 | 1.004 |
| 50-node link 31 to 17 | 0.684 | 0.689 | 0.993 |
| 50-node link 49 to 14 | 0.979 | 0.980 | 1.327 |
| 50-node link 34 to 17 | 0.654 | 0.658 | 0.991 |
| Archived four-state output-closed model | 0.855 | 0.861 | 1.293 |
| $D=\operatorname{diag}(1,1.5)$ | 0.762 | 0.853 | 1.233 |
| $D=\operatorname{diag}(1,3)$ | 0.333 | 0.485 | 0.914 |
| $D=\operatorname{diag}(1,3+2\sqrt2)$ | 0.108 | 0.192 | 0.678 |
| Rotated anisotropy plus skew | 0.761 | 0.854 | 1.231 |

The numerical maximum relative error in $\kappa_L^2=\lambda_{\max}(\Omega_j)$ and the normalized covariance identity is below $10^{-7}$; all matrix-bound slacks are nonnegative up to floating-point tolerance $10^{-9}$. Full-window information can exceed the onset-local lower bound because unaffected prefix packets also inform the GLRT. The entries above are deterministic enumerations, not Monte Carlo estimates.

Reproduction command from the manuscript scripts directory: uv run --python 3.13 --with numpy --with scipy --with mpmath python validate_explicit_whitened_bound.py.

The CSV and JSON outputs are in review_audit_20261210/explicit_whitened_bound/.
