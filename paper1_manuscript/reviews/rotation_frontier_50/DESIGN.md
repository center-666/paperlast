# Three-packet information design

The original definition uses the last three column blocks of the full eight-packet whitener. The output-state parameter is normalized by the sum of the three unencoded packet energies. The Cholesky factor used in the main13 source differs from a symmetric inverse square root by right multiplication by an orthogonal matrix. It gives the same eigenvalues and projection. The coded offset uses the forward rotation in the decoder.

The 36 non-repeating words have 16, 16 and 4 members with zero, one and two opposite transitions. Their within-group Gram means give \(K_0,K_1,K_2\). The expectation is \((1-p)^2K_0+2p(1-p)K_1+p^2K_2\). The middle sign changes the expectation through first-lag cross terms only. For uniform initial keys, the mean one-step rotation is \(-pI\). The first-lag terms are odd and the second-lag terms are even, giving \(M_-(p)=M_+(-p)\) by polynomial evaluation.

The wordwise loss \(X_-^\top(I-P_+)X_-\) is positive semidefinite for \(P_+=X_+X_+^\dagger\). This tests energy captured by the true-onset candidate of the original scanner. [Coefficients and derivative certificates](tables/design_coefficients.json)

The affine matrix derivative is uniformly positive for \(M_+\), with minimum eigenvalue 0.34733336, and uniformly negative for \(M_-\) and the mismatched projection information, with maximum eigenvalues −0.38822598 and −0.17128728. The eigenvalue bounds are checked for each sender at both endpoints. Convex combinations extend the signs over the interval. The absolute two-waveform objective has supremum 0.5347527612 as \(p\downarrow0\), with no maximizer for \(0<p<1/2\). At zero the graph has two successors and lower half quantile zero. On \([0.10,0.45]\) and \([1/3,0.45]\) the absolute criterion selects the lower endpoint. The first closed interval follows from imposed atom bounds \([0.05,0.45]\). The second adds the preference that the opposite transition have at least the probability of either side.

| \(p\) | \(\Phi_+\) | \(\Phi_-\) | \(\Psi_-\) |
|---:|---:|---:|---:|
| 0 (limit) | 0.534753 | 0.534753 | 0.177032 |
| \(1/3\) | 0.659646 | 0.400809 | 0.110221 |
| 0.45 | 0.701221 | 0.351791 | 0.089132 |
| 0.5 (reference) | 0.718699 | 0.330443 | 0.080459 |

The separately normalized objectives have positive denominators. The normalized positive target strictly increases and the second normalized target strictly decreases. Each pair changes order across the closed reference interval and crosses once. Root solving gives R at \(p=0.20149909414674463\) with retention 0.850610, and D at \(p=0.1497399842566661\) with retention 0.823679. Internal solutions pertain to the relative retention objective.

At \(p=0.45\), the worst-sender minima are 0.351791 for negative-waveform full white information and 0.089132 for the same true-onset candidate. The quotient of these two minima is descriptive. [Full precision](tables/design_objective_summary.json) · [Objective plots](figures/information_objectives.pdf) · [Empirical contrasts](tables/secondary_contrasts.csv)
