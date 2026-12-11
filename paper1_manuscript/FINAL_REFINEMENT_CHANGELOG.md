# Final refinement changelog

- Replaced the title, abstract, and Introduction with a six-part argument centered on the two-packet residual, its geometric guarantee, the noise-normalized information bridge, and the conditional estimation result. The abstract contains no network size or measured percentages.
- Reframed the first-layer design as a guarantee against structural two-packet cancellation. Added the diagonal anisotropy counterexample showing its whitened information can tend to zero while its unwhitened margin remains positive.
- Condensed the GLRT exposition to the residual-energy reduction, retaining the causal candidate scan, threshold calibration, and online algorithm.
- Kept two main theorem contributions and the conditional estimator-error proposition. Markov weighting is presented as an early-detection enhancement. The common contraction is stated only for the verified gain/mode family and bounded second-moment disturbances.
- Added Huang et al. 2026 to the literature comparison with volume 184 and clarified the difference between its partial-channel consensus rank conditions and this paper's rotation-set minimax problem.
- Updated the Zhou-style encoder adaptation with the unified 8,192 calibration, 8,192 independent validation, and 6,144 half-amplitude attack protocol. Added it to Table 1, Table 2, and Figure 6, and reported its matrix singular-value and decoded-energy scales.
- Renamed the periodic encoder control to “Deterministic four-state cycle” and removed its incorrect Ding citation. Added the innovation-saturation adaptation to Figure 6 so the plot matches Table 2.
- Disambiguated $F_{\mathcal N_i}$, $\Psi_{\mathcal R}$, and the weighted norm $\|\cdot\|_{P,2}$. Removed the auxiliary $B_\ell$ symbol from Theorem 2 and retained $R_j^{\mathrm{noise}}$ for covariance notation.
- Moved detailed amplitude, energy-normalization, loss, and four-dimensional certificates to the supplemental reports. Kept Figure 7's missed-alarm mechanism example before the References.

## Verification

The rebuilt main_2_3_12.pdf passes the manuscript audit with 12 pages, 6 sections, 34 references in first-use order, 7 figures, 2 tables, no unresolved references, and no overfull or underfull boxes. Huang's source volume is 184. Miao, Huang, and He DOI strings were checked against the archived references.

The requested 10–11 page target was not met. The manuscript remains 12 pages with the full 34-item reference list, two main result tables, seven figures, and the detailed source-adaptation comparison included. The complete bibliography and Figure 7 remain in the main PDF.
