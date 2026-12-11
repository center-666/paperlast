# Direct watermark comparison audit

## Zhou et al. (IEEE TAC, 2023)

The full text uses the estimate-sharing interface. The sender transmits

$$\Gamma_{j,k}=M_k^{-1}\hat x_{j,k},\qquad M_k=\lambda I+\beta_k\beta_k^\top,$$

and the receiver reconstructs the estimate after decoding. The paper's detector is a Kullback--Leibler divergence comparison for the received estimate residual. The analysis distinguishes an attacker that has not learned watermark parameters from one that has. Its objective and detector differ from the present packet-measurement parity GLRT.

The new experiment is explicitly a **Zhou-style multiplicative-encoder adaptation under a common detector**, not a reproduction of the original full algorithm. It uses $M_{j,k}=(2I+\beta_{j,k}\beta_{j,k}^{\top})/201.007$, with $\beta_{j,k}\sim\mathcal N(0,100I_2)$ independently over links and time. The authorized receiver decodes with the same matrix, preserving intact measurements. The attack waveform and scaling match the main half-amplitude protocol. Across 5,529,600 realized matrices, singular values range from 0.00995 to 16.957. Decoded attack energy is 0.9996 times the orthogonal control on average, with paired 95% interval [0.9909, 1.0083]. Both methods use identical physical trajectories, an eight-packet GLRT, the main scoring horizon, and the gated estimator.

Calibration and independent health validation each use 8,192 trajectories. Each of six direction-onset scenes uses 1,024 paired attack trials, matching the main benchmark. The calibrated thresholds are 21.63 for the multiplicative adaptation and 22.11 for weighted orthogonal switching. Independent validation gives 5.07% FAR (415/8,192, exact 95% interval [4.60%, 5.56%]) and 5.26% (431/8,192, [4.79%, 5.77%]), respectively.

| Quantity | Zhou-style adaptation | Weighted orthogonal |
|---|---:|---:|
| Mean first-packet detection | 19.69% | 34.12% |
| Mean second-packet cumulative detection | 35.92% | 57.39% |
| Mean third-packet cumulative detection | 48.67% | 85.89% |
| Attack-window mean five-receiver MSE | 0.05759 | 0.05664 |
| Observed maximum trial attack-window mean MSE | 0.08718 | 0.07299 |

The paired weighted-minus-Zhou third-packet difference is 37.23 percentage points, with stratified paired 95% interval [36.68, 37.73]. The paired attack-window MSE difference (Zhou minus weighted) is 0.00096, interval [0.00091, 0.00100]. Under this common half-amplitude protocol, the multiplicative adaptation does not outperform weighted switching on first-packet detection, three-packet detection, or the reported fusion means. This is still an encoder adaptation under the present receiver and attack family. It is not a reproduction of Zhou's original KL detector and does not establish a ranking against the full source algorithm.

Reproduction command from the manuscript scripts directory:

uv run --python 3.13 --with numpy --with scipy --with mpmath python validate_zhou_multiplicative_adaptation.py

The sampled singular-value audit is regenerated with `uv run --python 3.13 --with numpy python summarize_zhou_matrix_scale.py`.

Raw protocol and scene-level results are in review_audit_20261210/zhou_multiplicative_adaptation/.

## Ding et al. (IJRNLC, 2024)

Ding's full method has a preparation stage that creates a finite sequence of encoded estimates and a periodic stage that reuses those estimates. The receiver uses a recursive decoder. The detection theorem assumes the encoding matrix is unstable and that the attack starts after preparation. The main paper's deterministic quarter-turn comparator retains only periodic switching. It does not reproduce Ding's recursive estimate encoding, preparation phase, or original attack interface. This comparator remains an encoding ablation.

## Baldoni et al. (IEEE Access, 2021)

Baldoni's method selects signed-permutation matrices according to its Fibonacci sequence and associated parameter/index updates. The source paper uses an innovation detector. The manuscript's Fibonacci comparator retains that detector and uses the archived encoder adaptation. It is the closest existing source-specific benchmark among the current controls. It still follows the local state-estimation interface used here and should be described as an adapted implementation unless every source parameter and communication assumption is matched.

## Fairness and scope

The common detector controls isolate how an encoding affects the same receiver, attack energy, physical trajectory, and scoring horizon. Separately calibrated trajectory-level thresholds target the same FAR. This is useful for mechanism comparison but does not replace reproductions of Zhou's KL detector or Ding's preparation-period scheme. The corresponding input/output interfaces differ, so their reported rates should not be interpreted as head-to-head evaluations of the complete source algorithms.

## Huang et al. (Automatica, 2026)

Huang et al. study partial-channel false-data injection against a distributed consensus estimator. Their defense combines a Euclidean-distance detector with invertible channel coding. Theorem 4 requires a channel matrix satisfying $\operatorname{rank}(I-M_{ij})=n$ to make the additional residual diverge for the source attack. Theorem 5 states that an attacker using an incorrect time-varying coding matrix cannot guarantee strict stealthiness. These are rank and matrix-mismatch conditions for a consensus residual. They do not give a uniform lower bound for $R_bD-DR_a$ over a dynamics class, a four-rotation minimax result, or a whitened finite-window information extraction. The full comparison is in HUANG2026_COMPARISON_REPORT.md.
