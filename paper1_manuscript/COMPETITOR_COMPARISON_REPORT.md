# Direct watermark comparison audit

## Zhou et al. (IEEE TAC, 2023)

The full text uses the estimate-sharing interface. The sender transmits

$$\Gamma_{j,k}=M_k^{-1}\hat x_{j,k},\qquad M_k=\lambda I+\beta_k\beta_k^\top,$$

and the receiver reconstructs the estimate after decoding. The paper's detector is a Kullback--Leibler divergence comparison for the received estimate residual. The analysis distinguishes an attacker that has not learned watermark parameters from one that has. Its objective and detector differ from the present packet-measurement parity GLRT.

The new experiment is explicitly a **Zhou-style multiplicative-encoder adaptation under a common detector**, not a reproduction of the original full algorithm. It uses the positive-definite matrix family with $\lambda=2$ and $\beta_{j,k}\sim\mathcal N(0,100I_2)$ independently over links and time. The authorized receiver inverts the same matrix used by the sender, so attack-free decoded measurements are unchanged. A code-domain injected waveform is scaled by $\sqrt{\lambda^2+2\lambda\sigma+4\sigma^2}$, the square root of the expected per-coordinate squared action of the random matrix for $\sigma=100$. The decoded attack energy is then matched in expectation to the weighted orthogonal control. Each method uses the same eight-packet GLRT, health population, trajectory-level maximum, and gated estimator. Key and physical noise remain independent of the prescribed attack parameters.

Calibration and independent health validation each use 2,048 trajectories. Each of six direction-onset scenes uses 256 paired attack trials. The calibrated thresholds are 21.663 for the multiplicative adaptation and 21.972 for weighted orthogonal switching. Independent validation gives 4.44% FAR (91/2,048, exact 95% interval [3.59%, 5.43%]) and 5.47% (112/2,048, [4.52%, 6.54%]), respectively. Both intervals include the 5% target.

| Quantity | Zhou-style adaptation | Weighted orthogonal |
|---|---:|---:|
| Mean first-packet detection | 56.38% | 38.09% |
| Mean second-packet cumulative detection | 77.80% | 94.47% |
| Mean third-packet cumulative detection | 90.04% | 100.00% |
| Attack-window mean five-receiver MSE | 0.05756 | 0.05661 |
| Mean of trial peak five-receiver MSE | 0.1782 | 0.1673 |

The paired weighted-minus-Zhou third-packet difference is 9.96 percentage points, with stratified paired 95% interval [8.53, 11.46]. The paired attack-window MSE difference (Zhou minus weighted) is 0.00095, interval [0.00085, 0.00105]. The paired trial-peak MSE difference is 0.01087, interval [0.00866, 0.01322]. Zhou-style multiplication improves first-packet detection in this setup, while its later cumulative detection and fusion results are lower. This is a receiver-interface adaptation under the present attack family. It does not establish superiority over the original KL-divergence method.

Reproduction command from the manuscript scripts directory:

uv run --python 3.13 --with numpy --with scipy --with mpmath python validate_zhou_multiplicative_adaptation.py

Raw protocol and scene-level results are in review_audit_20261210/zhou_multiplicative_adaptation/.

## Ding et al. (IJRNLC, 2024)

Ding's full method has a preparation stage that creates a finite sequence of encoded estimates and a periodic stage that reuses those estimates. The receiver uses a recursive decoder. The detection theorem assumes the encoding matrix is unstable and that the attack starts after preparation. The main paper's deterministic quarter-turn comparator retains only periodic switching. It does not reproduce Ding's recursive estimate encoding, preparation phase, or original attack interface. This comparator remains an encoding ablation.

## Baldoni et al. (IEEE Access, 2021)

Baldoni's method selects signed-permutation matrices according to its Fibonacci sequence and associated parameter/index updates. The source paper uses an innovation detector. The manuscript's Fibonacci comparator retains that detector and uses the archived encoder adaptation. It is the closest existing source-specific benchmark among the current controls. It still follows the local state-estimation interface used here and should be described as an adapted implementation unless every source parameter and communication assumption is matched.

## Fairness and scope

The common detector controls isolate how an encoding affects the same receiver, attack energy, physical trajectory, and scoring horizon. Separately calibrated trajectory-level thresholds target the same FAR. This is useful for mechanism comparison but does not replace reproductions of Zhou's KL detector or Ding's preparation-period scheme. The corresponding input/output interfaces differ, so their reported rates should not be interpreted as head-to-head evaluations of the complete source algorithms.

## Huang et al. (Automatica, 2026)

Huang et al. study partial-channel false-data injection against a distributed consensus estimator. Their defense combines a Euclidean-distance detector with invertible channel coding. Theorem 4 requires a channel matrix satisfying $\operatorname{rank}(I-M_{ij})=n$ to make the additional residual diverge for the source attack. Theorem 5 states that an attacker using an incorrect time-varying coding matrix cannot guarantee strict stealthiness. These are rank and matrix-mismatch conditions for a consensus residual. They do not give a uniform lower bound for $R_bD-DR_a$ over a dynamics class, a four-rotation minimax result, or a whitened finite-window information extraction. The full comparison is in HUANG2026_COMPARISON_REPORT.md.
