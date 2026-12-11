# Huang et al. 2026 comparison

## Source

Huang et al., *Secure Distributed Consensus Estimation under False Data Injection Attacks: A Defense Strategy Based on Partial Channel Coding*, Automatica 184 (2026), Article 112701, DOI `10.1016/j.automatica.2025.112701`. The downloaded arXiv v1 is 15 pages, SHA-256 `EEDAB27D8DF9952C7F6FCE84C1EE959756597FB0BE834B4CDA320EA3E2CA9F01`.

## Mechanism and detector

Huang et al. use a distributed consensus estimator in which each node broadcasts its state estimate. Two residual families are formed from local innovation-type information and local-neighbor estimate differences. The attack tampers with selected directed communication channels. The coding defense encodes a transmitted estimate with an invertible matrix $M_{ij}^{-1}$ and decodes it with $M_{ij}$. The decoded attacked estimate contains the term $M_{ij}a_{ij}(k)$. The paper also considers a time-varying matrix generated from a shared seed and argues that the attacker cannot guarantee strict stealthiness while its estimated matrix differs from the true matrix.

The primary detector is a chi-square test on the distributed residuals. The paper's additional Euclidean-distance detector is used to address most vulnerabilities before coding is invoked. Its channel-allocation procedure minimizes the number of encoded channels subject to rank conditions. The attack model is partial-channel false-data injection against a consensus estimator, with unstable modes and graph-level reachability conditions.

## Theorem 4 and Theorem 5

Theorem 4 states a sufficient coding condition for the attack sequence that bypasses both Huang's residual detectors and diverges the estimation error. If the attacked channel has a coding matrix satisfying $\operatorname{rank}(I_n-M_{ij})=n$, the residual induced by the additional coding detector diverges as the attack amplitude grows. This is a rank condition on one channel's coding matrix for the source estimator and residual, not a lower bound on a two-step input-to-residual singular value over a dynamics class.

Theorem 5 considers an attacker that redesigns the attack using an estimated time-varying matrix $\widetilde M_{ij}(k)$. If $\widetilde M_{ij}(k)\ne M_{ij}(k)$, the attacker cannot guarantee strict stealthiness under Huang's detector. The proof concerns mismatch between the true and estimated coding matrix. It does not optimize a finite rotation set, transition support, or Markov entropy subject to a worst-case singular-value objective.

## Difference from the present paper

| Dimension | Huang et al. | Present manuscript |
|---|---|---|
| Communication object | Distributed state estimates on selected consensus channels | Sensor measurements on monitored links |
| Coding family | General invertible $n\times n$ matrices, static or time-varying | Four energy-preserving planar rotations with no-repeat Markov support |
| Attack scope | Partial-channel FDI designed against two consensus residual families | Model-consistent link perturbations analyzed through the ordered pair $R_bD-DR_a$ |
| Main design question | Which channels to encode and whether matrix mismatch breaks stealthiness | Which four-state orientation and transition support maximize a uniform two-packet singular-value margin |
| Main theorem | Rank$(I-M_{ij})=n$ and mismatch-based non-stealth conditions | Class-wide minimax value $\sqrt2\alpha$ and axial uniqueness under four proper rotations, all twelve non-self transitions, and unbounded anisotropy |
| Statistical bridge | Chi-square residual detector in the consensus estimator | Full parity whitening, two-block extraction, finite-window information matrix, and matched-template GLRT bound |

There is mechanism overlap at the level of invertible synchronized coding and partial-channel attack protection. The two theorem statements do not solve the same optimization problem and do not establish the same result. Huang's paper is therefore a direct prior-art boundary for broad claims about coded distributed estimation, but it does not cover the present residual-geometry minimax theorem based on $R_bD-DR_a$.

The present manuscript's claims remain conditional. Huang's time-varying code secrecy argument also reinforces the need to state the key and packet-synchronization assumptions explicitly. Neither paper treats its coding mechanism as a replacement for cryptographic message authentication.
