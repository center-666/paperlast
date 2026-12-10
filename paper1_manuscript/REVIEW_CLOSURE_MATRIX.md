# JFI review-closure matrix

## Source coverage

The workspace does not contain the original Associate Editor letter or the full reviewer package. A previous response draft records four known items, R1.2, R2.2, R3.5, and R5.3, together with an attachment SHA-256 and approximate row locations. The referenced source path jfi_reviewer_driven_research_20261115/review_items.json is absent from the current workspace and could not be recovered from the Codex attachment index. Therefore, this matrix closes the four recoverable items and marks the complete AE/all-reviewer audit as **not closed**. The original correspondence is required to complete that part without inventing review text.

## Recoverable reviewer items

| Item | Reviewer concern | Manuscript change or evidence | Status | Remaining limit |
|---|---|---|---|---|
| R1.2 | Multiplicative and switching watermarks already exist; distinguish the proposed method and compare related methods | Introduction now distinguishes Miao, Zhou, Ferrari, Ding, Baldoni, Gallo, Wang, and Ji by matrix mechanism, objective, and detector. Theorem 1 states its four-rotation and unbounded-anisotropy restrictions. A common-GLRT Zhou-style multiplicative adaptation is now reported in COMPETITOR_COMPARISON_REPORT.md. | Partly resolved | It is not a reproduction of Zhou's KL detector or estimate-sharing algorithm. Ding is represented by a periodic encoder ablation, not by the full preparation-stage method. |
| R2.2 | Explain the main technical difficulties and advantages relative to prior watermark results | Theorem 1 isolates ordered-pair dependence and the determinant rank-loss witness. Theorem 2 now gives an explicit fixed-link matrix information bound through the two-block extractor. Geometry experiments distinguish margin, finite-window information, and average detection. | Resolved for the stated model | All analytical bounds require output closure, exact whitening, fixed noise covariance, and the stated transition support. |
| R3.5 | Clarify the differences from existing multiplicative watermarking | The audit and revised Introduction compare matrix family, switching, encoded object, detector, goal, and theorem. The manuscript does not claim novelty for rotations, Markov coding, signed permutations, or switching in isolation. | Resolved for the reviewed literature set | A future directly equivalent theorem outside the eight audited papers would change the priority assessment. |
| R5.3 | Explain the specific derivation difficulty when formulas resemble existing methods | The revised response identifies the noncommuting ordered-pair residual minimax proof and the row-space/pseudoinverse step that transfers it to whitened information. Theorem 2's explicit covariance identity is independently checked. | Resolved for the derivations addressed | Standard GLRT and noncentral chi-square arguments remain based on established detection theory. |

## Additional technical concerns in the current task

| Concern | Evidence and location | Status | Remaining limit |
|---|---|---|---|
| Theorem 1 quantifiers and state count | THEOREM_FINAL_AUDIT.md; sections/03_scheduling_optimality.tex | Resolved | Uniqueness remains planar, four-state, all-twelve-edge, and unbounded-anisotropy only. |
| Fixed-noise whitened matrix bound | THEOREM_FINAL_AUDIT.md; sections/04_scanner_interface.tex; explicit_whitened_bound.csv | Resolved | Correlated or mismatched noise requires a new covariance operator. |
| Bounded anisotropy and orientation | figures/bounded_geometry_tradeoff.pdf and watermark_novelty_20261210/geometry_information_scan.csv | Resolved | The plotted diagonal slice is a deterministic diagnostic, not a representative distribution over all plants. |
| Attack amplitude | review_audit_20261210/amplitude_trial_rates.csv | Resolved from prior run | Uses 1,536 paired attack trials, fixed main threshold, and two distinct energy-normalization protocols. |
| Initial versus cumulative attack energy | Same CSV and sections/05_experiments.tex | Resolved from prior run | The protocols answer different normalization questions and cannot be collapsed into a single ranking. |
| High-dimensional output closure | Four-state model row in review_audit_20261210/explicit_whitened_bound.csv | Resolved for one archived closed model | This is one model instance, not a general numerical survey. |
| Nonclosed high-dimensional example | review_audit_20261210/nonclosed_finite_window_certificate.json and Proposition finite-window in section 2 | Resolved as a finite-window rank certificate | The analytic output-closed Theorem 2 does not apply. |
| Random packet loss | review_audit_20261210/missing_window_rates.json and EXPERIMENT_PROTOCOLS.json | Resolved for incomplete-window skipping | Full windows are scored only when complete. At 5% and 10% packet loss, valid-window rates are 66.44% and 43.23%; detection rates use the physical packet clock. |
| Authentication, synchronization, and attack information | Assumptions in sections/02_problem_and_detectability.tex | Resolved by explicit assumptions | The watermark does not replace a message authentication code; packet index integrity and synchronized keys are required. Adaptive attackers, seed compromise, and model mismatch are outside the stated probability bound. |

## Overall closure

The four recoverable JFI concerns have manuscript changes and evidence. The new task's specific mathematical and experimental questions are addressed in the accompanying reports. The complete review cycle, including the AE letter and any additional reviewer points, remains **not closed** until the original correspondence is available.
