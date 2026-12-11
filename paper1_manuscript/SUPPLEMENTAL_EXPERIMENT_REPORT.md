# Targeted supplemental experiment report

## A. Bounded anisotropy

The deterministic scan varies $D=R_\psi\operatorname{diag}(1,t)R_\psi^\top+sJ$, measurement variance, and selected anisotropy levels. The new figure uses the diagonal slice $D=\operatorname{diag}(1,t)$ at isotropic noise. Its axial two-step margin remains $\sqrt2$ while the 45-degree-rotated margin declines to zero at $t=3+2\sqrt2$. Equal-energy, eight-packet information has a different ordering. At $t=1.5$ it is 0.502 axial versus 0.535 rotated. The figure and full CSV are generated from the same deterministic scan. These are selected model checks, not a probability distribution over engineering plants.

## B. Explicit whitened information bound

See THEOREM_FINAL_AUDIT.md. The independent script checks the fixed covariance identity and matrix Loewner bound over all no-repeat words on the six main links, one archived four-state output-closed model, and four geometric models. All tests pass to the stated numerical tolerances.

## C. Direct multiplicative-watermark adaptation

The Zhou-style positive-definite encoder was tested under the unified 8,192 calibration, 8,192 validation, and 6,144 half-amplitude attack protocol with the common GLRT and gated estimator. It is an encoder-mechanism adaptation. The original KL detector and estimate-sharing interface were not reproduced. See COMPETITOR_COMPARISON_REPORT.md and the raw protocol, JSON, scene CSV, and path-level MSE archive under review_audit_20261210/zhou_multiplicative_adaptation/.

The same main benchmark already includes a periodic-cycle encoder adaptation and a Fibonacci signed-permutation adaptation. The periodic source is method Periodic in review_audit_20261210/detection_table.csv and the independent-phase protocol in results/periodic_sender_phase_20261210/. The Fibonacci method uses its source-specific Kalman innovation detector in the unified controls output. Neither should be represented as a full reproduction of Ding et al.'s preparation-stage method. The Fibonacci adaptation is closer to the source detector, but its current communication and estimator interface still must be checked against the source paper before claiming exact reproduction.

## D. Low, medium, and high attack amplitude

The archived paired amplitude scan uses 1,536 physical trials from the main scenes, with scales 0.5, 1, and 2, under both fixed-total-energy and fixed-initial-energy normalization. It uses the main weighted threshold and paired stratified bootstrap intervals. At scale 0.5, pooled detection is 37.46% under fixed total energy and 6.94% under fixed initial energy. At scale 1, the corresponding rates are 85.54% and 83.01%. At scale 2 both reach 100% on this sample. These are empirical rates for the stated six-scene attack family.

## E. Initial energy versus cumulative energy

The same paired scan retains both protocols because they answer different questions. At scale 0.5, fixed cumulative energy makes the -45-degree direction saturate at 100%, while fixed onset energy gives 5.79%. At scale 1, the direction gives 100% under cumulative matching and 81.38% under onset matching. This difference is a consequence of the unstable plant's energy growth after onset, not an interchangeable normalization.

## F. Higher-dimensional closed and nonclosed systems

The four-dimensional, two-output closed model from the archived study is included in the explicit-bound validation. Its eight-packet scalar, matrix, and enumerated information minima are 0.855, 0.861, and 1.293. This is one model instance.

The nonclosed three-state/two-output example is governed by the finite-window rank criterion, not Theorem 2's output-closed analytic bound. Exhaustive enumeration of 8,748 axial no-repeat words gives full rank for every fully affected eight-packet design and minimum information eigenvalue 0.200. The reported relative output-closure residual is 0.064, so the example is explicitly not claimed to satisfy output closure.

## G. Missing-window scan

The current receiver's missing-window study skips every incomplete eight-packet window and preserves the physical packet clock. It does not impute missing data. With 1,536 attack trials per loss condition, complete-window availability is 66.44% at 5% loss and 43.23% at 10% loss. Three-packet detection on scored complete windows is 60.19% and 42.27%, versus 85.54% without loss. Independently calibrated validation FARs are 5.13% and 5.63%; the 10% loss interval lies above the 5% target. Thus synchronization is consistent when packet indices remain intact, while random loss causes substantial detection opportunity loss under this skip-window rule.

## Reproduction commands

Run from the manuscript scripts directory.

- Geometry matrix scan: uv run --python 3.13 --with numpy --with scipy python validate_explicit_whitened_bound.py
- Geometry figure: uv run --python 3.13 --with numpy --with matplotlib python plot_bounded_geometry_scan.py
- Zhou encoder adaptation: uv run --python 3.13 --with numpy --with scipy --with mpmath python validate_zhou_multiplicative_adaptation.py
- Manuscript audit: uv run --python 3.13 --with numpy --with scipy --with mpmath python audit_review_manuscript.py --job main_2_3_12 --output ../review_audit_20261210/final_main_2_3_12

Prior amplitude and packet-loss runs are immutable outputs in review_audit_20261210/amplitude_trial_rates.csv and review_audit_20261210/missing_window_rates.json, with their generating scripts and protocol in scripts/review_amplitude_trials.py, scripts/review_missing_windows.py, and review_audit_20261210/EXPERIMENT_PROTOCOLS.json.

## H. Two-state and complementary-measurement checks

The two-state ablation uses the same paired protocol. Deterministic alternation has zero conditional entropy, a two-step margin of $2\alpha$, and nearly identical three-packet detection to weighted four-state switching. Its early fusion MSE is lower in this fixed attack family. The result is a state-count and design-constraint check, not a universal performance ranking.

The archived four-dimensional certificate shows local rank 2, complementary stacked rank 4, and a one-step posterior trace reduction from 2.449 to 0.888. It establishes the information role of a neighbor measurement without asserting a new closed-loop stability theorem.
