# Final submission risk assessment

## Scientific position

The current evidence supports judgment B: a defensible theoretical increment under stated assumptions. The claimed uniqueness is limited to four distinct proper planar rotations, support on all twelve directed non-self transitions, output dynamics with a positive symmetric-part lower bound, and no anisotropy upper bound. Huang et al. 2026 is included as a direct boundary for partial-channel consensus coding. No claim is made for arbitrary orthogonal matrix sets, all state counts, bounded plant classes, or universal average-detection superiority.

The entropy condition is a scheduler randomness requirement. It is not a cryptographic security guarantee. Key secrecy, synchronization, and intact packet indices remain assumptions. The watermark consistency test is separate from sender authentication and does not replace a message authentication code.

The explicit fixed-link information matrix bound has been proved and exhaustively checked over the stated finite key sets and systems. It requires output closure, exact whitening, fixed temporally white noise covariances, and at least two affected suffix packets. Correlated or mismatched noise requires a different covariance derivation.

## Evidence and comparator limits

The Zhou multiplicative result is an encoder adaptation under the manuscript's GLRT and estimator. The periodic cycle is a reduced encoder ablation of Ding's method. The Fibonacci comparator retains a source-specific detector, but an exact source-interface reproduction has not been established. Therefore the experiments support controlled mechanism comparisons and do not establish complete-algorithm superiority over those papers.

The targeted amplitude, energy-normalization, missing-window, closed four-dimensional, and nonclosed finite-window results each retain their original protocols. The 10% packet-loss validation FAR interval lies above the 5% target, which is reported as a limitation.

## Review-cycle completeness

Four historical reviewer points, R1.2, R2.2, R3.5, and R5.3, were recoverable from the prior response draft and have manuscript evidence. The original Associate Editor letter and complete reviewer package were not available in the current workspace or attachment index. The full AE/all-reviewer closure requirement therefore remains open until those source documents can be checked.

## Release artifact

The final built manuscript is main_2_3_11.pdf. Its audit passes with 12 pages, six sections, ten subsections, seven figures, two tables, 34 references in first-use order, zero unresolved references, and no overfull horizontal boxes. The log contains one 1.41-point vertical box overflow at a page break without figure or text overlap. The separate audit JSON is review_audit_20261210/final_main_2_3_11/manuscript_check.json.

## Stop condition

Core watermark and detector development is complete for this iteration. Remaining work is submission verification against the original AE/reviewer package, if recovered, and any future literature update before submission.
