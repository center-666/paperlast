# Two-state deterministic alternation ablation

The ablation compares deterministic $\{I,-I\}$ alternation with the frozen weighted four-state no-repeat policy. Both methods use the same six half-amplitude direction-onset scenes, 8,192 calibration trials, 8,192 independent health-validation trials, 6,144 paired attack trials, the same causal eight-packet GLRT, and the same gated estimator.

| Quantity | Two-state alternation | Weighted four-state |
|---|---:|---:|
| Conditional entropy (bits/step) | 0 | 1.535 |
| Worst two-step margin for $\alpha=1$ | 2.000 | 1.414 |
| Independent health FAR | 4.86% | 5.26% |
| Mean first-packet detection | 33.99% | 34.12% |
| Mean three-packet cumulative detection | 100.00% | 99.98% |
| Mean early three-packet fusion MSE | 0.07497 | 0.07953 |

The paired three-packet difference is small, with a two-state minus four-state 95% interval of [0.00, 0.05] percentage points under the physical-trial bootstrap. The early fusion MSE difference is -0.00456, with interval [-0.00516, -0.00400]. The fixed attack model therefore permits the deterministic alternator to perform as well or better on these metrics.

The ablation does not contradict the four-state design criterion. The two-state chain has zero conditional entropy and is excluded by the prescribed randomness requirement. The appropriate conclusion is that four states are the minimum feasible no-repeat support for the stated entropy threshold, while two-state alternation remains a valid deterministic comparator when that requirement is removed. Conditional entropy does not measure cryptographic secrecy.

The raw JSON and CSV are in `review_audit_20261210/two_state_ablation/`. The generating command is

`uv run --python 3.13 --with numpy --with scipy --with mpmath python scripts/run_two_state_ablation.py`
