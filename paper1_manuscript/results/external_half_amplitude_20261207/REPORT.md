# Three-Arm External Baseline Results

Run protocol hash `a9d3623150ac15c1446bc98679ba9070b77644b143cbee44ab33e9c4c95aa6e9`.

| Policy | Threshold | Holdout FAR (95% CI) | Three-packet detection (95% CI) | Mean MSE (95% CI) | Max MSE |
|---|---:|---:|---:|---:|---:|
| Baldoni sender-local adaptation | 21.962674 | 4.86% [4.40, 5.35]% | 69.81% [69.39, 70.21]% | 0.057663 [0.057468, 0.057901] | 0.557652 |
| Uniform no-repeat | 22.166215 | 5.15% [4.68, 5.65]% | 83.04% [82.69, 83.39]% | 0.056711 [0.056604, 0.056816] | 0.074820 |
| Weighted no-repeat | 22.107039 | 5.26% [4.79, 5.77]% | 85.89% [85.56, 86.23]% | 0.056637 [0.056530, 0.056742] | 0.072989 |

## Paired detection differences

| Comparison | Difference (pp) | 95% CI (pp) |
|---|---:|---:|
| Uniform no-repeat minus Baldoni sender-local adaptation | +13.23 | [+12.69, +13.78] |
| Weighted no-repeat minus Baldoni sender-local adaptation | +16.08 | [+15.57, +16.60] |
| Weighted no-repeat minus Uniform no-repeat | +2.85 | [+2.41, +3.30] |

## Saved outputs

- `PROTOCOL.json` records the seed namespace, codebook matrices, scheduler ranges, threshold rule, frozen decoder interface, and source hashes.
- `calibration_maxima.npz` and `holdout_maxima.npz` store pathwise threshold calibration and evaluation maxima.
- `scene_0.npz` through `scene_5.npz` store per-path attack scores, MSE, prior alarms, and transition counts.
- `HEALTH.csv`, `ARM_SUMMARY.csv`, `PAIRED_DIFFERENCES.csv`, and `PATHS.csv` contain the machine-readable reported results.
