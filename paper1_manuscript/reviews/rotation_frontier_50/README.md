# P1 rotation frontier and 50-node GLRT validation

## Conclusion

Four-state axial switching has a defensible but scoped analytic role. For distinct proper planar rotations and the unbounded symmetric-part dynamics class, it is the unique reachable balanced maximizer of the worst two-packet geometric margin and lower closed-disk successor quantile over \(1/3<q\le1/2\), when the criterion weights the two quantities equally. The theorem is geometric. It does not assert a general maximizer of finite-window information, statistical detection, or estimation quality.

The frozen main13 experiment does not support waveform-independent detection superiority. At matched pathwise FAR, U is below B by 12.51 percentage points and below T by 5.17 points on the original waveform. On the preregistered alternating-sign waveform, U is above B by 10.48 points and above T by 6.70 points. Paired 95% intervals exclude zero and retain these signs with threshold recalibration. Alternate-waveform estimation tails expose substantial costs for B, F and U. The absolute information objective has a boundary supremum, while the two relative-retention alternatives have different interior roots.

## Frozen identities

- Public repository anchor: 8f13bdcbfc9a75078af5ac9dd1fc77084196c1f9.
- Inspected development parent: a1d329e4c8ed1a1a86399eda649c237e1f497f47.
- Local analysis is isolated from existing paper trees. The phase commits are local records. The published branch must use a clean history rooted only at the public anchor.
- Main13 PDF SHA-256: 710de49b07adc935767c7de7f5901b2339dbc2b8caeaa4501293aff1d9ae31ec.
- Main13 platform NPZ SHA-256: 68c5884de284c81e83bd3d987483da39f049f19e84b1527f44d3ea29c6258647.
- P1 budget attachment was not present in the provided attachment or searched worktree. The separately locked public arrays and source were used as input.

## Contents

PROOF_AUDIT.md gives the exact edge infimum, finite-support covering, equality scope, quantile interval, last-packet inclusion and conditional-probability argument. COUNTEREXAMPLES.md records triangle, sparse-support, rotated-codebook and scan-interface counterexamples. DESIGN.md reconstructs the main13 objective and proves endpoint monotonicity through the quadratic matrix coefficients. PLATFORM_AUDIT.md documents frozen input hashes, estimator recurrence, startup whitening, practical detection thresholds and the position-only model. RESULTS_REPORT.md, CLAIM_MATRIX.md and ERRATA.md provide empirical results, permitted claims and the historical main13 audit.

SOURCE_INDEX.json records source paths, byte hashes, Git blob IDs and imported array shapes. CONFIRM_LOCK.json fixes confirmation methods, probabilities, sources and seed namespace. THRESHOLDS.json contains the 11 independently calibrated thresholds. The compact directory contains compressed per-trial confirmation/development arrays and health maxima. The tables directory has main, paired, tail, bound, calibration, historical and sensitivity results. The figures directory contains PDF, SVG and PNG versions. No saved physical state/noise trajectories, private worktree or prior manuscript history is included.

## Reproduced data

- Frozen replay: 768 old 50-node trajectories. All alarms match the archived reference. The normalized independent score discrepancy is at most 1.55e-15 at the audited times. Maximum five-receiver MSE discrepancy is \(1.78\times10^{-10}\).
- New main confirmation: 8,192 health calibration paths, 8,192 independent health validation paths and 1,024 paths per each of six direction/onset cells, or 6,144 paired physical trajectories. Each trajectory was run under two fixed waveform forms and 11 coding/detector arms.
- Main health validation FAR is 4.52%–5.15% across arms. The per-arm exact binomial interval appears in tables/confirm_health.csv.
- Main contrasts use the physical path as paired unit, with 10,000 within-cell bootstrap replicates. A separate 2,000-replicate bootstrap resamples health calibration paths and attacked paths to propagate threshold variation.
- Window/amplitude sensitivity has 4,096 calibration and 4,096 validation paths per window/variant and 256 attacks per scene. A position-only four-dimensional test has 4,096 calibration and 4,096 validation paths, plus 256 trajectories for each of three initial-state templates.

## Resource and batching record

The 192-path, six-scene smoke took 1.17 s with eight workers. Measured parent-plus-child peak RSS was 728 MiB. Trial arrays use deterministic path-index seeds and atomic compressed batches of 16, 32 or 64. Smoke results were exactly identical across batch sizes 16, 32 and 64 and worker counts 3, 6 and 8. BLAS/OpenMP threads are fixed at one. The timing above covers the smoke workload. Confirm arrays total about 9 MiB. The package remains below GitHub's per-file limit.

## Replication

From repository root:

~~~powershell
uv run --python 3.13 --with numpy==2.5.5 --with scipy==1.18.1 --with matplotlib==3.11.2 --with mpmath==1.4.1 --with pytest --with psutil python paper1_manuscript/reviews/rotation_frontier_50/run.py verify
~~~

Run tests:

~~~powershell
uv run --python 3.13 --with numpy==2.5.5 --with scipy==1.18.1 --with matplotlib==3.11.2 --with mpmath==1.4.1 --with pytest pytest paper1_manuscript/reviews/rotation_frontier_50/tests -q
~~~

The runner accepts theory, platform, design, smoke, development, confirm, sensitivity, report, verify, or all. It resumes intact batches by protocol hash. New confirmation runs should use a new reserved namespace and protocol. Do not overwrite this frozen result set.

The public anchor includes a hash-pinned C scanner. On Windows, it compiles a temporary DLL using Visual Studio C tools; elsewhere it uses cc. Sensitivity includes separately calibrated 3/4/6/8/12-packet families. Full report generation reads compact arrays.

## Limitations

The confirmation covers the frozen synthetic network, the model-consistent 60-packet attack and one fixed alternating-sign stress waveform. This deterministic stress test does not represent every adaptive attacker. The direction-conditioned C(r) is a worst-background upper envelope, not a realized error probability. The Gaussian candidate calculation is a conservative maximum of single-candidate powers. The historical Fibonacci innovation result was read from its main13 audit record, not rerun here. Grid-codebook searches are finite and exploratory. This task did not alter the manuscript PDF or source.

## Checking the publication

From this directory, run the following commands with Python 3.13 in a clean checkout. The first command verifies the release bytes and reconstructs the core table. The full run writes derived outputs into the checkout.

~~~sh
uv run --python 3.13 --with-requirements requirements.txt python check_release.py
uv run --python 3.13 --with-requirements requirements.txt python run.py all --workers 6 --batch 32
~~~

The preregistered design summary carries a byte-level CRLF fingerprint. Its single binary Git attribute preserves that input across operating systems. Source and report text use LF in Git.
