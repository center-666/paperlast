# W5 History-Coupling Watermark Screen

This branch evaluates a development-stage screen against the read-only W5 worktree at commit b5d2bb9db633dc30a607a493ff4964fc30b9f5c3. The runner imports the existing W5 sender model, matched-GLRT implementation, templates, and common-G gains. It does not write to the W5 worktree or reuse split42 attack paths.

## Runtime

- Python 3.15.2
- NumPy 2.5.5
- SciPy 1.18.1
- NetworkX 3.7
- mpmath 1.3.0

From the repository root, execute run_screen.py in this order: smoke, health-scales, health-dev, development, calibrate, holdout, and prepare-lock. Then commit EVALUATION_LOCK_V2.json. The runner checks that the lock's code parent, branch, frozen-source hashes, pre-evaluation artifact hashes, and indexed lock blob match the current checkout before allowing evaluation.

EVALUATION_LOCK_FAILED_OUTPUT_ATTEMPT.json and EVALUATION_FAILURE_RECEIPT.json preserve the first evaluation batch, whose random values were generated but whose outputs failed before archiving. The corrected run replays that batch deterministically with the same seed and path IDs, and records the replay identity. It does not count the replay as additional independent sampling.

After committing the lock, run the evaluation stage and then the one-shot recovery stage. Their seed purposes are distinct. The six-cell main evaluation uses 160 paired paths per cell, and the one-shot recovery screen uses 64 per cell. Main evaluation output is checkpointed by scene and batch to path CSV, tick NPZ, and a hash receipt.

All generated data are written under the ignored results/ directory. Stages refuse to proceed when their required predecessor artifact is absent. The frozen W5 dependency is treated as read-only.
