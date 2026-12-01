# W5 History-Coupling Watermark Screen

This branch evaluates a development-stage screen against the read-only W5 worktree at commit b5d2bb9db633dc30a607a493ff4964fc30b9f5c3. The runner imports the existing W5 sender model, matched-GLRT implementation, templates, and common-G gains. It does not write to the W5 worktree or reuse split42 attack paths.

## Runtime

- Python 3.15.2
- NumPy 2.5.5
- SciPy 1.18.1
- NetworkX 3.7
- mpmath 1.3.0

From the repository root, execute run_screen.py in this order: smoke, health-scales, health-dev, development, calibrate, holdout, and prepare-lock. Then commit EVALUATION_LOCK.json. The runner checks that the lock's code parent, branch, frozen-source hashes, and indexed lock blob match the current checkout before allowing evaluation.

After committing the lock, run the evaluation stage and then the one-shot recovery stage. Their seed purposes are distinct. The six-cell main evaluation uses 160 paired paths per cell, and the one-shot recovery screen uses 64 per cell.

All generated data are written under the ignored results/ directory. Stages refuse to proceed when their required predecessor artifact is absent. The frozen W5 dependency is treated as read-only.
