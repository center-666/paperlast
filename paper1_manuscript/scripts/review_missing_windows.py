"""Evaluate complete-window availability and early detection under packet loss."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from run_unified_benchmark import BATCH, SCENES, base, setup, ROT
from analyze_review_benchmarks import stratified_paired_bootstrap
import numpy as np
from scipy.stats import binomtest

OUT = Path(__file__).resolve().parents[1] / "review_audit_20261210"


def batch_result(job):
    pop, scene, batch = job
    source, model, generate, _, ops, _, policies = setup()
    phys, u = base.input_batch(generate, model, pop, scene, batch)
    senders = model.links[:, 1]
    keys = ROT[base.scheduling.sample_codes(u[:, :, senders], policies[1])]
    y = phys.y[:, :, senders].copy()
    onset = SCENES[scene][1]
    if pop == 2:
        fixed = 0.5 * source.rotated_raw_attack(model, SCENES[scene][0])[0][50:110]
        y[:, onset : onset + 60] += (keys[:, onset : onset + 60] @ fixed[..., None])[
            ..., 0
        ]
    scores = base.frozen.exp.receiver.matched(y, keys, ops)
    loss_draw = np.random.default_rng([20261210, 341, pop, scene, batch]).random(
        scores.shape
    )
    rows = []
    for loss in (0.0, 0.05, 0.1):
        # No score from a window with a missing report. Startup slots follow the
        # parent's initialization: k=5..7 uses reports 1..k, k>=8 uses k-7..k.
        arrived = loss_draw >= loss
        valid = np.zeros_like(arrived)
        for k in range(5, 150):
            valid[:, k] = arrived[:, max(1, k - 7) : k + 1].all(axis=1)
        observed = np.where(valid, scores, -np.inf)
        if pop < 2:
            rows.append(observed[:, 5:].max(axis=(1, 2))[:, None])
        else:
            rows.append(
                np.column_stack(
                    (
                        observed[:, onset : onset + 3].max(axis=1),
                        valid[:, 8:].mean(axis=(1, 2)),
                    )
                )
            )
    return np.stack(rows, axis=1)


def main():
    with ProcessPoolExecutor(max_workers=6) as pool:
        populations = []
        for pop in range(3):
            count = 256 if pop == 2 else 8192
            jobs = [
                (pop, s, b)
                for s in (range(6) if pop == 2 else [0])
                for b in range(count // BATCH)
            ]
            populations.append(
                np.concatenate(list(pool.map(batch_result, jobs, chunksize=2)))
            )
    cal, val, attack = populations
    results = []
    for i, loss in enumerate((0.0, 0.05, 0.1)):
        tau = base.frozen.cutoff(cal[:, i, 0])["threshold"]
        hits = int((val[:, i, 0] > tau).sum())
        trial_rate = (attack[:, i, :6] > tau).mean(axis=1).reshape(6, 256)
        if i == 0:
            intact = trial_rate
        lo, hi = stratified_paired_bootstrap(
            list(trial_rate - intact), replicates=10000, seed=573
        )
        results.append(
            dict(
                loss=loss,
                threshold=tau,
                far=hits / len(val),
                far_ci=list(binomtest(hits, len(val)).proportion_ci()),
                trials=1536,
                early3=trial_rate.mean(),
                difference_vs_intact=(trial_rate - intact).mean(),
                difference_ci=[lo, hi],
                valid_full_windows=attack[:, i, 6].mean(),
            )
        )
    base.frozen.atomic_json(OUT / "missing_window_rates.json", results)
    base.frozen.atomic_npz(
        OUT / "missing_window_trials.npz", dict(cal=cal, val=val, attack=attack)
    )


if __name__ == "__main__":
    main()
