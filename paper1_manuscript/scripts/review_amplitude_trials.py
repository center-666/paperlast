"""Score the same physical trials with fixed initial and fixed total signal energies."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import json
from run_unified_benchmark import BATCH, SCENES, OUTPUT, base, setup, ROT
from analyze_review_benchmarks import stratified_paired_bootstrap
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "review_audit_20261210"


def evaluate(job):
    scene, batch = job
    source, model, generate, _, ops, _, policies = setup()
    physical, u = base.input_batch(generate, model, 2, scene, batch)
    angle, onset = SCENES[scene]
    senders = model.links[:, 1]
    # The physical scoring horizon and warm-up agree with the main run.
    end = onset + 3
    raw = physical.y[:, :end, senders]
    keys = ROT[base.scheduling.sample_codes(u[:, :end, senders], policies[1])]
    reference = source.rotated_raw_attack(model, 0)[0][50]
    archived = source.rotated_raw_attack(model, angle)[0][50:53]
    factor = np.linalg.norm(reference) / np.linalg.norm(archived[0])
    threshold = json.loads((OUTPUT / "THRESHOLDS.json").read_bytes())["Weighted"]
    values = []
    for multiplier in (0.25, 0.5, 1.0):
        for scale in (multiplier, multiplier * factor):
            decoded = raw.copy()
            decoded[:, onset:end] += (
                keys[:, onset:end] @ (scale * archived[..., None])
            )[..., 0]
            scores = base.frozen.exp.receiver.matched(decoded, keys, ops)
            values.append((scores[:, onset:end] > threshold).any(axis=1).mean(axis=1))
    return np.stack(values, axis=1)


def main():
    n = 256
    with ProcessPoolExecutor(max_workers=6) as pool:
        data = np.concatenate(
            list(
                pool.map(
                    evaluate, [(s, b) for s in range(6) for b in range(n // BATCH)]
                )
            )
        )
    data = data.reshape(6, n, 3, 2)
    for s in range(6):
        with np.load(OUTPUT / f"scene_{s}.npz") as old:
            np.testing.assert_array_equal(
                data[s, :, 1, 0], old["hits"][:n, -1].any(axis=1).mean(axis=1)
            )
    base.frozen.atomic_npz(OUT / "amplitude_trial_rates.npz", dict(rate=data))
    with (OUT / "amplitude_trial_rates.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "scale_relative_to_main",
                "protocol",
                "trials",
                "zero",
                "minus45",
                "plus45",
                "mean",
                "lo95",
                "hi95",
            ]
        )
        for i, scale in enumerate((0.5, 1.0, 2.0)):
            for j, name in enumerate(
                (
                    "fixed_total_energy_across_directions",
                    "fixed_initial_energy_across_directions",
                )
            ):
                x = data[:, :, i, j]
                lo, hi = stratified_paired_bootstrap(
                    list(x), replicates=10000, seed=761
                )
                writer.writerow(
                    [
                        scale,
                        name,
                        6 * n,
                        *x.reshape(3, 2, n).mean(axis=(1, 2)),
                        x.mean(),
                        lo,
                        hi,
                    ]
                )


if __name__ == "__main__":
    main()
