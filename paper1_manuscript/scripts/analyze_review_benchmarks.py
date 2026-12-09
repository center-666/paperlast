"""Audit paired estimator evidence for the 2026-12-10 manuscript review."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
UNIFIED = ROOT / "results/unified_half_amplitude_20261208"
SATURATION = ROOT / "results/innovation_saturation_review"
DEFAULT_OUTPUT = ROOT / "review_audit_20261210"
METHOD_NAMES = [
    "unprotected",
    "passive parity",
    "Haar rotation",
    "diagonal signs",
    "periodic cycle",
    "Fibonacci permutation",
    "IID axial",
    "uniform no-repeat",
    "weighted no-repeat",
]
SCENES = [
    (0.0, 50),
    (0.0, 65),
    (-45.0, 50),
    (-45.0, 65),
    (45.0, 50),
    (45.0, 65),
]


def stratified_paired_bootstrap(
    scene_differences: list[np.ndarray],
    *,
    replicates: int,
    seed: int,
) -> tuple[float, float]:
    """Percentile interval for equally weighted, scene-stratified paired means."""
    rng = np.random.default_rng(seed)
    bootstrap_means = np.zeros(replicates)
    for differences in scene_differences:
        scene_means = np.empty(replicates)
        batch_size = 256
        for start in range(0, replicates, batch_size):
            stop = min(start + batch_size, replicates)
            indices = rng.integers(
                0, len(differences), size=(stop - start, len(differences))
            )
            scene_means[start:stop] = differences[indices].mean(axis=1)
        bootstrap_means += scene_means / len(scene_differences)
    low, high = np.quantile(bootstrap_means, [0.025, 0.975])
    return float(low), float(high)


def scene_attack_means(values: np.ndarray) -> list[np.ndarray]:
    result = []
    offset = 0
    for _, onset in SCENES:
        scene_values = values[offset : offset + 1024]
        result.append(scene_values[:, onset : onset + 60].mean(axis=1))
        offset += 1024
    return result


def main(output: Path, replicates: int) -> None:
    baseline_scenes = [np.load(UNIFIED / f"scene_{index}.npz") for index in range(6)]
    trace_by_scene = []
    for index, scene in enumerate(baseline_scenes):
        trace = scene["mse"]
        with np.load(
            ROOT / "results/sender_independent_phase" / f"scene_{index}.npz"
        ) as periodic:
            trace[:, 4] = periodic["mse"]
        trace_by_scene.append(trace)
    baseline_mse = np.concatenate(trace_by_scene, axis=0)
    saturation_attack = np.load(SATURATION / "attack.npz")
    saturated_mse = saturation_attack["mse"]
    ordinary_mse = saturation_attack["ordinary"]
    validation = np.load(SATURATION / "validation.npz")
    saturated_health = validation["mse"][:, 20:].mean(axis=1)
    ordinary_health = validation["ordinary"][:, 20:].mean(axis=1)

    if baseline_mse.shape != (6144, 9, 150) or saturated_mse.shape != (6144, 150):
        raise ValueError("Unexpected unified or saturation result dimensions.")
    if not np.array_equal(baseline_mse[:, 0], ordinary_mse):
        max_difference = float(np.max(np.abs(baseline_mse[:, 0] - ordinary_mse)))
        raise ValueError(
            f"Saturation trials do not replay the paired unprotected paths: {max_difference}"
        )

    saturated_attack_scenes = scene_attack_means(saturated_mse)
    # Rebuild method values by the same six-scene ordering used by the saturation runner.
    method_attack_scenes: list[list[np.ndarray]] = []
    for method in range(9):
        method_scenes = []
        for scene_index, (_, onset) in enumerate(SCENES):
            values = trace_by_scene[scene_index][:, method]
            method_scenes.append(values[:, onset : onset + 60].mean(axis=1))
        method_attack_scenes.append(method_scenes)

    rows = []
    onset_indices = np.concatenate(
        [
            np.arange(scene_index * 1024, (scene_index + 1) * 1024)
            for scene_index, (_, onset) in enumerate(SCENES)
            if onset == 50
        ]
    )
    for method, name in enumerate(METHOD_NAMES):
        trial_means = np.concatenate(method_attack_scenes[method])
        onset_mse = np.concatenate(
            [
                trace_by_scene[scene_index][:, method, 52]
                for scene_index, (_, onset) in enumerate(SCENES)
                if onset == 50
            ]
        )
        recovery_mse = np.concatenate(
            [
                trace_by_scene[scene_index][:, method, onset + 60 : 150].mean(axis=1)
                for scene_index, (_, onset) in enumerate(SCENES)
            ]
        )
        rows.append(
            {
                "method": name,
                "attack_window_mean": float(trial_means.mean()),
                "attack_window_max_observed": float(trial_means.max()),
                "onset_k52_mean": float(onset_mse.mean()),
                "recovery_mean": float(recovery_mse.mean()),
                "trials": int(len(trial_means)),
            }
        )
    saturation_trial_means = np.concatenate(saturated_attack_scenes)
    saturation_onset_mse = saturated_mse[onset_indices, 52]
    saturation_recovery = np.concatenate(
        [
            saturated_mse[
                scene_index * 1024 : (scene_index + 1) * 1024, onset + 60 : 150
            ].mean(axis=1)
            for scene_index, (_, onset) in enumerate(SCENES)
        ]
    )
    rows.append(
        {
            "method": "innovation saturation adaptation",
            "attack_window_mean": float(saturation_trial_means.mean()),
            "attack_window_max_observed": float(saturation_trial_means.max()),
            "onset_k52_mean": float(saturation_onset_mse.mean()),
            "recovery_mean": float(saturation_recovery.mean()),
            "trials": int(len(saturation_trial_means)),
        }
    )

    weighted_differences = [
        saturated - weighted
        for saturated, weighted in zip(saturated_attack_scenes, method_attack_scenes[8])
    ]
    passive_differences = [
        saturated - passive
        for saturated, passive in zip(saturated_attack_scenes, method_attack_scenes[1])
    ]
    saturation_vs_weighted_ci = stratified_paired_bootstrap(
        weighted_differences, replicates=replicates, seed=20261210
    )
    saturation_vs_passive_ci = stratified_paired_bootstrap(
        passive_differences, replicates=replicates, seed=20261211
    )
    onset_difference_scenes = [
        saturated_mse[scene_index * 1024 : (scene_index + 1) * 1024, 52]
        - trace_by_scene[scene_index][:, 8, 52]
        for scene_index, (_, onset) in enumerate(SCENES)
        if onset == 50
    ]
    saturation_vs_weighted_onset_ci = stratified_paired_bootstrap(
        onset_difference_scenes, replicates=replicates, seed=20261214
    )
    health_ratio_values = saturated_health / ordinary_health
    health_ratio_ci = stratified_paired_bootstrap(
        [health_ratio_values], replicates=replicates, seed=20261212
    )
    health_difference_ci = stratified_paired_bootstrap(
        [saturated_health - ordinary_health], replicates=replicates, seed=20261213
    )

    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "innovation_saturation_paired_comparison.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "method",
                "onset_k52_mean",
                "attack_window_mean",
                "attack_window_max_observed",
                "recovery_mean",
                "trials",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "status": "PASS",
        "baseline_trials": int(len(baseline_mse)),
        "scenes": SCENES,
        "pairing_check": "Saturation ordinary estimator is elementwise identical to the unified unprotected estimator on all 6144 trials.",
        "saturation_radius": 5.0,
        "calibration_trials": 8192,
        "independent_health_validation_trials": int(len(saturated_health)),
        "attack_trials": int(len(saturation_trial_means)),
        "bootstrap": {
            "method": "paired trial bootstrap stratified by direction and onset, 95% percentile interval",
            "replicates": replicates,
            "seed": 20261210,
        },
        "healthy_mse": {
            "ordinary_mean": float(ordinary_health.mean()),
            "saturation_mean": float(saturated_health.mean()),
            "paired_mean_difference": float(
                (saturated_health - ordinary_health).mean()
            ),
            "paired_mean_difference_ci95": list(health_difference_ci),
            "mean_ratio": float(health_ratio_values.mean()),
            "mean_ratio_ci95": list(health_ratio_ci),
        },
        "attack_window": {
            "saturation_mean": float(saturation_trial_means.mean()),
            "saturation_max_observed": float(saturation_trial_means.max()),
            "weighted_mean": float(np.concatenate(method_attack_scenes[8]).mean()),
            "weighted_max_observed": float(
                np.concatenate(method_attack_scenes[8]).max()
            ),
            "saturation_onset_k52_mean": float(saturation_onset_mse.mean()),
            "weighted_onset_k52_mean": float(
                np.concatenate(
                    [
                        trace_by_scene[scene_index][:, 8, 52]
                        for scene_index, (_, onset) in enumerate(SCENES)
                        if onset == 50
                    ]
                ).mean()
            ),
            "paired_saturation_minus_weighted_onset_k52_difference": float(
                np.mean(np.concatenate(onset_difference_scenes))
            ),
            "paired_saturation_minus_weighted_onset_k52_ci95": list(
                saturation_vs_weighted_onset_ci
            ),
            "paired_saturation_minus_weighted_mean_difference": float(
                np.mean(np.concatenate(weighted_differences))
            ),
            "paired_saturation_minus_weighted_ci95": list(saturation_vs_weighted_ci),
            "passive_mean": float(np.concatenate(method_attack_scenes[1]).mean()),
            "paired_saturation_minus_passive_mean_difference": float(
                np.mean(np.concatenate(passive_differences))
            ),
            "paired_saturation_minus_passive_ci95": list(saturation_vs_passive_ci),
        },
        "interpretation": (
            "This is a receiver-interface robust-fusion adaptation, not a reproduction of a cited full method. "
            "It has no alarm output. Compare estimation error only."
        ),
    }
    (output / "innovation_saturation_paired_comparison.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--replicates", type=int, default=20_000)
    arguments = parser.parse_args()
    main(arguments.output.resolve(), arguments.replicates)
