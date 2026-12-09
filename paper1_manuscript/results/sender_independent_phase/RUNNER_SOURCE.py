"""Evaluate periodic coding with an independent random phase per sender."""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from run_unified_benchmark import BATCH, FUSION, METHODS, OUTPUT as UNIFIED, ROT, SCENES, base, five_node_error, setup


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results/periodic_sender_phase_20261210"
PHASE_STREAM = 7
BOOTSTRAP_REPLICATES = 20_000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_batch(job):
    population, scene, batch, threshold = job
    source, model, generate, estimator, ops, _, _ = setup()
    physical, _ = base.input_batch(generate, model, population, scene, batch)
    raw = physical.y[:, :, model.links[:, 1]]
    phase_rng = np.random.default_rng(
        [*base.NAMESPACE, 0, scene, population, batch, PHASE_STREAM]
    )
    phases = phase_rng.integers(0, 4, size=(BATCH, raw.shape[2]))
    ticks = np.arange(model.T)[None, :, None]
    keys = ROT[(phases[:, None, :] + ticks) % 4]
    keys = np.broadcast_to(keys, (*raw.shape, 2)).copy()

    displacement = np.zeros_like(raw)
    angle, onset = SCENES[scene]
    stop = onset + 60
    if population == 2:
        waveform = 0.5 * source.rotated_raw_attack(model, angle)[0][50:110]
        displacement[:, onset:stop] = (
            keys[:, onset:stop] @ waveform[None, ..., None]
        )[..., 0]

    score = base.frozen.exp.receiver.matched(raw + displacement, keys, ops)
    result = {"phases": phases}
    if population == 0:
        result["maxima"] = score[:, 5:].max(axis=(1, 2))
    elif population == 1:
        result["maxima"] = score[:, 5:].max(axis=(1, 2))
        trace = five_node_error(
            estimator, model, physical, displacement, score > threshold
        )
        result["nominal_mse"] = trace[:, 20:].mean(axis=1)
    else:
        trace = five_node_error(
            estimator, model, physical, displacement, score > threshold
        )
        result["mse"] = trace
        result["hits"] = score[:, onset:onset + 3] > threshold
        mean = np.einsum(
            "ejrm,bjem->ber", ops[8, False][0][:, -3:],
            displacement[:, onset:onset + 3],
        )
        from scipy.stats import ncx2
        result["template_power"] = ncx2.sf(
            threshold, 2, np.square(mean).sum(axis=-1)
        )
    return result


def paired_bootstrap(
    scene_differences: list[np.ndarray], *, seed: int
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    replicates = BOOTSTRAP_REPLICATES
    means = np.zeros(replicates)
    for differences in scene_differences:
        scene_means = np.empty(replicates)
        for start in range(0, replicates, 256):
            stop = min(start + 256, replicates)
            indices = rng.integers(0, len(differences), size=(stop - start, len(differences)))
            scene_means[start:stop] = differences[indices].mean(axis=1)
        means += scene_means / len(scene_differences)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(np.mean([v.mean() for v in scene_differences])), float(low), float(high)


def run_population(pool, population: int, scenes: tuple[int, ...], total: int, threshold):
    jobs = [
        (population, scene, batch, threshold)
        for scene in scenes
        for batch in range(total // BATCH // len(scenes))
    ]
    results = list(pool.map(run_batch, jobs, chunksize=1))
    return {
        key: np.concatenate([result[key] for result in results], axis=0)
        for key in results[0]
    }


def main(workers: int, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    parent = json.loads((UNIFIED / "RECEIPT.json").read_bytes())
    parent_protocol = json.loads((UNIFIED / "PROTOCOL.json").read_bytes())
    protocol = {
        "parent_unified_protocol_sha256": parent["protocol"],
        "runner_sha256": sha256(Path(__file__)),
        "method": "four-step axial periodic cycle with one independent uniform initial phase per monitored sender and trial",
        "phase_rule": "independent phase in {0,1,2,3} for each sender; deterministic quarter-turn increments thereafter",
        "phase_seed": "[20261207,904631,1,0,scene,population,batch,7]",
        "phase_stream": PHASE_STREAM,
        "calibration_trials": 8192,
        "independent_validation_trials": 8192,
        "attack_trials": 6144,
        "attack_conditions": [list(scene) for scene in SCENES],
        "threshold_rule": "parent benchmark trajectory maximum order statistic at 5% target, strict exceedance",
        "paired_physical_paths": True,
        "parent_backend_commit": parent_protocol["backend_commit"],
    }
    protocol_file = output / "PROTOCOL.json"
    if protocol_file.exists() and json.loads(protocol_file.read_bytes()) != protocol:
        raise ValueError("This result directory is already locked to a different protocol.")
    base.frozen.atomic_json(protocol_file, protocol)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        calibration = run_population(pool, 0, (0,), 8192, None)
        threshold = float(base.frozen.cutoff(calibration["maxima"])["threshold"])
        validation = run_population(pool, 1, (0,), 8192, threshold)
        attacks = [
            run_population(pool, 2, (scene,), 1024, threshold)
            for scene in range(len(SCENES))
        ]

    base.frozen.atomic_npz(output / "calibration.npz", calibration)
    base.frozen.atomic_npz(output / "validation.npz", validation)
    for scene, data in enumerate(attacks):
        base.frozen.atomic_npz(output / f"scene_{scene}.npz", data)

    validation_alarms = int(np.count_nonzero(validation["maxima"] > threshold))
    far_interval = binomtest(validation_alarms, len(validation["maxima"])).proportion_ci()
    periodic_detection_by_scene = []
    periodic_attack_mse_by_scene = []
    periodic_onset_by_scene = []
    periodic_recovery_by_scene = []
    periodic_template_power = []
    weighted_detection_by_scene = []
    weighted_attack_mse_by_scene = []
    weighted_onset_by_scene = []
    weighted_recovery_by_scene = []

    baseline_scenes = [np.load(UNIFIED / f"scene_{scene}.npz") for scene in range(6)]
    for scene, (_, onset) in enumerate(SCENES):
        periodic = attacks[scene]
        periodic_cumulative = np.maximum.accumulate(periodic["hits"], axis=1)
        periodic_detection_by_scene.append(periodic_cumulative)
        periodic_attack_mse_by_scene.append(
            periodic["mse"][:, onset:onset + 60].mean(axis=1)
        )
        if onset == 50:
            periodic_onset_by_scene.append(periodic["mse"][:, 52])
        periodic_recovery_by_scene.append(
            periodic["mse"][:, onset + 60:150].mean(axis=1)
        )
        periodic_template_power.append(periodic["template_power"].mean(axis=(0, 1)))

        weighted_hits = baseline_scenes[scene]["hits"][:, METHODS.index("Weighted")]
        weighted_detection_by_scene.append(
            np.maximum.accumulate(weighted_hits, axis=1)
        )
        weighted_mse = baseline_scenes[scene]["mse"][:, FUSION.index("Weighted")]
        weighted_attack_mse_by_scene.append(weighted_mse[:, onset:onset + 60].mean(axis=1))
        if onset == 50:
            weighted_onset_by_scene.append(weighted_mse[:, 52])
        weighted_recovery_by_scene.append(
            weighted_mse[:, onset + 60:150].mean(axis=1)
        )

    periodic_scene_rates = [values.mean(axis=(0, 2)) for values in periodic_detection_by_scene]
    weighted_scene_rates = [values.mean(axis=(0, 2)) for values in weighted_detection_by_scene]
    periodic_rates = np.stack([
        np.mean([periodic_scene_rates[index] for index in indices], axis=0)
        for indices in ((0, 1), (2, 3), (4, 5))
    ])
    weighted_rates = np.stack([
        np.mean([weighted_scene_rates[index] for index in indices], axis=0)
        for indices in ((0, 1), (2, 3), (4, 5))
    ])
    detection_difference = paired_bootstrap(
        [
            periodic_detection_by_scene[scene][:, 2].mean(axis=1)
            - weighted_detection_by_scene[scene][:, 2].mean(axis=1)
            for scene in range(6)
        ],
        seed=20261211,
    )
    mse_difference = paired_bootstrap(
        [
            periodic_attack_mse_by_scene[scene]
            - weighted_attack_mse_by_scene[scene]
            for scene in range(6)
        ],
        seed=20261212,
    )
    onset_difference = paired_bootstrap(
        [
            periodic_onset_by_scene[scene]
            - weighted_onset_by_scene[scene]
            for scene in range(3)
        ],
        seed=20261213,
    )

    periodic_mse_trials = np.concatenate(periodic_attack_mse_by_scene)
    weighted_mse_trials = np.concatenate(weighted_attack_mse_by_scene)
    summary = {
        "status": "complete",
        "protocol_sha256": sha256(protocol_file),
        "threshold": threshold,
        "validation_trials": int(len(validation["maxima"])),
        "validation_false_alarm_trials": validation_alarms,
        "validation_far": validation_alarms / len(validation["maxima"]),
        "validation_far_ci95_exact": [float(far_interval.low), float(far_interval.high)],
        "attack_trials": int(len(periodic_mse_trials)),
        "per_direction_three_packet_detection": {
            "0": float(periodic_rates[0, 2]),
            "-45": float(periodic_rates[1, 2]),
            "+45": float(periodic_rates[2, 2]),
        },
        "overall_three_packet_detection": float(periodic_rates[:, 2].mean()),
        "weighted_overall_three_packet_detection": float(weighted_rates[:, 2].mean()),
        "paired_detection_difference_periodic_minus_weighted": {
            "mean": detection_difference[0], "ci95": list(detection_difference[1:])
        },
        "attack_window_mean_mse": float(periodic_mse_trials.mean()),
        "attack_window_max_trial_mean_observed": float(periodic_mse_trials.max()),
        "weighted_attack_window_mean_mse": float(weighted_mse_trials.mean()),
        "paired_attack_window_mean_mse_difference_periodic_minus_weighted": {
            "mean": mse_difference[0], "ci95": list(mse_difference[1:])
        },
        "onset_k52_mean_mse": float(np.mean(np.concatenate(periodic_onset_by_scene))),
        "weighted_onset_k52_mean_mse": float(np.mean(np.concatenate(weighted_onset_by_scene))),
        "paired_onset_mse_difference_periodic_minus_weighted": {
            "mean": onset_difference[0], "ci95": list(onset_difference[1:])
        },
        "recovery_mse": float(np.mean(np.concatenate(periodic_recovery_by_scene))),
        "weighted_recovery_mse": float(np.mean(np.concatenate(weighted_recovery_by_scene))),
        "third_packet_true_onset_power_by_direction_0_minus45_plus45": np.asarray(
            periodic_template_power
        ).reshape(3, 2).mean(axis=1).tolist(),
        "bootstrap": {
            "unit": "paired physical trial, stratified across the six direction-onset conditions",
            "replicates": BOOTSTRAP_REPLICATES,
            "seed_root": [20261211, 20261212, 20261213],
            "confidence_level": 0.95,
        },
        "interpretation": (
            "The periodic sequence remains deterministic after its initial phase. "
            "This phase randomization is an interface-matched adaptation, not a full reproduction of the cited periodic method."
        ),
    }
    base.frozen.atomic_json(output / "SUMMARY.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    main(args.workers, args.output.resolve())
