"""Compare a Zhou-style multiplicative encoder under the common W5 GLRT."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_distribution

import run_unified_benchmark as benchmark

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "review_audit_20261210" / "zhou_multiplicative_adaptation"
TRIALS_PER_SCENE = 1024
POPULATION_TRIALS = 8192
BATCH = benchmark.BATCH
LAMBDA = 2.0
BETA_VARIANCE = 100.0
NORMALIZER = np.sqrt(LAMBDA**2 + 2 * LAMBDA * BETA_VARIANCE + 4 * BETA_VARIANCE**2)
TARGET_FAR = 0.05
THRESHOLD_RANK = int(np.ceil((POPULATION_TRIALS + 1) * (1 - TARGET_FAR)))


def encoder_matrices(count: int, ticks: int, links: int, seed: int) -> np.ndarray:
    generator = np.random.default_rng(seed)
    beta = generator.normal(
        scale=np.sqrt(BETA_VARIANCE),
        size=(count, ticks, links, 2),
    )
    outer = beta[..., :, None] * beta[..., None, :]
    identity = np.eye(2)
    return (LAMBDA * identity + outer) / NORMALIZER


def score_job(job):
    population, scene, batch, thresholds = job
    source, model, generate, estimator, ops, scheduler, policies = benchmark.setup()
    physical, uniforms = benchmark.base.input_batch(
        generate, model, population, scene, batch
    )
    senders = model.links[:, 1]
    raw = physical.y[:, :, senders]
    count, ticks, links, _ = raw.shape
    matrices = encoder_matrices(
        count,
        ticks,
        links,
        seed=724_001 + population * 100_000 + scene * 1_000 + batch,
    )
    weighted_keys = list(
        benchmark.key_matrices(
            uniforms, senders, scheduler, policies, population, scene, batch
        )
    )[-1]
    decoded = {}
    decoded["zhou"] = raw
    decoded["weighted"] = raw
    if population == 2:
        angle, onset = benchmark.SCENES[scene]
        waveform = 0.5 * source.rotated_raw_attack(model, angle)[0][50:110]
        stop = onset + 60
        zhou_attack = np.zeros_like(raw)
        weighted_attack = np.zeros_like(raw)
        attack_code = waveform
        zhou_attack[:, onset:stop] = np.einsum(
            "btlij,tlj->btli", matrices[:, onset:stop], attack_code
        )
        weighted_attack[:, onset:stop] = np.einsum(
            "btlij,tlj->btli", weighted_keys[:, onset:stop], waveform
        )
        decoded["zhou"] = raw + zhou_attack
        decoded["weighted"] = raw + weighted_attack

    scores = {
        "zhou": benchmark.base.frozen.exp.receiver.matched(
            decoded["zhou"], matrices, ops
        ),
        "weighted": benchmark.base.frozen.exp.receiver.matched(
            decoded["weighted"], weighted_keys, ops
        ),
    }
    maxima = {name: score[:, 5:].max(axis=(1, 2)) for name, score in scores.items()}
    result = {f"max_{name}": value for name, value in maxima.items()}

    if population == 1 and thresholds is not None:
        nominal = {}
        for name, score in scores.items():
            gate = score > thresholds[name]
            gate[:, :5] = False
            error = benchmark.five_node_error(
                estimator, model, physical, np.zeros_like(raw), gate
            )
            nominal[name] = error[:, 20:150].mean(axis=1)
        result["nominal"] = nominal

    if population == 2:
        _, onset = benchmark.SCENES[scene]
        rows = {}
        for name, score in scores.items():
            alarm = score > 0.0
            alarm[:, :onset] = False
            first_three = np.maximum.accumulate(
                (score[:, onset : onset + 3] > thresholds[name]), axis=1
            )
            gate = score > thresholds[name]
            gate[:, :5] = False
            estimate_mse = benchmark.five_node_error(
                estimator,
                model,
                physical,
                decoded[name] - raw,
                gate,
            )
            rows[name] = {
                "first_packet": first_three[:, 0].mean(axis=1),
                "second_packet": first_three[:, 1].mean(axis=1),
                "third_packet": first_three[:, 2].mean(axis=1),
                "onset_plus_2_mse": estimate_mse[:, onset + 2],
                "attack_mean_mse": estimate_mse[:, onset : onset + 60].mean(axis=1),
                "attack_recovery_mse": estimate_mse[:, onset + 60 : 150].mean(axis=1),
                "attack_path_mean_mse": estimate_mse[:, onset : onset + 60].mean(axis=1),
                "instantaneous_mse": estimate_mse,
                "decoded_energy_ratio": (
                    np.square((decoded[name] - raw)[:, onset : onset + 60]).sum(axis=(1, 2, 3))
                    / np.square(weighted_attack[:, onset : onset + 60]).sum(axis=(1, 2, 3))
                ),
            }
        result["attack"] = rows
    return result


def collect(pool, population: int, scene: int, n: int, thresholds=None) -> dict:
    jobs = [
        (population, scene, batch, thresholds)
        for batch in range(n // BATCH)
    ]
    batches = list(pool.map(score_job, jobs, chunksize=1))
    result = {
        name: np.concatenate([batch[f"max_{name}"] for batch in batches])
        for name in ("zhou", "weighted")
    }
    if population == 2:
        result["attack"] = {
            name: {
                key: np.concatenate([batch["attack"][name][key] for batch in batches])
                for key in batches[0]["attack"][name]
            }
            for name in ("zhou", "weighted")
        }
    if population == 1:
        result["nominal"] = {
            name: np.concatenate([batch["nominal"][name] for batch in batches])
            for name in ("zhou", "weighted")
        }
    return result


def stratified_paired_interval(values: np.ndarray, replicates: int = 5000):
    generator = np.random.default_rng(724_009)
    strata = np.array_split(values, 6)
    draws = np.empty(replicates)
    for index in range(replicates):
        draws[index] = np.concatenate(
            [stratum[generator.integers(0, len(stratum), len(stratum))] for stratum in strata]
        ).mean()
    return np.quantile(draws, [0.025, 0.975]).tolist()


def binomial_interval(successes: int, trials: int) -> list[float]:
    return [
        0.0 if successes == 0 else float(beta_distribution.ppf(0.025, successes, trials - successes + 1)),
        1.0 if successes == trials else float(beta_distribution.ppf(0.975, successes + 1, trials - successes)),
    ]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        calibration = collect(pool, population=0, scene=0, n=POPULATION_TRIALS)
        thresholds = {}
        for name, maxima in calibration.items():
            thresholds[name] = float(
                np.partition(maxima, THRESHOLD_RANK - 1)[THRESHOLD_RANK - 1]
            )

        main_thresholds = json.loads(
            (benchmark.OUTPUT / "THRESHOLDS.json").read_bytes()
        )
        if thresholds["weighted"] != float(main_thresholds["Weighted"]):
            raise AssertionError("Weighted threshold does not match the main benchmark.")
        validation = collect(
            pool, population=1, scene=0, n=POPULATION_TRIALS, thresholds=thresholds
        )
        validation_summary = {}
        for name in ("zhou", "weighted"):
            maxima = validation[name]
            false_alarms = int(np.count_nonzero(maxima > thresholds[name]))
            validation_summary[name] = {
                "trials": len(maxima),
                "false_alarms": false_alarms,
                "false_alarm_rate": false_alarms / len(maxima),
                "false_alarm_rate_95_exact_interval": binomial_interval(false_alarms, len(maxima)),
                "nominal_mse": float(validation["nominal"][name].mean()),
            }

        scene_results = []
        trial_attack_mean = {"zhou": [], "weighted": []}
        trial_onset_mse = {"zhou": [], "weighted": []}
        trial_recovery_mse = {"zhou": [], "weighted": []}
        trial_mse_time = {"zhou": [], "weighted": []}
        paired = {key: [] for key in (
            "first_packet",
            "second_packet",
            "third_packet",
            "onset_plus_2_mse",
            "attack_mean_mse",
            "attack_recovery_mse",
            "attack_path_mean_mse",
            "decoded_energy_ratio",
        )}
        for scene in range(6):
            result = collect(
                pool,
                population=2,
                scene=scene,
                n=TRIALS_PER_SCENE,
                thresholds=thresholds,
            )
            _, onset = benchmark.SCENES[scene]
            row = {"scene": scene, "direction_deg": benchmark.SCENES[scene][0], "onset": onset, "trials": TRIALS_PER_SCENE}
            for name in ("zhou", "weighted"):
                row[f"{name}_threshold"] = thresholds[name]
                for packet, field in enumerate(("first_packet", "second_packet", "third_packet"), start=1):
                    values = result["attack"][name][field]
                    row[f"{name}_packet_{packet}_rate"] = float(values.mean())
                for metric in ("onset_plus_2_mse", "attack_mean_mse", "attack_recovery_mse"):
                    row[f"{name}_{metric}"] = float(result["attack"][name][metric].mean())
                row[f"{name}_attack_observed_max"] = float(
                    result["attack"][name]["attack_path_mean_mse"].max()
                )
                trial_attack_mean[name].append(result["attack"][name]["attack_path_mean_mse"])
                trial_onset_mse[name].append(result["attack"][name]["onset_plus_2_mse"])
                trial_recovery_mse[name].append(result["attack"][name]["attack_recovery_mse"])
                trial_mse_time[name].append(result["attack"][name]["instantaneous_mse"])
            for key in paired:
                difference = np.asarray(
                    result["attack"]["zhou"][key], dtype=float
                ) - np.asarray(result["attack"]["weighted"][key], dtype=float)
                paired[key].extend(difference.tolist())
            scene_results.append(row)

    summary = {}
    for key, values in paired.items():
        array = np.asarray(values)
        summary[key] = {
            "zhou_minus_weighted_mean": float(array.mean()),
            "paired_95_interval": stratified_paired_interval(array),
        }
    pooled = {}
    for name in ("zhou", "weighted"):
        pooled[name] = {
            "first_packet_detection": float(
                np.mean([row[f"{name}_packet_1_rate"] for row in scene_results])
            ),
            "second_packet_detection": float(
                np.mean([row[f"{name}_packet_2_rate"] for row in scene_results])
            ),
            "third_packet_detection": float(
                np.mean([row[f"{name}_packet_3_rate"] for row in scene_results])
            ),
            "detection_0deg": float(
                np.mean([row[f"{name}_packet_3_rate"] for row in scene_results if row["direction_deg"] == 0.0])
            ),
            "detection_minus45deg": float(
                np.mean([row[f"{name}_packet_3_rate"] for row in scene_results if row["direction_deg"] == -45.0])
            ),
            "detection_plus45deg": float(
                np.mean([row[f"{name}_packet_3_rate"] for row in scene_results if row["direction_deg"] == 45.0])
            ),
            "nominal_mse": validation_summary[name]["nominal_mse"],
            "attack_window_mean_mse": float(
                np.mean([row[f"{name}_attack_mean_mse"] for row in scene_results])
            ),
            "attack_window_max_observed_path_mean": float(
                max(row[f"{name}_attack_observed_max"] for row in scene_results)
            ),
            "onset_plus_2_mse": float(
                np.mean([row[f"{name}_onset_plus_2_mse"] for row in scene_results])
            ),
            "k52_mse": float(
                np.mean([
                    row[f"{name}_onset_plus_2_mse"]
                    for row in scene_results
                    if row["onset"] == 50
                ])
            ),
            "recovery_mse": float(
                np.mean([row[f"{name}_attack_recovery_mse"] for row in scene_results])
            ),
        }
    protocol = {
        "purpose": "Zhou-style encoder adaptation under the common causal GLRT; not a reproduction of Zhou et al.'s KL detector or estimate-sharing interface.",
        "source_mechanism": "M_k = lambda I + beta_k beta_k^T, lambda=2, beta_k ~ N(0,100 I_2), independently sampled by link and time.",
        "energy_normalization": "Scale the code-domain attack by the analytic isotropic RMS factor sqrt(lambda^2 + 2 lambda sigma + 4 sigma^2); attack parameters remain independent of keys.",
        "nominal_interface": "Encode M_k^{-1} y and decode with M_k, so healthy decoded measurements and the estimator are unchanged.",
        "receiver": "The same eight-packet key-matched GLRT and the same five-receiver gated estimator for both encoders.",
        "target_trajectory_far": TARGET_FAR,
        "calibration_trials": POPULATION_TRIALS,
        "validation_trials": POPULATION_TRIALS,
        "attack_trials": 6 * TRIALS_PER_SCENE,
        "trials_per_direction_onset": TRIALS_PER_SCENE,
        "bootstrap": "5000 resamples stratified over the six direction-onset scenes.",
        "thresholds": thresholds,
        "validation": validation_summary,
        "main_protocol_match": {
            "physical_path_generator": "run_unified_benchmark.base.input_batch with the main namespace and population/scene/batch identifiers",
            "half_amplitude_scale": 0.5,
            "scoring_horizon": [5, 149],
            "attack_duration": 60,
            "weighted_threshold_matches_main": thresholds["weighted"] == float(main_thresholds["Weighted"]),
            "threshold_rule": "ascending order statistic ceil((n+1)*0.95)",
        },
        "paired_summary": summary,
        "pooled_comparison": pooled,
        "scene_results": scene_results,
        "limitations": [
            "This is a controlled encoder-mechanism ablation, not a full reproduction of Zhou et al.'s KL-divergence detector.",
            "The source method's original distributed estimate interface and attack design are not interchangeable with this measurement-sharing receiver.",
        ],
    }
    (OUT / "protocol_and_results.json").write_text(
        json.dumps(protocol, indent=2) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        OUT / "trial_fusion_metrics.npz",
        zhou_attack_mean=np.concatenate(trial_attack_mean["zhou"]),
        weighted_attack_mean=np.concatenate(trial_attack_mean["weighted"]),
        zhou_onset_mse=np.concatenate(trial_onset_mse["zhou"]),
        weighted_onset_mse=np.concatenate(trial_onset_mse["weighted"]),
        zhou_recovery_mse=np.concatenate(trial_recovery_mse["zhou"]),
        weighted_recovery_mse=np.concatenate(trial_recovery_mse["weighted"]),
        zhou_mse_time_by_scene=np.stack(trial_mse_time["zhou"]),
        weighted_mse_time_by_scene=np.stack(trial_mse_time["weighted"]),
    )
    with (OUT / "scene_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scene_results[0]))
        writer.writeheader()
        writer.writerows(scene_results)
    print(json.dumps(protocol, indent=2))


if __name__ == "__main__":
    main()
