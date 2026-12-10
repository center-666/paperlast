"""Paired two-state alternation versus four-state weighted switching."""

from __future__ import annotations

import csv
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import run_unified_benchmark as benchmark
from analyze_review_benchmarks import stratified_paired_bootstrap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "review_audit_20261210" / "two_state_ablation"
N_HEALTH = 8192
N_ATTACK_PER_SCENE = 1024
TARGET_FAR = 0.05
WEIGHTED_INDEX = 7


def matrices_for_codes(code: np.ndarray) -> np.ndarray:
    signs = np.where(code == 0, 1.0, -1.0)
    return signs[..., None, None] * np.eye(2)


def key_arms(uniforms, senders, scheduler, policies, scene, population, batch):
    count, ticks, _ = uniforms[:, :, senders].shape
    phase = (uniforms[:, 0, senders] >= 0.5).astype(np.uint8)
    time_parity = (np.arange(ticks)[None, :, None] % 2).astype(np.uint8)
    alternating = np.broadcast_to(phase[:, None, :], (count, ticks, len(senders))) ^ time_parity
    yield matrices_for_codes(alternating)

    codes = benchmark.base.scheduling.sample_codes(
        uniforms[:, :, senders], policies[1]
    )
    yield benchmark.ROT[codes]


def evaluate(job):
    population, scene, batch, thresholds = job
    source, model, generate, estimator, ops, scheduler, policies = benchmark.setup()
    physical, uniforms = benchmark.base.input_batch(
        generate, model, population, scene, batch
    )
    senders = model.links[:, 1]
    raw = physical.y[:, :, senders]
    count, ticks, links, _ = raw.shape
    blank = np.zeros_like(raw)
    angle, onset = benchmark.SCENES[scene]
    active = population == 2
    if active:
        waveform = 0.5 * source.rotated_raw_attack(model, angle)[0][50:110]
    maxima = np.empty((count, 2))
    if active:
        hit = np.zeros((count, 2, 3, links), dtype=bool)
        onset_mse = np.empty((count, 2, 3))

    for arm, matrices in enumerate(
        key_arms(uniforms, senders, scheduler, policies, scene, population, batch)
    ):
        displacement = blank.copy()
        if active:
            displacement[:, onset : onset + 60] = (
                matrices[:, onset : onset + 60] @ waveform[..., None]
            )[..., 0]
        score = benchmark.base.frozen.exp.receiver.matched(
            raw + displacement, matrices, ops
        )
        maxima[:, arm] = score[:, 5:].max(axis=(1, 2))
        if not active:
            continue
        alarm = score > thresholds[arm]
        alarm[:, :5] = False
        hit[:, arm] = alarm[:, onset : onset + 3]
        mse = benchmark.five_node_error(
            estimator,
            model,
            physical,
            displacement,
            alarm,
        )
        onset_mse[:, arm] = mse[:, onset : onset + 3]

    if active:
        return {"hit": hit, "onset_mse": onset_mse}
    return {"maxima": maxima}


def collect(pool, population: int, scene: int, trials: int, thresholds=None):
    jobs = [
        (population, scene, batch, thresholds)
        for batch in range(trials // benchmark.BATCH)
    ]
    batches = list(pool.map(evaluate, jobs, chunksize=1))
    if population != 2:
        return {"maxima": np.concatenate([batch["maxima"] for batch in batches])}
    return {
        key: np.concatenate([batch[key] for batch in batches])
        for key in ("hit", "onset_mse")
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source, model, generate, estimator, ops, scheduler, policies = benchmark.setup()
    with ProcessPoolExecutor(max_workers=6) as pool:
        calibration = collect(pool, 0, 0, N_HEALTH)["maxima"]
        thresholds = [
            float(benchmark.base.frozen.cutoff(calibration[:, method])["threshold"])
            for method in range(2)
        ]
        validation = collect(pool, 1, 0, N_HEALTH, thresholds)["maxima"]
        validation_rows = []
        for method, name in enumerate(("two_state_alternating", "weighted_four_state")):
            false_alarms = int(np.count_nonzero(validation[:, method] > thresholds[method]))
            validation_rows.append(
                {
                    "method": name,
                    "threshold": thresholds[method],
                    "trials": N_HEALTH,
                    "false_alarms": false_alarms,
                    "far": false_alarms / N_HEALTH,
                }
            )

        scene_rows = []
        paired_hits = []
        paired_early_mse = []
        for scene, (angle, onset) in enumerate(benchmark.SCENES):
            data = collect(pool, 2, scene, N_ATTACK_PER_SCENE, thresholds)
            cumulative = np.maximum.accumulate(data["hit"], axis=2)
            scene_difference = (
                cumulative[:, 0, 2].astype(float)
                - cumulative[:, 1, 2].astype(float)
            )
            scene_difference = (
                cumulative[:, 0, 2].any(axis=1).astype(float)
                - cumulative[:, 1, 2].any(axis=1).astype(float)
            )
            paired_hits.append(scene_difference)
            early_mse = data["onset_mse"].mean(axis=2)
            paired_early_mse.append(early_mse[:, 0] - early_mse[:, 1])
            scene_rows.append(
                {
                    "scene": scene,
                    "direction_deg": angle,
                    "onset": onset,
                    "trials": N_ATTACK_PER_SCENE,
                    "two_state_packet1": float(data["hit"][:, 0, 0].mean()),
                    "four_state_packet1": float(data["hit"][:, 1, 0].mean()),
                    "two_state_cumulative3": float(
                        cumulative[:, 0, 2].any(axis=1).mean()
                    ),
                    "four_state_cumulative3": float(
                        cumulative[:, 1, 2].any(axis=1).mean()
                    ),
                    "two_state_early3_mean_mse": float(data["onset_mse"][:, 0].mean()),
                    "four_state_early3_mean_mse": float(data["onset_mse"][:, 1].mean()),
                }
            )

    hit_ci = stratified_paired_bootstrap(
        paired_hits, replicates=10000, seed=2026121101
    )
    mse_ci = stratified_paired_bootstrap(
        paired_early_mse, replicates=10000, seed=2026121102
    )
    result = {
        "status": "paired validation complete",
        "protocol": {
            "attack_trials": N_ATTACK_PER_SCENE * len(benchmark.SCENES),
            "trials_per_direction_onset": N_ATTACK_PER_SCENE,
            "health_calibration_trials": N_HEALTH,
            "independent_health_validation_trials": N_HEALTH,
            "target_far": TARGET_FAR,
            "receiver": "same eight-packet causal key-matched GLRT and gated estimator",
            "attack": "same six-scene half-amplitude model-consistent waveform",
            "paired_physical_paths": True,
            "two_state_keys": "uniform initial phase, then deterministic I,-I alternation per sender",
            "four_state_keys": "frozen weighted no-repeat Markov policy",
            "conditional_entropy_bits_per_step": {
                "two_state_alternating": 0.0,
                "weighted_four_state": float(
                    -benchmark.base.P_WEIGHTED * np.log2(benchmark.base.P_WEIGHTED)
                    - (1 - benchmark.base.P_WEIGHTED)
                    * np.log2((1 - benchmark.base.P_WEIGHTED) / 2)
                ),
            },
            "geometry_min_two_step_sigma_alpha1": {
                "two_state_alternating": 2.0,
                "weighted_four_state": float(np.sqrt(2)),
            },
            "paired_bootstrap_replicates": 10000,
        },
        "health_validation": validation_rows,
        "pooled_detection": {
            "two_state_packet1": float(
                np.mean([row["two_state_packet1"] for row in scene_rows])
            ),
            "four_state_packet1": float(
                np.mean([row["four_state_packet1"] for row in scene_rows])
            ),
            "two_state_cumulative3": float(
                np.mean([row["two_state_cumulative3"] for row in scene_rows])
            ),
            "four_state_cumulative3": float(
                np.mean([row["four_state_cumulative3"] for row in scene_rows])
            ),
            "paired_two_minus_four_cumulative3_percentage_points": float(
                np.mean([row["two_state_cumulative3"] - row["four_state_cumulative3"] for row in scene_rows]) * 100
            ),
            "paired_cumulative3_95_interval_percentage_points": [
                hit_ci[0] * 100,
                hit_ci[1] * 100,
            ],
        },
        "early_fusion": {
            "two_state_mean_mse": float(
                np.mean([row["two_state_early3_mean_mse"] for row in scene_rows])
            ),
            "four_state_mean_mse": float(
                np.mean([row["four_state_early3_mean_mse"] for row in scene_rows])
            ),
            "paired_two_minus_four_mean_difference": float(
                np.mean([
                    row["two_state_early3_mean_mse"]
                    - row["four_state_early3_mean_mse"]
                    for row in scene_rows
                ])
            ),
            "paired_95_interval": list(mse_ci),
        },
        "scene_results": scene_rows,
    }
    (OUT / "two_state_ablation.json").write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )
    with (OUT / "two_state_ablation.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scene_rows[0]))
        writer.writeheader()
        writer.writerows(scene_rows)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
