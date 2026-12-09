"""Benchmark radial innovation saturation on the unified physical trials.

This is a receiver-interface adaptation of innovation-saturated distributed
filters. It does not implement the full network observer in He et al.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from run_unified_benchmark import BATCH, OUTPUT, SCENES, base, setup, five_node_error

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/innovation_saturation_20261210"
RADII = np.array([3.0, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0, 10.0, np.inf])


def saturated_trace(physical, model, attack, radii):
    count, ticks = physical.x.shape[:2]
    number = len(radii)
    receiver, sender = np.where(np.asarray(model.adjacency) != 0)
    incidence = np.zeros((len(receiver), 50))
    incidence[np.arange(len(receiver)), receiver] = 1.0
    monitored = model.edge_index
    edge_displacement = np.zeros((count, ticks, len(receiver), 2))
    for edge, pair in enumerate(zip(receiver.tolist(), sender.tolist())):
        link = monitored.get(pair)
        if link is not None:
            edge_displacement[:, :, edge] = attack[:, :, link]
    state = np.zeros((count, number, 50, 2))
    error = np.zeros((count, number, ticks, 5))
    local_gain = model.K_lookup[0]
    neighbor_gain = model.G_lookup[0]
    for time in range(1, ticks):
        prediction = np.einsum("bcin,nm->bcim", state, model.A.T, optimize=True)
        local = physical.y[:, time, None] - np.einsum(
            "bcin,imn->bcim", prediction, model.H, optimize=True
        )
        remote = physical.y[:, time, sender][:, None] + edge_displacement[:, time, None]
        remote = remote - np.einsum(
            "bcen,emn->bcem", prediction[:, :, receiver], model.H[sender], optimize=True
        )
        norms = np.linalg.norm(remote, axis=-1)
        weights = np.minimum(1.0, radii[None, :, None] / np.maximum(norms, 1e-300))
        aggregate = np.einsum("bcem,ei->bcim", remote * weights[..., None], incidence, optimize=True)
        state = (
            prediction
            + np.einsum("inm,bcim->bcin", local_gain, local, optimize=True)
            + np.einsum("inm,bcim->bcin", neighbor_gain, aggregate, optimize=True)
        )
        residual = state[:, :, model.receiver_ids] - physical.x[:, time, None, None]
        error[:, :, time] = np.square(residual).sum(axis=-1)
    return error.mean(axis=-1)


def run_batch(job):
    population, scene, batch, radii = job
    _, model, generate, estimator, _, _, _ = setup()
    physical, _ = base.input_batch(generate, model, population, scene, batch)
    attack = np.zeros((BATCH, 150, 6, 2))
    if population == 2:
        angle, onset = SCENES[scene]
        signal = .5 * base.frozen.exp.old.backend("unstable")[0].rotated_raw_attack(model, angle)[0][50:110]
        attack[:, onset:onset + 60] = signal[None]
    errors = saturated_trace(physical, model, attack, radii)
    ordinary = five_node_error(
        estimator, model, physical, attack, np.zeros(attack.shape[:-1], dtype=bool)
    )
    return errors, ordinary


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(workers, output):
    output.mkdir(parents=True, exist_ok=True)
    parent = json.loads((OUTPUT / "RECEIPT.json").read_bytes())
    protocol = {
        "parent_unified_protocol_sha256": parent["protocol"],
        "runner_sha256": file_hash(__file__),
        "method": "per-link radial Huber influence applied to each received remote innovation before the all-neighbor sum; nominal DARE gains fixed at the all-neighbor mask; local innovation unchanged",
        "baseline_relation": "receiver-interface adaptation inspired by robust distributed filtering in He et al.; not a reproduction of the full consensus observer",
        "calibration": "ten candidate radii tuned on the unified attack-free calibration population, choose the smallest radius with at most 1% increase in five-receiver mean MSE relative to the ordinary estimator",
        "radii": [float(x) if np.isfinite(x) else "infinity" for x in RADII],
        "validation_population": 8192,
        "attack_trials": 6144,
        "attack_conditions": [list(scene) for scene in SCENES],
    }
    lock = output / "PROTOCOL.json"
    if lock.exists() and json.loads(lock.read_bytes()) != protocol:
        raise ValueError("This output directory is locked to another protocol.")
    base.frozen.atomic_json(lock, protocol)

    calibration_file = output / "calibration.npz"
    if calibration_file.exists():
        with np.load(calibration_file) as saved:
            calibration = saved["mse"].copy()
            ordinary_calibration = saved["ordinary"].copy()
    else:
        jobs = [(0, 0, batch, RADII) for batch in range(8192 // BATCH)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pairs = list(pool.map(run_batch, jobs, chunksize=1))
        calibration = np.concatenate([pair[0] for pair in pairs])
        ordinary_calibration = np.concatenate([pair[1] for pair in pairs])
        base.frozen.atomic_npz(calibration_file, {
            "mse": calibration, "ordinary": ordinary_calibration
        })
    ordinary_mean = float(ordinary_calibration[:, 20:].mean())
    radius_means = calibration[:, :, 20:].mean(axis=(0, 2))
    feasible = np.flatnonzero(radius_means <= 1.01 * ordinary_mean)
    if not len(feasible):
        raise ValueError("No saturation radius meets the 1% nominal-MSE budget.")
    selected = int(feasible[0])
    radius = RADII[selected]
    base.frozen.atomic_json(output / "TUNING.json", {
        "ordinary_calibration_mse": ordinary_mean,
        "maximum_allowed_mse": 1.01 * ordinary_mean,
        "saturation_radius": float(radius) if np.isfinite(radius) else None,
        "calibration_mse_by_radius": [float(x) for x in radius_means],
        "calibration_trials": len(calibration),
    })

    result_rows = []
    attack_mse = np.empty((6144, 60))
    recovery_mse = np.empty(6144)
    for population, stage, total, scenes in (
        (1, "validation", 8192, (0,)),
        (2, "attack", 6144, range(6)),
    ):
        batch_errors = []
        ordinary_errors = []
        jobs = [(population, scene, batch, np.array([radius])) for scene in scenes
                for batch in range(total // BATCH // len(scenes))]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pairs = list(pool.map(run_batch, jobs, chunksize=1))
        for pair in pairs:
            batch_errors.append(pair[0][:, 0])
            ordinary_errors.append(pair[1])
        errors = np.concatenate(batch_errors)
        ordinary = np.concatenate(ordinary_errors)
        base.frozen.atomic_npz(output / f"{stage}.npz", {
            "mse": errors, "ordinary": ordinary
        })
        if population == 1:
            result_rows.append({
                "method": "Innovation saturation", "trials": len(errors),
                "ordinary_nominal_mse": float(ordinary[:, 20:].mean()),
                "saturated_nominal_mse": float(errors[:, 20:].mean()),
                "nominal_ratio": float(errors[:, 20:].mean() / ordinary[:, 20:].mean()),
                "radius": float(radius) if np.isfinite(radius) else None,
            })
        else:
            for scene, angle_onset in enumerate(SCENES):
                onset = angle_onset[1]
                start = scene * 1024
                stop = start + 1024
                attack_mse[start:stop] = errors[start:stop, onset:onset + 60]
                recovery_mse[start:stop] = errors[start:stop, onset + 60:].mean(axis=1)
    trial_attack = attack_mse.mean(axis=1)
    result_rows[0].update(
        attack_trials=len(trial_attack),
        attack_window_mean=float(trial_attack.mean()),
        attack_window_max=float(trial_attack.max()),
        recovery_mean=float(recovery_mse.mean()),
        recovery_trials=len(recovery_mse),
        has_alarm=None,
        trajectory_far=None,
    )
    with (output / "ATTACK_TRIALS.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["trial", "attack_window_mse"], lineterminator="\n")
        writer.writeheader()
        writer.writerows({"trial": i, "attack_window_mse": value}
                         for i, value in enumerate(trial_attack))
    base.frozen.atomic_npz(output / "attack_windows.npz", {
        "attack_instantaneous_mse": attack_mse, "recovery_trial_average_mse": recovery_mse
    })
    base.frozen.atomic_json(output / "SUMMARY.json", {
        "status": "complete", "protocol_sha256": file_hash(lock), **result_rows[0]
    })
    print(json.dumps(result_rows[0], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=ROOT / "results/innovation_saturation_20261210")
    args = parser.parse_args()
    main(args.workers, args.output.resolve())
