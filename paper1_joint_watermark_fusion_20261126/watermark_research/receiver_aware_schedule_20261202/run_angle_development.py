"""Evaluate receiver-aware W5 watermarks on paired development paths."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True

import numpy as np
import scipy
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
W5_ROOT = Path(os.environ.get("W5_ROOT", r"D:\paperlast-w5-frozen-b5d2bb9")).resolve()
W5_COMMIT = "b5d2bb9db633dc30a607a493ff4964fc30b9f5c3"
W5_STUDY = W5_ROOT / "paper1_watermark_early_detection_20261125" / "comparators" / "transfer_validation"
ARMS = ("uniform_phi90", "schedule_phi90", "codebook_phi80", "joint_phi80")
PERMUTATION = np.array([0, 2, 1, 3])
COMMON_OPPOSITE = 0.4605400092554434
COMMON_QUARTER = 0.2697299953722783
ANGLES = (0.0, -45.0, 45.0)
ONSETS = (50, 65)
SCENES = tuple((angle, onset) for angle in ANGLES for onset in ONSETS)
PURPOSES = {"calibration": 1, "holdout": 2, "attack": 3, "bootstrap": 4}
NAMESPACE = (20261203, 918274, 1)
BATCH = 32
TARGET_FWER = 0.05
HALF_SCALE = 0.5
BOOTSTRAP_REPLICATES = 20_000


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def codes_and_codebooks(path, senders):
    payload = json.loads(path.read_bytes())
    policies, codebooks, entropies = {}, {}, {}
    for arm in ARMS:
        config = payload["arms"][arm]
        phi = float(config["phi_degrees"])
        angle = np.deg2rad(phi)
        r = np.array([[np.cos(angle), -np.sin(angle)],
                      [np.sin(angle), np.cos(angle)]])
        codebooks[arm] = np.stack((np.eye(2), r, -np.eye(2), -r))
        matrix = np.asarray(config["transition_matrix"], dtype=float)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid transition matrix for {arm}")
        np.testing.assert_allclose(matrix.sum(0), 1, atol=1e-12)
        np.testing.assert_allclose(matrix.sum(1), 1, atol=1e-12)
        if np.any(np.diag(matrix) != 0) or np.any(
            matrix[~np.eye(4, dtype=bool)] < payload["minimum_off_diagonal_probability"]-1e-12
        ):
            raise ValueError(f"Invalid no-repeat transition support for {arm}")
        entropy = -np.sum(matrix[~np.eye(4, dtype=bool)]
                          * np.log2(matrix[~np.eye(4, dtype=bool)])) / 4
        if entropy < np.log2(3)-payload["entropy_loss_bits_per_step"]-1e-12:
            raise ValueError(f"Entropy constraint failed for {arm}")
        policies[arm] = np.broadcast_to(matrix, (len(senders), 4, 4))
        entropies[arm] = float(entropy)
    return policies, codebooks, entropies


def sample_codes(uniforms, policy):
    """Use the frozen cyclic order of the three successor states for common draws."""
    successors = (np.arange(4)[:, None] + np.arange(1, 4)[None, :]) % 4
    cumulative = np.cumsum(
        np.take_along_axis(policy, successors[None, :, :], axis=2), axis=2
    )
    cumulative[:, :, -1] = 1.0
    codes = np.empty(uniforms.shape, dtype=np.uint8)
    codes[:, 0] = np.floor(4 * uniforms[:, 0]).astype(np.uint8)
    senders = np.arange(uniforms.shape[2])
    for step in range(1, uniforms.shape[1]):
        previous = codes[:, step - 1]
        boundaries = cumulative[senders, previous, :2]
        offset = np.sum(uniforms[:, step, :, None] >= boundaries, axis=-1)
        codes[:, step] = successors[previous, offset]
    return codes


def draw_batch(generate, model, stage, scene, batch, count):
    root = (*NAMESPACE, PURPOSES[stage], scene, batch)
    physical = generate(model, count, np.random.SeedSequence([*root, 0]))
    uniforms = np.random.default_rng(np.random.SeedSequence([*root, 1])).random(
        (count, physical.y.shape[1], physical.y.shape[2])
    )
    return physical, uniforms


def bootstrap_delta(values, random):
    """Resample complete matched batches within each scene."""
    scenes, batches = values.shape
    indices = random.integers(batches, size=(BOOTSTRAP_REPLICATES, scenes, batches))
    means = values[np.arange(scenes)[None, :, None], indices].mean(axis=(1, 2))
    return {"difference": float(values.mean()), "ci95": np.quantile(means, [0.025, 0.975]).tolist()}


def run(policy_file, output, calibration_paths, holdout_paths, scene_paths):
    if min(calibration_paths, holdout_paths, scene_paths) < BATCH or any(
        n % BATCH for n in (calibration_paths, holdout_paths, scene_paths)
    ):
        raise ValueError("Use positive whole batches of 32 paths.")
    if output.exists():
        raise FileExistsError(f"Result directory already exists: {output}")

    commit = subprocess.check_output(
        ["git", "-C", str(W5_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != W5_COMMIT:
        raise ValueError(f"Expected the frozen W5 checkout, found {commit}")
    sys.path.insert(0, str(W5_STUDY))
    import study_transfer as frozen

    source, model, generate, estimator, operators = frozen.exp.old.backend("unstable")
    senders = np.asarray(model.links[:, 1], dtype=int)
    payload = json.loads(policy_file.read_bytes())
    policies, codebooks, policy_entropy = codes_and_codebooks(policy_file, senders)
    scanner = frozen.exp.receiver.matched

    physical, uniforms = draw_batch(generate, model, "calibration", 0, 0, BATCH)
    fixed_codes = frozen.rotation_codes(uniforms, "no_repeat")[:, :, senders]
    own_codes = sample_codes(uniforms[:, :, senders], policies["uniform_phi90"])
    if not np.array_equal(fixed_codes, own_codes):
        raise AssertionError("Uniform angle-screen sampler disagrees with frozen no-repeat keys.")
    raw = physical.y[:, :, senders]
    keys = codebooks["uniform_phi90"][own_codes]
    scores = scanner(raw, keys, operators)
    truncated_scores = scanner(raw[:, :53], keys[:, :53], operators)
    if not np.array_equal(truncated_scores, scores[:, :53]):
        raise AssertionError("The scored prefix must agree with the full-path call.")

    start = time.perf_counter()
    arrays = {}
    thresholds = {}
    for stage, count in (("calibration", calibration_paths), ("holdout", holdout_paths)):
        maxima = np.empty((count, len(ARMS)))
        for batch in range(count // BATCH):
            physical, uniforms = draw_batch(generate, model, stage, 0, batch, BATCH)
            raw = physical.y[:, :, senders]
            for arm_index, arm in enumerate(ARMS):
                codes = sample_codes(uniforms[:, :, senders], policies[arm])
                maxima[batch * BATCH:(batch + 1) * BATCH, arm_index] = scanner(
                    raw, codebooks[arm][codes], operators
                )[:, 5:].max(axis=(1, 2))
        arrays[f"{stage}_maxima"] = maxima
        if stage == "calibration":
            thresholds = {
                arm: frozen.cutoff(maxima[:, index], TARGET_FWER)
                for index, arm in enumerate(ARMS)
            }
        print(f"{stage} complete ({count} paths, {time.perf_counter() - start:.1f} s elapsed)", flush=True)

    shape = (len(SCENES), scene_paths, len(ARMS))
    early = np.empty((*shape, 3, len(senders)), dtype=bool)
    early_score = np.empty(early.shape, dtype=float)
    mse = np.empty((*shape, 2), dtype=float)
    for scene, (angle, onset) in enumerate(SCENES):
        fixture = source.rotated_raw_attack(model, angle)[0][50:110]
        stop = onset + len(fixture)
        for batch in range(scene_paths // BATCH):
            positions = slice(batch * BATCH, (batch + 1) * BATCH)
            physical, uniforms = draw_batch(generate, model, "attack", scene, batch, BATCH)
            raw = physical.y[:, :, senders]
            for arm_index, arm in enumerate(ARMS):
                codes = sample_codes(uniforms[:, :, senders], policies[arm])
                keys = codebooks[arm][codes]
                delta = np.zeros_like(raw)
                delta[:, onset:stop] = HALF_SCALE * (
                    keys[:, onset:stop] @ fixture[None, ..., None]
                )[..., 0]
                energy = np.sum(delta[:, onset:stop] ** 2, axis=(1, 2, 3))
                np.testing.assert_allclose(
                    energy, HALF_SCALE ** 2 * np.sum(fixture ** 2), rtol=1e-12, atol=1e-12
                )
                score = scanner(raw + delta, keys, operators)
                gates = score > thresholds[arm]["threshold"]
                early_score[scene, positions, arm_index] = score[:, onset:onset + 3]
                early[scene, positions, arm_index] = np.logical_or.accumulate(
                    gates[:, onset:onset + 3], axis=1
                )
                world = estimator(
                    model, physical, delta, sender_packets=physical.y, gate_override=gates
                )
                error = np.sum((world.post - physical.x[:, :, None]) ** 2, axis=-1)
                mse[scene, positions, arm_index, 0] = error[:, onset:stop, model.receiver_ids].mean((1, 2))
                mse[scene, positions, arm_index, 1] = error[:, stop:, model.receiver_ids].mean((1, 2))
        print(f"scene {scene + 1}/{len(SCENES)} complete ({time.perf_counter() - start:.1f} s elapsed)", flush=True)

    totals = early.mean(axis=-1)
    random = np.random.default_rng(np.random.SeedSequence([*NAMESPACE, PURPOSES["bootstrap"]]))
    groups = {"all_six": tuple(range(len(SCENES)))}
    groups.update({f"{angle:g}deg": (2 * i, 2 * i + 1) for i, angle in enumerate(ANGLES)})
    groups.update({
        f"{angle:g}deg_onset{onset}": (i,) for i, (angle, onset) in enumerate(SCENES)
    })
    paired = {}
    for name, (left, right) in {
        "schedule_effect_phi90": (1, 0),
        "codebook_effect_uniform_schedule": (2, 0),
        "codebook_effect_equal_p": (3, 1),
        "schedule_effect_phi80": (3, 2),
    }.items():
        paired[name] = {}
        for group, scenes in groups.items():
            delta = totals[np.asarray(scenes), :, left, 2] - totals[np.asarray(scenes), :, right, 2]
            paired[name][group] = bootstrap_delta(
                delta.reshape(len(scenes), -1, BATCH).mean(axis=-1), random
            )
    rates = {
        group: {
            arm: totals[np.asarray(scenes), :, index].mean(axis=(0, 1)).tolist()
            for index, arm in enumerate(ARMS)
        }
        for group, scenes in groups.items()
    }
    health = {}
    alarms_by_arm = {}
    for index, arm in enumerate(ARMS):
        alarms = arrays["holdout_maxima"][:, index] > thresholds[arm]["threshold"]
        alarms_by_arm[arm] = alarms
        hits = int(alarms.sum())
        bounds = binomtest(hits, holdout_paths).proportion_ci(method="exact")
        health[arm] = {
            "hits": hits, "paths": holdout_paths, "fwer": float(alarms.mean()),
            "ci95": [bounds.low, bounds.high],
        }

    health_diffs = {}
    for control in ("uniform_phi90", "schedule_phi90", "codebook_phi80"):
        delta = (
            alarms_by_arm["joint_phi80"].astype(float) - alarms_by_arm[control].astype(float)
        )
        health_diffs[f"joint_phi80_minus_{control}"] = bootstrap_delta(
            delta.reshape(1, -1, BATCH).mean(axis=-1), random
        )

    output.mkdir(parents=True)
    arrays.update(early_alarm_by_link=early, early_scores_by_link=early_score, affected_five_node_mse=mse)
    path_archive = output / "DEVELOPMENT_PATHS.npz"
    np.savez_compressed(path_archive, **arrays)
    summary = {
        "evidence": "development_only",
        "W5_commit": commit,
        "source_hashes": {
            "runner": file_hash(Path(__file__)),
            "policies": file_hash(policy_file),
            "frozen_experiment": file_hash(Path(frozen.exp.__file__)),
            "frozen_projection": file_hash(frozen.exp.HERE / "projection.c"),
            "frozen_transfer_study": file_hash(Path(frozen.__file__)),
        },
        "rng_namespace": NAMESPACE,
        "rng_purpose_ids": PURPOSES,
        "batch_size": BATCH,
        "development_paths": scene_paths * len(SCENES),
        "paths_per_scene": scene_paths,
        "scene_order": SCENES,
        "schedule_order": ARMS,
        "sender_ids_zero_based": senders.tolist(),
        "codebook_and_schedule_by_arm": {
            arm: {
                "phi_degrees": float(payload["arms"][arm]["phi_degrees"]),
                "opposite_transition_probability": float(payload["arms"][arm]["opposite_probability"]),
                "entropy_bits_per_step": policy_entropy[arm],
            } for arm in ARMS
        },
        "comparison_interval": "two-sided paired percentile cluster bootstrap, stratified by scene and conditional on thresholds",
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "thresholds": thresholds,
        "healthy_holdout": health,
        "healthy_holdout_paired_differences": health_diffs,
        "cumulative_per_link_detection_by_packet": rates,
        "three_packet_paired_differences": paired,
        "mean_five_node_mse_by_window": {
            arm: dict(zip(("affected", "recovery"), mse[:, :, index].mean((0, 1)).tolist()))
            for index, arm in enumerate(ARMS)
        },
        "uniform_sampler_frozen_regression_paths": BATCH,
        "scanner_prefix_full_path_regression_paths": BATCH,
        "path_archive_sha256": file_hash(path_archive),
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__},
        "wall_seconds": time.perf_counter() - start,
    }
    (output / "DEVELOPMENT_SUMMARY.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "thresholds": thresholds, "healthy_holdout": health,
        "overall": rates["all_six"],
        "main_differences": {name: groups["all_six"] for name, groups in paired.items()},
    }, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-file", type=Path, default=HERE / "POLICIES.json")
    parser.add_argument("--output", type=Path, default=HERE / "development")
    parser.add_argument("--calibration-paths", type=int, default=4096)
    parser.add_argument("--holdout-paths", type=int, default=4096)
    parser.add_argument("--scene-paths", type=int, default=256)
    args = parser.parse_args()
    run(args.policy_file, args.output, args.calibration_paths, args.holdout_paths, args.scene_paths)


if __name__ == "__main__":
    main()
