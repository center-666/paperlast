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
ARMS = ("uniform_no_repeat", "receiver_aware", "entropy_matched", "common_circulant")
PERMUTATION = np.array([0, 2, 1, 3])
COMMON_OPPOSITE = 0.4605400092554434
COMMON_QUARTER = 0.2697299953722783
ANGLES = (0.0, -45.0, 45.0)
ONSETS = (50, 65)
SCENES = tuple((angle, onset) for angle in ANGLES for onset in ONSETS)
PURPOSES = {"calibration": 1, "holdout": 2, "attack": 3, "bootstrap": 4}
NAMESPACE = (20261202, 594370, 1)
BATCH = 32
TARGET_FWER = 0.05
HALF_SCALE = 0.5
BOOTSTRAP_REPLICATES = 20_000


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def policies_for_senders(path, senders):
    payload = json.loads(path.read_bytes())
    mapping = payload["sender_policies"]
    uniform = (np.ones((4, 4)) - np.eye(4)) / 3
    aware = np.stack([mapping[str(int(sender))] for sender in senders]).astype(float)
    if aware.shape != (len(senders), 4, 4) or not np.isfinite(aware).all():
        raise ValueError("Every monitored sender needs a finite 4-by-4 policy.")
    if not np.allclose(aware.sum(axis=1), 1, rtol=0, atol=1e-8) or not np.allclose(
        aware.sum(axis=2), 1, rtol=0, atol=1e-8
    ):
        raise ValueError("Policies must be doubly stochastic.")
    off_diagonal = aware[:, ~np.eye(4, dtype=bool)]
    if np.any(np.diagonal(aware, axis1=1, axis2=2) != 0) or np.any(
        off_diagonal < payload["min_off_diagonal_probability"] - 1e-8
    ):
        raise ValueError("Policy violates the no-repeat support or probability floor.")
    entropy = -np.sum(off_diagonal * np.log2(off_diagonal), axis=1) / 4
    if np.any(entropy < np.log2(3) - payload["entropy_loss_budget_bits"] - 1e-8):
        raise ValueError("Policy violates its entropy requirement.")
    relabelled = aware[:, PERMUTATION][:, :, PERMUTATION]
    control_entropy = -np.sum(
        relabelled[:, ~np.eye(4, dtype=bool)] * np.log2(relabelled[:, ~np.eye(4, dtype=bool)]),
        axis=1,
    ) / 4
    np.testing.assert_allclose(control_entropy, entropy, atol=1e-14, rtol=0)
    difference = (np.arange(4)[None, :] - np.arange(4)[:, None]) % 4
    common = np.array([0, COMMON_QUARTER, COMMON_OPPOSITE, COMMON_QUARTER])[difference]
    np.testing.assert_allclose(common.sum(axis=1), 1, rtol=0, atol=1e-14)
    common_entropy = -np.sum(common[0, 1:] * np.log2(common[0, 1:]))
    if common_entropy < np.log2(3) - payload["entropy_loss_budget_bits"] - 1e-8:
        raise ValueError("The common policy violates the entropy requirement.")
    return {
        "uniform_no_repeat": np.broadcast_to(uniform, aware.shape),
        "receiver_aware": aware,
        "entropy_matched": relabelled,
        "common_circulant": np.broadcast_to(common, aware.shape),
    }, entropy, float(common_entropy)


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
    policies, policy_entropy, common_entropy = policies_for_senders(policy_file, senders)
    rotations = frozen.exp.ROTATION
    scanner = frozen.exp.receiver.matched

    physical, uniforms = draw_batch(generate, model, "calibration", 0, 0, BATCH)
    fixed_codes = frozen.rotation_codes(uniforms, "no_repeat")[:, :, senders]
    own_codes = sample_codes(uniforms[:, :, senders], policies["uniform_no_repeat"])
    if not np.array_equal(fixed_codes, own_codes):
        raise AssertionError("Uniform sampler disagrees with the frozen no-repeat schedule.")
    raw = physical.y[:, :, senders]
    keys = rotations[own_codes]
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
                    raw, rotations[codes], operators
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
                keys = rotations[codes]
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
        "aware_minus_uniform": (1, 0),
        "aware_minus_entropy_matched": (1, 2),
        "entropy_matched_minus_uniform": (2, 0),
        "common_minus_uniform": (3, 0),
        "aware_minus_common": (1, 3),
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
    for control in ("uniform_no_repeat", "entropy_matched", "common_circulant"):
        delta = (
            alarms_by_arm["receiver_aware"].astype(float) - alarms_by_arm[control].astype(float)
        )
        health_diffs[f"aware_minus_{control}"] = bootstrap_delta(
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
        "entropy_matched_label_permutation": PERMUTATION.tolist(),
        "entropy_bits_per_sender": policy_entropy.tolist(),
        "common_circulant_entropy_bits": common_entropy,
        "common_circulant_transition": {
            "opposite": COMMON_OPPOSITE, "each_quarter_turn": COMMON_QUARTER,
        },
        "entropy_matched_max_absolute_policy_difference": float(
            np.max(np.abs(policies["receiver_aware"] - policies["entropy_matched"]))
        ),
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
