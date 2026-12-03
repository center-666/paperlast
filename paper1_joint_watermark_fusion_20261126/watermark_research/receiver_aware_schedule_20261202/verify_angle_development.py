"""Independently rebuild angle-screen metrics from paired per-path arrays."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resample_paired_batches(left, right, batch_size, replicates, rng):
    paired = (left - right).reshape(left.shape[0], -1, batch_size).mean(axis=2)
    n_scenes, n_batches = paired.shape
    draws = rng.integers(n_batches, size=(replicates, n_scenes, n_batches))
    means = np.take_along_axis(paired[None, :, :], draws, axis=2).mean(axis=(1, 2))
    return [paired.mean(), *np.quantile(means, [0.025, 0.975])]


def check(result_dir, policy_file):
    summary = json.loads((result_dir / "DEVELOPMENT_SUMMARY.json").read_bytes())
    archive = result_dir / "DEVELOPMENT_PATHS.npz"
    if sha256(archive) != summary["path_archive_sha256"]:
        raise ValueError("Development archive hash does not match the summary.")
    for name, path in (("runner", HERE / "run_angle_development.py"), ("policies", policy_file)):
        if sha256(path) != summary["source_hashes"][name]:
            raise ValueError(f"{name} hash does not match the summary.")
    arms = summary["schedule_order"]
    angle_settings = summary["codebook_and_schedule_by_arm"]
    for arm, settings in angle_settings.items():
        phi = np.deg2rad(settings["phi_degrees"])
        r = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
        rotations = np.stack((np.eye(2), r, -np.eye(2), -r))
        np.testing.assert_allclose(rotations @ np.transpose(rotations, (0, 2, 1)),
                                   np.broadcast_to(np.eye(2), (4, 2, 2)), atol=1e-14)
    scenes = summary["scene_order"]
    batch_size = summary["batch_size"]
    replicas = summary["bootstrap_replicates"]
    stream = [*summary["rng_namespace"], summary["rng_purpose_ids"]["bootstrap"]]
    rng = np.random.default_rng(np.random.SeedSequence(stream))
    with np.load(archive) as records:
        calibration = records["calibration_maxima"]
        holdout = records["holdout_maxima"]
        scores = records["early_scores_by_link"]
        flags = records["early_alarm_by_link"]
        mse = records["affected_five_node_mse"]
    cuts = []
    for index, arm in enumerate(arms):
        recorded = summary["thresholds"][arm]
        rank = int(np.ceil((len(calibration) + 1) * (1 - recorded["target_fwer"])))
        cutoff = np.partition(calibration[:, index], rank - 1)[rank - 1]
        np.testing.assert_equal([cutoff, rank], [recorded["threshold"], recorded["one_based_rank"]])
        cuts.append(cutoff)
        actual = int(np.count_nonzero(holdout[:, index] > cutoff))
        exact = binomtest(actual, len(holdout)).proportion_ci(method="exact")
        published = summary["healthy_holdout"][arm]
        np.testing.assert_allclose(
            [actual, len(holdout), actual / len(holdout), exact.low, exact.high],
            [published["hits"], published["paths"], published["fwer"], *published["ci95"]],
            rtol=1e-12, atol=1e-14,
        )
        np.testing.assert_allclose(
            mse[:, :, index].mean((0, 1)),
            [summary["mean_five_node_mse_by_window"][arm][window] for window in ("affected", "recovery")],
            rtol=1e-12, atol=1e-14,
        )
    np.testing.assert_array_equal(
        np.logical_or.accumulate(scores > np.asarray(cuts)[None, None, :, None, None], axis=3),
        flags,
    )
    np.testing.assert_equal(np.prod(flags.shape[:2]), summary["development_paths"])
    rates = flags.mean(axis=-1)
    groups = {"all_six": list(range(len(scenes)))}
    for angle in dict.fromkeys(angle for angle, _ in scenes):
        groups[f"{angle:g}deg"] = [i for i, (a, _) in enumerate(scenes) if a == angle]
    for i, (angle, onset) in enumerate(scenes):
        groups[f"{angle:g}deg_onset{onset}"] = [i]
    for group, select in groups.items():
        np.testing.assert_allclose(
            rates[select].mean(axis=(0, 1)),
            [summary["cumulative_per_link_detection_by_packet"][group][arm] for arm in arms],
            rtol=1e-12, atol=1e-14,
        )
    comparisons = {
        "schedule_effect_phi90": ("schedule_phi90", "uniform_phi90"),
        "codebook_effect_uniform_schedule": ("codebook_phi80", "uniform_phi90"),
        "codebook_effect_equal_p": ("joint_phi80", "schedule_phi90"),
        "schedule_effect_phi80": ("joint_phi80", "codebook_phi80"),
    }
    for comparison, pair in comparisons.items():
        left, right = (arms.index(arm) for arm in pair)
        for group, select in groups.items():
            rebuilt = resample_paired_batches(
                rates[select, :, left, 2], rates[select, :, right, 2], batch_size, replicas, rng
            )
            recorded = summary["three_packet_paired_differences"][comparison][group]
            np.testing.assert_allclose(
                rebuilt, [recorded["difference"], *recorded["ci95"]], rtol=1e-12, atol=1e-14
            )
    health = (holdout > np.asarray(cuts)[None, :]).astype(float)
    for comparison, recorded in summary["healthy_holdout_paired_differences"].items():
        right = arms.index(comparison.removeprefix("joint_phi80_minus_"))
        rebuilt = resample_paired_batches(
            health[None, :, arms.index("joint_phi80")], health[None, :, right],
            batch_size, replicas, rng,
        )
        np.testing.assert_allclose(
            rebuilt, [recorded["difference"], *recorded["ci95"]], rtol=1e-12, atol=1e-14
        )
    print(f"Verified {summary['development_paths']:,} paired paths, four codebook/schedule policies, threshold ranks and paired intervals.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path, nargs="?", default=HERE / "development")
    parser.add_argument("--policy-file", type=Path, default=HERE / "ANGLE_POLICIES.json")
    args = parser.parse_args()
    check(args.result_dir, args.policy_file)
