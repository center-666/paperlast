"""Run the locked two-schedule W5 confirmation with the frozen causal receiver."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import run_angle_development as development

import numpy as np
import scipy
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "CONFIRMATION_PROTOCOL.json"
OUTPUT = HERE / "confirmation"
PLANNING_ARCHIVE = HERE / "development_phi80" / "DEVELOPMENT_PATHS.npz"
SCHEDULES = development.ARMS[:2]
RNG_NAMESPACE = (20261203, 736271, 2)
PATHS_PER_SCENE = 1024
HEALTH_PATHS = 8192
BATCH_SIZE = development.BATCH


def locked_inputs():
    frozen_root = development.W5_ROOT
    git = ["git", "-C", str(frozen_root)]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output([*git, "status", "--porcelain"], text=True)
    if commit != development.W5_COMMIT or status.strip():
        raise ValueError("Expected a clean frozen W5 checkout at the recorded commit.")
    sys.path.insert(0, str(development.W5_STUDY))
    import study_transfer as frozen

    source = frozen.exp.old.base
    tracked_frozen = {
        **{name: str(path.relative_to(frozen_root).as_posix())
           for name, path in {
               "frozen_transfer_study": Path(frozen.__file__),
               "frozen_experiment": Path(frozen.exp.__file__),
               "frozen_projection": frozen.exp.HERE / "projection.c",
               "frozen_online_scores": frozen.exp.BASE / "online_scores.py",
           }.items()},
        **{f"frozen_{path.name}": path.relative_to(frozen_root).as_posix()
           for path in (source.SOURCE50 / "physical_configuration.json",
                        source.SOURCE50 / "gain_table.json",
                        source.SOURCE50 / "run_common_g_50.py",
                        source.THEORY / "source_model.py")},
    }
    tracked_research = {
        "runner": Path(__file__).name,
        "development_helper": Path(development.__file__).name,
        "development_policies": "ANGLE_POLICIES.json",
        "planning_archive": PLANNING_ARCHIVE.relative_to(HERE).as_posix(),
    }
    source_hashes = {
        **{name: {"root": "research", "path": path, "sha256": development.file_hash(HERE / path)}
           for name, path in tracked_research.items()},
        **{name: {"root": "frozen_w5", "path": path,
                  "sha256": development.file_hash(frozen_root / path)}
           for name, path in tracked_frozen.items()},
    }
    policy_payload = json.loads((HERE / "ANGLE_POLICIES.json").read_bytes())
    p = float(policy_payload["arms"]["schedule_phi90"]["opposite_probability"])
    if p != development.COMMON_OPPOSITE:
        raise ValueError("Candidate must match the full precision of the development policy.")
    weights = {
        SCHEDULES[0]: [1 / 3, 1 / 3, 1 / 3],
        SCHEDULES[1]: [(1 - p) / 2, p, (1 - p) / 2],
    }
    with np.load(PLANNING_ARCHIVE) as archive:
        development_rates = archive["early_alarm_by_link"][:, :, :2, 2].mean(axis=-1)
    paired = development_rates[:, :, 1] - development_rates[:, :, 0]
    variances = paired.reshape(6, -1, BATCH_SIZE).mean(axis=-1).var(axis=1, ddof=1)
    planning_half_width = 1.96 * np.sqrt(variances.sum() / (PATHS_PER_SCENE / BATCH_SIZE)) / 6
    protocol = {
        "identity": "independent_confirmation",
        "frozen_w5_sha": commit,
        "research_base_sha": subprocess.check_output(
            ["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True
        ).strip(),
        "source_hashes": source_hashes,
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "scipy": scipy.__version__},
        "schedule_order": SCHEDULES,
        "codebook_degrees": [0, 90, 180, 270],
        "initial_state": "uniform",
        "cyclic_successor_probabilities": weights,
        "entropy_bits_per_step": {
            name: float(-np.dot(row, np.log2(row))) for name, row in weights.items()
        },
        "development_rng_namespaces_excluded": [[20261202, 594370, 1], [20261203, 918274, 1]],
        "rng_namespace": RNG_NAMESPACE,
        "rng_purpose_ids": development.PURPOSES,
        "seed_suffix": "[purpose, scene, batch, component]; 0=physical, 1=key uniforms; bootstrap only uses purpose",
        "batch_size": BATCH_SIZE,
        "scene_order": development.SCENES,
        "paths_per_scene": PATHS_PER_SCENE,
        "calibration_paths": HEALTH_PATHS,
        "holdout_paths": HEALTH_PATHS,
        "planning_nominal_95_half_width_pp": float(100 * planning_half_width),
        "fixed_w5_fixture": {
            "model": "unstable",
            "nodes": 50,
            "edges": 6,
            "half_amplitude": development.HALF_SCALE,
            "duration_steps": 60,
            "full_window_steps": 8,
            "scoring_steps_zero_based_inclusive": [5, 149],
        },
        "healthy_fwer_target": development.TARGET_FWER,
        "healthy_fwer_bounds": [0.04, 0.06],
        "healthy_fwer_max_abs_difference": 0.01,
        "threshold_rule": "ceil((n+1)*(1-target)), ascending one-based rank; strict score > threshold",
        "primary_metric": "Fraction of six monitored links alarming at least once in the first three perturbed measurements, averaged within scene then equally across six scenes.",
        "comparison": "schedule_phi90 minus uniform_phi90",
        "bootstrap_replicates": development.BOOTSTRAP_REPLICATES,
        "interval_rule": "95% percentile bootstrap, resampling paired whole batches within each scene, conditional on thresholds.",
        "decision_rule": "Both healthy FWERs must lie in [0.04, 0.06] and differ by no more than 0.01; paired primary 95% interval lower endpoint must exceed 0.",
        "stopping_rule": "One fixed sample. No outcome-dependent augmentation or tuning; scene rates are descriptive.",
    }
    # Round-trip to make tuples comparable to the protocol read from disk.
    return json.loads(json.dumps(protocol, allow_nan=False)), frozen


def draw(generate, model, protocol, purpose, scene, batch):
    root = [*protocol["rng_namespace"], protocol["rng_purpose_ids"][purpose], scene, batch]
    physical = generate(model, protocol["batch_size"], np.random.SeedSequence([*root, 0]))
    uniforms = np.random.default_rng(np.random.SeedSequence([*root, 1])).random(physical.y.shape[:3])
    return physical, uniforms


def codes_for(uniforms, tables):
    for table in tables:
        yield development.sample_codes(uniforms, table)


def run(protocol, frozen):
    if OUTPUT.exists():
        raise FileExistsError(f"Result directory already exists: {OUTPUT}")
    start = time.perf_counter()
    source, model, generate, _, operators = frozen.exp.old.backend("unstable")
    senders = model.links[:, 1]
    if len(senders) != 6 or len(np.unique(senders)) != 6:
        raise AssertionError("Expected six monitored edges with distinct senders.")
    rotations = frozen.exp.ROTATION
    offsets = (np.arange(4)[:, None] + np.arange(1, 4)) % 4
    tables = []
    for schedule in SCHEDULES:
        table = np.zeros((4, 4))
        table[np.arange(4)[:, None], offsets] = protocol["cyclic_successor_probabilities"][schedule]
        np.testing.assert_allclose(table.sum(axis=0), 1)
        np.testing.assert_allclose(table.sum(axis=1), 1)
        tables.append(np.broadcast_to(table, (len(senders), 4, 4)))

    scanner = frozen.exp.receiver.matched
    physical, uniforms = draw(generate, model, protocol, "calibration", 0, 0)
    expected = frozen.rotation_codes(uniforms, "no_repeat")[:, :, senders]
    actual = development.sample_codes(uniforms[:, :, senders], tables[0])
    np.testing.assert_array_equal(actual, expected)
    raw = physical.y[:, :, senders]
    keys = rotations[actual]
    full = scanner(raw, keys, operators)
    if raw.shape != (BATCH_SIZE, 150, 6, 2):
        raise AssertionError(f"Unexpected W5 dimensions: {raw.shape}")
    for _, onset in protocol["scene_order"]:
        end = onset + 3
        np.testing.assert_array_equal(scanner(raw[:, :end], keys[:, :end], operators), full[:, :end])

    arrays = {}
    for purpose in ("calibration", "holdout"):
        count = protocol[f"{purpose}_paths"]
        maxima = np.empty((count, len(SCHEDULES)))
        for batch in range(count // BATCH_SIZE):
            physical, uniforms = draw(generate, model, protocol, purpose, 0, batch)
            raw = physical.y[:, :, senders]
            positions = slice(batch * BATCH_SIZE, (batch + 1) * BATCH_SIZE)
            for index, codes in enumerate(codes_for(uniforms[:, :, senders], tables)):
                maxima[positions, index] = scanner(raw, rotations[codes], operators)[:, 5:].max(axis=(1, 2))
        arrays[f"{purpose}_maxima"] = maxima
        print(f"{purpose}: {count} paths in {time.perf_counter() - start:.1f} s", flush=True)

    thresholds = {
        name: frozen.cutoff(arrays["calibration_maxima"][:, index], protocol["healthy_fwer_target"])
        for index, name in enumerate(SCHEDULES)
    }
    cutoffs = np.array([thresholds[name]["threshold"] for name in SCHEDULES])
    health = {}
    for index, name in enumerate(SCHEDULES):
        maxima = arrays["holdout_maxima"][:, index]
        hits = int(np.count_nonzero(maxima > cutoffs[index]))
        interval = binomtest(hits, len(maxima)).proportion_ci(method="exact")
        health[name] = {"hits": hits, "paths": len(maxima), "fwer": hits / len(maxima),
                        "ci95": [interval.low, interval.high]}
    healthy_rates = [health[name]["fwer"] for name in SCHEDULES]
    lower, upper = protocol["healthy_fwer_bounds"]
    alignment = (all(lower <= rate <= upper for rate in healthy_rates)
                 and abs(healthy_rates[1] - healthy_rates[0]) <= protocol["healthy_fwer_max_abs_difference"])

    scenes = protocol["scene_order"]
    scene_paths = protocol["paths_per_scene"]
    scores = np.empty((len(scenes), scene_paths, len(SCHEDULES), 3, len(senders)))
    transitions = np.zeros((len(SCHEDULES), 4, 4), dtype=np.int64)
    for scene, (angle, onset) in enumerate(scenes):
        fixture = source.rotated_raw_attack(model, angle)[0][50:110]
        np.testing.assert_equal(fixture.shape, (60, 6, 2))
        end = onset + 3
        for batch in range(scene_paths // BATCH_SIZE):
            positions = slice(batch * BATCH_SIZE, (batch + 1) * BATCH_SIZE)
            physical, uniforms = draw(generate, model, protocol, "attack", scene, batch)
            raw = physical.y[:, :end, senders]
            for index, codes in enumerate(codes_for(uniforms[:, :, senders], tables)):
                adjacent = 4 * codes[:, :-1] + codes[:, 1:]
                transitions[index] += np.bincount(adjacent.ravel(), minlength=16).reshape(4, 4)
                keys = rotations[codes[:, :end]]
                received = raw.copy()
                received[:, onset:end] += protocol["fixed_w5_fixture"]["half_amplitude"] * (
                    keys[:, onset:end] @ fixture[None, :3, ..., None]
                )[..., 0]
                scores[scene, positions, index] = scanner(received, keys, operators)[:, onset:end]
        print(f"scene {scene + 1}/{len(scenes)}: {scene_paths} paths in {time.perf_counter() - start:.1f} s",
              flush=True)

    if not all(np.isfinite(values).all() for values in (*arrays.values(), scores)):
        raise ValueError("Nonfinite scores in confirmation.")
    flags = np.logical_or.accumulate(scores > cutoffs[None, None, :, None, None], axis=3)
    rates = flags.mean(axis=-1)
    groups = {"all_six": list(range(len(scenes)))}
    for angle in development.ANGLES:
        groups[f"{angle:g}deg"] = [i for i, (a, _) in enumerate(scenes) if a == angle]
    groups.update({f"{angle:g}deg_onset{onset}": [i] for i, (angle, onset) in enumerate(scenes)})
    paired = rates[:, :, 1, 2] - rates[:, :, 0, 2]
    batch_means = paired.reshape(len(scenes), -1, BATCH_SIZE).mean(axis=-1)
    random = np.random.default_rng(np.random.SeedSequence([
        *protocol["rng_namespace"], protocol["rng_purpose_ids"]["bootstrap"]
    ]))
    primary = development.bootstrap_delta(batch_means, random)

    arrays.update(early_scores_by_link=scores, early_alarm_by_link=flags, transition_counts=transitions)
    OUTPUT.mkdir()
    archive = OUTPUT / "CONFIRMATION_PATHS.npz"
    frozen.atomic_npz(archive, arrays)
    summary = {
        "protocol_sha256": development.file_hash(PROTOCOL),
        "path_archive_sha256": development.file_hash(archive),
        "confirmation_paths": len(scenes) * scene_paths,
        "thresholds": thresholds,
        "healthy_holdout": health,
        "healthy_alignment_pass": alignment,
        "cumulative_per_link_detection_by_packet": {
            group: dict(zip(SCHEDULES, rates[indices].mean(axis=(0, 1)).tolist()))
            for group, indices in groups.items()
        },
        "paired_primary": primary,
        "confirmation_pass": alignment and primary["ci95"][0] > 0,
        "sender_ids_zero_based": senders.tolist(),
        "scanner_prefix_regression_paths": BATCH_SIZE,
        "wall_seconds": time.perf_counter() - start,
    }
    frozen.atomic_json(OUTPUT / "CONFIRMATION_SUMMARY.json", summary)
    print(json.dumps({key: summary[key] for key in (
        "healthy_holdout", "paired_primary", "confirmation_pass"
    )}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", action="store_true", help="Write the protocol prior to any model runs.")
    args = parser.parse_args()
    protocol, frozen = locked_inputs()
    if args.lock:
        with PROTOCOL.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(protocol, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(f"Locked {PROTOCOL.name}: {development.file_hash(PROTOCOL)}")
        return
    if protocol != json.loads(PROTOCOL.read_bytes()):
        raise ValueError("Current source or settings differ from the locked protocol.")
    run(protocol, frozen)


if __name__ == "__main__":
    main()

