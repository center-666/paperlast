"""Compare three existing encoders on new, paired half-amplitude paths."""
from __future__ import annotations

import argparse
import ast
import csv
from functools import lru_cache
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

PROJECT = Path(__file__).resolve().parents[1]
REPOSITORY = PROJECT.parent
BACKEND = Path(r"D:\paperlast-w5-frozen-b5d2bb9")
RESEARCH = (Path(r"D:\paperlast-receiver-aware-schedule")
            / "paper1_joint_watermark_fusion_20261126/watermark_research/receiver_aware_schedule_20261202")
ORIGINAL_COMMIT = "5004167343d7da884d2bb60363cd35bb7819d0d6"
ORIGINAL_PATH = ("paper1_joint_watermark_fusion_20261126/watermark_research/"
                 "run_baldoni_w5_confirmation_v10.py")
NAMESPACE = [20261207, 904631, 1]
ARMS = ("Baldoni sender-local adaptation", "Uniform no-repeat", "Weighted no-repeat")
SCENES = [(angle, onset) for angle in (0.0, -45.0, 45.0) for onset in (50, 65)]
BATCH = 32
HEALTH_PATHS = 8192
SCENE_PATHS = 1024
REPLICATES = 20000
P_WEIGHTED = 0.4605400092554434

sys.path.insert(0, str(RESEARCH))
import run_angle_development as scheduling
sys.path.insert(0, str(BACKEND / "paper1_watermark_early_detection_20261125/comparators/transfer_validation"))
import study_transfer as frozen


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def original_scheduler(raw):
    """Load the two original schedule functions without executing its runner."""
    tree = ast.parse(raw.decode("utf-8"))
    wanted = {"P_RANGE", "N_RANGE", "MATRICES_C"}
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in wanted for target in node.targets
        ):
            nodes.append(node)
        if isinstance(node, ast.FunctionDef) and node.name in {"ramp_table", "key_schedule"}:
            nodes.append(node)
    scope = {"np": np, "lru_cache": lru_cache, "SEED_ROOT": NAMESPACE}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), ORIGINAL_PATH, "exec"), scope)
    if len(nodes) != 5:
        raise ValueError("The historical scheduler extraction differs from its expected structure")
    matrices = scope["MATRICES_C"]
    np.testing.assert_array_equal(matrices @ matrices.transpose(0, 2, 1), np.tile(np.eye(2), (6, 1, 1)))
    return scope["key_schedule"], matrices


def input_batch(generate, model, population, scene, batch):
    root = [*NAMESPACE, 0, scene, population, batch]
    physical = generate(model, BATCH, np.random.SeedSequence([*root, 0]))
    uniforms = np.random.default_rng(np.random.SeedSequence([*root, 1])).random((BATCH, 150, 50))
    return physical, uniforms


def keys_by_arm(uniforms, tables, sender_ids, external, population, scene, batch):
    external_keys, detail = external(BATCH, 0, scene, population, batch, sender_ids, 6)
    yield external_keys, detail["code"]
    for table in tables:
        codes = scheduling.sample_codes(uniforms[:, :, sender_ids], table)
        yield frozen.exp.ROTATION[codes], codes


def paired_bootstrap(values, random):
    """Resample complete physical paths within each direction-onset stratum."""
    scenes, paths, arms, metrics = values.shape
    estimates = values.mean(axis=(0, 1))
    draws = np.empty((REPLICATES, arms, metrics))
    for first in range(0, REPLICATES, 100):
        count = min(100, REPLICATES - first)
        indices = random.integers(paths, size=(count, scenes, paths))
        selected = values[np.arange(scenes)[None, :, None], indices]
        draws[first:first + count] = selected.mean(axis=(1, 2))
    return estimates, draws


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    original = subprocess.check_output(
        ["git", "show", f"{ORIGINAL_COMMIT}:{ORIGINAL_PATH}"], cwd=REPOSITORY
    )
    snapshot = output / "original_baldoni_runner_v10.py"
    if snapshot.exists() and snapshot.read_bytes() != original:
        raise ValueError("Historical source snapshot changed")
    snapshot.write_bytes(original)
    external, external_matrices = original_scheduler(original)
    source, model, generate, estimator, operators = frozen.exp.old.backend("unstable")
    sender_ids = model.links[:, 1]
    tables = []
    for p in (1 / 3, P_WEIGHTED):
        table = np.zeros((4, 4))
        for state in range(4):
            table[state, (state + 2) % 4] = p
            table[state, (state + 1) % 4] = (1 - p) / 2
            table[state, (state + 3) % 4] = (1 - p) / 2
        tables.append(np.broadcast_to(table, (6, 4, 4)))
    dependencies = [Path(__file__), Path(scheduling.__file__), Path(frozen.__file__),
                    Path(frozen.exp.__file__), snapshot,
                    BACKEND / "paper1_watermark_early_detection_20261125/comparators/projection.c",
                    BACKEND / "paper1_watermark_early_detection_20261125/online_scores.py",
                    BACKEND / "paper1_watermark_early_detection_20261125/matched_glrt.py",
                    BACKEND / "paper1_common_g50_gain_acceptance_20261121/gain_table.json",
                    BACKEND / "paper1_common_g50_gain_acceptance_20261121/run_common_g_50.py",
                    BACKEND / "paper1_original50_source_20261121/configuration_snapshot.json"]
    protocol = {
        "namespace": NAMESPACE, "arms": ARMS, "scenes": SCENES,
        "calibration_paths": HEALTH_PATHS, "holdout_paths": HEALTH_PATHS,
        "attack_paths_per_scene": SCENE_PATHS, "batch_size": BATCH,
        "physical_seed": "namespace + [0, scene, population, batch, 0]",
        "markov_seed": "namespace + [0, scene, population, batch, 1]",
        "external_seed": "namespace + [0, scene, population, batch, 3]",
        "population_ids": {"calibration": 0, "holdout": 1, "attack": 2},
        "bootstrap_seed": NAMESPACE + [4], "bootstrap_replicates": REPLICATES,
        "bootstrap_unit": "whole physical path, stratified by direction and onset",
        "confidence_level": 0.95, "target_pathwise_far": 0.05,
        "threshold_rule": "ascending rank ceil((n+1)*0.95), strict exceedance",
        "score_horizon": [5, 149], "duration": 60, "amplitude_scale": 0.5,
        "weighted_opposite_probability": P_WEIGHTED,
        "external_source_commit": ORIGINAL_COMMIT, "external_source_path": ORIGINAL_PATH,
        "external_matrices": external_matrices.tolist(),
        "external_p_range": [1, 1000], "external_p_refresh": 5,
        "external_n_range": [0, 999], "external_n_refresh": 1,
        "backend_commit": subprocess.check_output(["git", "-C", str(BACKEND), "rev-parse", "HEAD"], text=True).strip(),
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__},
        "source_hashes": {str(path): sha256(path) for path in dependencies},
    }
    protocol = json.loads(json.dumps(protocol))
    protocol_path = output / "PROTOCOL.json"
    if protocol_path.exists() and json.loads(protocol_path.read_bytes()) != protocol:
        raise ValueError("Run settings or sources differ from the saved protocol")
    frozen.atomic_json(protocol_path, protocol)
    start = time.perf_counter()
    scanner = frozen.exp.receiver.matched
    maxima = {}
    for population, stage in enumerate(("calibration", "holdout")):
        stage_file = output / f"{stage}_maxima.npz"
        if stage_file.exists():
            with np.load(stage_file) as saved:
                maxima[stage] = saved["maxima"]
            continue
        values = np.empty((HEALTH_PATHS, 3))
        for batch in range(HEALTH_PATHS // BATCH):
            physical, uniforms = input_batch(generate, model, population, 0, batch)
            raw = physical.y[:, :, sender_ids]
            for arm, (keys, _) in enumerate(keys_by_arm(uniforms, tables, sender_ids, external, population, 0, batch)):
                score = scanner(raw, keys, operators)
                values[batch * BATCH:(batch + 1) * BATCH, arm] = score[:, 5:].max(axis=(1, 2))
                if population == 0 and batch == 0:
                    np.testing.assert_array_equal(scanner(raw[:, :53], keys[:, :53], operators), score[:, :53])
            if (batch + 1) % 64 == 0:
                print(stage, (batch + 1) * BATCH, "paths", round(time.perf_counter() - start, 1), "s", flush=True)
        frozen.atomic_npz(stage_file, {"maxima": values})
        maxima[stage] = values
    thresholds = np.array([frozen.cutoff(maxima["calibration"][:, arm], 0.05)["threshold"] for arm in range(3)])
    frozen.atomic_json(output / "THRESHOLDS.json", dict(zip(ARMS, thresholds.tolist())))
    all_scenes = []
    for scene, (angle, onset) in enumerate(SCENES):
        scene_file = output / f"scene_{scene}.npz"
        if scene_file.exists():
            with np.load(scene_file) as saved:
                all_scenes.append({key: saved[key] for key in saved.files})
            continue
        fixture = source.rotated_raw_attack(model, angle)[0][50:110]
        stop = onset + 60
        early = np.empty((SCENE_PATHS, 3, 3, 6))
        mse = np.empty((SCENE_PATHS, 3))
        prior_alarm = np.empty((SCENE_PATHS, 3), dtype=bool)
        transitions = np.zeros((3, 6, 6), dtype=np.int64)
        for batch in range(SCENE_PATHS // BATCH):
            physical, uniforms = input_batch(generate, model, 2, scene, batch)
            raw = physical.y[:, :, sender_ids]
            positions = slice(batch * BATCH, (batch + 1) * BATCH)
            for arm, (keys, codes) in enumerate(keys_by_arm(uniforms, tables, sender_ids, external, 2, scene, batch)):
                delta = np.zeros_like(raw)
                delta[:, onset:stop] = 0.5 * (keys[:, onset:stop] @ fixture[None, ..., None])[..., 0]
                np.testing.assert_allclose(np.sum(delta ** 2, axis=(1, 2, 3)), np.sum(fixture ** 2) / 4, rtol=1e-12)
                score = scanner(raw + delta, keys, operators)
                gate = score > thresholds[arm]
                early[positions, arm] = score[:, onset:onset + 3]
                prior_alarm[positions, arm] = gate[:, 5:onset].any(axis=(1, 2))
                world = estimator(model, physical, delta, sender_packets=physical.y, gate_override=gate)
                error = np.sum((world.post - physical.x[:, :, None]) ** 2, axis=-1)
                mse[positions, arm] = error[:, onset:stop, model.receiver_ids].mean(axis=(1, 2))
                transitions[arm] += np.bincount((6 * codes[:, :-1] + codes[:, 1:]).ravel(), minlength=36).reshape(6, 6)
        arrays = {"early_scores": early, "attack_mse": mse, "prior_alarm": prior_alarm, "transition_counts": transitions}
        frozen.atomic_npz(scene_file, arrays)
        all_scenes.append(arrays)
        print("scene", scene, angle, onset, "complete", round(time.perf_counter() - start, 1), "s", flush=True)
    early_scores = np.stack([scene["early_scores"] for scene in all_scenes])
    alarm = early_scores > thresholds[None, None, :, None, None]
    rate = alarm.any(axis=3).mean(axis=-1)
    mse = np.stack([scene["attack_mse"] for scene in all_scenes])
    prior = np.stack([scene["prior_alarm"] for scene in all_scenes])
    values = np.stack((rate, mse, prior), axis=-1)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite experiment result")
    groups = {"Overall": list(range(6)), "0deg": [0, 1], "-45deg": [2, 3], "+45deg": [4, 5]}
    groups.update({f"{angle:g}deg_onset{onset}": [i] for i, (angle, onset) in enumerate(SCENES)})
    random = np.random.default_rng(np.random.SeedSequence([*NAMESPACE, 4]))
    arm_rows, contrasts, health_rows, path_rows = [], [], [], []
    for arm, label in enumerate(ARMS):
        hits = int(np.count_nonzero(maxima["holdout"][:, arm] > thresholds[arm]))
        interval = binomtest(hits, HEALTH_PATHS).proportion_ci(method="exact")
        health_rows.append({"arm": label, "paths": HEALTH_PATHS, "threshold": thresholds[arm],
                            "false_alarm_paths": hits, "far": hits / HEALTH_PATHS,
                            "far_lo95": interval.low, "far_hi95": interval.high})
    for group, scenes in groups.items():
        estimates, draws = paired_bootstrap(values[scenes], random)
        for arm, label in enumerate(ARMS):
            interval = np.quantile(draws[:, arm], [0.025, 0.975], axis=0)
            row = {"group": group, "arm": label, "paths": len(scenes) * SCENE_PATHS}
            for metric, name in enumerate(("detection", "mean_mse", "pre_attack_far")):
                row[name] = estimates[arm, metric]
                row[name + "_lo95"] = interval[0, metric]
                row[name + "_hi95"] = interval[1, metric]
            row["max_mse"] = mse[scenes, :, arm].max()
            arm_rows.append(row)
        for left, right in ((1, 0), (2, 0), (2, 1)):
            for metric, name in enumerate(("detection", "mean_mse", "pre_attack_far")):
                interval = np.quantile(draws[:, left, metric] - draws[:, right, metric], [0.025, 0.975])
                contrasts.append({"group": group, "left": ARMS[left], "right": ARMS[right],
                                  "metric": name, "paths": len(scenes) * SCENE_PATHS,
                                  "difference_left_minus_right": estimates[left, metric] - estimates[right, metric],
                                  "lo95": interval[0], "hi95": interval[1]})
    for scene, (angle, onset) in enumerate(SCENES):
        for path in range(SCENE_PATHS):
            for arm, label in enumerate(ARMS):
                path_rows.append({"scene": scene, "angle": angle, "onset": onset,
                                  "path": path, "batch": path // BATCH, "arm": label,
                                  "early_link_mask": "".join(str(int(v)) for v in alarm[scene, path, arm].any(axis=0)),
                                  "detection": rate[scene, path, arm], "attack_mse": mse[scene, path, arm],
                                  "pre_attack_alarm": int(prior[scene, path, arm])})
    for name, rows in (("HEALTH.csv", health_rows), ("ARM_SUMMARY.csv", arm_rows),
                       ("PAIRED_DIFFERENCES.csv", contrasts), ("PATHS.csv", path_rows)):
        write_csv(output / name, rows)
    summary = {"status": "complete", "protocol_sha256": sha256(protocol_path),
               "wall_seconds_this_invocation": time.perf_counter() - start,
               "healthy": health_rows, "overall": [row for row in arm_rows if row["group"] == "Overall"],
               "overall_contrasts": [row for row in contrasts if row["group"] == "Overall"],
               "outputs": {path.name: sha256(path) for path in output.iterdir() if path.suffix in {".csv", ".npz", ".json", ".py"} and path.name != "SUMMARY.json"}}
    frozen.atomic_json(output / "SUMMARY.json", summary)
    print(json.dumps(summary["overall"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "results/external_half_amplitude_20261207")
    arguments = parser.parse_args()
    run(arguments.output.resolve())
