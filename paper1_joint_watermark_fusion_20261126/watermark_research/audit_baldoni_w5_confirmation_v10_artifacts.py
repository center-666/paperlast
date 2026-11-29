"""Independently audit split-40 path summaries and reconstruct schedule diagnostics."""
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import beta, binomtest

HERE = Path(__file__).resolve().parent
OUT = HERE / "confirm_20261129_v10"
COMPARATOR = Path(r"C:\Users\zhongxin\shixidoc\paperlast-watermark-w1\paper1_watermark_early_detection_20261125\comparators")
sys.path.insert(0, str(COMPARATOR))
import experiment as exp
import run_baldoni_w5_confirmation_v10 as frozen


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({key for row in rows for key in row}),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def event_pair(left, right):
    left = np.asarray(left, dtype=int)
    right = np.asarray(right, dtype=int)
    left_only = int(np.sum((left == 1) & (right == 0)))
    right_only = int(np.sum((left == 0) & (right == 1)))
    discordant = left_only + right_only
    return {
        "left_only": left_only,
        "right_only": right_only,
        "both": int(np.sum((left == 1) & (right == 1))),
        "neither": int(np.sum((left == 0) & (right == 0))),
        "mcnemar_exact_two_sided_p": float(
            binomtest(left_only, discordant, p=0.5).pvalue) if discordant else 1.0,
    }


def bootstrap_interval(scene_values, seed):
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    result = np.zeros(20000)
    for scene_index, values in enumerate(scene_values):
        batches = np.asarray([values[i * 32:(i + 1) * 32].mean()
                              for i in range(19)])
        for start in range(0, len(result), 500):
            count = min(500, len(result) - start)
            selected = rng.integers(0, len(batches), size=(count, len(batches)))
            result[start:start + count] += batches[selected].mean(axis=1) / len(scene_values)
    return [float(np.quantile(result, 0.025)), float(np.quantile(result, 0.975))]


def main():
    paths = read_csv(OUT / "BALDONI_W5_CONFIRM_PATHS.csv")
    recorded = read_csv(OUT / "BALDONI_W5_CONFIRM_SCHEDULE_DIAGNOSTICS.csv")
    by_arm_scene_batch_sender = {
        (row["arm"], row["model"], int(row["scene"]), int(row["batch"]), int(row["sender"])): row
        for row in recorded
    }
    expected_path_ids = set(range(608))
    paths_by_cell = defaultdict(dict)
    for row in paths:
        key = (row["dynamics"], int(row["scene"]), row["arm"])
        paths_by_cell[key][int(row["path_id"])] = row
    for key, rows_by_path in paths_by_cell.items():
        if set(rows_by_path) != expected_path_ids:
            raise AssertionError((key, len(rows_by_path)))
        for path_id, row in rows_by_path.items():
            if int(row["schedule_batch"]) != path_id // 32:
                raise AssertionError((key, path_id, row["schedule_batch"]))
    by = paths_by_cell

    schedule_audit = []
    for model_index, model_name in enumerate(exp.MODEL):
        model = exp.old.backend(model_name)[1]
        arms = ("C_baldoni_local", "D_four_state") if model_name == "unstable" else ("D_four_state",)
        for scene in range(6):
            for batch in range(19):
                for arm in arms:
                    modulus = 6 if arm == "C_baldoni_local" else 4
                    _, scheduled = frozen.key_schedule(
                        32, model_index, scene, 2, batch, model.links[:, 1], modulus)
                    codes = scheduled["code"]
                    for sender_column, sender in enumerate(model.links[:, 1]):
                        state = codes[:, :, sender_column]
                        code_counts = np.bincount(state.ravel(), minlength=modulus)
                        transition_counts = np.bincount(
                            (state[:, :-1].ravel() * modulus + state[:, 1:].ravel()),
                            minlength=modulus * modulus).reshape(modulus, modulus)
                        key = (arm, model_name, scene, batch, int(sender))
                        prior = by_arm_scene_batch_sender[key]
                        if json.loads(prior["code_counts"]) != code_counts.tolist():
                            raise AssertionError((key, "code counts differ from frozen run"))
                        if json.loads(prior["transition_counts"]) != transition_counts.tolist():
                            raise AssertionError((key, "transition counts differ from frozen run"))
                        p_values = scheduled["p"][:, :, sender_column]
                        n_values = scheduled["n"][:, :, sender_column]
                        schedule_audit.append({
                            "arm": arm, "model": model_name, "scene": scene,
                            "batch": batch, "sender": int(sender),
                            "codebook_size": modulus,
                            "p_unique_values": int(np.unique(p_values).size),
                            "p_min": int(p_values.min()), "p_max": int(p_values.max()),
                            "p_plugin_empirical_entropy_bits": float(
                                -np.sum((np.unique(p_values, return_counts=True)[1] / p_values.size) *
                                        np.log2(np.unique(p_values, return_counts=True)[1] / p_values.size))),
                            "n_unique_values": int(np.unique(n_values).size),
                            "n_min": int(n_values.min()), "n_max": int(n_values.max()),
                            "n_plugin_empirical_entropy_bits": float(
                                -np.sum((np.unique(n_values, return_counts=True)[1] / n_values.size) *
                                        np.log2(np.unique(n_values, return_counts=True)[1] / n_values.size))),
                            "same_state_transition_fraction": float(
                                np.trace(transition_counts) / transition_counts.sum()),
                            "recorded_code_transition_counts_match": True,
                        })

    arm_endpoints = {}
    for arm in ("A_no_repeat", "C_baldoni_local", "D_four_state"):
        selected = [by[("unstable", scene, arm)][path_id]
                    for scene in range(6) for path_id in range(608)]
        mse = np.asarray([float(row["attack_mse"]) for row in selected])
        arm_endpoints[arm] = {
            "paths": len(selected),
            "early_edge_rate": float(np.mean([
                np.mean(json.loads(row["early_link_mask_json"])) for row in selected])),
            "attack_mse_mean": float(mse.mean()),
            "attack_mse_median": float(np.median(mse)),
            "attack_mse_p99": float(np.quantile(mse, 0.99)),
            "attack_mse_maximum": float(mse.max()),
            "recovery_mse_mean": float(np.mean([
                float(row["recovery_mse"]) for row in selected])),
            "late_accept_events": int(sum(int(row["late_path"]) for row in selected)),
            "registered_tail_events": int(sum(int(row["registered_tail"]) for row in selected)),
        }

    summary_rows = read_csv(OUT / "BALDONI_W5_CONFIRM_SUMMARY.csv")
    event_comparisons = {}
    for label, left, right in (
        ("A_minus_C", "A_no_repeat", "C_baldoni_local"),
        ("A_minus_D", "A_no_repeat", "D_four_state"),
        ("C_minus_D", "C_baldoni_local", "D_four_state"),
    ):
        for endpoint in ("late_path", "registered_tail"):
            left_values = []
            right_values = []
            for scene in range(6):
                for path_id in range(608):
                    left_values.append(int(by[("unstable", scene, left)][path_id][endpoint]))
                    right_values.append(int(by[("unstable", scene, right)][path_id][endpoint]))
            event_comparisons[f"{label}_{endpoint}"] = event_pair(left_values, right_values)

    comparison_results = {}
    for left, right, label in (
        ("A_no_repeat", "C_baldoni_local", "primary_A_minus_C"),
        ("A_no_repeat", "D_four_state", "secondary_A_minus_D"),
    ):
        comparison_results[label] = {}
        for endpoint in ("early_link_rate", "attack_mse", "recovery_mse"):
            scene_differences = []
            scene_left = []
            scene_right = []
            for scene in range(6):
                left_rows = [by[("unstable", scene, left)][i] for i in range(608)]
                right_rows = [by[("unstable", scene, right)][i] for i in range(608)]
                if endpoint == "early_link_rate":
                    left_values = np.asarray([
                        np.mean(json.loads(row["early_link_mask_json"])) for row in left_rows])
                    right_values = np.asarray([
                        np.mean(json.loads(row["early_link_mask_json"])) for row in right_rows])
                else:
                    source_name = "attack_mse" if endpoint == "attack_mse" else "recovery_mse"
                    left_values = np.asarray([float(row[source_name]) for row in left_rows])
                    right_values = np.asarray([float(row[source_name]) for row in right_rows])
                scene_left.append(left_values)
                scene_right.append(right_values)
                scene_differences.append(left_values - right_values)
            difference = float(np.mean([values.mean() for values in scene_differences]))
            stored = next(row for row in summary_rows
                          if row["scene"] == "equal_weighted_all" and row["arm"] == label
                          and row["endpoint"] == endpoint)
            if abs(difference - float(stored["difference"])) > 1e-12:
                raise AssertionError((label, endpoint, difference, stored["difference"]))
            comparison_results[label][endpoint] = {
                "left_mean": float(np.mean([values.mean() for values in scene_left])),
                "right_mean": float(np.mean([values.mean() for values in scene_right])),
                "difference": difference,
                "independent_cluster_bootstrap_95": bootstrap_interval(
                    scene_differences,
                    [20261129, 558017, 4040, 0 if right == "C_baldoni_local" else 1,
                     len(endpoint)]),
                "locked_summary_95": [float(stored["lower95"]), float(stored["upper95"])],
            }

    schedule_path = HERE / "BALDONI_W5_CONFIRM_V10_RECONSTRUCTED_SCHEDULE_AUDIT.csv"
    write_csv(schedule_path, schedule_audit)
    receipt = {
        "status": "PASS_independent_readout_v10",
        "namespace_split": 40,
        "attack_path_rows": len(paths),
        "complete_path_sets": len(paths_by_cell),
        "path_id_and_batch_check": "PASS all 0..607 IDs and 19 ordered 32-path batches",
        "reconstructed_schedule_rows": len(schedule_audit),
        "schedule_reconstruction": "Reconstructed C/D p/n streams from locked split-40 seeds and frozen scheduler code, then matched code and transition counts to the runner's persisted diagnostics.",
        "note": "The frozen runner left p/n diagnostic columns blank because its local schedule reference was not retained. This independent reconstruction supplies those diagnostic fields without changing the confirmation endpoints.",
        "unstable_arm_endpoints_recomputed_from_paths": arm_endpoints,
        "paired_path_event_counts_recomputed_from_paths": event_comparisons,
        "paired_metric_differences_recomputed_from_paths": comparison_results,
        "health_fwer": [
            {"dynamics": row["dynamics"], "arm": row["arm"],
             "events": int(row["events"]), "n": int(row["n"]),
             "fwer": float(row["fwer"]), "ci95": json.loads(row["ci95"]),
             "health_mse": float(row["health_mse"])}
            for row in read_csv(OUT / "BALDONI_W5_CONFIRM_HEALTH.csv")],
        "source_hashes": {
            name: sha(OUT / name) for name in (
                "BALDONI_W5_CONFIRM_RECEIPT.json",
                "BALDONI_W5_CONFIRM_PATHS.csv",
                "BALDONI_W5_CONFIRM_HEALTH.csv",
                "BALDONI_W5_CONFIRM_SCHEDULE_DIAGNOSTICS.csv",
                "BALDONI_W5_CONFIRM_SUMMARY.csv",
                "BALDONI_W5_CONFIRM_PAIRED_EVENTS.csv",
                "BALDONI_W5_CONFIRM_SUMMARY_RECEIPT.json",
            )
        },
        "reconstructed_schedule_audit_sha256": sha(schedule_path),
    }
    (HERE / "BALDONI_W5_CONFIRM_V10_INDEPENDENT_AUDIT.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
