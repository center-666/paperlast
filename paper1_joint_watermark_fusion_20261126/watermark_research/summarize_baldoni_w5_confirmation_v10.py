"""Locked cluster-paired analysis for Baldoni W5 confirmation paths."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta, binomtest

OUT = Path(__file__).resolve().parent / "confirm_20261129_v10"
ARMS = ("A_no_repeat", "C_baldoni_local", "D_four_state")
BOOT = 20000
SEED = [20261129, 558017, 301]
CHUNK = 32


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_pair_counts(a, b):
    return {"left_only": int(np.sum((a == 1) & (b == 0))),
            "right_only": int(np.sum((a == 0) & (b == 1))),
            "both": int(np.sum((a == 1) & (b == 1))),
            "neither": int(np.sum((a == 0) & (b == 0)))}


def one_sided_upper(k, n, alpha=.05):
    return 1. if k == n else float(beta.ppf(1 - alpha, k + 1, n - k))


def cluster_bootstrap(scene_differences, seed):
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    result = np.zeros(BOOT)
    for differences in scene_differences:
        batches = len(differences)
        for start in range(0, BOOT, 500):
            count = min(500, BOOT - start)
            selected = rng.integers(0, batches, size=(count, batches))
            result[start:start + count] += differences[selected].mean(axis=1) / len(scene_differences)
    return float(np.quantile(result, .025)), float(np.quantile(result, .975))


def main():
    lock_path = OUT.parent / "BALDONI_CONFIRM_LOCK_V10.json"
    if not lock_path.exists():
        raise FileNotFoundError("Confirmation summary requires the committed preconfirmation lock")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    run_receipt = json.loads((OUT / "BALDONI_W5_CONFIRM_RECEIPT.json").read_text(encoding="utf-8"))
    if lock["status"] != "LOCKED_preconfirmation":
        raise ValueError("Confirmation lock is not in locked preconfirmation status")
    if run_receipt["lock_sha256"] != digest(lock_path):
        raise ValueError("Confirmation execution receipt references a different lock")
    if run_receipt["status"] != "PASS_independent_Baldoni_W5_confirmation_run":
        raise ValueError("Confirmation execution did not complete successfully")
    if run_receipt["runner_sha256"] != lock["runner_sha256"]:
        raise ValueError("Confirmation receipt runner hash differs from lock")
    if digest(Path(__file__)) != lock["summary_sha256"]:
        raise ValueError("Summary script hash differs from lock")
    if digest(OUT.parent / "FAILED_NAMESPACE30_RECEIPT.json") != lock["failed_namespace30_receipt_sha256"]:
        raise ValueError("Failed namespace 30 exclusion manifest differs from lock")
    if digest(OUT.parent / "FAILED_NAMESPACE31_RECEIPT.json") != lock["failed_namespace31_receipt_sha256"]:
        raise ValueError("Failed namespace 31 exclusion manifest differs from lock")
    if digest(OUT.parent / "FAILED_NAMESPACE32_RECEIPT.json") != lock["failed_namespace32_receipt_sha256"]:
        raise ValueError("Failed namespace 32 exclusion manifest differs from lock")
    if digest(OUT.parent / "FAILED_NAMESPACE33_RECEIPT.json") != lock["failed_namespace33_receipt_sha256"]:
        raise ValueError("Failed namespace 33 exclusion manifest differs from lock")
    if digest(OUT.parent / "FAILED_NAMESPACE39_RECEIPT.json") != lock["failed_namespace39_receipt_sha256"]:
        raise ValueError("Failed namespace 39 exclusion manifest differs from lock")
    if digest(OUT.parent / "RESERVED_NAMESPACE_NOTE_20261129.json") != lock["reserved_namespace_note_sha256"]:
        raise ValueError("Reserved namespace note differs from lock")
    rows = list(csv.DictReader((OUT / "BALDONI_W5_CONFIRM_PATHS.csv").open(encoding="utf-8")))
    # Verify every confirmation scene has 19 complete 32-path schedule batches per arm.
    expected = set(range(608))
    for dynamics in ("unstable", "stable"):
        for scene in range(6):
            expected_arms = ARMS if dynamics == "unstable" else ("A_no_repeat", "D_four_state")
            expected_arms += ("negative_reference",) if dynamics == "unstable" else ()
            for arm in expected_arms:
                selected_rows = [r for r in rows if r["dynamics"] == dynamics and
                                 int(r["scene"]) == scene and r["arm"] == arm]
                ids = {int(r["path_id"]) for r in selected_rows}
                if ids != expected:
                    raise ValueError((dynamics, scene, arm, len(ids), sorted(expected - ids)[:4]))
                for row in selected_rows:
                    path_id = int(row["path_id"])
                    batch = path_id // CHUNK
                    if int(row["schedule_batch"]) != batch:
                        raise ValueError((dynamics, scene, arm, path_id, "schedule batch mismatch"))
                    namespace = json.loads(row["schedule_seed_namespace"])
                    expected_namespace = [20261129, 558017, 40,
                                          0 if dynamics == "unstable" else 1,
                                          scene, 2, batch, 3]
                    if namespace != expected_namespace:
                        raise ValueError((dynamics, scene, arm, path_id, namespace))
    by = {}
    for r in rows:
        key = (r["dynamics"], int(r["scene"]), r["arm"])
        by.setdefault(key, []).append(r)
    summaries, pairs = [], []
    rng = np.random.default_rng(np.random.SeedSequence(SEED))
    comparisons = [("A_no_repeat", "C_baldoni_local", "primary_A_minus_C", "unstable"),
                   ("A_no_repeat", "D_four_state", "secondary_A_minus_D", "unstable"),
                   ("C_baldoni_local", "D_four_state", "descriptive_C_minus_D", "unstable"),
                   ("A_no_repeat", "D_four_state", "descriptive_A_minus_D", "stable")]
    for dynamics, scene, arm in by:
        if arm not in ARMS:
            continue
        current = by[(dynamics, scene, arm)]
        values = {name: np.asarray([float(r[name]) for r in current])
                  for name in ("early_link_rate", "attack_mse", "recovery_mse", "late_path")}
        summaries.append({"dynamics": dynamics, "scene": scene, "arm": arm,
                          **{f"{name}_mean": float(x.mean()) for name, x in values.items()},
                          "attack_mse_median": float(np.median(values["attack_mse"])),
                          "attack_mse_p99": float(np.quantile(values["attack_mse"], .99)),
                          "attack_mse_maximum": float(values["attack_mse"].max()),
                          "paths": len(current), "schedule_batches": 19,
                          "independent_binomial_late_path_upper95": one_sided_upper(
                              int(values["late_path"].sum()), len(current))})
    for dynamics in ("unstable", "stable"):
        arm_names = ARMS if dynamics == "unstable" else ("A_no_repeat", "D_four_state")
        for arm in arm_names:
            arm_rows = [r for r in rows if r["dynamics"] == dynamics and r["arm"] == arm]
            late = np.asarray([int(r["late_path"]) for r in arm_rows], dtype=int)
            summaries.append({"dynamics": dynamics, "scene": "all_six", "arm": arm,
                              "endpoint": "late_path", "events": int(late.sum()),
                              "paths": len(late), "event_rate": float(late.mean()),
                              "one_sided_exact_upper95": one_sided_upper(int(late.sum()), len(late)),
                              "interval_assumption": "Clopper-Pearson binomial path-unit bound; paired method contrast is separately reported."})
            if dynamics == "unstable":
                tail = np.asarray([int(r["registered_tail"]) for r in arm_rows], dtype=int)
                summaries.append({"dynamics": dynamics, "scene": "all_six", "arm": arm,
                                  "endpoint": "registered_tail", "events": int(tail.sum()),
                                  "paths": len(tail), "event_rate": float(tail.mean()),
                                  "one_sided_exact_upper95": one_sided_upper(int(tail.sum()), len(tail)),
                                  "interval_assumption": "Clopper-Pearson binomial path-unit bound; paired method contrast is separately reported."})
            attack = np.asarray([float(r["attack_mse"]) for r in arm_rows])
            recovery = np.asarray([float(r["recovery_mse"]) for r in arm_rows])
            summaries.append({"dynamics": dynamics, "scene": "all_six", "arm": arm,
                              "endpoint": "attack_mse_distribution", "paths": len(attack),
                              "mean": float(attack.mean()), "median": float(np.median(attack)),
                              "p99": float(np.quantile(attack, .99)), "maximum": float(attack.max()),
                              "recovery_mse_mean": float(recovery.mean())})
    diffs_by_comparison = {}
    for left, right, name, dynamics in comparisons:
        scenes = range(6) if dynamics == "unstable" else range(6)
        per_endpoint = {endpoint: [] for endpoint in ("early_link_rate", "attack_mse", "recovery_mse", "late_path")}
        per_scene_diff = {endpoint: [] for endpoint in per_endpoint}
        for scene in scenes:
            a = by[(dynamics, scene, left)]
            b = by[(dynamics, scene, right)]
            am = {endpoint: np.asarray([float(r[endpoint]) for r in a]) for endpoint in per_endpoint}
            bm = {endpoint: np.asarray([float(r[endpoint]) for r in b]) for endpoint in per_endpoint}
            for endpoint in per_endpoint:
                for batch in range(19):
                    start = batch * CHUNK
                    stop = start + CHUNK
                    per_scene_diff[endpoint].append((scene, batch, float(
                        (am[endpoint][start:stop] - bm[endpoint][start:stop]).mean())))
            early_a = np.asarray([json.loads(r["early_link_mask_json"]) for r in a], dtype=bool)
            early_b = np.asarray([json.loads(r["early_link_mask_json"]) for r in b], dtype=bool)
            early_counts = exact_pair_counts(early_a, early_b)
            late_a = am["late_path"].astype(int)
            late_b = bm["late_path"].astype(int)
            late_counts = exact_pair_counts(late_a, late_b)
            tail_a = np.asarray([int(r.get("registered_tail", 0)) for r in a], dtype=int)
            tail_b = np.asarray([int(r.get("registered_tail", 0)) for r in b], dtype=int)
            tail_counts = exact_pair_counts(tail_a, tail_b)
            late_discordant = late_counts["left_only"] + late_counts["right_only"]
            tail_discordant = tail_counts["left_only"] + tail_counts["right_only"]
            pairs.append({"dynamics": dynamics, "scene": scene, "comparison": name,
                          **{f"early_edge_{k}": v for k, v in early_counts.items()},
                          **{f"late_path_{k}": v for k, v in late_counts.items()},
                          "late_path_mcnemar_exact_two_sided_p":
                              float(binomtest(late_counts["left_only"], late_discordant,
                                              p=.5, alternative="two-sided").pvalue)
                              if late_discordant else 1.,
                          **{f"tail_path_{k}": v for k, v in tail_counts.items()},
                          "tail_path_mcnemar_exact_two_sided_p":
                              float(binomtest(tail_counts["left_only"], tail_discordant,
                                              p=.5, alternative="two-sided").pvalue)
                              if tail_discordant else 1.})
        diffs_by_comparison[name] = per_scene_diff
    for left, right, name, dynamics in comparisons:
        per_scene_diff = diffs_by_comparison[name]
        aa = [r for r in rows if r["dynamics"] == dynamics and r["arm"] == left]
        bb = [r for r in rows if r["dynamics"] == dynamics and r["arm"] == right]
        if dynamics == "stable":
            # The stable D row is descriptive and has no registered Baldoni tail endpoint.
            pass
        late_a = np.asarray([int(r["late_path"]) for r in aa], dtype=int)
        late_b = np.asarray([int(r["late_path"]) for r in bb], dtype=int)
        late_counts = exact_pair_counts(late_a, late_b)
        late_discordant = late_counts["left_only"] + late_counts["right_only"]
        aggregate = {"dynamics": dynamics, "scene": "all_six", "comparison": name,
                     **{f"late_path_{k}": v for k, v in late_counts.items()},
                     "late_path_mcnemar_exact_two_sided_p":
                         float(binomtest(late_counts["left_only"], late_discordant,
                                         p=.5, alternative="two-sided").pvalue)
                         if late_discordant else 1.}
        if dynamics == "unstable":
            tail_a = np.asarray([int(r.get("registered_tail", 0)) for r in aa], dtype=int)
            tail_b = np.asarray([int(r.get("registered_tail", 0)) for r in bb], dtype=int)
            tail_counts = exact_pair_counts(tail_a, tail_b)
            tail_discordant = tail_counts["left_only"] + tail_counts["right_only"]
            aggregate.update({**{f"tail_path_{k}": v for k, v in tail_counts.items()},
                              "tail_path_mcnemar_exact_two_sided_p":
                                  float(binomtest(tail_counts["left_only"], tail_discordant,
                                                  p=.5, alternative="two-sided").pvalue)
                                  if tail_discordant else 1.})
        pairs.append(aggregate)
        for endpoint in per_endpoint:
            batch_differences = []
            point_scenes = []
            for scene in scenes:
                values = [v for s, _, v in per_scene_diff[endpoint] if s == scene]
                point_scenes.append(float(np.mean(values)))
                batch_differences.append(np.asarray(values))
            low, high = cluster_bootstrap(batch_differences,
                                          [*SEED, len(pairs), len(endpoint), len(dynamics)])
            left_values = np.concatenate([np.asarray([float(r[endpoint]) for r in by[(dynamics, scene, left)]])
                                          for scene in scenes])
            right_values = np.concatenate([np.asarray([float(r[endpoint]) for r in by[(dynamics, scene, right)]])
                                           for scene in scenes])
            point_difference = float(np.mean(point_scenes))
            marginal_difference = float(left_values.mean() - right_values.mean())
            if abs(point_difference - marginal_difference) > 1e-12:
                raise AssertionError((dynamics, name, endpoint,
                                      point_difference, marginal_difference))
            summaries.append({"dynamics": dynamics, "scene": "equal_weighted_all",
                              "arm": name, "endpoint": endpoint,
                              "left_mean": float(left_values.mean()),
                              "right_mean": float(right_values.mean()),
                              "difference": point_difference,
                              "lower95": low, "upper95": high,
                              "cluster_unit": "independent 32-path schedule/physical batch within scene",
                              "bootstrap_replicates": BOOT})
    write_csv("BALDONI_W5_CONFIRM_SUMMARY.csv", summaries)
    write_csv("BALDONI_W5_CONFIRM_PAIRED_EVENTS.csv", pairs)
    receipt = {"status": "PASS_locked_confirmation_summary",
               "lock_sha256": digest(lock_path),
               "runner_receipt_sha256": digest(OUT / "BALDONI_W5_CONFIRM_RECEIPT.json"),
               "summary_script_sha256": digest(Path(__file__)),
               "failed_namespace30_receipt_sha256": digest(OUT.parent / "FAILED_NAMESPACE30_RECEIPT.json"),
               "failed_namespace31_receipt_sha256": digest(OUT.parent / "FAILED_NAMESPACE31_RECEIPT.json"),
               "failed_namespace32_receipt_sha256": digest(OUT.parent / "FAILED_NAMESPACE32_RECEIPT.json"),
               "failed_namespace33_receipt_sha256": digest(OUT.parent / "FAILED_NAMESPACE33_RECEIPT.json"),
               "failed_namespace39_receipt_sha256": digest(OUT.parent / "FAILED_NAMESPACE39_RECEIPT.json"),
               "reserved_namespace_note_sha256": digest(OUT.parent / "RESERVED_NAMESPACE_NOTE_20261129.json"),
               "path_file_sha256": digest(OUT / "BALDONI_W5_CONFIRM_PATHS.csv"),
               "health_file_sha256": digest(OUT / "BALDONI_W5_CONFIRM_HEALTH.csv"),
               "summary_file_sha256": digest(OUT / "BALDONI_W5_CONFIRM_SUMMARY.csv"),
               "paired_events_sha256": digest(OUT / "BALDONI_W5_CONFIRM_PAIRED_EVENTS.csv"),
               "resampling": "Stratified by scene; resample complete 32-path batches within scene, keeping all methods and metrics paired.",
               "single_method_rare_event_upper": "One-sided 95% Clopper-Pearson limits are in the path-arm summary and health table.",
               "status_interpretation": "New confirmation namespace, only if the execution receipt verifies lock and source hashes."}
    (OUT / "BALDONI_W5_CONFIRM_SUMMARY_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


def write_csv(filename, rows):
    with (OUT / filename).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({key for row in rows for key in row}),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
