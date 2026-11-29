"""Summarize paired C/D development, path discordance and schedule frequencies."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

COMPARATOR = Path(r"C:\Users\zhongxin\shixidoc\paperlast-watermark-w1\paper1_watermark_early_detection_20261125\comparators")
W5 = COMPARATOR / "markov_confirm"
OUT = Path(__file__).resolve().parent
ARMS = ("A_no_repeat", "C_baldoni_local", "D_four_state")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def bootstrap_difference(strata, left, right, endpoint, seed):
    rng = np.random.default_rng(seed)
    boot = np.zeros(20000)
    scene_means = []
    for stratum in strata:
        a = stratum[left][endpoint]
        b = stratum[right][endpoint]
        difference = a - b
        scene_means.append(float(difference.mean()))
        for start in range(0, 20000, 500):
            n = min(500, 20000 - start)
            indices = rng.integers(0, len(difference), size=(n, len(difference)))
            boot[start:start+n] += difference[indices].mean(axis=1) / len(strata)
    return {"difference": float(np.mean(scene_means)),
            "lower95": float(np.quantile(boot, .025)),
            "upper95": float(np.quantile(boot, .975)),
            "scene_equal_weighted": True, "bootstrap_replicates": 20000}


def main():
    paths = read_csv(OUT / "BALDONI_W5_DEV_PATHS.csv")
    strata = []
    tail_events = []
    for dynamics in ("unstable", "stable"):
        for scene in range(6):
            subset = [r for r in paths if r["dynamics"] == dynamics and int(r["scene"]) == scene]
            scene_record = {"dynamics": dynamics, "scene": scene}
            with np.load(W5 / f"{dynamics}_attack_{scene}.npz") as archive:
                negative_reference = archive["negative_exact_attack_mse"].copy()
            for arm in ARMS:
                arm_rows = [r for r in subset if r["arm"] == arm]
                if not arm_rows:
                    continue
                scene_record[arm] = {
                    "early_path": np.array([float(r["early_link_rate"]) for r in arm_rows]),
                    "attack_mse": np.array([float(r["attack_mse"]) for r in arm_rows]),
                    "recovery_mse": np.array([float(r["recovery_mse"]) for r in arm_rows]),
                    "late_path": np.array([int(r["late_large_count"]) > 0 for r in arm_rows], dtype=float),
                    "tail_path": ((np.asarray([float(r["attack_mse"]) for r in arm_rows]) > 1.) &
                                  (np.asarray([float(r["attack_mse"]) for r in arm_rows]) >=
                                   10 * negative_reference)).astype(float),
                    "early_link": np.asarray([json.loads(r["early_link_mask_json"])
                                               for r in arm_rows], dtype=bool)
                        if "early_link_mask_json" in arm_rows[0] else None,
                }
                tail_mask = ((scene_record[arm]["attack_mse"] > 1.) &
                             (scene_record[arm]["attack_mse"] >= 10 * negative_reference))
                for index in np.flatnonzero(tail_mask):
                    tail_events.append({"dynamics": dynamics, "scene": scene,
                                        "path_id": int(arm_rows[index]["path_id"]),
                                        "arm": arm,
                                        "attack_mse": float(scene_record[arm]["attack_mse"][index]),
                                        "negative_reference_mse": float(negative_reference[index]),
                                        "late_large_count": int(arm_rows[index]["late_large_count"])})
            strata.append(scene_record)
    comparisons = []
    for dynamics in ("unstable", "stable"):
        local = [s for s in strata if s["dynamics"] == dynamics]
        candidates = [("A_no_repeat", "D_four_state", "A_minus_D")]
        if dynamics == "unstable":
            candidates.extend((("A_no_repeat", "C_baldoni_local", "A_minus_C"),
                               ("C_baldoni_local", "D_four_state", "C_minus_D")))
        for left, right, name in candidates:
            for endpoint in ("early_path", "attack_mse", "recovery_mse", "late_path", "tail_path"):
                result = bootstrap_difference(local, left, right, endpoint,
                                              [20261129, 99431, dynamics == "stable", len(comparisons)])
                a = np.concatenate([s[left][endpoint] for s in local])
                b = np.concatenate([s[right][endpoint] for s in local])
                result.update({"dynamics": dynamics, "comparison": name,
                               "endpoint": endpoint, "left_mean": float(a.mean()),
                               "right_mean": float(b.mean()),
                               "n_paths_per_arm": len(a)})
                if endpoint in ("late_path", "tail_path"):
                    result.update({"left_only": int(np.sum((a > 0) & (b == 0))),
                                   "right_only": int(np.sum((b > 0) & (a == 0))),
                                   "both": int(np.sum((a > 0) & (b > 0))),
                                   "neither": int(np.sum((a == 0) & (b == 0)))})
                if endpoint == "early_path":
                    a_edge = np.concatenate([s[left]["early_link"].ravel() for s in local])
                    b_edge = np.concatenate([s[right]["early_link"].ravel() for s in local])
                    result.update({"edge_left_only": int(np.sum(a_edge & ~b_edge)),
                                   "edge_right_only": int(np.sum(b_edge & ~a_edge)),
                                   "edge_both": int(np.sum(a_edge & b_edge)),
                                   "edge_neither": int(np.sum(~a_edge & ~b_edge)),
                                   "edge_observations": len(a_edge)})
                comparisons.append(result)
    arms_summary = []
    for dynamics in ("unstable", "stable"):
        for arm in ARMS:
            arrays = [s[arm] for s in strata if s["dynamics"] == dynamics and arm in s]
            if not arrays:
                continue
            for endpoint in ("early_path", "attack_mse", "recovery_mse", "late_path", "tail_path"):
                values = np.concatenate([a[endpoint] for a in arrays])
                arms_summary.append({"dynamics": dynamics, "arm": arm, "endpoint": endpoint,
                                     "paths": len(values), "mean": float(values.mean()),
                                     "median": float(np.median(values)),
                                     "p99": float(np.quantile(values, .99)),
                                     "maximum": float(values.max())})
    write_csv("BALDONI_W5_DEV_COMPARISONS.csv", comparisons)
    write_csv("BALDONI_W5_DEV_ARM_SUMMARY.csv", arms_summary)
    write_csv("BALDONI_W5_DEV_TAIL_EVENTS.csv", tail_events)
    schedule = read_csv(OUT / "BALDONI_W5_DEV_SCHEDULE_DIAGNOSTICS.csv")
    schedule_summary = []
    for dynamics in ("unstable", "stable"):
        for arm in ARMS:
            rows = [r for r in schedule if r["dynamics"] == dynamics and r["arm"] == arm]
            if not rows:
                continue
            m = 6 if arm == "C_baldoni_local" else 4
            states = np.zeros(m, dtype=np.int64)
            transitions = np.zeros((m, m), dtype=np.int64)
            for row in rows:
                states += np.asarray(json.loads(row["code_frequency_counts"]), dtype=np.int64)[:m]
                transitions += np.asarray(json.loads(row["transition_count_matrix"]), dtype=np.int64)[:m, :m]
            state_frequency = states / states.sum()
            row_sums = transitions.sum(axis=1)
            row_probabilities = np.divide(
                transitions, row_sums[:, None], out=np.zeros_like(transitions, dtype=float),
                where=row_sums[:, None] > 0)
            conditional_entropy = 0.
            for state_index, probability in enumerate(row_probabilities):
                nonzero = probability > 0
                if row_sums[state_index] > 0:
                    conditional_entropy += (row_sums[state_index] / row_sums.sum()) * \
                        float(-np.sum(probability[nonzero] * np.log2(probability[nonzero])))
            state_nonzero = state_frequency > 0
            schedule_summary.append({"dynamics": dynamics, "arm": arm,
                                     "codebook_size": m, "code_counts": states.tolist(),
                                     "state_frequency": state_frequency.tolist(),
                                     "state_entropy_bits": float(-np.sum(
                                         state_frequency[state_nonzero] *
                                         np.log2(state_frequency[state_nonzero]))),
                                     "transition_counts": transitions.tolist(),
                                     "transition_frequency": (transitions / transitions.sum()).tolist(),
                                     "conditional_transition_entropy_bits": conditional_entropy,
                                     "adjacent_repeat_fraction": float(np.trace(transitions) / transitions.sum()),
                                     "longest_repeat_segment_max": max(
                                         int(r["longest_repeat_segment_in_batch"]) for r in rows),
                                     "schedule_batches": len(rows)})
    (OUT / "BALDONI_W5_DEV_SCHEDULE_SUMMARY.json").write_text(
        json.dumps(schedule_summary, indent=2) + "\n", encoding="utf-8")
    source = json.loads((OUT / "BALDONI_W5_DEV_RECEIPT.json").read_text(encoding="utf-8"))
    receipt = {"status": "PASS_paired_W5_development_summaries",
               "development_receipt_sha256": hashlib.sha256(
                   (OUT / "BALDONI_W5_DEV_RECEIPT.json").read_bytes()).hexdigest(),
               "summarizer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "path_file_sha256": hashlib.sha256((OUT / "BALDONI_W5_DEV_PATHS.csv").read_bytes()).hexdigest(),
               "schedule_file_sha256": hashlib.sha256((OUT / "BALDONI_W5_DEV_SCHEDULE_DIAGNOSTICS.csv").read_bytes()).hexdigest(),
               "comparison_file_sha256": hashlib.sha256((OUT / "BALDONI_W5_DEV_COMPARISONS.csv").read_bytes()).hexdigest(),
               "arm_summary_sha256": hashlib.sha256((OUT / "BALDONI_W5_DEV_ARM_SUMMARY.csv").read_bytes()).hexdigest(),
               "tail_events_sha256": hashlib.sha256((OUT / "BALDONI_W5_DEV_TAIL_EVENTS.csv").read_bytes()).hexdigest(),
               "schedule_summary_sha256": hashlib.sha256((OUT / "BALDONI_W5_DEV_SCHEDULE_SUMMARY.json").read_bytes()).hexdigest(),
               "development_stage_only": source["stage"]}
    (OUT / "BALDONI_W5_DEV_SUMMARY_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "comparisons": comparisons,
                      "arms": arms_summary, "schedule": schedule_summary}, indent=2))


def write_csv(name, rows):
    if not rows:
        return
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({k for row in rows for k in row}),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
