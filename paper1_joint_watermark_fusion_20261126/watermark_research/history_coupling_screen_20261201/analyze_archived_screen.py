"""Read-only paired analysis of the locked W5 history-coupling screen records."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ARMS = ("frozen_glrt", "energy_timestamp",
        "energy_synchronized", "energy_recursive")
SCENES = tuple(range(6))
BOOTSTRAP_REPLICATES = 20000
SEED_ROOT = (20261201, 917601)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def edge_mean(row, arm, report):
    return float(np.mean(json.loads(row[f"{arm}_report{report}_edge_mask"])))


def bootstrap_scalar(rows, left_field, right_field, label):
    by_scene = {
        scene: [row for row in rows if int(row["scene"]) == scene]
        for scene in SCENES
    }
    if any(not by_scene[scene] for scene in SCENES):
        raise ValueError("Every locked scenario cell must retain paths.")
    paired = [
        np.array([
            float(row[left_field]) - float(row[right_field])
            for row in by_scene[scene]
        ], dtype=float)
        for scene in SCENES
    ]
    estimate = float(np.mean([values.mean() for values in paired]))
    seed = hashlib.sha256(label.encode("utf-8")).digest()[:8]
    seed_value = int.from_bytes(seed, "little")
    rng = np.random.default_rng(np.random.SeedSequence([
        *SEED_ROOT, 91, seed_value & 0xFFFFFFFF, seed_value >> 32
    ]))
    draws = np.empty(BOOTSTRAP_REPLICATES, dtype=float)
    for index in range(BOOTSTRAP_REPLICATES):
        draws[index] = np.mean([
            rng.choice(values, size=len(values), replace=True).mean()
            for values in paired
        ])
    return {
        "difference": estimate,
        "ci95": [float(value) for value in np.quantile(draws, [0.025, 0.975])],
        "replicates": BOOTSTRAP_REPLICATES,
        "paths_per_scene": [len(by_scene[scene]) for scene in SCENES],
    }


def analyze_main(rows, lock, health):
    expected = lock["attack_paths_per_scene"]
    if len(rows) != expected * len(SCENES):
        raise ValueError(f"Expected {expected * len(SCENES)} main paths, found {len(rows)}")
    for scene in SCENES:
        cell = [row for row in rows if int(row["scene"]) == scene]
        ids = sorted(int(row["path_id"]) for row in cell)
        if ids != list(range(expected)):
            raise ValueError(f"Path IDs are incomplete or duplicated in scene {scene}")

    absolute = {}
    for arm in ARMS:
        absolute[arm] = {}
        for report in (1, 2, 3):
            per_scene = [
                float(np.mean([
                    edge_mean(row, arm, report)
                    for row in rows if int(row["scene"]) == scene
                ]))
                for scene in SCENES
            ]
            absolute[arm][f"report{report}_equal_scene_rate"] = float(np.mean(per_scene))
            absolute[arm][f"report{report}_per_scene"] = per_scene
        attack = np.array([float(row[f"{arm}_attack_mse"]) for row in rows])
        recovery = np.array([float(row[f"{arm}_recovery_mse"]) for row in rows])
        absolute[arm]["attack_mse"] = {
            "mean": float(attack.mean()), "median": float(np.median(attack)),
            "p99": float(np.quantile(attack, 0.99)), "maximum": float(attack.max()),
        }
        absolute[arm]["recovery_mse"] = {
            "mean": float(recovery.mean()), "median": float(np.median(recovery)),
            "p99": float(np.quantile(recovery, 0.99)), "maximum": float(recovery.max()),
        }
        for event in ("late_large_accept", "registered_tail", "mse_gt1"):
            absolute[arm][f"{event}_paths"] = int(
                sum(int(row[f"{arm}_{event}"]) for row in rows)
            )

    comparisons = {}
    pairs = (
        ("energy_recursive", "frozen_glrt"),
        ("energy_recursive", "energy_synchronized"),
        ("energy_recursive", "energy_timestamp"),
    )
    for left, right in pairs:
        key = f"{left}_minus_{right}"
        comparisons[key] = {}
        for report in (1, 2, 3):
            delta_rows = [
                {
                    **row,
                    "_delta": edge_mean(row, left, report) - edge_mean(row, right, report),
                    "_zero": 0.0,
                }
                for row in rows
            ]
            comparisons[key][f"report{report}"] = bootstrap_scalar(
                delta_rows, "_delta", "_zero", f"{key}_report{report}"
            )
            comparisons[key][f"report{report}"]["difference"] = float(np.mean([
                np.mean([row["_delta"] for row in delta_rows
                         if int(row["scene"]) == scene])
                for scene in SCENES
            ]))

    primary = comparisons["energy_recursive_minus_frozen_glrt"]
    primary["attack_window_mse"] = bootstrap_scalar(
        rows, "energy_recursive_attack_mse", "frozen_glrt_attack_mse",
        "continuous_attack_mse_recursive_minus_frozen"
    )
    primary["recovery_window_mse"] = bootstrap_scalar(
        rows, "energy_recursive_recovery_mse", "frozen_glrt_recovery_mse",
        "continuous_recovery_mse_recursive_minus_frozen"
    )
    return {
        "status": "PASS_read_only_reconstruction",
        "config": lock["selected_config"],
        "thresholds": lock["thresholds"],
        "paths_per_scene": expected,
        "total_paths": len(rows),
        "absolute": absolute,
        "comparisons": comparisons,
        "fairness_screen": lock["health_fairness_screen"],
        "health_holdout": health["pathwise_fwer"],
        "random_stream_purpose": lock["purpose_ids"]["attack_evaluation"],
    }


def analyze_one_shot(rows, lock):
    expected = lock["one_shot_paths_per_scene"]
    if len(rows) != expected * len(SCENES):
        raise ValueError("One-shot recovery paths are incomplete.")
    result = {}
    for arm in ("frozen_glrt", "energy_synchronized", "energy_recursive"):
        values = np.array([
            float(row[f"{arm}_one_shot_16tick_mse"]) for row in rows
        ])
        result[arm] = {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "p95": float(np.quantile(values, 0.95)),
            "clean_report_rejections_next_16": int(sum(
                int(row[f"{arm}_clean_rejects_next_16"]) for row in rows
            )),
        }
    result["recursive_relative_increase_vs_frozen"] = (
        result["energy_recursive"]["mean"] / result["frozen_glrt"]["mean"] - 1.0
    )
    result["recursive_minus_frozen_16tick_mse"] = bootstrap_scalar(
        rows, "energy_recursive_one_shot_16tick_mse",
        "frozen_glrt_one_shot_16tick_mse", "one_shot_recursive_minus_frozen"
    )
    result["recursive_minus_synchronized_16tick_mse"] = bootstrap_scalar(
        rows, "energy_recursive_one_shot_16tick_mse",
        "energy_synchronized_one_shot_16tick_mse", "one_shot_recursive_minus_sync"
    )
    result["paths"] = len(rows)
    return result


def main():
    lock_path = HERE / "EVALUATION_LOCK_V2.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    main_paths = RESULTS / "EVALUATION_PATHS.csv"
    one_shot_paths = RESULTS / "ONE_SHOT_EVALUATION_PATHS.csv"
    if not main_paths.is_file() or not one_shot_paths.is_file():
        raise FileNotFoundError("Both locked evaluation path tables are required.")
    receipts = sorted((RESULTS / "evaluation_batches/evaluation").glob("*.json"))
    expected_batches = len(SCENES) * (lock["attack_paths_per_scene"] // 32)
    if len(receipts) != expected_batches:
        raise ValueError(f"Expected {expected_batches} complete path receipts")
    for receipt_path in receipts:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        csv_path = receipt_path.with_suffix(".csv")
        npz_path = receipt_path.with_suffix(".npz")
        if receipt["lock_sha256"] != digest(lock_path):
            raise ValueError(f"Batch lock hash mismatch in {receipt_path.name}")
        if receipt["csv_sha256"] != digest(csv_path) or receipt["npz_sha256"] != digest(npz_path):
            raise ValueError(f"Batch payload hash mismatch in {receipt_path.name}")

    main_rows = read_csv(main_paths)
    one_shot_rows = read_csv(one_shot_paths)
    health = json.loads((RESULTS / "HEALTH_HOLDOUT.json").read_text(encoding="utf-8"))
    summary = analyze_main(main_rows, lock, health)
    summary["one_shot_recovery"] = analyze_one_shot(one_shot_rows, lock)
    summary["analysis_identity"] = "read-only reconstruction from archived path CSVs"
    summary["batch_receipts"] = len(receipts)
    summary["source_hashes"] = {
        str(main_paths): digest(main_paths),
        str(one_shot_paths): digest(one_shot_paths),
        str(lock_path): digest(lock_path),
        str(RESULTS / "HEALTH_HOLDOUT.json"): digest(RESULTS / "HEALTH_HOLDOUT.json"),
    }
    target = RESULTS / "EVALUATION_SUMMARY.json"
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8", newline="\n")
    receipt = {
        "status": "PASS_read_only_analysis_replay",
        "prior_analysis_failure": "run_screen.py used the wrong one-shot clean-rejection field name",
        "no_physical_or_key_paths_generated": True,
        "main_path_rows": len(main_rows),
        "one_shot_path_rows": len(one_shot_rows),
        "main_csv_sha256": digest(main_paths),
        "one_shot_csv_sha256": digest(one_shot_paths),
        "summary_sha256": digest(target),
    }
    (RESULTS / "ANALYSIS_REPLAY.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )
    print(json.dumps({
        "status": receipt["status"], "summary": str(target),
        "main_paths": len(main_rows), "one_shot_paths": len(one_shot_rows),
        "batch_receipts": len(receipts),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
