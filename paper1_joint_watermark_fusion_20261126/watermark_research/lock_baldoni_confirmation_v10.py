"""Create the one-way preconfirmation lock after implementation is committed."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIRM_OUT = HERE / "confirm_20261129_v10"
LOCK = HERE / "BALDONI_CONFIRM_LOCK_V10.json"
W5 = Path(r"C:\Users\zhongxin\shixidoc\paperlast-watermark-w1\paper1_watermark_early_detection_20261125\comparators\markov_confirm")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if LOCK.exists():
        raise FileExistsError(f"Refusing to modify existing confirmation lock {LOCK}")
    if CONFIRM_OUT.exists() and any(CONFIRM_OUT.iterdir()):
        raise FileExistsError("New confirmation output directory is not empty")
    status = subprocess.check_output(["git", "status", "--porcelain"],
                                     cwd=HERE.parent.parent, text=True,
                                     encoding="utf-8").strip()
    if status:
        raise RuntimeError("Commit and push the protocol/runner before creating the lock")
    protocol = HERE / "BALDONI_W5_CONFIRM_PROTOCOL_V10_20261129.md"
    runner = HERE / "run_baldoni_w5_confirmation_v10.py"
    summary = HERE / "summarize_baldoni_w5_confirmation_v10.py"
    audit = HERE / "audit_baldoni_confirmation_runner_v10.py"
    pendubot = HERE / "BALDONI_PENDUBOT_VERIFICATION.json"
    codebook = HERE / "W5_BALDONI_CODEBOOK_RECEIPT.json"
    a_regression = HERE / "BALDONI_CONFIRM_A_REGRESSION_V10.json"
    failed_receipts = {"30": "FAILED_NAMESPACE30_RECEIPT.json",
                       "31": "FAILED_NAMESPACE31_RECEIPT.json",
                       "32": "FAILED_NAMESPACE32_RECEIPT.json",
                       "33": "FAILED_NAMESPACE33_RECEIPT.json"}
    for namespace, receipt_name in failed_receipts.items():
        receipt = json.loads((HERE / receipt_name).read_text(encoding="utf-8"))
        if int(receipt["namespace_split"]) != int(namespace):
            raise RuntimeError(f"Failed-run receipt namespace mismatch: {namespace}")
    failed_manifest = HERE / "FAILED_NAMESPACE30_RECEIPT.json"
    failed = json.loads(failed_manifest.read_text(encoding="utf-8"))
    if failed["status"] != "FAILED_execution_metadata_path_index":
        raise RuntimeError("Failed namespace 30 manifest is missing or changed")
    failed39_manifest = HERE / "FAILED_NAMESPACE39_RECEIPT.json"
    failed39 = json.loads(failed39_manifest.read_text(encoding="utf-8"))
    if (failed39["status"] != "FAILED_confirmation_runner_unbound_local_path" or
        failed39["namespace_split"] != 39 or
        failed39["random_stream_consumed"] is not True or
        failed39["output_files_written"] != []):
        raise RuntimeError("Failed namespace 39 record is missing or changed")
    failed_dir = HERE / "confirm_20261129_failed_path_index"
    for filename, metadata in failed["files"].items():
        failed_path = failed_dir / filename
        if not failed_path.is_file() or sha(failed_path) != metadata["sha256"]:
            raise RuntimeError(f"Failed namespace 30 artifact mismatch: {filename}")
    failed31_manifest = HERE / "FAILED_NAMESPACE31_RECEIPT.json"
    failed31 = json.loads(failed31_manifest.read_text(encoding="utf-8"))
    if failed31["status"] != "FAILED_confirmation_summary_aggregation":
        raise RuntimeError("Failed namespace 31 manifest is missing or changed")
    failed31_dir = HERE / "confirm_20261129_failed_summary_v2"
    for filename, metadata in failed31["files"].items():
        failed_path = failed31_dir / filename
        if not failed_path.is_file() or sha(failed_path) != metadata["sha256"]:
            raise RuntimeError(f"Failed namespace 31 artifact mismatch: {filename}")
    failed32_manifest = HERE / "FAILED_NAMESPACE32_RECEIPT.json"
    failed32 = json.loads(failed32_manifest.read_text(encoding="utf-8"))
    if failed32["status"] != "FAILED_confirmation_summary_integrity":
        raise RuntimeError("Failed namespace 32 manifest is missing or changed")
    failed32_dir = HERE / "confirm_20261129_failed_analysis_v3"
    for filename, metadata in failed32["files"].items():
        failed_path = failed32_dir / filename
        if not failed_path.is_file() or sha(failed_path) != metadata["sha256"]:
            raise RuntimeError(f"Failed namespace 32 artifact mismatch: {filename}")
    reserved_path = HERE / "RESERVED_NAMESPACE_NOTE_20261129.json"
    reserved = json.loads(reserved_path.read_text(encoding="utf-8-sig"))
    if reserved["status"] != "RESERVED_NOT_RUN" or reserved["namespaces"] != [34, 35, 36, 37]:
        raise RuntimeError("Reserved namespace note differs from the workspace audit")
    failed33_manifest = HERE / "FAILED_NAMESPACE33_RECEIPT.json"
    failed33 = json.loads(failed33_manifest.read_text(encoding="utf-8"))
    if failed33["status"] != "FAILED_confirmation_summary_lock_hash":
        raise RuntimeError("Failed namespace 33 manifest is missing or changed")
    failed33_dir = HERE / "confirm_20261129_failed_summary_v4"
    for filename, metadata in failed33["files"].items():
        failed_path = failed33_dir / filename
        if not failed_path.is_file() or sha(failed_path) != metadata["sha256"]:
            raise RuntimeError(f"Failed namespace 33 artifact mismatch: {filename}")
    regression = json.loads(a_regression.read_text(encoding="utf-8"))
    if regression["status"] != "PASS_confirmation_A_old_W5_regression":
        raise RuntimeError("A arm old-W5 regression failed")
    pend = json.loads(pendubot.read_text(encoding="utf-8"))
    codebook_data = json.loads(codebook.read_text(encoding="utf-8"))
    if pend["status"] != "PASS_pendubot_matrix_and_table2_regression":
        raise RuntimeError("Pendubot source gate failed")
    if codebook_data["status"] != "PASS_verified_source_predicate_applied_to_W5_interfaces":
        raise RuntimeError("W5 applicability gate failed")
    run = json.loads((W5 / "RUN.json").read_text(encoding="utf-8"))
    if run["identity"]["split"] == 30:
        raise RuntimeError("Confirmation split is present in the old W5 source")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=HERE.parent.parent, text=True,
                                     encoding="utf-8").strip()
    record = {
        "status": "LOCKED_preconfirmation",
        "freeze_commit": commit,
        "branch": subprocess.check_output(["git", "branch", "--show-current"],
                                           cwd=HERE.parent.parent, text=True,
                                           encoding="utf-8").strip(),
        "protocol_sha256": sha(protocol),
        "runner_sha256": sha(runner),
        "summary_sha256": sha(summary),
        "audit_sha256": sha(audit),
        "lock_builder_sha256": sha(Path(__file__)),
        "pendubot_pdf_sha256": pend["paper_pdf_sha256"],
        "pendubot_verification_sha256": sha(pendubot),
        "codebook_receipt_sha256": sha(codebook),
        "A_regression_receipt_sha256": sha(a_regression),
        "W5_RUN_sha256": sha(W5 / "RUN.json"),
        "W5_original_split": run["identity"]["split"],
        "namespace_split": 40,
        "seed_root": [20261129, 558017, 40],
        "random_stream_ids": {"physical": 0, "A_uniforms": 1,
                              "negative_reference_keys": 2, "C_D_p_n_schedule": 3},
        "attack_paths_per_cell": 608,
        "independent_schedule_batches_per_cell": 19,
        "paths_per_schedule_batch": 32,
        "schedule_batches_per_cell": 19,
        "paths_per_batch": 32,
        "calibration_paths_per_model_arm": 4096,
        "healthy_holdout_paths_per_model_arm": 4096,
        "calibration_paths_per_arm": 4096,
        "holdout_paths_per_arm": 4096,
        "health_order_statistic_rank_1_based": 3893,
        "health_max_score_ticks_zero_based": [5, 149],
        "alarm_comparison": "strict score > calibrated threshold",
        "health_fairness": {"target_fwer": 0.05, "acceptable_point_range": [0.04, 0.06],
                            "A_vs_C_absolute_point_difference_max": 0.01},
        "p_range": [1, 1000],
        "n_range_local_adapter": [0, 999],
        "scenes": [["unstable", angle, onset]
                   for angle in (0., -45., 45.) for onset in (50, 65)],
        "primary_comparison": "A_no_repeat minus C_baldoni_local early path average, six unstable scenes equally weighted",
        "primary_interval": "95% two-sided cluster bootstrap, 20000 replicates, resample complete 32-path batches within each scene, six scenes equally weighted",
        "secondary_gatekeeping": ["A_minus_C_attack_mse_after_primary_only",
                                  "A_minus_C_late_large_accept_after_attack_mse_only",
                                  "A_minus_D_mechanism_after_primary_gate_only"],
        "late_large_accept_rule": "At least one post-first-alarm accepted decoded injected packet with norm >= 100 during the 60-tick attack window",
        "registered_tail_rule": "Attack-window MSE > 1 and >= 10 times same-path negative-reference attack MSE",
        "zero_event_one_sided_confidence": 0.95,
        "primary_threshold_fwer_target": 0.05,
        "python_version": sys.version,
        "failed_namespace30_receipt_sha256": sha(failed_manifest),
        "failed_namespace31_receipt_sha256": sha(failed31_manifest),
        "failed_namespace32_receipt_sha256": sha(failed32_manifest),
        "failed_namespace33_receipt_sha256": sha(failed33_manifest),
        "failed_namespace39_receipt_sha256": sha(failed39_manifest),
        "failed_namespace_excluded": True,
        "failed_prior_namespaces": [30,31,32,33],
        "reserved_unused_namespaces": [34,35,36,37],
        "reserved_namespace_note_sha256": sha(HERE / "RESERVED_NAMESPACE_NOTE_20261129.json"),
        "lock_parent_check": "At runtime HEAD is the lock commit, HEAD^ equals this recorded code-freeze commit, and working tree is clean.",
        "failed_prior_run_paths": ["confirm_20261129_failed_path_index",
                                    "confirm_20261129_failed_summary_v2",
                                    "confirm_20261129_failed_analysis_v3",
                                    "confirm_20261129_failed_summary_v4"],
        "random_draw_usage": "Namespaces 30-33 failed and are excluded. Namespaces 34-37 were reserved or rejected before RNG creation as recorded in the reserved note. Namespace 38 was rejected before RNG creation because lock line endings differed. Namespace 39 consumed fresh streams but failed before output due to an aggregation path-variable error and is excluded. Namespace 40 is the locked new confirmation stream.",
        "interpretation": "Preconfirmation execution lock. All W5 split-16, split-85, and split-90 data remain development/replay only."
    }
    LOCK.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
