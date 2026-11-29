"""Create the one-way preconfirmation lock after implementation is committed."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIRM_OUT = HERE / "confirm_20261129_v4"
LOCK = HERE / "BALDONI_CONFIRM_LOCK_V4.json"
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
    protocol = HERE / "BALDONI_W5_CONFIRM_PROTOCOL_V4_20261129.md"
    runner = HERE / "run_baldoni_w5_confirmation_v4.py"
    summary = HERE / "summarize_baldoni_w5_confirmation_v4.py"
    audit = HERE / "audit_baldoni_confirmation_runner_v4.py"
    pendubot = HERE / "BALDONI_PENDUBOT_VERIFICATION.json"
    codebook = HERE / "W5_BALDONI_CODEBOOK_RECEIPT.json"
    a_regression = HERE / "BALDONI_CONFIRM_A_REGRESSION_V4.json"
    failed_manifest = HERE / "FAILED_NAMESPACE30_RECEIPT.json"
    failed = json.loads(failed_manifest.read_text(encoding="utf-8"))
    if failed["status"] != "FAILED_execution_metadata_path_index":
        raise RuntimeError("Failed namespace 30 manifest is missing or changed")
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
    if failed32["status"] != "FAILED_confirmation_summary_validation":
        raise RuntimeError("Failed namespace 32 manifest is missing or changed")
    failed32_dir = HERE / "confirm_20261129_failed_analysis_v3"
    for filename, metadata in failed32["files"].items():
        failed_path = failed32_dir / filename
        if not failed_path.is_file() or sha(failed_path) != metadata["sha256"]:
            raise RuntimeError(f"Failed namespace 32 artifact mismatch: {filename}")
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
        "namespace_split": 33,
        "seed_root": [20261129, 558017, 33],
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
        "p_range": [1, 1000],
        "n_range_local_adapter": [0, 999],
        "scenes": [["unstable", angle, onset]
                   for angle in (0., -45., 45.) for onset in (50, 65)],
        "primary_comparison": "A_no_repeat minus C_baldoni_local early path average, six unstable scenes equally weighted",
        "primary_threshold_fwer_target": 0.05,
        "python_version": sys.version,
        "failed_namespace30_receipt_sha256": sha(failed_manifest),
        "failed_namespace31_receipt_sha256": sha(failed31_manifest),
        "failed_namespace32_receipt_sha256": sha(failed32_manifest),
        "failed_namespace_excluded": True,
        "failed_prior_namespaces": [30,31,32],
        "failed_prior_run_paths": ["confirm_20261129_failed_path_index",
                                    "confirm_20261129_failed_summary_v2",
                                    "confirm_20261129_failed_analysis_v3"],
        "random_draw_usage": "Namespaces 30, 31 and 32 failed and are preserved/excluded. Namespace 30 had path-index metadata errors, namespace 31 summary aggregation was invalid, and namespace 32 failed its summary integrity gate. Namespace 33 uses a new RNG stream.",
        "interpretation": "Preconfirmation execution lock. All W5 split-16, split-85, and split-90 data remain development/replay only."
    }
    LOCK.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
