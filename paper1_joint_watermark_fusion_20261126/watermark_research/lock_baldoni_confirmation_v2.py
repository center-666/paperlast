"""Create the one-way preconfirmation lock after implementation is committed."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIRM_OUT = HERE / "confirm_20261129_v2"
LOCK = HERE / "BALDONI_CONFIRM_LOCK_V2.json"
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
    protocol = HERE / "BALDONI_W5_CONFIRM_PROTOCOL_V2_20261129.md"
    runner = HERE / "run_baldoni_w5_confirmation_v2.py"
    summary = HERE / "summarize_baldoni_w5_confirmation_v2.py"
    audit = HERE / "audit_baldoni_confirmation_runner_v2.py"
    pendubot = HERE / "BALDONI_PENDUBOT_VERIFICATION.json"
    codebook = HERE / "W5_BALDONI_CODEBOOK_RECEIPT.json"
    a_regression = HERE / "BALDONI_CONFIRM_A_REGRESSION_V2.json"
    failed_manifest = HERE / "FAILED_NAMESPACE30_RECEIPT.json"
    failed = json.loads(failed_manifest.read_text(encoding="utf-8"))
    if failed["status"] != "FAILED_execution_metadata_path_index":
        raise RuntimeError("Failed namespace 30 manifest is missing or changed")
    failed_dir = HERE / "confirm_20261129_failed_path_index"
    for filename, metadata in failed["files"].items():
        failed_path = failed_dir / filename
        if not failed_path.is_file() or sha(failed_path) != metadata["sha256"]:
            raise RuntimeError(f"Failed namespace 30 artifact mismatch: {filename}")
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
        "namespace_split": 31,
        "seed_root": [20261129, 558017, 31],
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
        "failed_namespace_receipt_sha256": sha(failed_manifest),
        "failed_namespace_excluded": True,
        "failed_prior_namespace": 30,
        "failed_prior_run_path": "confirm_20261129_failed_path_index",
        "random_draw_usage": "Namespace 30 path-index metadata bug was detected before endpoint analysis; those raw outputs are preserved as failed and excluded. Namespace 31 is a new RNG stream.",
        "interpretation": "Preconfirmation execution lock. All W5 split-16, split-85, and split-90 data remain development/replay only."
    }
    LOCK.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
