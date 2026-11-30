"""Create the immutable one-way namespace42 confirmation lock."""
import csv
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy
import mpmath

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
W5=Path(r"D:\paperlast-w5-frozen-b5d2bb9")
LOCK=HERE/"HALF_AMPLITUDE_LOCK_SPLIT42.json"
OUT=HERE/"confirm_split42"
BRANCH="watermark-half-amplitude-confirm-20261130"
EXPECTED_B5="b5d2bb9db633dc30a607a493ff4964fc30b9f5c3"
BASELINE="e6c9322f147b3ca954ea082dff09087d5df64096"
W5_FILES=[
    "paper1_watermark_early_detection_20261125/comparators/transfer_validation/METHOD_FREEZE.md",
    "paper1_watermark_early_detection_20261125/comparators/transfer_validation/THEORY.md",
    "paper1_watermark_early_detection_20261125/comparators/transfer_validation/PROTOCOL.md",
    "paper1_watermark_early_detection_20261125/comparators/transfer_validation/study_transfer.py",
    "paper1_watermark_early_detection_20261125/comparators/transfer_validation/verify_transfer.py",
    "paper1_watermark_early_detection_20261125/comparators/transfer_validation/confirm/RUN.json",
    "paper1_watermark_early_detection_20261125/comparators/transfer_validation/confirm/health_fwer.csv",
    "paper1_watermark_early_detection_20261125/comparators/transfer_validation/dev/RUN.json",
    "paper1_watermark_early_detection_20261125/comparators/experiment.py",
    "paper1_watermark_early_detection_20261125/comparators/projection.c",
    "paper1_watermark_early_detection_20261125/online_scores.py",
    "paper1_watermark_early_detection_20261125/matched_glrt.py",
    "paper1_watermark_early_detection_20261125/study.py",
    "paper1_watermark_early_detection_20261125/comparators/rotation_markov.py",
    "paper1_watermark_early_detection_20261125/watermark_keys.py",
    "paper1_watermark_early_detection_20261125/run_stage1.py",
    "paper1_sscd_commonrandom_20261122/run_crn_development.py",
    "paper1_sscd_dev_protocol_20261122/run_development.py",
    "paper1_common_g50_gain_acceptance_20261121/run_common_g_50.py",
    "paper1_common_g50_gain_acceptance_20261121/physical_configuration.json",
    "paper1_50node_tv_gate_theory_20261121/source_model.py",
    "paper1_original50_source_20261121/configuration_snapshot.json",
]
LOCAL_LOCK_FILES=[
    ".gitattributes","HALF_AMPLITUDE_LOCK.json",
    "confirm_split41/FAILED_NAMESPACE41_RECEIPT.json",
    "confirm_split41/PROGRESS.json",
    "HALF_AMPLITUDE_PROTOCOL.md","half_amplitude_study.py",
    "build_half_amplitude_lock.py","run_half_amplitude_confirmation.py",
    "summarize_half_amplitude.py","verify_half_amplitude.py",
    "build_confirmation_report.py",
    "verify_namespace.py","build_preconfirm_report.py",
    "TIMING_CORRECTION.md","HALF_AMPLITUDE_GEOMETRY.csv",
    "DEVELOPMENT_PRECHECK.json","DEV_PATHS.csv","DEV_SCENE_PLANNING.csv",
    "DEV_OUTCOME_PATHS.csv","DEV_OUTCOME_SUMMARY.csv","NAMESPACE_AUDIT.json",
    "RESULTS_BEFORE_LOCK_ZH.md",
    "theory/THEORY_OPTIMALITY_ZH.md","theory/PROOF_REVIEW_ZH.md",
    "theory/RESULTS_A2_ZH.md","theory/SOURCES.json","theory/REVIEW.json",
    "theory/check_optimality.py","theory/SVD_CHECKS.csv",
    "theory/EXACT_FACTOR_IDENTITIES.json","theory/BOUNDARY_ALPHA_I.json",
    "theory/BOUNDARY_NONCOMMUTING.json","theory/POLICY_EXAMPLES.json",
    "theory/PAIR_ENTROPY_COUNTEREXAMPLE.json",
    "literature/LITERATURE_DIFFERENCES_ZH.md","literature/LITERATURE_SOURCES.json",
    "literature/PRIOR_ZHOU_FULLTEXT_REVIEW.json",
]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(cwd,*args):
    return subprocess.check_output(["git",*args],cwd=cwd,text=True,encoding="utf-8").strip()


def file_map(root,names):
    output={}
    for name in names:
        path=root/name
        if not path.is_file():
            raise FileNotFoundError(path)
        output[name]={"sha256":digest(path),"bytes":path.stat().st_size}
    return output


def main():
    if LOCK.exists():
        raise FileExistsError(f"Refusing to replace immutable lock {LOCK}")
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError("split42 confirmation output is not empty")
    if git(REPO,"status","--porcelain"):
        raise RuntimeError("Commit and push all source/protocol files before lock creation.")
    branch=git(REPO,"branch","--show-current")
    if branch!=BRANCH:
        raise RuntimeError(("unexpected branch",branch))
    baseline=git(REPO,"rev-parse",BASELINE)
    if baseline!=BASELINE:
        raise RuntimeError(("integrated baseline object mismatch",baseline))
    w5_head=git(W5,"rev-parse","HEAD")
    if w5_head!=EXPECTED_B5:
        raise RuntimeError(("frozen W5 checkout mismatch",w5_head))
    namespace_audit=json.loads((HERE/"NAMESPACE_AUDIT.json").read_text(encoding="utf-8"))
    if namespace_audit["status"]!="PASS_namespace42_root_audit":
        raise RuntimeError("Namespace audit did not pass")
    if (namespace_audit["new_root"]!=[20261130,883701,42] or
        namespace_audit["new_random_numbers_consumed"] is not False or
        len(namespace_audit["prior_Baldoni_namespaces_checked"])!=11 or
        any(row["namespace_collision_with_new_root"]
            for row in namespace_audit["prior_Baldoni_namespaces_checked"])):
        raise RuntimeError("Prior confirmation namespace inventory check failed")
    prior_attempt=namespace_audit["prior_half_amplitude_attempts"][0]
    failed_receipt=json.loads((HERE/prior_attempt["receipt_path"]).read_text(encoding="utf-8"))
    if (failed_receipt["status"]!="FAILED_namespace41_half_amplitude_confirmation" or
        failed_receipt["namespace_root"]!=[20261130,883701,41] or
        failed_receipt["random_numbers_consumed"] is not True or
        failed_receipt["completed_attack_batches"]!=0):
        raise RuntimeError("Consumed namespace41 failure record is invalid")
    dev=json.loads((HERE/"DEVELOPMENT_PRECHECK.json").read_text(encoding="utf-8"))
    if dev["status"]!="PASS_half_amplitude_development_precheck":
        raise RuntimeError("Half-amplitude old-path precheck did not pass")
    if (dev["attack_input_norm_ratio"]!=0.5 or dev["attack_input_squared_energy_ratio"]!=0.25
        or dev["new_independent_paths"]!=0 or dev["new_thresholds"]!=0):
        raise RuntimeError("Development precheck reports an unexpected input/sample identity")
    if dev["old_split21_probe_regression"]["maximum_physical_probe_error"]!=0 or \
       dev["old_split21_probe_regression"]["maximum_key_probe_error"]!=0 or \
       dev["old_split21_probe_regression"]["maximum_path_id_error"]!=0:
        raise RuntimeError("Split21 path identity regression failed")
    if dev["full_scale_legacy_detector_regression"]["early_edge_mask_mismatches"]!=0:
        raise RuntimeError("Full-scale W5 score regression failed")
    dominance=dev["full_scanner_candidate_dominance"]
    if dominance["status"]!="PASS_full_scanner_equals_max_of_all_eight_candidates_at_first_three_reports" or \
       dominance["maximum_abs_reconstruction_error"]>2e-8 or \
       dominance["minimum_full_scan_minus_true_onset_candidate"] < -2e-8:
        raise RuntimeError("Full scanner candidate-score dominance regression failed")
    if dev["half_scale_energy_regression"]["status"]!="PASS":
        raise RuntimeError("Half-scale energy regression failed")
    if dev["confirm_batches_per_scene"]!=132 or dev["confirm_paths_per_scene"]!=4224:
        raise RuntimeError("Development variance plan differs from sample lock")
    expected_power={"no_repeat":0.8075,"iid":0.6994,"no_opposite":0.5827}
    for arm,expected in expected_power.items():
        actual=dev["deterministic_half_amplitude_geometry"][
            "equal_sender_direction_schedule_weight_true_template_power"][arm]
        if abs(actual-expected)>0.001:
            raise RuntimeError(("single-template geometry regression",arm,actual,expected))
    a2=json.loads((HERE/"theory/REVIEW.json").read_text(encoding="utf-8"))
    if a2["status"]!="PASS_A2_EXACT_AND_NUMERICAL_CHECKS":
        raise RuntimeError("A2 deterministic audit failed")
    lit=json.loads((HERE/"literature/LITERATURE_SOURCES.json").read_text(encoding="utf-8"))
    if lit["scope_limit"]=="":
        raise RuntimeError("Literature evidence scope is missing")
    integrated_first3=REPO/"paper1_joint_watermark_fusion_20261126/watermark_research/first3_receiver_theory_20261129"
    w5_run=json.loads((W5/W5_FILES[5]).read_text(encoding="utf-8"))
    if w5_run["identity"]["split"]!=22 or w5_run["identity"]["paths_per_scene"]!=1024:
        raise RuntimeError("W5 split22 threshold/analysis identity differs")
    thresholds_by_model={
        model:{arm:float(w5_run["thresholds"][model][f"{arm}_exact"]["threshold"])
               for arm in ("no_repeat","iid","no_opposite","negative")}
        for model in ("unstable","stable")
    }
    thresholds=thresholds_by_model["unstable"]
    local_hashes=file_map(HERE,LOCAL_LOCK_FILES)
    dependency_hashes=file_map(W5,W5_FILES)
    record={
        "status":"LOCKED_preconfirmation",
        "freeze_commit":git(REPO,"rev-parse","HEAD"),
        "branch":branch,
        "integrated_baseline_commit":baseline,
        "W5_frozen_commit":w5_head,
        "W5_confirm_RUN_sha256":digest(W5/W5_FILES[5]),
        "W5_dev_RUN_sha256":digest(W5/W5_FILES[7]),
        "W5_frozen_confirm_execution_commit":w5_run["execution_commit"],
        "integrated_first3_geometry_sha256":digest(
            integrated_first3/"FROZEN_GEOMETRY.npz"),
        "integrated_first3_timing_table_sha256":digest(
            integrated_first3/"TIMING_AND_TEMPLATES.csv"),
        "integrated_first3_triple_matrix_table_sha256":digest(
            integrated_first3/"ALL_64_TRIPLE_MATRICES.csv"),
        "thresholds":thresholds,
        "thresholds_by_model":thresholds_by_model,
        "thresholds_unstable_exact":{
            f"{arm}_exact":value for arm,value in thresholds.items()},
        "threshold_rule":"strict score > threshold",
        "W5_transfer_confirm_paths_per_scene":w5_run["identity"]["paths_per_scene"],
        "W5_transfer_confirm_split":w5_run["identity"]["split"],
        "method_arms":{
            "A":"quarter-state no-repeat: initial floor(4U), each offset floor(3U)+1 modulo4",
            "B":"iid quarter-state: floor(4U) independently per sender and report",
            "C":"no-opposite equal-budget: initial floor(4U), offsets {0,1,3} equally",
        },
        "attack_scale_after_original_normalization":0.5,
        "expected_decoded_report_norm_ratio":0.5,
        "expected_total_squared_input_energy_ratio":0.25,
        "scenario_order":[
            {"scene":0,"angle_degrees":0.0,"onset":50},
            {"scene":1,"angle_degrees":0.0,"onset":65},
            {"scene":2,"angle_degrees":-45.0,"onset":50},
            {"scene":3,"angle_degrees":-45.0,"onset":65},
            {"scene":4,"angle_degrees":45.0,"onset":50},
            {"scene":5,"angle_degrees":45.0,"onset":65},
        ],
        "attacked_support":"All six registered W5 edges",
        "attack_window_half_open_ticks":"[onset,onset+60)",
        "alarm_ticks_zero_based":"5..149",
        "main_endpoint":"Within each physical path, average the six attacked-edge hit indicators in the first three attacked reports.",
        "primary_comparison":"A_no_repeat minus B_iid, equal-weight average over six scenes",
        "sample_size_per_scene":4224,
        "independent_batches_per_scene":132,
        "batch_size":32,
        "health_holdout_paths_per_model":4096,
        "health_holdout_batches_per_model":128,
        "health_models":["unstable","stable"],
        "health_fairness":{
            "target_fwer":0.05,"A_and_B_point_range":[0.04,0.06],
            "A_vs_B_absolute_point_difference_max":0.01,
            "C_is_reported":True,
            "path_event":"any target edge alarm at any zero-based tick 5..149",
            "thresholds_are_frozen_from_split22":True,
        },
        "sample_size_plan":{
            "source_split":21,
            "source_paths_per_scene":256,
            "sample_variance_planned_batches":dev["sample_variance_batches_required"],
            "discordance_sensitivity_batches":dev["discordance_sensitivity"]["batches_required"],
            "locked_batches":132,
            "target_normal_interval_halfwidth":0.01,
            "conservative_planned_standard_error":dev["planned_standard_error_from_discordance_sensitivity"],
            "conservative_normal_interval_halfwidth":
                1.96*dev["planned_standard_error_from_discordance_sensitivity"],
            "formula":"K=max(20,ceil((1.96/.01)^2 sum_h Var(batch mean difference_h)/36)); then also take max with the registered per-path any-edge discordance sensitivity K.",
        },
        "analysis":{
            "bootstrap_replicates":20000,
            "bootstrap_seed":[20261130,883701,9101],
            "resampling_unit":"complete shared 32-path batch within each scene",
            "scene_weights":"six scenes equally weighted",
            "confidence_level":0.95,
            "health_intervals":"path-level exact Clopper-Pearson 95%",
            "A_minus_C":"secondary descriptive",
            "mse_and_tail":"all three arms reported as paired secondary outcomes",
        },
        "seed_namespace_root":[20261130,883701,42],
        "random_components":{"physical":0,"shared_quarter_uniforms":1,"negative_reference_draws":2},
        "stream_suffix_attack":"[scene,population=2,batch,component]",
        "stream_suffix_health":"[model_index,population=3,batch,component]",
        "path_id_rule":"batch_id*32+local_path_id",
        "arms_share_physical_and_uniform_components":True,
        "namespace_audit_sha256":digest(HERE/"NAMESPACE_AUDIT.json"),
        "prior_Baldoni_namespace_inventory":namespace_audit["prior_Baldoni_namespaces_checked"],
        "development_precheck_sha256":digest(HERE/"DEVELOPMENT_PRECHECK.json"),
        "A2_review_sha256":digest(HERE/"theory/REVIEW.json"),
        "literature_sources_sha256":digest(HERE/"literature/LITERATURE_SOURCES.json"),
        "W5_source_hashes":dependency_hashes,
        "local_freeze_file_hashes":local_hashes,
        "python":sys.version,"numpy":np.__version__,"scipy":scipy.__version__,
        "mpmath":mpmath.__version__,
        "validation":"Runner requires clean worktree, HEAD=lock commit, HEAD^=freeze_commit, matching branch and indexed lock blob after LF normalization.",
        "prior_failed_namespace41_receipt_sha256":digest(
            HERE/"confirm_split41/FAILED_NAMESPACE41_RECEIPT.json"),
        "evidence_scope":"split21 is development planning/replay; split22 supplies frozen W5 thresholds and source comparator; namespace41 failed before a complete batch and is excluded; only split42 may be confirmation.",
    }
    LOCK.write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n",
                    encoding="utf-8",newline="\n")
    print(json.dumps(record,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
