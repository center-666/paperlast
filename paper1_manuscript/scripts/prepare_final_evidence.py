"""Read archived evidence and generate the final external-comparison table."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = (Path(r"D:\paperlast-receiver-aware-schedule")
            / "paper1_joint_watermark_fusion_20261126/watermark_research")
EXTERNAL = ROOT / "results/external_half_amplitude_20261207"
SCHEDULING = RESEARCH / "receiver_aware_schedule_20261202"
CLOSURE = RESEARCH / "prealarm_estimation_20261204/final_closure_20261205"
FOUR_DIMENSION = RESEARCH / "general_dimension_theory_20261129/batch3_20261129"
ANALYSIS_ROOT = RESEARCH.parents[1]
ANALYSIS_COMMIT = "ef601ced7e99b236c7a35cef38820216e16e7c65"
ANALYSIS_SOURCE_RELATIVE = Path(
    "paper1_joint_watermark_fusion_20261126/watermark_research/"
    "receiver_aware_schedule_20261202/run_angle_development.py"
)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    sources = []
    protocol = json.loads((EXTERNAL / "PROTOCOL.json").read_bytes())
    summary = json.loads((EXTERNAL / "SUMMARY.json").read_bytes())
    sources.extend([EXTERNAL / "PROTOCOL.json", EXTERNAL / "SUMMARY.json"])
    assert summary["protocol_sha256"] == sha256(sources[0])
    for filename, digest in summary["outputs"].items():
        assert sha256(EXTERNAL / filename) == digest, filename
    arms = protocol["arms"]
    health = {row["arm"]: row for row in read_csv(EXTERNAL / "HEALTH.csv")}
    all_results = read_csv(EXTERNAL / "ARM_SUMMARY.csv")
    by_group = {(row["group"], row["arm"]): row for row in all_results}
    paired = read_csv(EXTERNAL / "PAIRED_DIFFERENCES.csv")
    sources.extend(EXTERNAL / name for name in ("HEALTH.csv", "ARM_SUMMARY.csv", "PAIRED_DIFFERENCES.csv"))
    mechanism_path = SCHEDULING / "confirmation/MECHANISM_SUMMARY.csv"
    mechanism = read_csv(mechanism_path)
    sources.append(mechanism_path)
    common = [row for row in mechanism if row["analysis"] in {
        "cross_threshold_detection", "cross_threshold_health_fwer", "cross_threshold_difference"
    } and row["direction"] in {"six_scenes_equal", "+45deg", "healthy_validation"}]

    codebook_path = CLOSURE / "codebook_modelmatched_paths.csv"
    codebook_summary_path = CLOSURE / "codebook_modelmatched_summary.csv"
    fixed_attack_summary_path = CLOSURE / "codebook_summary.csv"
    arm_means_path = CLOSURE / "arm_mean_intervals.csv"
    codebook = [row for row in read_csv(codebook_path) if row["mode"] == "exact"]
    sources.extend([codebook_path, codebook_summary_path, fixed_attack_summary_path, arm_means_path,
                    CLOSURE / "FINAL_CLOSURE_REPORT_ZH.md"])
    aggregate_row = next(row for row in read_csv(fixed_attack_summary_path)
                         if row["mode"] == "exact" and row["metric"] == "early3_edge")
    index = {(int(row["scene"]), int(row["path"]), row["codebook"]): float(row["early3_edge"])
             for row in codebook}
    values = np.array([[[index[scene, path, arm] for arm in ("axial", "rot45")]
                        for path in range(512)] for scene in range(6)])
    means = values.mean(axis=(0, 1))
    delta = values[:, :, 1] - values[:, :, 0]
    report_text = (CLOSURE / "FINAL_CLOSURE_REPORT_ZH.md").read_text(encoding="utf-8").replace("−", "-")
    reported = re.search(
        r"\| 精确，全部三方向 \| ([\d.]+)% \| ([\d.]+)% \| ([+-][\d.]+) pp \[([+-][\d.]+), ([+-][\d.]+)\] \|",
        report_text,
    )
    if not reported:
        raise ValueError("The model-matched overall comparison is absent from the source report.")
    assert reported.groups()[:3] == (
        f"{100*means[0]:.2f}", f"{100*means[1]:.2f}", f"{100*delta.mean():+.2f}"
    )
    codebook_means = read_csv(arm_means_path)
    crosscheck_means = {
        row["method"]: float(row["mean"])
        for row in codebook_means
        if row["file"] == codebook_path.name and row["mode"] == "exact"
        and row["metric"] == "early3_edge"
    }
    np.testing.assert_allclose(
        [means[0], means[1]], [crosscheck_means["axial"], crosscheck_means["rot45"]],
        rtol=0, atol=1e-14,
    )
    random = np.random.default_rng(2026120522)
    draws = np.empty(20000)
    for first in range(0, len(draws), 100):
        indices = random.integers(512, size=(100, 6, 512))
        draws[first:first + 100] = delta[np.arange(6)[None, :, None], indices].mean(axis=(1, 2))
    orientation = {"paths": len(codebook) // 2, "axial": float(means[0]), "rot45": float(means[1]),
                   "difference_rot45_minus_axial": float(delta.mean()),
                   "paired_ci95_recomputed": np.quantile(draws, [0.025, 0.975]).tolist(),
                   "published_ci95_pp": [float(value) for value in reported.groups()[3:]],
                   "resampling_seed": 2026120522, "replicates": len(draws),
                   "scope": "Same encoded model-consistent attack, keys and physical paths; receiver-independent scores.",
                   "path_rows_sha256": sha256(codebook_path),
                   "arm_mean_crosscheck_sha256": sha256(arm_means_path),
                   "separate_aggregate_summary_row": aggregate_row,
                   "separate_aggregate_summary_scope": "codebook_summary.csv summarizes fixed decoded-physical attacks, while the manuscript comparison uses codebook_modelmatched_paths.csv with codebook-matched attack generation.",
                   "summary_table_consistent_with_paths": None}
    print("orientation", orientation)

    sys.path.insert(0, str(SCHEDULING))
    import design_schedule as design
    geometry_path = SCHEDULING.parent / "first3_receiver_theory_20261129/FROZEN_GEOMETRY.npz"
    sources.extend([Path(design.__file__), geometry_path])
    policy_path = SCHEDULING / "ANGLE_POLICIES.json"
    policies = json.loads(policy_path.read_bytes())
    numbers_lock_path = CLOSURE / "paper_numbers_lock.json"
    numbers_lock = json.loads(numbers_lock_path.read_bytes())
    analysis_source = ANALYSIS_ROOT / ANALYSIS_SOURCE_RELATIVE
    pinned_source = subprocess.check_output(
        ["git", "-C", str(ANALYSIS_ROOT), "show",
         f"{ANALYSIS_COMMIT}:{ANALYSIS_SOURCE_RELATIVE.as_posix()}"]
    )
    assert sha256(analysis_source) == hashlib.sha256(pinned_source).hexdigest()
    assert numbers_lock["baseline"]["analysis_tree"] == ANALYSIS_COMMIT
    assert numbers_lock["baseline"]["frozen_backend"] == protocol["backend_commit"]
    sources.extend([policy_path, numbers_lock_path, analysis_source])
    code_provenance = {
        "analysis_tree_commit": ANALYSIS_COMMIT,
        "analysis_source_path": str(ANALYSIS_SOURCE_RELATIVE).replace("\\", "/"),
        "analysis_source_sha256": sha256(analysis_source),
        "analysis_source_matches_commit_blob": True,
        "frozen_backend_commit": protocol["backend_commit"],
        "numbers_lock_sha256": sha256(numbers_lock_path),
    }
    selected_p = policies["arms"]["schedule_phi90"]["opposite_probability"]
    budget = policies["entropy_loss_bits_per_step"]

    def entropy(p):
        return -p * np.log2(p) - (1 - p) * np.log2((1 - p) / 2)

    endpoint = brentq(lambda p: entropy(p) - np.log2(3) + budget, 1 / 3, 0.9)
    np.testing.assert_allclose(endpoint, selected_p, atol=1e-12, rtol=0)
    information = []
    with np.load(geometry_path) as geometry:
        grams = [design.enumerate_grams(geometry, edge) for edge in range(len(geometry["unstable_links"]))]
        for p in (1 / 3, selected_p, 0.460540, 0.461):
            probabilities = np.array([
                0.25 * (p if (b - a) % 4 == 2 else (1 - p) / 2)
                * (p if (c - b) % 4 == 2 else (1 - p) / 2)
                for a, b, c in design.WORDS
            ])
            eigenvalues = [float(np.linalg.eigvalsh(np.einsum("w,wij->ij", probabilities, g))[0]) for g in grams]
            information.append({"p": p, "Phi": min(eigenvalues), "sender_values": eigenvalues})
    print("information", information)

    geometry_4d_path = FOUR_DIMENSION / "E2_4D_GEOMETRY.csv"
    empirical_path = FOUR_DIMENSION / "E2_4D_EARLY3_EMPIRICAL.csv"
    bounds_path = FOUR_DIMENSION / "E2_4D_EARLY3_BOUNDS.csv"
    run_path = FOUR_DIMENSION / "D_E_RUN.json"
    sources.extend([geometry_4d_path, empirical_path, bounds_path, run_path])
    geometry_4d = read_csv(geometry_4d_path)
    empirical = [row for row in read_csv(empirical_path) if row["input"] == "continuous"]
    bounds = [row for row in read_csv(bounds_path) if row["input"] == "continuous"]
    run = json.loads(run_path.read_bytes())
    for path in (geometry_4d_path, empirical_path, bounds_path):
        assert sha256(path) == run["output_sha256"][path.name], path
    assert all(int(row["state_dimension"]) == 4 and int(row["report_dimension"]) == 2
               and int(row["rank_H"]) == 2 and int(row["rank_O_8"]) == 2 for row in geometry_4d)
    assert all(int(row["paths"]) == 512 for row in empirical)
    higher_dimension = {"configurations": len(empirical), "paths_per_configuration": 512,
                        "state_dimension": 4, "measurement_dimension": 2, "rank_H": 2,
                        "rank_O_8": 2, "parity_dimension": 14,
                        "empirical_detection_range": [min(float(row["empirical_early3_rate"]) for row in empirical),
                                                      max(float(row["empirical_early3_rate"]) for row in empirical)],
                        "key_average_bound_range": [min(float(row["exact_key_average_early3_lower"]) for row in bounds),
                                                    max(float(row["exact_key_average_early3_lower"]) for row in bounds)],
                        "score_replay_error": run["E2"]["E2_max_compiled_archive_error"],
                        "scope": "Deterministic replay of existing receiver data, continuous-input records only"}
    evidence = {"orientation": orientation, "information": information,
                "code_provenance": code_provenance,
                "entropy_budget": budget, "entropy_at_selected_p": float(entropy(selected_p)),
                "entropy_if_one_edge_deleted_upper": float((1 + 3 * np.log2(3)) / 4),
                "common_threshold_replay": common, "higher_dimension": higher_dimension,
                "external_overall": summary["overall"], "external_health": summary["healthy"],
                "external_differences": paired,
                "source_sha256": {str(path): sha256(path) for path in sources}}
    destination = ROOT / "tables/final_evidence_20261207.json"
    destination.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8", newline="\n")
    table = [
        r"\begin{table*}[!t]", r"\centering",
        r"\caption{Half-amplitude comparison with the same causal detector and distributed estimator.}",
        r"\label{tab:external_baseline}", r"\small", r"\setlength{\tabcolsep}{6pt}",
        r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
        r"Policy & Threshold & FAR (\%) & Detection (\%) & Mean MSE & Max MSE \\",
        r"\midrule",
    ]
    for arm in arms:
        overall = by_group["Overall", arm]
        healthy = health[arm]
        table.append(
            f"{arm} & {float(healthy['threshold']):.3f} & {100*float(healthy['far']):.2f} & "
            f"{100*float(overall['detection']):.2f} & "
            f"{float(overall['mean_mse']):.5f} & {float(overall['max_mse']):.5f} \\\\"
        )
    table.extend([
        r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
        r"\begin{minipage}{0.98\textwidth}\footnotesize",
        (f"Each arm uses {protocol['attack_paths_per_scene'] * len(protocol['scenes']):,} paired attack paths "
         f"across six direction--onset conditions and separate {protocol['calibration_paths']:,}-path "
         "attack-free calibration and holdout sets. Holdout FAR exact 95\\% intervals in row order are "
         + ", ".join(f"$[{100*float(health[arm]['far_lo95']):.2f},"
                     f"{100*float(health[arm]['far_hi95']):.2f}]\\%$" for arm in arms)
         + ". Overall-detection 95\\% intervals are "
         + ", ".join(f"$[{100*float(by_group['Overall', arm]['detection_lo95']):.2f},"
                     f"{100*float(by_group['Overall', arm]['detection_hi95']):.2f}]\\%$" for arm in arms)
         + ". Mean-MSE 95\\% intervals are "
         + ", ".join(f"$[{float(by_group['Overall', arm]['mean_mse_lo95']):.5f},"
                     f"{float(by_group['Overall', arm]['mean_mse_hi95']):.5f}]$" for arm in arms)
         + ". Detection and mean-MSE intervals resample complete paths within each direction--onset condition."),
        r"\end{minipage}", r"\end{table*}", "",
    ])
    (ROOT / "tables/external_baseline.tex").write_text(
        "\n".join(table), encoding="utf-8", newline="\n"
    )
    print("Saved", destination)


if __name__ == "__main__":
    main()
