"""Generate the separate W5 weighted-schedule confirmation table and geometry plot."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq


PROJECT = Path(__file__).resolve().parents[1]
REPOSITORY = PROJECT.parent
RESEARCH = (
    REPOSITORY.parent
    / "paperlast-receiver-aware-schedule"
    / "paper1_joint_watermark_fusion_20261126"
    / "watermark_research"
    / "receiver_aware_schedule_20261202"
)
CONFIRMATION = RESEARCH / "confirmation"
GEOMETRY = (
    REPOSITORY
    / "paper1_joint_watermark_fusion_20261126"
    / "watermark_research"
    / "half_amplitude_confirm_20261130"
    / "HALF_AMPLITUDE_GEOMETRY.csv"
)
LOCK = GEOMETRY.parent / "HALF_AMPLITUDE_LOCK_SPLIT42.json"
OUTPUT_TABLE = PROJECT / "tables" / "weighted_confirmation.tex"
OUTPUT_TABLE_CSV = PROJECT / "tables" / "weighted_confirmation_data.csv"
OUTPUT_MECHANISM_TABLE = PROJECT / "tables" / "weighted_mechanism.tex"
OUTPUT_MECHANISM_CSV = PROJECT / "tables" / "weighted_mechanism_data.csv"
OUTPUT_PARETO = PROJECT / "figures" / "switching_entropy_pareto.pdf"
OUTPUT_PARETO_PNG = PROJECT / "figures" / "switching_entropy_pareto.png"
OUTPUT_PARETO_CSV = PROJECT / "figures" / "switching_entropy_pareto_data.csv"
OUTPUT_MANIFEST = PROJECT / "tables" / "weighted_policy_manifest.json"
MECHANISM_SHA256 = "2b380ae11433a97a801f3eecc9a9b5e5f605480da748ed311476550a2d8aa030"

SCHEDULES = ("uniform_phi90", "schedule_phi90")
LABELS = {
    "uniform_phi90": "Uniform no-repeat",
    "schedule_phi90": "Weighted no-repeat",
}
COLORS = {"uniform_phi90": "#1f5a8c", "schedule_phi90": "#d97706"}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def entropy_bits(p: float) -> float:
    q = (1.0 - p) / 2.0
    if p <= 0 or q <= 0:
        return 0.0
    return -p * math.log2(p) - 2.0 * q * math.log2(q)


def check_inputs() -> tuple[dict, dict, dict, dict[str, str], dict[str, float], list[dict[str, str]]]:
    protocol_path = RESEARCH / "CONFIRMATION_PROTOCOL.json"
    summary_path = CONFIRMATION / "CONFIRMATION_SUMMARY.json"
    archive_path = CONFIRMATION / "CONFIRMATION_PATHS.npz"
    mechanism_path = CONFIRMATION / "MECHANISM_SUMMARY.csv"
    policies_path = RESEARCH / "ANGLE_POLICIES.json"

    protocol = read_json(protocol_path)
    summary = read_json(summary_path)
    policies = read_json(policies_path)
    lock = read_json(LOCK)

    if sha256(protocol_path) != summary["protocol_sha256"]:
        raise ValueError("The confirmation protocol hash does not match its summary.")
    if sha256(archive_path) != summary["path_archive_sha256"]:
        raise ValueError("The confirmation path archive hash does not match its summary.")
    expected_geometry = lock["local_freeze_file_hashes"][GEOMETRY.name]["sha256"]
    if sha256(GEOMETRY) != expected_geometry:
        raise ValueError("The frozen geometry table hash does not match its lock.")

    source_hashes: dict[str, str] = {
        "confirmation_protocol": sha256(protocol_path),
        "confirmation_summary": sha256(summary_path),
        "confirmation_archive": sha256(archive_path),
        "mechanism_summary": sha256(mechanism_path),
        "geometry_table": sha256(GEOMETRY),
        "geometry_lock": sha256(LOCK),
        "schedule_policies": sha256(policies_path),
    }
    if source_hashes["mechanism_summary"] != MECHANISM_SHA256:
        raise ValueError("The post-confirmation mechanism summary hash changed.")
    with (CONFIRMATION / "MECHANISM_SUMMARY.csv").open(
            "r", encoding="utf-8-sig", newline="") as stream:
        mechanism_rows = list(csv.DictReader(stream))
    geometry_powers = {
        row["schedule"]: float(row["estimate"])
        for row in mechanism_rows
        if row["analysis"] == "old_geometry_enumeration"
        and row["metric"] == "single_template_power"
        and row["threshold"] == "22.40282852857648"
    }
    if set(geometry_powers) != set(SCHEDULES):
        raise ValueError("The mechanism summary lacks the frozen geometry cross-check.")
    for name, entry in protocol["source_hashes"].items():
        source_root = RESEARCH if entry["root"] == "research" else Path(r"D:\paperlast-w5-frozen-b5d2bb9")
        source = source_root / Path(entry["path"])
        actual = sha256(source)
        if actual != entry["sha256"]:
            raise ValueError(f"Locked confirmation source changed: {name}")
        source_hashes[f"locked_{name}"] = actual

    if summary["confirmation_paths"] != 6_144:
        raise ValueError("Unexpected weighted-confirmation path count.")
    if list(protocol["schedule_order"]) != list(SCHEDULES):
        raise ValueError("Schedule order differs from the locked confirmation protocol.")
    for name in SCHEDULES:
        policy = policies["arms"][name]
        if float(policy["phi_degrees"]) != 90.0:
            raise ValueError("The weighted confirmation must use the 90-degree set.")
        p_protocol = float(protocol["cyclic_successor_probabilities"][name][1])
        if not math.isclose(p_protocol, float(policy["opposite_probability"]), abs_tol=1e-14):
            raise ValueError(f"Policy probability mismatch for {name}.")

    return protocol, summary, policies, source_hashes, geometry_powers, mechanism_rows


def read_geometry() -> list[dict[str, str]]:
    with GEOMETRY.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def transition_probability(first: int, second: int, p: float) -> float:
    delta = (second - first) % 4
    if delta == 2:
        return p
    if delta in (1, 3):
        return (1.0 - p) / 2.0
    return 0.0


def expected_template_power(geometry_rows: list[dict[str, str]], p: float) -> float:
    group_values: dict[tuple[int, float], list[tuple[tuple[int, int, int], float]]] = {}
    for row in geometry_rows:
        if row["model"] != "unstable" or row["triple"] == "no_repeat_summary":
            continue
        if int(row["no_repeat_allowed"]) != 1:
            continue
        triple = tuple(int(value.strip()) for value in row["triple"].strip("[]").split(","))
        if len(triple) != 3 or triple[0] == triple[1] or triple[1] == triple[2]:
            raise ValueError("The geometry table contains an invalid no-repeat triple.")
        group = (int(row["sender_one_based"]), float(row["angle_degrees"]))
        group_values.setdefault(group, []).append(
            (triple, float(row["single_true_template_power_no_repeat"]))
        )

    if len(group_values) != 18 or any(len(words) != 36 for words in group_values.values()):
        raise ValueError("Expected 36 legal words for each of 18 sender-direction groups.")

    means = []
    for words in group_values.values():
        power = 0.0
        for (first, second, third), word_power in words:
            word_probability = (
                0.25
                * transition_probability(first, second, p)
                * transition_probability(second, third, p)
            )
            power += word_probability * word_power
        means.append(power)
    return float(np.mean(means))


def build_table(protocol: dict, summary: dict) -> list[dict[str, object]]:
    policies = protocol["cyclic_successor_probabilities"]
    rates = summary["cumulative_per_link_detection_by_packet"]["all_six"]
    rows = []
    for schedule in SCHEDULES:
        p = float(policies[schedule][1])
        q = float(policies[schedule][0])
        threshold = float(summary["thresholds"][schedule]["threshold"])
        health = summary["healthy_holdout"][schedule]
        steps = rates[schedule]
        entropy = float(protocol["entropy_bits_per_step"][schedule])
        rows.append({
            "schedule": LABELS[schedule],
            "policy_id": schedule,
            "opposite_transition_probability": p,
            "each_side_transition_probability": q,
            "one_step_entropy_bits": entropy,
            "step1_detection_rate": float(steps[0]),
            "steps1_2_detection_rate": float(steps[1]),
            "steps1_3_detection_rate": float(steps[2]),
            "threshold": threshold,
            "healthy_fwer": float(health["fwer"]),
            "false_alarm_paths": int(health["hits"]),
            "independent_validation_paths": int(health["paths"]),
            "attack_confirmation_paths": int(summary["confirmation_paths"]),
            "paths_per_scene": int(protocol["paths_per_scene"]),
        })
        if not math.isclose(entropy, entropy_bits(p), abs_tol=1e-12):
            raise ValueError(f"Entropy mismatch for {schedule}.")

    difference = summary["paired_primary"]["difference"]
    ci = summary["paired_primary"]["ci95"]
    rows.append({
        "schedule": "Weighted minus uniform",
        "policy_id": "paired_primary_difference",
        "opposite_transition_probability": "",
        "each_side_transition_probability": "",
        "one_step_entropy_bits": "",
        "step1_detection_rate": "",
        "steps1_2_detection_rate": "",
        "steps1_3_detection_rate": float(difference),
        "threshold": "",
        "healthy_fwer": "",
        "false_alarm_paths": "",
        "independent_validation_paths": "",
        "attack_confirmation_paths": int(summary["confirmation_paths"]),
        "paths_per_scene": int(protocol["paths_per_scene"]),
        "paired_ci95_low": float(ci[0]),
        "paired_ci95_high": float(ci[1]),
    })
    return rows


def write_confirmation_table(rows: list[dict[str, object]]) -> None:
    data_rows = rows[:2]
    difference = rows[2]
    fields = list(rows[0]) + ["paired_ci95_low", "paired_ci95_high"]
    with OUTPUT_TABLE_CSV.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    body = [
        r"\footnotesize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Switching policy & $p$ & $q$ & Entropy & Step 1 & Steps 1--2 & Steps 1--3 & Healthy FWER & Threshold \\",
        r" & & & (bits/step) & (\%) & (\%) & (\%) & (\%) & \\",
        r"\midrule",
    ]
    for row in data_rows:
        body.append(
            f"{row['schedule']} & "
            f"{float(row['opposite_transition_probability']):.6f} & "
            f"{float(row['each_side_transition_probability']):.6f} & "
            f"{float(row['one_step_entropy_bits']):.5f} & "
            f"{100*float(row['step1_detection_rate']):.3f} & "
            f"{100*float(row['steps1_2_detection_rate']):.3f} & "
            f"{100*float(row['steps1_3_detection_rate']):.3f} & "
            f"{100*float(row['healthy_fwer']):.3f} & "
            f"{float(row['threshold']):.3f} \\\\"
        )
    body.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\par\smallskip",
        r"\begin{minipage}{0.98\textwidth}",
        r"\footnotesize",
        (
            "Each schedule was calibrated on 8,192 independent healthy paths and evaluated on a separate "
            "8,192-path validation set. The healthy false-alarm counts were "
            f"{data_rows[0]['false_alarm_paths']}/8,192 and "
            f"{data_rows[1]['false_alarm_paths']}/8,192. The three-step primary early-detection metric "
            f"increased by {100*float(difference['steps1_3_detection_rate']):.3f} percentage points "
            f"(paired 95\\% CI [{100*float(difference['paired_ci95_low']):.3f}, "
            f"{100*float(difference['paired_ci95_high']):.3f}]). "
            "Thresholds use the strict score-greater-than-threshold rule."
        ),
        r"\end{minipage}",
        "",
    ])
    OUTPUT_TABLE.write_text("\n".join(body), encoding="utf-8", newline="\n")


def build_mechanism_table(mechanism_rows: list[dict[str, str]]) -> None:
    metrics = [
        ("third_true_start_template", "Third-measurement true-onset template"),
        ("third_other_candidate_only", "Other onset candidates only"),
        ("earlier_hit_third_scan_miss", "Earlier hit, third-step scan miss"),
        ("first_three_full_scan_cumulative", "First-three-step full scan"),
    ]
    by_key = {
        (row["analysis"], row["threshold"], row["metric"]): row
        for row in mechanism_rows
    }
    output_rows = []
    lines = [
        r"\small",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Fixed threshold & Detection component & $W-U$ (pp) & 95\% CI lower & 95\% CI upper \\",
        r"\midrule",
    ]
    for threshold in ("tau_U", "tau_W"):
        for metric, label in metrics:
            if metric == "first_three_full_scan_cumulative":
                row = by_key[("cross_threshold_difference", threshold, metric)]
            else:
                row = by_key[("event_component_difference", threshold, metric)]
            values = {
                "fixed_threshold": threshold,
                "component": label,
                "difference_percentage_points": 100 * float(row["estimate"]),
                "ci95_low_percentage_points": 100 * float(row["ci95_low"]),
                "ci95_high_percentage_points": 100 * float(row["ci95_high"]),
                "n_paired_paths": int(row["n_paths"]),
                "source": "Post-confirmation deterministic replay; fixed common threshold",
            }
            output_rows.append(values)
            latex_threshold = threshold.replace("_", r"\_")
            lines.append(
                f"{latex_threshold} & {label} & {values['difference_percentage_points']:+.3f} & "
                f"{values['ci95_low_percentage_points']:+.3f} & "
                f"{values['ci95_high_percentage_points']:+.3f} \\\\"
            )
        if threshold == "tau_U":
            lines.append(r"\addlinespace")
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    OUTPUT_MECHANISM_TABLE.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    with OUTPUT_MECHANISM_CSV.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output_rows)


def write_pareto(geometry_rows: list[dict[str, str]], policies: dict) -> tuple[list[dict[str, object]], float, float]:
    policy_file = read_json(RESEARCH / "ANGLE_POLICIES.json")
    budget = float(policy_file["entropy_loss_bits_per_step"])
    probability_floor = float(policy_file["minimum_off_diagonal_probability"])
    selected_p = float(policies["schedule_phi90"][1])
    baseline_p = float(policies["uniform_phi90"][1])
    if abs(entropy_bits(baseline_p) - math.log2(3.0)) > 1e-12:
        raise ValueError("The baseline is not the uniform three-successor schedule.")
    if math.log2(3.0) - entropy_bits(selected_p) > budget + 1e-12:
        raise ValueError("The selected schedule exceeds its stated entropy-loss budget.")

    p_min = probability_floor
    p_max = 1.0 - 2.0 * probability_floor
    p_values = np.unique(np.concatenate([
        np.linspace(p_min, p_max, 171),
        np.array([baseline_p, selected_p]),
    ]))
    rows = []
    for p in p_values:
        entropy = entropy_bits(float(p))
        rows.append({
            "opposite_transition_probability_p": float(p),
            "each_side_transition_probability_q": (1.0 - float(p)) / 2.0,
            "entropy_bits_per_step": entropy,
            "entropy_loss_from_uniform_bits": math.log2(3.0) - entropy,
            "mean_true_onset_template_power": expected_template_power(geometry_rows, float(p)),
            "metric": "equal-sender-direction nominal Gaussian single-template power",
            "geometry_threshold": 22.40282852857648,
            "positive_transition_floor": probability_floor,
            "selected_by_worst_direction_information_objective": math.isclose(float(p), selected_p, abs_tol=1e-14),
            "uniform_policy": math.isclose(float(p), baseline_p, abs_tol=1e-14),
        })
    with OUTPUT_PARETO_CSV.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    losses = np.array([row["entropy_loss_from_uniform_bits"] for row in rows], dtype=float)
    powers = np.array([row["mean_true_onset_template_power"] for row in rows], dtype=float)
    p_axis = np.array([row["opposite_transition_probability_p"] for row in rows], dtype=float)
    chosen = np.isclose(p_axis, selected_p, atol=1e-14)
    uniform = np.isclose(p_axis, baseline_p, atol=1e-14)
    p_low = brentq(lambda p: math.log2(3.0) - entropy_bits(p) - budget,
                   p_min, baseline_p)
    p_high = brentq(lambda p: math.log2(3.0) - entropy_bits(p) - budget,
                    baseline_p, p_max)

    fig, ax = plt.subplots(figsize=(6.7, 3.45), constrained_layout=True)
    ax.axvspan(0.0, budget, color="#dbeafe", alpha=0.62, zorder=0,
               label=f"Entropy-loss budget ($\\Delta h\\leq {budget:.2f}$ bit/step)")
    below_uniform = p_axis <= baseline_p
    above_uniform = p_axis >= baseline_p
    ax.plot(losses[below_uniform], powers[below_uniform], color="#64748b", lw=1.8,
            label="Lower opposite-transition probability")
    ax.plot(losses[above_uniform], powers[above_uniform], color="#1f5a8c", lw=2.0,
            label="Higher opposite-transition probability")
    ax.scatter(losses[uniform], powers[uniform], marker="o", s=38, color="#166534",
               edgecolor="white", linewidth=0.7, zorder=4, label="$p=1/3$ uniform schedule")
    ax.scatter(losses[chosen], powers[chosen], marker="D", s=44, color="#d97706",
               edgecolor="white", linewidth=0.7, zorder=5,
               label=f"Selected $p={selected_p:.5f}$")
    ax.axvline(budget, color="#475569", lw=1.0, ls="--", alpha=0.8)
    ax.axvline(float(losses[chosen][0]), color="#d97706", lw=0.9, ls=":", alpha=0.9)
    ax.annotate(
        f"$p={selected_p:.5f}$\nselected by worst-direction\ninformation objective",
        xy=(float(losses[chosen][0]), float(powers[chosen][0])),
        xytext=(0.18, 0.86), textcoords="axes fraction",
        arrowprops={"arrowstyle": "->", "color": "#d97706", "lw": 0.9},
        fontsize=8, ha="left", va="top",
    )
    ax.set_xlim(0.0, max(losses) * 1.02)
    ax.set_ylim(max(0.0, float(powers.min()) - 0.025), min(1.0, float(powers.max()) + 0.025))
    ax.set_xlabel("One-step entropy loss from uniform switching (bits/step)")
    ax.set_ylabel("Mean true-onset template power")
    ax.grid(True, which="major", color="#94a3b8", alpha=0.25, linewidth=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower right", ncol=1)
    fig.savefig(
        OUTPUT_PARETO,
        bbox_inches="tight",
        metadata={
            "Creator": "generate_weighted_policy_results.py",
            "CreationDate": datetime(2026, 12, 3, tzinfo=timezone.utc),
            "ModDate": datetime(2026, 12, 3, tzinfo=timezone.utc),
        },
    )
    fig.savefig(OUTPUT_PARETO_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return rows, p_low, p_high


def main() -> None:
    OUTPUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PARETO.parent.mkdir(parents=True, exist_ok=True)
    protocol, summary, policies, input_hashes, mechanism_geometry_powers, mechanism_rows = check_inputs()
    geometry_rows = read_geometry()
    table_rows = build_table(protocol, summary)
    write_confirmation_table(table_rows)
    pareto_rows, p_low, p_high = write_pareto(
        geometry_rows, protocol["cyclic_successor_probabilities"]
    )
    for schedule in SCHEDULES:
        generated_power = expected_template_power(
            geometry_rows,
            float(protocol["cyclic_successor_probabilities"][schedule][1]),
        )
        if not math.isclose(generated_power, mechanism_geometry_powers[schedule], abs_tol=1e-10):
            raise ValueError(f"Frozen geometry cross-check failed for {schedule}.")
    build_mechanism_table(mechanism_rows)
    script_hash = sha256(Path(__file__))
    manifest = {
        "status": "PASS_weighted_policy_confirmation_outputs",
        "evidence_scope": "Independent W5 weighted-policy confirmation and frozen true-onset geometry only",
        "frozen_w5_commit": protocol["frozen_w5_sha"],
        "research_base_commit": protocol["research_base_sha"],
        "confirmation_paths": summary["confirmation_paths"],
        "paths_per_scene": protocol["paths_per_scene"],
        "scene_order": protocol["scene_order"],
        "schedule_order": SCHEDULES,
        "entropy_loss_budget_bits_per_step": float(read_json(RESEARCH / "ANGLE_POLICIES.json")["entropy_loss_bits_per_step"]),
        "feasible_p_interval_under_entropy_budget_and_probability_floor": [p_low, p_high],
        "pareto_metric": "Equal-weight mean Gaussian true-onset single-template power from the frozen geometry table at its common no-repeat threshold",
        "geometry_power_crosscheck_from_mechanism_analysis": mechanism_geometry_powers,
        "not_full_scanner_detection": True,
        "geometry_groups": 18,
        "legal_words_per_group": 36,
        "script_sha256": script_hash,
        "input_sha256": input_hashes,
        "outputs": {
            str(path.relative_to(PROJECT)).replace("\\", "/"): sha256(path)
            for path in (OUTPUT_TABLE, OUTPUT_TABLE_CSV, OUTPUT_MECHANISM_TABLE,
                         OUTPUT_MECHANISM_CSV, OUTPUT_PARETO, OUTPUT_PARETO_PNG,
                         OUTPUT_PARETO_CSV)
        },
    }
    OUTPUT_MANIFEST.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n",
                               encoding="utf-8", newline="\n")
    print(json.dumps({
        "weighted_detection": [table_rows[0]["steps1_3_detection_rate"],
                                table_rows[1]["steps1_3_detection_rate"]],
        "paired_difference_ci95": [table_rows[2]["steps1_3_detection_rate"],
                                    table_rows[2]["paired_ci95_low"],
                                    table_rows[2]["paired_ci95_high"]],
        "pareto_rows": len(pareto_rows),
        "entropy_budget_p_interval": [p_low, p_high],
        "outputs": manifest["outputs"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
