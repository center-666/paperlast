"""Check the December 7 manuscript revision against its archived evidence."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
JOB_NAME = "main_2_3_2"
CONFIRMATION = (ROOT.parent / "paper1_joint_watermark_fusion_20261126/watermark_research/"
                "half_amplitude_confirm_20261130/confirm_split42")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    main_source = (ROOT / "main.tex").read_text(encoding="utf-8")
    sections = [ROOT / (name + ".tex") for name in re.findall(r"\\input\{([^}]+)\}", main_source)]
    source = "\n".join(path.read_text(encoding="utf-8") for path in sections)
    aux = (ROOT / f"{JOB_NAME}.aux").read_text(encoding="utf-8")
    first_citations = list(dict.fromkeys(
        key for group in re.findall(r"\\citation\{([^}]+)\}", aux) for key in group.split(",")
    ))
    numbers = {key: int(number) for key, number in re.findall(r"\\bibcite\{([^}]+)\}\{\{(\d+)\}", aux)}
    sequence = [numbers[key] for key in first_citations]
    assert sequence == list(range(1, 35)), sequence
    bibliography = (ROOT / "refs.bib").read_text(encoding="utf-8")
    assert len(re.findall(r"^@\w+\{", bibliography, re.M)) == 34
    counts = {name: len(re.findall(pattern, source)) for name, pattern in {
        "sections": r"\\section\{", "subsections": r"\\subsection\{",
        "figures": r"\\begin\{figure\*?\}", "tables": r"\\begin\{table\*?\}",
    }.items()}
    assert counts == {"sections": 6, "subsections": 8, "figures": 6, "tables": 2}, counts
    pdf = ROOT / f"{JOB_NAME}.pdf"
    text = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"], encoding="utf-8")
    terms = ["W5", "B0", "A0", "W1", "frozen", "registered", "entropy", "constellation",
             "full-support", "anti-phase", "Student Member", "healthy"]
    forbidden = {term: len(re.findall(r"\b" + re.escape(term) + r"\b", text, re.I)) for term in terms}
    assert not any(forbidden.values()), forbidden
    assert "??" not in text
    log = (ROOT / f"{JOB_NAME}.log").read_text(encoding="utf-8", errors="replace")
    assert not re.search(r"Overfull|undefined|multiply defined", log, re.I)
    underfull = re.findall(r"Underfull \\[hv]box[^\n]*", log)
    info = subprocess.check_output(["pdfinfo", str(pdf)])
    pages = int(re.search(rb"Pages:\s+(\d+)", info).group(1))
    assert 9 <= pages <= 10, pages
    for label in ["eq:commonG", "eq:whitened_information_bound", "alg:online"]:
        assert r"\newlabel{" + label + "}" in aux
    assert r"\kappa_L=\max_{0\le\ell\le L-2}\|C_\ell W_L^\dagger\|_2" in source
    assert r"C_\ell=C_\ell W_L^\dagger W_L" in source
    assert r"(C_\ell W_L^\dagger)X_{\ell,\omega}" in source
    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", source, re.S).group(1)
    assert not re.search(r"\d", abstract)
    assert r"Z_k=W_L\widetilde Y_{I_k}" in source
    theory = (ROOT / "sections/03_scheduling_optimality.tex").read_text(encoding="utf-8")
    assert "0.460540" not in theory and "0.05" not in theory

    rows = read_csv(ROOT / "figures/typical_paired_path_data.csv")
    diagnostics = read_csv(ROOT / "figures/paired_path_link_diagnostics.csv")
    manifest_path = ROOT / "figures/section5_figure_data_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    paired = manifest["paired_path"]
    assert [int(row["tick"]) for row in rows] == list(range(40, 116))
    assert paired["attack_stop_tick"] == 110
    assert sha256(ROOT / "figures/typical_paired_path_data.csv") == paired["trace_data_sha256"]
    assert sha256(ROOT / "figures/paired_path_link_diagnostics.csv") == paired["link_diagnostics_sha256"]
    for row in rows:
        for arm in ["no_repeat", "iid"]:
            scores = [float(item["score"]) for item in diagnostics
                      if item["policy"] == arm and item["tick"] == row["tick"]]
            assert len(scores) == 6
            assert math.isclose(float(row["score_min_" + arm]), min(scores), rel_tol=1e-12)
    for arm in ["no_repeat", "iid"]:
        window = [float(row["mse5_" + arm]) for row in rows if 50 <= int(row["tick"]) < 110]
        assert len(window) == 60
        assert math.isclose(sum(window) / 60, paired[arm + "_attack_five_mse"],
                            rel_tol=1e-11, abs_tol=1e-12)
    spike = max(rows, key=lambda row: float(row["mse5_iid"]))
    assert int(spike["tick"]) == 100
    admitted = [item for item in diagnostics
                if item["policy"] == "iid" and item["tick"] == "100" and item["accepted"] == "1"]
    assert [(int(item["sender"]), int(item["receiver"])) for item in admitted] == [(31, 17)]
    first_alarm = min(int(item["tick"]) for item in diagnostics
                      if item["policy"] == "iid" and item["sender"] == "31"
                      and item["receiver"] == "17" and int(item["tick"]) >= paired["onset"]
                      and item["accepted"] == "0")
    assert first_alarm == 53
    assert not [item for item in diagnostics if item["policy"] == "no_repeat"
                and item["tick"] == "100" and item["accepted"] == "1"]
    assert [int(item["key_code"]) for item in diagnostics if item["policy"] == "iid"
            and item["sender"] == "31" and 93 <= int(item["tick"]) <= 100] == [0] * 8

    section5 = (ROOT / "sections/05_experiments.tex").read_text(encoding="utf-8")
    normalized = " ".join(re.sub(r"\\textbf\{([^}]+)\}", r"\1", section5).split())
    normalized = re.sub(r"(?<= & )([+-]\d+\.\d+)(?= \\\\)", r"$\1$", normalized)
    support_comparisons = read_csv(CONFIRMATION / "HALF_AMPLITUDE_CONFIRM_COMPARISONS.csv")
    primary = next(row for row in support_comparisons if row["comparison"] == "A_minus_B")
    ablation = next(row for row in support_comparisons if row["comparison"] == "C_minus_B")
    rates_and_gains = {
        "no_repeat": (primary["left_equal_scene_rate"], primary["difference_left_minus_right"]),
        "iid": (primary["right_equal_scene_rate"], 0),
        "no_opposite": (ablation["left_equal_scene_rate"], ablation["difference_left_minus_right"]),
    }
    labels = {"no_repeat": "No-repeat", "iid": "IID", "no_opposite": "No-opposite"}
    for row in read_csv(CONFIRMATION / "HALF_AMPLITUDE_CONFIRM_HEALTH.csv"):
        if row["model"] == "unstable":
            rate, gain = rates_and_gains[row["arm"]]
            values = [labels[row["arm"]], f"{float(row['threshold']):.2f}",
                      f"{100 * float(row['FWER']):.2f}", f"{100 * float(rate):.2f}",
                      f"${100 * float(gain):+.2f}$" if gain else "$0.00$"]
            assert " & ".join(values) in normalized
    uniform, weighted, delta = read_csv(ROOT / "tables/weighted_confirmation_data.csv")
    for row in (uniform, weighted):
        gain = 100 * float(delta["steps1_3_detection_rate"]) if row is weighted else 0
        values = [row["schedule"], f"{float(row['threshold']):.2f}",
                  f"{100 * float(row['healthy_fwer']):.2f}",
                  f"{100 * float(row['steps1_3_detection_rate']):.2f}",
                  f"${gain:+.2f}$" if gain else "$0.00$"]
        assert " & ".join(values) in normalized
    gains = sorted(float(row["difference_percentage_points"])
                   for row in read_csv(ROOT / "tables/weighted_mechanism_data.csv")
                   if row["component"] == "First-three-step full scan")
    assert len(gains) == 2
    assert f"${gains[0]:.2f}$--${gains[1]:.2f}$" in normalized
    paired_mse = next(row for row in read_csv(CONFIRMATION / "HALF_AMPLITUDE_CONFIRM_PAIRED_MSE.csv")
                      if row["comparison"] == "A_minus_B" and row["metric"] == "attack_five_mse")
    for field in ("difference_left_minus_right", "lower95_pointwise", "upper95_pointwise"):
        assert f"{float(paired_mse[field]):.4f}" in normalized

    summary_path = CONFIRMATION / "HALF_AMPLITUDE_CONFIRM_MSE.csv"
    for row in read_csv(summary_path):
        values = [f"{float(row['attack_mean']):.4f}", f"{float(row['attack_p99']):.4f}"]
        maximum = float(row["attack_max"])
        values.append(f"{maximum:.4f}" if maximum < 1 else f"{maximum:.2f}")
        values += [row["late_large_accept_paths"], row["registered_tail_paths"]]
        assert " & ".join([labels[row["arm"]], *values]) in normalized

    generation_path = ROOT / "tables/GENERATION_MANIFEST.json"
    generation = json.loads(generation_path.read_text(encoding="utf-8"))
    for relative in ["figures\\cumulative_detection_by_direction.pdf",
                     "figures\\cumulative_detection_by_direction.png",
                     "figures\\attack_mse_tail_ccdf.pdf", "figures\\attack_mse_tail_ccdf.png",
                     "tables\\attack_mse_ccdf_data.csv"]:
        path = ROOT / relative
        if path.suffix == ".csv":
            assert sha256(path) == generation["outputs"][relative]["sha256"]
        generation["outputs"][relative] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    generation["presentation_revision_20261207"] = {
        "script_sha256": sha256(ROOT / "scripts/generate_results.py"),
        "scope": "Detection and CCDF figure layout",
    }
    manifest["presentation"] = {
        "score_display": "minimum score across the six monitored links",
        "plot_script_sha256": sha256(ROOT / "scripts/generate_section5_figures.py"),
        "export_script_sha256": sha256(ROOT / "scripts/export_section5_figure_data.py"),
        "outputs": {name: sha256(ROOT / "figures" / name)
                    for name in ["transition_topologies.pdf", "anisotropy_margin.pdf",
                                 "network_topology.pdf", "typical_paired_path.pdf"]},
    }
    metadata_path = ROOT / "tables/reference_metadata_audit_20261207.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    assert len(metadata["records"]) == 32
    assert all(item["status"] == "retrieved" for item in metadata["records"])
    write_json(generation_path, generation)
    write_json(manifest_path, manifest)

    artifacts = [pdf.relative_to(ROOT), Path("main.tex"), Path("refs.bib"),
                 *[path.relative_to(ROOT) for path in sections],
                 Path("scripts/generate_section5_figures.py"), Path("scripts/export_section5_figure_data.py"),
                 Path("scripts/generate_results.py"), Path("scripts/audit_review_revision.py"),
                 Path("figures/typical_paired_path_data.csv"), Path("figures/paired_path_link_diagnostics.csv"),
                 Path("figures/section5_figure_data_manifest.json"),
                 Path("tables/reference_metadata_audit_20261207.json")]
    estimator = Path("D:/paperlast-w5-frozen-b5d2bb9/paper1_common_g50_gain_acceptance_20261121/run_common_g_50.py")
    result = {"status": "PASS", "checked_on": "2026-12-07", "pages": pages, **counts,
              "citation_first_occurrence_numbers": sequence, "forbidden_terms_in_pdf": forbidden,
              "overfull_boxes": 0, "unresolved_references": 0, "underfull_warnings": underfull,
              "checked_result_tables": [1, 2], "common_threshold_gains_pp": gains,
              "spike_tick": 100, "admitted_iid_link": admitted[0], "iid_first_alarm_on_link": first_alarm,
              "iid_instantaneous_mse_at_spike": float(spike["mse5_iid"]),
              "no_repeat_instantaneous_mse_at_spike": float(spike["mse5_no_repeat"]),
              "source_estimator": {"path": str(estimator), "function": "run_common_g",
                                   "lines": "87-138", "sha256": sha256(estimator)},
              "artifacts": {path.as_posix(): sha256(ROOT / path) for path in artifacts}}
    write_json(ROOT / "tables/review_revision_audit_20261207.json", result)
    print(json.dumps({key: result[key] for key in ["status", "pages", "sections", "subsections",
                     "figures", "tables", "underfull_warnings", "spike_tick", "admitted_iid_link"]}, indent=2))
    print("PDF SHA-256", result["artifacts"][pdf.name])


if __name__ == "__main__":
    main()
