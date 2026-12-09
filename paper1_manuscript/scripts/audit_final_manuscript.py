"""Audit the final paper build, theorem notation, citations, and result tables."""
from __future__ import annotations

import csv
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOB = "main_2_3_3"
EXTERNAL = ROOT / "results/external_half_amplitude_20261207"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main(job: str) -> None:
    source_files = [ROOT / "sections" / name for name in (
        "00_abstract.tex", "01_introduction.tex", "02_problem_and_detectability.tex",
        "03_scheduling_optimality.tex", "04_scanner_interface.tex",
        "05_experiments.tex", "07_conclusion.tex",
    )]
    source = "\n".join(path.read_text(encoding="utf-8") for path in source_files)
    source += "\n" + (ROOT / "tables/external_baseline.tex").read_text(encoding="utf-8")
    main_source = (ROOT / "main.tex").read_text(encoding="utf-8")
    full_source = source + main_source + (ROOT / "figures/link_architecture.tex").read_text(encoding="utf-8")
    pdf = ROOT / f"{job}.pdf"
    pdf_text = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"], encoding="utf-8")
    log = (ROOT / f"{job}.log").read_text(encoding="utf-8", errors="replace")
    aux = (ROOT / f"{job}.aux").read_text(encoding="utf-8")

    forbidden = ("common-G", "common-$G$", "W5", "B0", "A0", "frozen", "registered",
                 "Student Member", "P99", "Post-alarm acc.", "Large-loss", "archived",
                 "Fig. 6", "??")
    found = {term: len(re.findall(re.escape(term), pdf_text, flags=re.IGNORECASE))
             for term in forbidden}
    assert not any(found.values()), found
    source_counts = {term: full_source.lower().count(term.lower()) for term in forbidden}
    assert not any(source_counts.values()), source_counts
    architecture = ROOT / "figures/system_architecture.pdf"
    assert re.search(rb"Pages:\s+1\s", subprocess.check_output(["pdfinfo", str(architecture)]))
    assert "Synchronized Markov key generator" in " ".join(pdf_text.split())
    scanner_source = (ROOT / "sections/04_scanner_interface.tex").read_text(encoding="utf-8")
    theorem = re.search(r"\\begin\{theorem\}.*?\\end\{proof\}", scanner_source, re.S).group(0)
    assert not re.search(r"W_L\^\s*\\top|W_L\^\s*T", theorem)
    assert theorem.count(r"W_L^\dagger") == 3
    assert all(f"Assumption {index}" in pdf_text for index in range(1, 5))
    assert r"\label{eq:hypothesis_test}" in source and "maximum-likelihood" in scanner_source
    assert "initialized to zero" in " ".join(pdf_text.split())

    counts = {
        "sections": len(re.findall(r"\\section\{", source)),
        "subsections": len(re.findall(r"\\subsection\{", source)),
        "figures": len(re.findall(r"\\begin\{figure\*?\}", source)),
        "tables": len(re.findall(r"\\begin\{table\*?\}", source)),
        "algorithms": len(re.findall(r"\\begin\{algorithm\}", source)),
    }
    assert counts == {"sections": 6, "subsections": 8, "figures": 5, "tables": 3, "algorithms": 1}, counts
    for prefix, sequence in (("fig:", range(1, 6)), ("tab:", range(1, 4)), ("alg:", [1])):
        printed = re.findall(r"\\newlabel\{" + prefix + r"[^}]+\}\{\{(\d+)\}", aux)
        assert sorted(map(int, printed)) == list(sequence), (prefix, printed)
    assert r"\label{eq:estimator}" in source
    assert r"\label{eq:commonG}" not in source
    assert r"\label{tab:external_baseline}" in source

    citations = list(dict.fromkeys(
        key for group in re.findall(r"\\citation\{([^}]+)\}", aux)
        for key in group.split(",")
    ))
    bibcite = {key: int(number) for key, number in re.findall(
        r"\\bibcite\{([^}]+)\}\{\{?(\d+)", aux
    )}
    citation_numbers = [bibcite[key] for key in citations]
    assert citation_numbers == list(range(1, 35)), citation_numbers
    assert len(re.findall(r"^@\w+\{", (ROOT / "refs.bib").read_text(encoding="utf-8"), re.M)) == 34
    assert "??" not in pdf_text
    assert not re.search(r"Overfull|undefined|multiply defined", log, re.I)
    assert "Underfull" not in log
    pages = int(re.search(rb"Pages:\s+(\d+)", subprocess.check_output(["pdfinfo", str(pdf)])).group(1))
    assert 9 <= pages <= 10, pages

    # Theorem 2's statement and both extractor identities use the pseudoinverse.
    assert r"\|C_\ell W_L^\dagger\|_2" in source
    assert r"C_\ell=C_\ell W_L^\dagger W_L" in source
    assert r"(C_\ell W_L^\dagger)X_{\ell,\omega}" in source

    protocol = json.loads((EXTERNAL / "PROTOCOL.json").read_bytes())
    summary = json.loads((EXTERNAL / "SUMMARY.json").read_bytes())
    assert protocol["namespace"] == [20261207, 904631, 1]
    assert protocol["attack_paths_per_scene"] == 1024
    assert protocol["calibration_paths"] == protocol["holdout_paths"] == 8192
    assert protocol["bootstrap_replicates"] == 20000
    assert summary["protocol_sha256"] == sha256(EXTERNAL / "PROTOCOL.json")
    for name, digest in summary["outputs"].items():
        assert sha256(EXTERNAL / name) == digest, name
    result_rows = read_csv(EXTERNAL / "ARM_SUMMARY.csv")
    overall = {row["arm"]: row for row in result_rows if row["group"] == "Overall"}
    health_rows = {row["arm"]: row for row in read_csv(EXTERNAL / "HEALTH.csv")}
    assert set(overall) == set(protocol["arms"])
    assert set(health_rows) == set(protocol["arms"])
    assert all(0.04 <= float(row["far"]) <= 0.06 for row in health_rows.values())
    tex = (ROOT / "tables/external_baseline.tex").read_text(encoding="utf-8")
    section5_text = (ROOT / "sections/05_experiments.tex").read_text(encoding="utf-8")
    for arm, row in overall.items():
        values = (f"{float(health_rows[arm]['threshold']):.3f}",
                  f"{100*float(health_rows[arm]['far']):.2f}",
                  f"{100*float(row['detection']):.2f}",
                  f"{float(row['mean_mse']):.5f}",
                  f"{float(row['max_mse']):.5f}")
        assert " & ".join((arm, *values)) + r" \\" in tex, (arm, values)
        assert " ".join((arm, *values)) in " ".join(pdf_text.split()), (arm, values)
        for direction in ("0deg", "+45deg", "-45deg"):
            directional = next(
                item for item in result_rows
                if item["group"] == direction and item["arm"] == arm
            )
            value = f"{100*float(directional['detection']):.2f}"
            assert value in section5_text, (direction, arm, value)
        value = f"{100*float(row['pre_attack_far']):.2f}"
        assert value in section5_text, (arm, value)
    for row in read_csv(EXTERNAL / "PAIRED_DIFFERENCES.csv"):
        if row["group"] == "Overall" and row["metric"] == "detection":
            values = (
                f"{100*float(row['difference_left_minus_right']):.2f}",
                f"{100*float(row['lo95']):.2f}",
                f"{100*float(row['hi95']):.2f}",
            )
            assert all(value in section5_text for value in values), values

    evidence = json.loads((ROOT / "tables/final_evidence_20261207.json").read_bytes())
    provenance = evidence["code_provenance"]
    assert provenance["analysis_tree_commit"] == "ef601ced7e99b236c7a35cef38820216e16e7c65"
    assert provenance["analysis_source_matches_commit_blob"] is True
    assert provenance["frozen_backend_commit"] == protocol["backend_commit"]
    for filename, digest in protocol["source_hashes"].items():
        assert sha256(Path(filename)) == digest, filename
    original_interval = evidence["orientation"]["published_ci95_pp"]
    assert f"[{original_interval[0]:+.2f},{original_interval[1]:+.2f}]" in section5_text
    uniform_information = next(
        row for row in evidence["information"] if float(row["p"]) == 1/3
    )
    selected_information = next(
        row for row in evidence["information"]
        if float(row["p"]) == protocol["weighted_opposite_probability"]
    )
    assert abs(uniform_information["Phi"] - 0.6596460702298038) < 1e-12
    assert abs(selected_information["Phi"] - 0.70492190351657) < 1e-12
    assert evidence["higher_dimension"]["parity_dimension"] == 14

    outputs = [pdf, ROOT / "main.tex", *source_files,
               ROOT / "FINAL_REVISION_REPORT.md", ROOT / "REVISION_LOG.md",
               ROOT / "figures/link_architecture.tex", ROOT / "figures/system_architecture.pdf",
               ROOT / "figures/network_topology.pdf", ROOT / "figures/cumulative_detection_by_direction.pdf",
               ROOT / "figures/typical_paired_path.pdf", ROOT / "tables/external_baseline.tex",
               ROOT / "tables/final_evidence_20261207.json", EXTERNAL / "PROTOCOL.json",
               EXTERNAL / "HEALTH.csv", EXTERNAL / "ARM_SUMMARY.csv",
               EXTERNAL / "PAIRED_DIFFERENCES.csv", EXTERNAL / "PATHS.csv",
               EXTERNAL / "REPORT.md", ROOT / "tables/estimation_and_tail.tex",
               ROOT / "tables/GENERATION_MANIFEST.json"]
    result = {
        "status": "PASS", "pages": pages, "counts": counts,
        "citation_numbers_in_first_use_order": citation_numbers,
        "forbidden_term_counts_in_pdf": found,
        "forbidden_term_counts_in_manuscript_sources": source_counts,
        "underfull_boxes": 0, "overfull_boxes": 0,
        "external_protocol_sha256": sha256(EXTERNAL / "PROTOCOL.json"),
        "external_paths_per_arm": protocol["attack_paths_per_scene"] * len(protocol["scenes"]),
        "external_seed_namespace": protocol["namespace"],
        "orientation_path_archive_sha256": evidence["orientation"]["path_rows_sha256"],
        "artifacts": {str(path.relative_to(ROOT)): sha256(path) for path in outputs},
    }
    (ROOT / "tables/final_audit_20261207.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", default=JOB)
    main(parser.parse_args().job)
