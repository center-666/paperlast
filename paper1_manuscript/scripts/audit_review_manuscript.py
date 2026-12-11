"""Verify the review PDF, citations, numerical tables, and result provenance."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "review_audit_20261210"
JOB = "main_2_3_8"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main(job: str = JOB, output: Path = AUDIT) -> None:
    pdf = ROOT / (job + ".pdf")
    text = subprocess.check_output(
        ["pdftotext", "-layout", str(pdf), "-"], encoding="utf-8"
    )
    compact = " ".join(text.split())
    log = (ROOT / (job + ".log")).read_text("utf-8", errors="replace")
    aux = (ROOT / (job + ".aux")).read_text("utf-8")
    info = subprocess.check_output(["pdfinfo", str(pdf)], encoding="utf-8", errors="replace")
    pages = int(re.search(r"Pages:\s+(\d+)", info)[1])
    sources = "\n".join(p.read_text("utf-8") for p in (ROOT / "sections").glob("*.tex"))
    assert pages <= 12, pages
    assert "??" not in text
    assert not re.search(r"undefined|multiply defined|Overfull \\[h]box", log, re.I)
    assert sources.count(r"\section{") == 6
    assert sources.count(r"\subsection{") == 9
    assert not re.search(
        r"\bW5\b|\bB0\b|\bA0\b|common-G|Student Member|pathwise|paired paths|"
        r"full-support|constellation|anti-phase|<[\w]+>|d[•·]",
        sources + text,
        re.I,
    )
    section_four = (ROOT / "sections/04_scanner_interface.tex").read_text("utf-8")
    theorem = section_four.split(r"\begin{theorem}", 1)[1].split(r"\end{proof}", 1)[0]
    assert r"C_\ell W_L^\top" not in theorem
    assert r"B_\ell" not in theorem
    assert r"\For{each time step $k\ge1$}" in section_four
    main_source = (ROOT / "main.tex").read_text("utf-8")
    assert main_source.index(r"\FloatBarrier") < main_source.index(r"\bibliography{refs}")
    assert "50-node" not in (ROOT / "sections/00_abstract.tex").read_text("utf-8")
    assert "83.04" not in (ROOT / "sections/00_abstract.tex").read_text("utf-8")
    assert "Periodic cycle [25]" not in sources + text

    citation_order = list(dict.fromkeys(
        key
        for group in re.findall(r"\\citation\{([^}]+)\}", aux)
        for key in group.split(",")
    ))
    numbering = {
        key: int(number)
        for key, number in re.findall(r"\\bibcite\{([^}]+)\}\{\{(\d+)", aux)
    }
    assert sorted(numbering.values()) == list(range(1, 35))
    labels = dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]+)\}", aux))
    assert labels["prop:finite_window"] == "2"
    assert labels["prop:detection_probability"] == "3"
    assert labels["prop:gate_uniform"] == "4"
    assert labels["thm:whitened_information"] == "2"
    assert labels["sec:parity_problem"] == "2.2"
    assert labels["eq:estimator"] == "4"
    for number, key in enumerate((
        "link_architecture", "two_layer_geometry", "network_topology",
        "bounded_geometry", "early_det", "mean_fusion", "worst_trial",
    ), 1):
        assert labels["fig:" + key] == str(number), key
    assert "10.1109/TCNS.2016.2573039" in (ROOT / "refs.bib").read_text("utf-8")

    revision_results = ROOT / "results/final_phase_trials_20261208"
    detection = rows(revision_results / "DETECTION.csv")
    fusion = rows(revision_results / "FUSION.csv")
    assert len(detection) == 9 and len(fusion) == 11
    for row in detection:
        numbers = [float(row[k]) for k in ("threshold", "far", "zero", "plus45", "three_packet")]
        rendered = f"{numbers[0]:.2f} " + " ".join(f"{100*v:.2f}" for v in numbers[1:])
        assert rendered in compact, (row["method"], rendered)
    for row in fusion:
        values = [float(row[k]) for k in ("k52", "attack_mean", "attack_max", "recovery")]
        rendered = " ".join(
            format(v, ".4f" if v < 1 else ".2f" if v < 100 else ".1f")
            for v in values
        )
        assert rendered in compact, (row["method"], rendered)

    periodic = ROOT / "results/sender_independent_phase"
    periodic_revision = ROOT / "results/final_phase_trials_20261208"
    saturation = ROOT / "results/innovation_saturation_review"
    for folder, script in (
        (periodic, "run_periodic_sender_phase_benchmark.py"),
        (saturation, "run_innovation_saturation_benchmark.py"),
    ):
        protocol = json.loads((folder / "PROTOCOL.json").read_bytes())
        result = json.loads((folder / "SUMMARY.json").read_bytes())
        assert protocol["runner_sha256"] == digest(ROOT / "scripts" / script)
        assert digest(folder / "RUNNER_SOURCE.py") == protocol["runner_sha256"]
        assert digest(folder / "PROTOCOL.json") == result["protocol_sha256"]

    current_periodic = next(row for row in detection if row["method"] == "Periodic")
    phase_receipt = json.loads((periodic_revision / "PHASE_RECEIPT.json").read_bytes())
    with np.load(periodic_revision / "periodic_calibration.npz") as calibration:
        values = np.sort(calibration["maxima"])
        threshold = values[int(np.ceil(.95 * (len(values) + 1))) - 1]
    assert float(phase_receipt["threshold"]) == threshold
    assert float(current_periodic["threshold"]) == threshold
    with np.load(periodic_revision / "periodic_validation.npz") as validation:
        assert float(current_periodic["far"]) == float((validation["maxima"] > threshold).mean())
    periodic_rates = []
    periodic_errors = []
    for scene in range(6):
        onset = (50, 65)[scene % 2]
        with np.load(periodic_revision / f"periodic_scene_{scene}.npz") as data:
            cumulative = np.maximum.accumulate(data["hits"], axis=1)
            periodic_rates.append(cumulative.mean(axis=(0, 2)))
            periodic_errors.extend(data["mse"][:, onset:onset + 60].mean(axis=1))
    periodic_rates = np.asarray(periodic_rates)
    assert np.isclose(periodic_rates[:, 2].mean(), float(current_periodic["three_packet"]))
    assert np.isclose(periodic_rates[[0, 1], 2].mean(), float(current_periodic["zero"]))
    assert np.isclose(periodic_rates[[4, 5], 2].mean(), float(current_periodic["plus45"]))
    fusion_periodic = next(row for row in fusion if row["method"] == "Periodic")
    assert np.isclose(np.mean(periodic_errors), float(fusion_periodic["attack_mean"]))
    assert np.isclose(np.max(periodic_errors), float(fusion_periodic["attack_max"]))

    stability = json.loads((AUDIT / "switching_stability_certificate.json").read_bytes())
    assert stability["checked_receiver_mask_matrices"] == 3200
    assert stability["max_induced_2_norm"] < .097
    assert stability["minimum_eigenvalue_I_minus_FtF"] > .99
    nonclosed = json.loads((AUDIT / "nonclosed_finite_window_certificate.json").read_bytes())
    assert nonclosed["enumerated_words"] == nonclosed["full_rank_words_at_tolerance_1e-10"] == 8748
    assert nonclosed["minimum_lambda_min_information"] > .199
    assert "Prop. 3" in subprocess.check_output(
        ["pdftotext", "-layout", str(ROOT / "figures/unified_detection.pdf"), "-"],
        encoding="utf-8",
    )

    artifacts = [
        pdf, ROOT / "main.tex", ROOT / "refs.bib",
        *(ROOT / "sections").glob("*.tex"),
        ROOT / "tables/unified_detection.tex", ROOT / "tables/unified_fusion.tex",
        ROOT / "figures/unified_detection.pdf", ROOT / "figures/unified_fusion_mse.pdf",
    ]
    report = {
        "status": "PASS",
        "pages": pages,
        "sections": 6,
        "subsections": 9,
        "figures": 7,
        "tables": 2,
        "references": 34,
        "first_use_citation_numbers": [numbering[key] for key in citation_order],
        "theorem_two_pseudoinverses": 3,
        "verified_table_rows": len(detection) + len(fusion),
        "overfull_boxes": log.count("Overfull"),
        "underfull_boxes": log.count("Underfull"),
        "unresolved_cross_references": 0,
        "baseline_pdf_sha256": digest(ROOT / ("main_2_3_11.pdf" if job == "main_2_3_12" else "main_2_3_7.pdf")),
        "revision_pdf_sha256": digest(pdf),
        "artifact_sha256": {str(p.relative_to(ROOT)): digest(p) for p in artifacts},
        "open_evidence_gaps": [
            "Original AE letter and complete reviewer package are unavailable in the current workspace.",
            "Complete direct-competitor algorithm benchmark beyond receiver-interface adaptations.",
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "manuscript_check.json").write_text(
        json.dumps(report, indent=2) + "\n", "utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", default=JOB)
    parser.add_argument("--output", type=Path, default=AUDIT)
    arguments = parser.parse_args()
    main(arguments.job, arguments.output)
