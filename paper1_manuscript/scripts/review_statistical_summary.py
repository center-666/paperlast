"""Pairwise uncertainty and provenance checks for the review experiment package."""

from pathlib import Path
import csv
import hashlib
import json

from analyze_review_benchmarks import stratified_paired_bootstrap
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "review_audit_20261210"


def main():
    methods = (
        "Passive",
        "Haar",
        "Diagonal",
        "Periodic",
        "Fibonacci",
        "IID",
        "Uniform",
        "Weighted",
    )
    hits = []
    mse = []
    for scene in range(6):
        with np.load(
            ROOT / f"results/unified_half_amplitude_20261208/scene_{scene}.npz"
        ) as base:
            h = base["hits"].copy()
            e = base["mse"].copy()
        with np.load(
            ROOT / f"results/sender_independent_phase/scene_{scene}.npz"
        ) as periodic:
            h[:, 3] = periodic["hits"]
            e[:, 4] = periodic["mse"]
        hits.append(h.any(axis=2).mean(axis=2))
        onset = (50, 65)[scene % 2]
        mse.append(e[:, :, onset : onset + 60].mean(axis=2))
    hit = np.stack(hits)
    error = np.stack(mse)
    rows = []
    for j, name in enumerate(methods):
        v = hit[:, :, -1] - hit[:, :, j]
        lo, hi = stratified_paired_bootstrap(list(v), replicates=20000, seed=202612104)
        rows.append(
            dict(
                comparison="Weighted minus " + name,
                metric="early3_per_link",
                trials=6144,
                difference=v.mean(),
                lo95=lo,
                hi95=hi,
            )
        )
    control = np.load(OUT / "detector_control_trials.npz")["attacked"].reshape(
        6, 1024, 3, 6
    )
    for i, name in enumerate(("p=0.214", "p=0.400", "Fibonacci innovation detector")):
        v = hit[:, :, -1] - control[:, :, i, 2]
        lo, hi = stratified_paired_bootstrap(list(v), replicates=20000, seed=204)
        rows.append(
            dict(
                comparison="Weighted minus " + name,
                metric="early3_per_link",
                trials=6144,
                difference=v.mean(),
                lo95=lo,
                hi95=hi,
            )
        )
    with (OUT / "paired_detection_intervals.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    percentiles = []
    for j, name in enumerate(("Unprotected", *methods)):
        v = error[:, :, j].ravel()
        percentiles.append(
            dict(
                method=name,
                trials=len(v),
                mean=v.mean(),
                median=np.median(v),
                q99=np.quantile(v, 0.99),
                max_observed=v.max(),
            )
        )
    with (OUT / "fusion_tail_quantiles.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=percentiles[0])
        writer.writeheader()
        writer.writerows(percentiles)
    # Archive hashes make versions of the reused orientation and four-state
    # detector studies distinguishable from the unified benchmark.
    research = Path(
        r"D:/paperlast-receiver-aware-schedule/paper1_joint_watermark_fusion_20261126/watermark_research"
    )
    sources = [
        research
        / "prealarm_estimation_20261204/final_closure_20261205/codebook_modelmatched_paths.csv",
        research / "prealarm_estimation_20261204/final_closure_20261205/geometry.csv",
        research
        / "prealarm_estimation_20261204/final_closure_20261205/synthetic_ladder_c.csv",
        research
        / "prealarm_estimation_20261204/theory_audit_20261205/certificate.json",
        research
        / "prealarm_estimation_20261204/theory_audit_20261205/edge_certificates.csv",
        research
        / "general_dimension_theory_20261129/batch3_20261129/E2_4D_GEOMETRY.csv",
        research
        / "general_dimension_theory_20261129/batch3_20261129/E2_4D_EARLY3_EMPIRICAL.csv",
        research
        / "general_dimension_theory_20261129/batch3_20261129/E2_4D_WINDOW_SUMMARY.csv",
    ]
    original = OUT / "archival_sources"
    original.mkdir(exist_ok=True)
    records = []
    for p in sources:
        target = original / p.name
        target.write_bytes(p.read_bytes())
        records.append(
            dict(
                source=str(p),
                copy=str(target.relative_to(ROOT)),
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            )
        )
    (OUT / "archival_source_receipts.json").write_text(
        json.dumps(records, indent=2) + "\n"
    )
    print(rows[-4:])


if __name__ == "__main__":
    main()
