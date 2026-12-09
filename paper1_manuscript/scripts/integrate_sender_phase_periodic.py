"""Generate manuscript tables and figures from the reviewed, identified trial arms."""

import csv
import json

import numpy as np
from scipy.stats import binomtest
from manuscript_figure_style import configure_plotting, mse_text
from summarize_unified_benchmark import (
    LABEL,
    CITES,
    detection_figure,
    fusion_figure,
    latex_table,
)
from run_unified_benchmark import ROOT, OUTPUT, SCENES, METHODS, FUSION

PERIODIC = ROOT / "results/sender_independent_phase"
REVIEW = ROOT / "review_audit_20261210"


def save(name, rows):
    with (REVIEW / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    thresholds = json.loads((OUTPUT / "THRESHOLDS.json").read_bytes())
    with np.load(OUTPUT / "validation.npz") as data:
        maxima, nominal = data["maxima"], data["nominal"].mean(axis=0)
    with np.load(PERIODIC / "validation.npz") as data:
        maxima[:, 3] = data["maxima"]
        nominal[4] = data["nominal_mse"].mean()
    with np.load(PERIODIC / "calibration.npz") as data:
        v = np.sort(data["maxima"])
        thresholds["Periodic"] = v[int(np.ceil((len(v) + 1) * 0.95)) - 1]
    hits, bounds, traces, clean, means, recovery = [], [], [], [], [], []
    for index, (_, onset) in enumerate(SCENES):
        with (
            np.load(OUTPUT / f"scene_{index}.npz") as data,
            np.load(PERIODIC / f"scene_{index}.npz") as per,
        ):
            h, b, m = data["hits"], data["template_power"], data["mse"]
            h[:, 3], b[:, 3], m[:, 4] = per["hits"], per["template_power"], per["mse"]
            hits.append(np.maximum.accumulate(h, axis=2).mean(axis=(0, 3)))
            bounds.append(b.mean(axis=(0, 2)))
            if onset == 50:
                traces.append(m.mean(axis=0))
                clean.append(data["nominal_trace"].mean(axis=0))
            means.append(m[:, :, onset : onset + 60].mean(axis=2))
            recovery.append(m[:, :, onset + 60 :].mean(axis=(0, 2)))
    rates = np.reshape(hits, (3, 2, 8, 3)).mean(axis=1)
    power = np.mean(bounds, axis=0)
    windows = np.array(means)
    curves = dict(zip(FUSION, np.mean(traces, axis=0)))
    curves["Nominal"] = np.mean(clean, axis=0)
    detection, fusion, table = [], [], []
    for i, arm in enumerate(METHODS):
        count = int((maxima[:, i] > thresholds[arm]).sum())
        ci = binomtest(count, len(maxima)).proportion_ci()
        overall = rates[:, i, 2].mean()
        detection.append(
            dict(
                method=arm,
                threshold=thresholds[arm],
                far=count / len(maxima),
                far_lo=ci.low,
                far_hi=ci.high,
                zero=rates[0, i, 2],
                plus45=rates[2, i, 2],
                minus45=rates[1, i, 2],
                overall=overall,
                nonsaturated=rates[[0, 2], i, 2].mean(),
                power=power[i],
            )
        )
        values = [f"{100 * v:.2f}" for v in (rates[0, i, 2], rates[2, i, 2], overall)]
        if arm == "Weighted":
            values = [r"\textbf{" + v + "}" for v in values]
        table.append(
            [
                LABEL[arm] + CITES.get(arm, ""),
                f"{thresholds[arm]:.2f}",
                f"{100 * count / len(maxima):.2f}",
                *values,
            ]
        )
    latex_table(
        "unified_detection.tex",
        r"lr@{\hspace{1.1em}}rrrr",
        [
            "Encoder",
            r"$\tau$",
            r"FAR (\%)",
            r"$0^\circ$ (\%)",
            r"$+45^\circ$ (\%)",
            r"All (\%)",
        ],
        table,
    )
    for i, arm in enumerate(FUSION):
        fusion.append(
            dict(
                method=arm,
                nominal=nominal[i],
                k52=curves[arm][52],
                attack_mean=windows[:, :, i].mean(),
                attack_max=windows[:, :, i].max(),
                recovery=np.mean(recovery, axis=0)[i],
            )
        )
    configure_plotting()
    detection_figure(rates, power)
    fusion_figure(curves, fusion, windows)
    robust = json.loads(
        (REVIEW / "innovation_saturation_paired_comparison.json").read_bytes()
    )
    saturation = json.loads(
        (ROOT / "results/innovation_saturation_review/SUMMARY.json").read_bytes()
    )
    fusion.append(
        dict(
            method="Innovation saturation",
            nominal=saturation["saturated_nominal_mse"],
            k52=robust["attack_window"]["saturation_onset_k52_mean"],
            attack_mean=saturation["attack_window_mean"],
            attack_max=saturation["attack_window_max"],
            recovery=saturation["recovery_mean"],
        )
    )
    table = []
    for row in fusion:
        arm = row["method"]
        values = []
        for key in ("k52", "attack_mean", "attack_max", "recovery"):
            v = mse_text(row[key])
            if arm == "Weighted" and row[key] == min(x[key] for x in fusion):
                v = r"\textbf{" + v + "}"
            values.append(v)
        table.append([LABEL.get(arm, arm) + CITES.get(arm, ""), *values])
    latex_table(
        "unified_fusion.tex",
        "lrrrr",
        ["Method", "$k=52$", "Attack mean", "Observed max", "Recovery"],
        table,
    )
    save("detection_table.csv", detection)
    save("fusion_table.csv", fusion)


if __name__ == "__main__":
    main()
