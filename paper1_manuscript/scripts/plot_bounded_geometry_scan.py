"""Plot the existing anisotropy scan's geometric and information tradeoff."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "watermark_novelty_20261210" / "geometry_information_scan.csv"
OUTPUT = ROOT / "figures" / "bounded_geometry_tradeoff.pdf"
COLORS = {"axial": "#0B3C5D", "rotated45": "#D9822B"}


def main() -> None:
    with SOURCE.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    selected = [
        row
        for row in rows
        if float(row["dynamics_angle_deg"]) == 0.0
        and float(row["skew"]) == 0.0
        and float(row["measurement_variance"]) == 0.5
    ]
    t_values = sorted({float(row["t"]) for row in selected})
    lookup = {(float(row["t"]), row["encoder"]): row for row in selected}
    encoders = ("axial", "rotated45")

    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    figure, axes = plt.subplots(1, 2, figsize=(7.0, 2.55))
    for encoder in encoders:
        margins = [
            float(lookup[(t, encoder)]["margin"])
            for t in t_values
        ]
        information = [
            float(lookup[(t, encoder)]["full8_energy_info"])
            for t in t_values
        ]
        style = {"axial": "-", "rotated45": "--"}[encoder]
        label = {"axial": "Axial", "rotated45": "Rotated 45 deg"}[encoder]
        axes[0].plot(
            t_values,
            margins,
            marker="o",
            linestyle=style,
            color=COLORS[encoder],
            linewidth=1.8,
            markersize=3.5,
            label=label,
        )
        axes[1].plot(
            t_values,
            information,
            marker="o",
            linestyle=style,
            color=COLORS[encoder],
            linewidth=1.8,
            markersize=3.5,
            label=label,
        )

    axes[0].axhline(np.sqrt(2), color="#777777", linestyle=":", linewidth=0.9)
    axes[0].set_title("(a) Two-step minimum singular value")
    axes[0].set_ylabel(r"$\min_{a\ne b}\,\sigma_{\min}(R_bD-DR_a)$")
    axes[1].set_title("(b) Equal-energy, eight-packet information")
    axes[1].set_ylabel(r"$\min\,\lambda_{\min}(E_8^{-1/2}X^\top XE_8^{-1/2})$")
    for axis in axes:
        axis.set_xlabel(r"Channel scaling ratio $t$ in $D=\mathrm{diag}(1,t)$")
        axis.set_xticks([1.0, 1.5, 3.0, 5.0, 3 + 2 * np.sqrt(2)])
        axis.set_xticklabels(["1", "1.5", "3", "5", "5.83"])
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.6)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.margins(x=0.04)
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylim(bottom=0)
    figure.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.995),
    )
    figure.tight_layout(rect=(0, 0, 1, 0.86), w_pad=1.2)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, bbox_inches="tight")
    figure.savefig(OUTPUT.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(OUTPUT)


if __name__ == "__main__":
    main()
