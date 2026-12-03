"""Render the frozen-geometry tradeoff between codebook margin and signal information."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
GRID = json.loads((HERE / "ANGLE_GRID.json").read_text(encoding="utf-8"))["all_angles"]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

margin = [row["margin_ratio_to_phi90_worst_sender"] for row in GRID]
information = [row["worst_sender_three_packet_information"] for row in GRID]
fig, axis = plt.subplots(figsize=(6.2, 3.6))
for row, x, y in zip(GRID, margin, information):
    if row["phi_degrees"] == 90:
        color = "#1f5a8c"
        size = 35
        zorder = 4
    elif row["meets_90pct_margin_constraint"]:
        color = "#d97706"
        size = 23
        zorder = 3
    else:
        color = "#64748b"
        size = 18
        zorder = 2
    axis.scatter(x, y, color=color, s=size, zorder=zorder)

axis.plot(margin, information, color="#94a3b8", linewidth=0.8, zorder=1)
axis.axvline(0.9, color="#991b1b", linestyle="--", linewidth=1.0,
             label="90% margin constraint")
axis.set_xlabel(r"Worst W5 two-packet margin relative to $\phi=90^\circ$")
axis.set_ylabel("Worst-sender three-packet information")
axis.grid(True, alpha=0.24, linewidth=0.55)
axis.spines["top"].set_visible(False)
axis.spines["right"].set_visible(False)
axis.legend(frameon=False, fontsize=8, loc="lower right")

labels = {
    72.0: (7, 9),
    80.0: (7, -13),
    90.0: (7, 8),
}
for phi, offset in labels.items():
    row = next(item for item in GRID if item["phi_degrees"] == phi)
    axis.annotate(
        rf"$\phi={phi:.0f}^\circ$",
        (row["margin_ratio_to_phi90_worst_sender"],
         row["worst_sender_three_packet_information"]),
        xytext=offset,
        textcoords="offset points",
        fontsize=8,
    )

fig.tight_layout()
fig.savefig(HERE / "ANGLE_PARETO.pdf", bbox_inches="tight")
fig.savefig(HERE / "ANGLE_PARETO.png", dpi=240, bbox_inches="tight")
plt.close(fig)
