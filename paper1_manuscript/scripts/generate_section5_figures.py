"""Generate the network and paired-trajectory figures for Section 5."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from generate_worst_iid_trial import main as draw_worst_iid_trial
from manuscript_figure_style import COLORS, GRID, configure_plotting


PROJECT = Path(__file__).resolve().parents[1]
FIGURES = PROJECT / "figures"
BLUE = COLORS["Weighted"]
RED = COLORS["Unprotected"]
RECEIVERS = {0, 2, 14, 15, 17}


def load_rows(filename: str) -> list[dict[str, str]]:
    with (FIGURES / filename).open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def draw_network_topology() -> None:
    rows = load_rows("50node_topology_data.csv")
    nodes = {
        int(row["source"]): (float(row["x"]), float(row["y"]))
        for row in rows if row["kind"] == "node"
    }
    edges = [
        (int(row["source"]), int(row["target"]))
        for row in rows if row["kind"] == "edge"
    ]
    attacked = [
        (int(row["source"]), int(row["target"]))
        for row in rows if row["kind"] == "attacked"
    ]

    figure, axis = plt.subplots(figsize=(3.5, 2.55), layout="constrained")
    for source, target in edges:
        axis.plot(
            [nodes[source][0], nodes[target][0]],
            [nodes[source][1], nodes[target][1]],
            color="#B5BFC8",
            linewidth=0.48,
            alpha=0.82,
            zorder=1,
        )

    for source, target in attacked:
        axis.add_patch(FancyArrowPatch(
            nodes[source], nodes[target], shrinkA=2.7, shrinkB=3.6,
            arrowstyle="-|>",
            mutation_scale=7.2,
            linewidth=0.67,
            color=RED,
            connectionstyle="arc3,rad=0.08",
            zorder=3,
        ))

    ordinary = sorted(set(nodes) - RECEIVERS)
    axis.scatter(
        [nodes[node][0] for node in ordinary],
        [nodes[node][1] for node in ordinary],
        s=10,
        color="#77899B",
        edgecolors="white",
        linewidths=0.35,
        zorder=2,
    )
    axis.scatter(
        [nodes[node][0] for node in RECEIVERS],
        [nodes[node][1] for node in RECEIVERS],
        s=23,
        color=BLUE,
        edgecolors="white",
        linewidths=0.65,
        zorder=4,
    )

    offsets = {
        0: (6, -7),
        2: (-9, -6),
        14: (10, -3),
        15: (-5, 11),
        17: (-15, 8),
    }
    for node, offset in offsets.items():
        axis.annotate(
            str(node), nodes[node], xytext=offset, textcoords="offset points",
            color=BLUE, fontsize=7, weight="bold", zorder=5,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8,
                  "alpha": 0.88},
        )

    offsets = {1:(-7,-8), 3:(4,-8), 16:(-10,4), 31:(-10,-6), 49:(4,4), 34:(-10,-5)}
    for sender, receiver in attacked:
        axis.annotate(str(sender), nodes[sender], xytext=offsets[sender],
                      textcoords="offset points", color="#704D48", fontstyle="italic",
                      fontsize=6.8, zorder=5,
                      bbox=dict(facecolor="white", edgecolor="none", pad=.5, alpha=.8))
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#77899B",
               markeredgecolor="white", markersize=4, label="Other node"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE,
               markeredgecolor="white", markersize=5, label="Affected receiver"),
        Line2D([0], [0], color=RED, linewidth=0.9, label="Monitored link"),
    ]
    legend = axis.legend(handles=handles, loc="upper left", bbox_to_anchor=(0,1.0),
                         frameon=True, edgecolor=GRID, ncol=1,
                         handlelength=1.2, fontsize=6.5)
    legend.get_frame().set_linewidth(0.45)
    axis.set_aspect("equal", adjustable="datalim")
    axis.margins(0.065)
    axis.axis("off")
    figure.savefig(FIGURES / "network_topology.pdf",
                   metadata={"CreationDate": None, "ModDate": None})
    plt.close(figure)


def main() -> None:
    configure_plotting()
    draw_network_topology()
    draw_worst_iid_trial()


if __name__ == "__main__":
    main()
