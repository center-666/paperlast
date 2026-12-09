"""Plot the archived three-packet template powers at single-column size."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


def main():
    figures = Path(__file__).resolve().parents[1] / "figures"
    with (figures / "switching_entropy_pareto_data.csv").open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        rows = sorted(csv.DictReader(stream),
                      key=lambda row: float(row["opposite_transition_probability_p"]))
    probabilities = np.array([float(row["opposite_transition_probability_p"]) for row in rows])
    powers = np.array([float(row["mean_true_onset_template_power"]) for row in rows])
    epsilon, p_max = 0.05, 0.460540
    lower = epsilon
    upper = p_max
    inside = (probabilities > lower) & (probabilities < upper)
    x = np.r_[lower, probabilities[inside], upper]
    y = np.interp(x, probabilities, powers)

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.5, 2.3), layout="constrained")
    ax.plot(x, y, linewidth=1.65, color="#1f5a8c")
    for value, label, marker, color, offset in (
        (1/3, "Uniform", "o", "#1f5a8c", (-12, 8)),
        (upper, "Weighted", "D", "#d97706", (-18, -15)),
    ):
        power = np.interp(value, probabilities, powers)
        ax.scatter(value, power, marker=marker, s=21, color=color, zorder=3)
        ax.annotate(label, (value, power), xytext=offset, textcoords="offset points", ha="center")
    ax.set(xlabel=r"Opposite-transition probability $p$", ylabel="True-onset template power",
           xlim=(lower-0.012, upper+0.012), ylim=(0.724, 0.852))
    ax.set_xticks([0.1, 0.2, 0.3, 0.4, upper], ["0.1", "0.2", "0.3", "0.4", "0.461"])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.grid(axis="y", color="#94a3b8", alpha=0.35, linewidth=0.55)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(figures / "transition_probability_power.pdf",
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
