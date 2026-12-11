"""Typography, labels and method encodings shared by the manuscript figures."""
import matplotlib as mpl

COLORS = {
    "Weighted": "#0B3C5D", "Uniform": "#328CC1", "Periodic": "#D9822B",
    "Haar": "#2E8B57", "Fibonacci": "#7B5EA7", "Diagonal": "#C85A53",
    "IID": "#7F8C8D", "Passive": "#8C564B", "Unprotected": "#A93226",
    "Nominal": "#30353A", "Saturation": "#6C5B7B", "Zhou": "#476C8A",
}
GRID = "#E5E7EB"
ORDER = ("Weighted", "Uniform", "Periodic", "Haar", "Fibonacci", "Diagonal", "IID", "Passive")
METHOD_LABELS = {
    "Weighted": "Weighted no-repeat (ours)", "Uniform": "Uniform no-repeat (ours)",
    "Periodic": "Deterministic four-state cycle", "Haar": "Haar rotation",
    "Fibonacci": "Fibonacci permutation [24]", "Diagonal": "Diagonal signs",
    "IID": "IID axial", "Passive": "Passive parity [11]–[13]",
    "Unprotected": "Unprotected", "Nominal": "Attack-free nominal",
    "Saturation": "Innovation saturation",
    "Zhou": "Zhou multiplicative (adapt.) [18]",
}
LINE_MARKER = {
    "Weighted": ("-", "o"), "Uniform": ("--", "s"), "Periodic": ("-.", "^"),
    "Haar": ((0, (3, 1)), "D"), "Fibonacci": ((0, (4, 1, 1, 1)), "v"),
    "Diagonal": ((0, (1.2, 1.1)), "P"), "IID": ((0, (5, 2)), "X"),
    "Passive": ((0, (2.5, 1, 1, 1)), "<"), "Nominal": (":", "+"),
    "Unprotected": ("-", ">"), "Saturation": ((0, (1, 1)), "h"),
    "Zhou": ((0, (2, 1)), "8"),
}


def configure_plotting():
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
        "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42,
        "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "axes.linewidth": .65, "axes.grid": True,
        "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": .45,
        "legend.frameon": False, "xtick.major.width": .55, "ytick.major.width": .55,
    })


def mse_text(value):
    """Follow the paper's examples: four decimal places below one, two on [1,100), and one at or above 100."""
    if value < 1:
        return f"{value:.4f}"
    return f"{value:.2f}" if value < 100 else f"{value:.1f}"


def draw_method(ax, x, y, name, **kwargs):
    line, marker = LINE_MARKER[name]
    proposed = name in ("Weighted", "Uniform")
    return ax.plot(x, y, color=COLORS[name], ls=line, marker=marker,
                   lw=1.7 if proposed else 1.05, ms=3.3 if proposed else 2.9,
                   mew=.7, zorder=5 if proposed else 3,
                   label=METHOD_LABELS[name], **kwargs)[0]
