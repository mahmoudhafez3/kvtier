"""One look for every paper figure: drawn at printed size (inches), so font sizes are what the reader sees."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
COLUMN, TEXT = 3.45, 7.0                                  # IEEE column and page text widths, inches
BLUE, ORANGE, AQUA, VIOLET, GRAY = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#7a7a76"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 6.5, "legend.frameon": False, "legend.handlelength": 1.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "axes.grid": True, "grid.linewidth": 0.4, "grid.color": "#dddddd", "axes.axisbelow": True,
    "lines.linewidth": 1.3, "lines.markersize": 3.5, "pdf.fonttype": 42, "savefig.dpi": 300,
})


def save(fig, name):
    """results/figures/<name>.pdf for the paper and .png for browsing the repository."""
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(ROOT, "results", "figures", f"{name}.{ext}"))
    plt.close(fig)
