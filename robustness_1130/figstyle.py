import os
import matplotlib.pyplot as plt

C = {0: "#257de0", 1: "#f47230", 2: "#00b894", 3: "#6a4ce2", "gray": "#9a9a9a", "text": "#191919"}


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
        "axes.labelsize": 11, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#888888", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
        "figure.dpi": 100, "savefig.dpi": 200, "legend.fontsize": 10, "axes.titlelocation": "left"})


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name + ".png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
