"""Shared chart style: one validated categorical palette, thin marks, recessive axes."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
NEUTRAL = "#9c9c9c"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#1757ac", "#84b9f3", "#efefef", "#f19a9a", "#b8282a"])
SEQUENTIAL = LinearSegmentedColormap.from_list("blue_seq", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "axes.prop_cycle": matplotlib.cycler(color=SERIES),
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "lines.linewidth": 2,
    "legend.frameon": False, "font.size": 10,
})


def save(fig, path) -> None:
    fig.savefig(path)
    plt.close(fig)
