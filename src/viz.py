"""Plot style shared by the whole project (matplotlib, static figures for the report and slides).

Categorical colours have a fixed order (never cycled); colour follows the *entity*
(for example, AMA is always blue), not its rank.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

FIG = Path(__file__).resolve().parents[1] / "figures"

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"

# sequential (one hue, light -> dark) and diverging (blue <-> red, neutral grey midpoint)
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#eef5fe", "#84b9f3", "#257de0", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div_br", ["#1757ac", "#84b9f3", "#efefef", "#f39a9a", "#b8282a"])


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "axes.prop_cycle": matplotlib.cycler(color=SERIES),
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.frameon": False, "legend.fontsize": 8, "text.color": INK,
        "lines.linewidth": 2, "font.family": "DejaVu Sans",
    })


def save(fig, name: str):
    FIG.mkdir(exist_ok=True)
    path = FIG / name
    fig.savefig(path)
    plt.close(fig)
    return path
