"""Plot style shared by all figures of the paper.

Validated palette (contrast and colour-blind safety), fixed hue order that is never recycled.
Sequential scales use a single hue from light to dark; diverging scales go from blue to red
through a neutral grey. No rainbow scales.
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Categorical palette, fixed order (blue, green, magenta, yellow, aqua, orange,
# purple, red). Beyond 4 series in a scatter plot: group them.
CAT = ["#2a78d6", "#008300", "#e87ba4", "#eda100", "#1baf7a", "#eb6834", "#4a3aa7", "#e34948"]

BLUE = "#2a78d6"
RED = "#e34948"
GOOD = "#0ca30c"
WARN = "#fab219"
CRIT = "#d03b3b"

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e2e1dd"

# Sequential: one hue, light -> dark
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)
# Diverging: blue <-> red, neutral midpoint
DIV = LinearSegmentedColormap.from_list(
    "div_br", ["#0d366b", "#2a78d6", "#9ec5f4", "#f0efec", "#f3a3a2", "#e34948", "#8f1f1e"]
)


def apply_style():
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "font.size": 9,
            "font.family": "sans-serif",
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "axes.labelsize": 9,
            "axes.labelcolor": INK_2,
            "axes.edgecolor": GRID,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "lines.linewidth": 2.0,
            "lines.markersize": 4,
            "text.color": INK,
        }
    )
    plt.rcParams["axes.prop_cycle"] = mpl.cycler(color=CAT)
