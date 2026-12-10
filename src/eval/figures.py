"""Style commun des figures (palette validée : skill dataviz, palette de référence).

Catégoriel (ordre fixe) : réel = bleu, synthétique = orange, puis aqua, jaune, magenta, vert, violet, rouge.
Divergent (corrélations, matrices z) : bleu <-> gris neutre <-> rouge.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
DIVERGING = LinearSegmentedColormap.from_list("bgr", ["#0f4a96", "#519ced", "#efefef", "#f18a59", "#b3262a"])


def setup() -> None:
    """Paramètres matplotlib : traits fins, grilles discrètes, encres de texte neutres."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "lines.linewidth": 2.0, "font.size": 9, "axes.titlesize": 9,
        "legend.frameon": False, "savefig.dpi": 150, "savefig.bbox": "tight",
    })
