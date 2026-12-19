"""Shared matplotlib style for all figures."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]


def set_style(grid=False):
    """Apply the project style and return pyplot."""
    rc = {"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
          "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
          "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
          "legend.frameon": False, "figure.dpi": 150}
    if grid:
        rc.update({"axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6, "axes.axisbelow": True})
    plt.rcParams.update(rc)
    return plt
