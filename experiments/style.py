"""Shared matplotlib style (Okabe-Ito colour-blind-safe palette, recessive axes)."""

import matplotlib.pyplot as plt

# Okabe-Ito colour-blind-safe palette (Okabe & Ito 2008); key names kept for compatibility.
COL = dict(blue="#0072B2", orange="#E69F00", aqua="#009E73", yellow="#F0E442", magenta="#CC79A7",
           green="#009E73", violet="#CC79A7", red="#D55E00", sky="#56B4E9",
           gray="#8a8984", axis="#52514e")


def setup():
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": COL["axis"], "axes.linewidth": 0.6,
        "xtick.color": COL["axis"], "ytick.color": COL["axis"],
        "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.5,
        "lines.linewidth": 1.4, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })
