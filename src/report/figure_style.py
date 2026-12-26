"""Shared geometry, sources and graphical marks for the conference figure set."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/fairness"))
from palette import (BLUE, SKY, GREEN, RED, PURPLE, ORANGE, GRAY, DARK, SLATE, BORDER,
                     LIGHT_BG, MODEL_COLORS)

O = ROOT / "outputs"
D, P, T = (O / name / "tables" for name in ("ddi", "pad", "fairness"))
R = O / "reviewed/fairness"
MODELS = list(MODEL_COLORS)
SIZE, DPI = (12.8, 7.2), 300
mpl.rcParams.update({
    "font.family": "Times New Roman", "font.size": 10.5, "text.color": DARK,
    "axes.labelsize": 11, "axes.labelcolor": DARK, "axes.linewidth": .8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": BORDER,
    "axes.axisbelow": True, "axes.unicode_minus": True, "lines.linewidth": 1.6,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "xtick.color": GRAY, "ytick.color": GRAY,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 6, "ytick.major.pad": 6,
    "grid.color": BORDER, "grid.linewidth": .65, "grid.alpha": .75, "legend.frameon": False,
    "figure.facecolor": "white", "savefig.facecolor": "white", "pdf.fonttype": 42,
    "ps.fonttype": 42, "pdf.compression": 9, "savefig.dpi": DPI, "savefig.bbox": None,
})


def js(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stats(ds):
    return js(D / "stats_results.json" if ds == "ddi" else P / "pad_stats_results.json")["metrics"]


def multi(ds):
    return js(R / "ext_multithreshold_results.json")[ds]["operating_points"]


def txt(f, x, y, value, size=11, color=DARK, bold=False, ha="left", **kw):
    return f.text(x, y, value, fontsize=size, color=color, ha=ha, va="center",
                  fontweight="bold" if bold else "normal", linespacing=1.36, **kw)


def line(f, x, y, u, v, color=BORDER, width=.8, **kw):
    f.add_artist(Line2D([x, u], [y, v], transform=f.transFigure, color=color,
                        lw=width, solid_capstyle="butt", **kw))


def arrow(f, x, y, u, v, color=GRAY):
    f.add_artist(FancyArrowPatch((x, y), (u, v), transform=f.transFigure,
                 arrowstyle="-|>", color=color, lw=1.35, mutation_scale=12, shrinkA=0, shrinkB=0))


def band(f, x, y, w, h, color=LIGHT_BG):
    f.add_artist(Rectangle((x, y), w, h, color=color, lw=0, transform=f.transFigure, zorder=-2))


def canvas(n, title, subtitle, note):
    f = plt.figure(figsize=SIZE, dpi=DPI)
    txt(f, .043, .915, title, 21, DARK, True)
    txt(f, .957, .917, f"FIG. {n:02d}", 11, BLUE, True, "right")
    txt(f, .044, .849, subtitle, 11.6, GRAY)
    line(f, .044, .802, .956, .802)
    line(f, .044, .802, .114, .802, BLUE, 2.4)
    line(f, .044, .095, .956, .095)
    txt(f, .044, .054, note, 9.6, GRAY)
    return f


def heading(f, x, label, y=.748, color=DARK, ha="left"):
    txt(f, x, y, label, 13, color, True, ha)


def legend(f, items, x, y, width, size=10.5):
    """Color and shape are redundant so the key survives grayscale printing."""
    for pos, (name, c, marker) in zip(np.linspace(x, x + width, len(items)), items):
        f.add_artist(Line2D([pos], [y], transform=f.transFigure, marker=marker,
                            ms=7, mfc=c, mec=c, lw=0))
        txt(f, pos + .012, y, name, size)


def interval(a, r, y, c, marker="o", ms=5.4, lw=1.65):
    lo, hi = r["ci95"]
    a.plot([lo, hi], [y, y], color=c, lw=lw, solid_capstyle="round", zorder=3)
    a.plot(r["point"], y, marker=marker, color=c, mec="white", mew=.55, ms=ms,
           lw=0, zorder=4)


def strip_axis(f, rect, n, limits, ticks, *, zero=False, grid=True):
    a = f.add_axes(rect)
    a.set(ylim=(n-.5, -.5), yticks=[], xticks=ticks)
    a.set_xlim(*limits)
    a.spines["left"].set_visible(False)
    if grid:
        a.grid(axis="x")
    if zero:
        a.axvline(0, color=GRAY, lw=1, ls="--")
    return a


def signed(x, digits=3):
    return f"{x:+.{digits}f}".replace("-", "−") if abs(x) >= .5*10**-digits else f"{0:.{digits}f}"


def heat(f, rect, mat, labels, columns, *, gap=True, size=10, digits=2):
    """One common scale for all signed gaps. Blue indicates a positive sign."""
    n, k = mat.shape
    a = f.add_axes(rect)
    scale = LinearSegmentedColormap.from_list("signed", [RED, "white", BLUE]) if gap else \
            LinearSegmentedColormap.from_list("balanced", [LIGHT_BG, BLUE])
    a.imshow(mat, extent=(-.5, k-.5, n-.5, -.5), aspect="auto", interpolation="nearest",
             cmap=scale, vmin=-.4 if gap else .45, vmax=.4 if gap else 1)
    a.set_xticks(range(k), columns)
    a.set_yticks(range(n), labels)
    a.xaxis.tick_top()
    a.spines[:].set_visible(False)
    for i in range(1, n):
        a.axhline(i-.5, color="white", lw=1)
    for j in range(1, k):
        a.axvline(j-.5, color="white", lw=1)
    for (i, j), v in np.ndenumerate(mat):
        fg = "white" if (v > .272 or v < -.345 if gap else v > .82) else DARK
        a.text(j, i, signed(v, digits) if gap else f"{v:.{digits}f}", ha="center",
               va="center", color=fg, fontsize=size, fontweight="medium")
    return a
