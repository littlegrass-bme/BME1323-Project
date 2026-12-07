"""37_preprocess_figures.py

Stage 3 of round 4: figures and tables for the preprocessing experiment.

Two figures:
  Fig5  performance by arm (AUC / sensitivity / specificity / Brier), so that the
        cost of each preprocessing step is visible next to its benefit
  Fig6  fairness by arm (group sensitivities and the deep-minus-light gap), so
        that "the gap shrank" can be checked against "the model got worse"

Reads only Table9 / Table10, the same files the prose quotes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "ddi" / "tables"
FIGS = ROOT / "outputs" / "ddi" / "figures"

OI = {"orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "blue": "#0072B2", "vermillion": "#D55E00", "grey": "#999999",
      "black": "#000000", "purple": "#CC79A7"}
ARM_COLOR = {"P0": OI["grey"], "P1": OI["sky"], "P2": OI["green"], "P3": OI["orange"]}
GROUP_COLOR = {"FST I-II": OI["sky"], "FST III-IV": OI["green"],
               "FST V-VI": OI["vermillion"]}
ARMS = ["P0", "P1", "P2", "P3"]
ARM_LABEL = {"P0": "P0 baseline", "P1": "P1 artefact removal + crop",
             "P2": "P2 = P1 + mild stretch", "P3": "P3 = P1 + augmentation"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 6.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "figure.dpi": 120, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})


def save(fig, stem):
    fig.savefig(FIGS / f"{stem}.png", dpi=300)
    fig.savefig(FIGS / f"{stem}.pdf")
    plt.close(fig)
    print(f"  wrote {stem}.png / .pdf")


def fig5(t9: pd.DataFrame):
    metrics = [("Overall ROC-AUC", "ROC-AUC"), ("Overall Sensitivity", "Sensitivity"),
               ("Overall Specificity", "Specificity"), ("Overall Brier", "Brier score")]
    models = ["M2", "M4a"]
    fig, axes = plt.subplots(1, 4, figsize=(11.4, 3.2))
    x = np.arange(len(models))
    w = 0.2
    for ax, (col, title) in zip(axes, metrics):
        for i, arm in enumerate(ARMS):
            vals = [t9[(t9.Model == m) & (t9.Arm == arm)][col].iloc[0] for m in models]
            ax.bar(x + (i - 1.5) * w, vals, w * 0.92, color=ARM_COLOR[arm],
                   edgecolor="white", linewidth=0.4, zorder=3, label=ARM_LABEL[arm])
            for xx, v in zip(x + (i - 1.5) * w, vals):
                # rotated so four labels per group cannot collide; horizontal
                # labels overlapped at this bar width
                ax.annotate(f"{v:.3f}", xy=(xx, v), xytext=(0, 1.2),
                            textcoords="offset points", ha="center",
                            fontsize=4.6, va="bottom", rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.set_title(title)
        ax.grid(axis="y", color="#EEEEEE", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        if col == "Overall Brier":
            lo = min(t9[col]) * 0.94
            ax.set_ylim(lo, max(t9[col]) * 1.04)
        else:
            ax.set_ylim(0, max(0.95, t9[col].max() * 1.15))
    handles = [Line2D([0], [0], color=ARM_COLOR[a], lw=6, label=ARM_LABEL[a])
               for a in ARMS]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Preprocessing arms: performance against the P0 baseline "
                 "(651 images, identical folds)", fontsize=8.8)
    fig.tight_layout(rect=(0, 0.09, 1, 0.94))
    save(fig, "Fig5_Preprocess_Performance")


def fig6(t9: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.4),
                                   gridspec_kw={"width_ratios": [1.25, 1.0]})
    models = ["M2", "M4a"]
    groups = ["FST I-II", "FST III-IV", "FST V-VI"]
    cols = ["Sens FST I-II", "Sens FST III-IV", "Sens FST V-VI"]

    pos = 0
    ticks, labels = [], []
    for m in models:
        for a_i, arm in enumerate(ARMS):
            row = t9[(t9.Model == m) & (t9.Arm == arm)].iloc[0]
            for g_i, (g, c) in enumerate(zip(groups, cols)):
                ax1.plot(pos, row[c], "o", color=GROUP_COLOR[g], ms=5.2, zorder=4,
                         markeredgecolor="white", markeredgewidth=0.6)
            # connect the three group points so the slope is visible
            ax1.plot([pos - 0.12, pos, pos + 0.12],
                     [row[cols[0]], row[cols[1]], row[cols[2]]],
                     color=ARM_COLOR[arm], lw=0.9, alpha=0.55, zorder=3)
            ticks.append(pos)
            labels.append(arm)
            pos += 1
        pos += 0.6
        ax1.axvline(pos - 0.8, color="#DDDDDD", lw=0.8, zorder=1)
    ax1.set_xticks(ticks)
    ax1.set_xticklabels(labels, fontsize=6.2)
    ax1.set_ylabel("Sensitivity")
    ax1.set_title("(a) Sensitivity by skin tone within each arm")
    ax1.grid(axis="y", color="#EEEEEE", lw=0.5)
    ax1.set_axisbelow(True)
    handles = [Line2D([0], [0], color=GROUP_COLOR[g], marker="o", lw=1.4, ms=5,
                      label=g) for g in groups]
    ax1.legend(handles=handles, loc="upper left", frameon=False, ncol=3,
               handlelength=1.1, columnspacing=0.9)

    # panel b: the gap itself, with the direction that "smaller" is not "better"
    x = np.arange(len(ARMS))
    w = 0.36
    for i, m in enumerate(models):
        vals = [t9[(t9.Model == m) & (t9.Arm == a)]["Delta Sens (V-VI - I-II)"].iloc[0]
                for a in ARMS]
        ax2.bar(x + (i - 0.5) * w, vals, w,
                color=OI["blue"] if m == "M4a" else OI["grey"],
                edgecolor="white", linewidth=0.4, zorder=3, label=m)
        for xx, v in zip(x + (i - 0.5) * w, vals):
            ax2.annotate(f"{v:+.3f}", xy=(xx, v), xytext=(0, 2 if v >= 0 else -8),
                         textcoords="offset points", ha="center", fontsize=5.4)
    ax2.axhline(0, color=OI["black"], lw=0.9, zorder=4)
    ax2.set_xticks(x)
    ax2.set_xticklabels(ARMS)
    ax2.set_ylabel(r"$\Delta$Sensitivity (FST V-VI $-$ FST I-II)")
    ax2.set_title("(b) Fairness gap per arm (below zero = deep-tone under-detection)")
    ax2.grid(axis="y", color="#EEEEEE", lw=0.5)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower right", frameon=False, ncol=2)

    fig.tight_layout()
    save(fig, "Fig6_Preprocess_Fairness")


def _audit_draw():
    """Redraw both figures without touching disk, for src/07_check_figures.py.

    The audit harness monkeypatches save(), so this callable only has to build
    the figures in memory; the real files are written by main().
    """
    t9 = pd.read_csv(TABLES / "Table9_Preprocess_Comparison.csv")
    fig5(t9)
    fig6(t9)


def main() -> int:
    print("=" * 78)
    print("STEP 37  PREPROCESS FIGURES")
    print("=" * 78)
    t9 = pd.read_csv(TABLES / "Table9_Preprocess_Comparison.csv")
    print(f"loaded {len(t9)} arm rows")
    fig5(t9)
    fig6(t9)

    # markdown mirrors so the report and the tables share one source
    for stem, title in (("Table9_Preprocess_Comparison",
                         "Table 9. Preprocessing comparison"),
                        ("Table10_Preprocess_Paired_Tests",
                         "Table 10. Paired tests against the P0 baseline")):
        df = pd.read_csv(TABLES / f"{stem}.csv")
        (TABLES / f"{stem}.md").write_text(
            f"# {title}\n\n" + df.to_markdown(index=False) + "\n", encoding="utf-8")
        print(f"  wrote {stem}.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
