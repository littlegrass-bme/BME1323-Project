"""Generate Fig00_clinical_background.png for PPT Slide P2 (Background).

Strictly aligned with P2 navy-crimson palette (<=3 hues, ZERO green/teal):
  NAVY    = #1B365D
  CRIMSON = #B22222
  SLATE   = #333F48
  INK     = #1A1F24
  GRID    = #E0E0E0
  WHITE   = #FFFFFF

Data sources (all verified from literature):
  (a) Melanoma 5-year relative survival (NCI SEER, 2015–2021, ACS):
      Localized >99%, Regional 76%, Distant 36%.
  (b) Prior skin-AI fixed-threshold sensitivity on DDI (Daneshjou et al., Sci. Adv. 2022):
      ModelDerm: FST I–II 41% vs V–VI 12%
      DeepDerm:  FST I–II 69% vs V–VI 23%
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "paper_figures" / "Fig00_clinical_background.png"

NAVY = "#1B365D"
CRIMSON = "#B22222"
SLATE = "#333F48"
GRAY = "#4A5560"
GRID = "#E0E0E0"
INK = "#1A1F24"
WHITE = "#FFFFFF"


def main() -> None:
    plt.rcParams.update({
        "font.family": "Arial",
        "axes.unicode_minus": True,
        "savefig.facecolor": WHITE,
        "figure.facecolor": WHITE,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.7, 4.45), dpi=300)
    fig.subplots_adjust(left=0.085, right=0.975, top=0.81, bottom=0.19, wspace=0.30)

    # ---- Panel (a): Melanoma 5-Year Relative Survival ----
    stages = ["Localized\n(Early)", "Regional\n(Spread)", "Distant\n(Metastatic)"]
    surv = [99.0, 76.0, 36.0]
    labels = [">99%", "76%", "36%"]
    colors = [NAVY, SLATE, CRIMSON]

    bars = ax1.bar(stages, surv, width=0.58, color=colors, edgecolor=INK, linewidth=0.6, zorder=3)
    for b, lbl, col in zip(bars, labels, colors):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 2.8,
            lbl,
            ha="center",
            va="bottom",
            fontsize=11.5,
            fontweight="bold",
            color=col,
        )

    ax1.set_ylim(0, 118)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=9, color=GRAY)
    ax1.tick_params(axis="x", labelsize=9.2, colors=INK, length=0, pad=7)
    ax1.set_ylabel("5-Year Relative Survival", fontsize=9.8, fontweight="bold", color=INK)
    ax1.set_title("(a) Melanoma Survival by Stage\n(NCI SEER, 2015–2021)", fontsize=10.5, fontweight="bold", color=INK, pad=10)
    ax1.yaxis.grid(True, color=GRID, linewidth=0.7, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color(SLATE)
    ax1.spines["bottom"].set_color(SLATE)
    ax1.spines["left"].set_linewidth(0.85)
    ax1.spines["bottom"].set_linewidth(0.85)

    # Subtle cliff annotation
    ax1.annotate(
        "−63 pp\ndelay cost",
        xy=(2.0, 44.0),
        xytext=(1.12, 104.0),
        ha="center",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color=CRIMSON,
        arrowprops={"arrowstyle": "-|>", "color": CRIMSON, "lw": 1.0, "connectionstyle": "arc3,rad=-0.22"},
    )

    # ---- Panel (b): Prior Skin-AI Fixed-Threshold Sensitivity Drop on DDI ----
    models = ["ModelDerm", "DeepDerm"]
    x = np.arange(len(models))
    w = 0.32
    se_light = [41.0, 69.0]
    se_dark = [12.0, 23.0]

    b1 = ax2.bar(x - w / 2 - 0.015, se_light, width=w, color=NAVY, edgecolor=INK, linewidth=0.6, label="FST I–II (Light)", zorder=3)
    b2 = ax2.bar(x + w / 2 + 0.015, se_dark, width=w, color=CRIMSON, edgecolor=INK, linewidth=0.6, label="FST V–VI (Dark)", zorder=3)

    for b in b1:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.0, f"{b.get_height():.0f}%",
                 ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=NAVY)
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.0, f"{b.get_height():.0f}%",
                 ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=CRIMSON)

    ax2.set_ylim(0, 92)
    ax2.set_yticks([0, 20, 40, 60, 80])
    ax2.set_yticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=9, color=GRAY)
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontsize=9.8, fontweight="bold", color=INK)
    ax2.tick_params(axis="x", length=0, pad=8)
    ax2.set_ylabel("Malignant Sensitivity", fontsize=9.8, fontweight="bold", color=INK)
    ax2.set_title("(b) Prior Skin-AI on DDI\n(Fixed Cutoff, Daneshjou '22)", fontsize=10.5, fontweight="bold", color=INK, pad=10)
    ax2.yaxis.grid(True, color=GRID, linewidth=0.7, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color(SLATE)
    ax2.spines["bottom"].set_color(SLATE)
    ax2.spines["left"].set_linewidth(0.85)
    ax2.spines["bottom"].set_linewidth(0.85)
    ax2.legend(loc="upper left", frameon=True, facecolor=WHITE, edgecolor=GRID, fontsize=8.5)

    # Bottom shared source note (small, clean)
    fig.text(
        0.5,
        0.045,
        "Sources: NCI SEER (2015–2021, ACS); Daneshjou et al., Science Advances (2022) — AUC gap 0.09–0.11 vs. sensitivity gap 29–46 pp.",
        ha="center",
        va="center",
        fontsize=7.6,
        color=GRAY,
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, facecolor=WHITE)
    plt.close(fig)
    print(f"WROTE: {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
