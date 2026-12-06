"""38_padufes_figures.py

Figures for the PAD-UFES-20 data-preparation report.

Two figures only, both about data, not results:

  Fig PAD-1  inclusion flow, from 2298 images down to the locked analysis set,
             drawn as a horizontal funnel with counts at every stage.
  Fig PAD-2  age distribution, patients and lesions, with the locked cut points
             at 50 and 65 marked, so the reader can see why those cuts were
             chosen and where the mass sits.

English labels, 300 dpi, matching the DDI pilot figure conventions.

Outputs
-------
outputs/figures/FigPAD1_Inclusion_Flow.png / .pdf
outputs/figures/FigPAD2_Age_Distribution.png / .pdf
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "padufes"
OUT_DIR = ROOT / "outputs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.linewidth": 0.8,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def fig_flow() -> None:
    dedup = json.loads((ROOT / "outputs" / "tables" / "padufes_dedup.json").read_text(encoding="utf-8"))
    crit = json.loads((ROOT / "outputs" / "tables" / "padufes_criteria.json").read_text(encoding="utf-8"))
    final = json.loads((ROOT / "outputs" / "tables" / "padufes_final_cv.json").read_text(encoding="utf-8"))

    n_raw = dedup["final"][0]["images"]
    n_main = dedup["final"][1]["images"]
    n_age = dedup["final"][2]["images"]
    excl_total = dedup["counts"]["images_excluded_total"]
    n_ack = n_raw - n_main - excl_total
    n_cross = crit["counts"]["patients_cross_group_conflict"]

    steps = [
        ("Raw release",
         f"{n_raw} images | 1891 lesions | 1373 patients", n_raw),
        ("ACK removed (premalignant)",
         f"{n_ack} images dropped", n_raw - n_ack),
        ("Duplicate / label-conflict review",
         f"{excl_total} images dropped", n_main),
        ("Locked analysis set",
         f"{n_main} images | {dedup['final'][1]['lesions']} lesions | "
         f"{dedup['final'][1]['patients']} patients", n_main),
        ("Age-fairness cohort",
         f"{n_age} images | {dedup['final'][2]['lesions']} lesions | "
         f"{dedup['final'][2]['patients']} patients "
         f"({n_cross} cross-group patients excluded)", n_age),
    ]

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ys = np.arange(len(steps))[::-1]
    vals = [s[2] for s in steps]
    colors = ["#9ecae1", "#9ecae1", "#9ecae1", "#3182bd", "#08519c"]
    ax.barh(ys, vals, color=colors, height=0.62, edgecolor="white")
    for y, (name, detail, v) in zip(ys, steps):
        ax.text(-40, y + 0.13, name, ha="right", va="center", fontsize=9, fontweight="bold")
        ax.text(-40, y - 0.16, detail, ha="right", va="center", fontsize=7.5, color="#444444")
        ax.text(v + 25, y, f"{v}", ha="left", va="center", fontsize=8.5)
    ax.set_xlim(0, max(vals) * 1.18)
    ax.set_ylim(-0.7, len(steps) - 0.3)
    ax.set_yticks([])
    ax.set_xlabel("Number of images")
    ax.set_title("PAD-UFES-20 inclusion flow", fontsize=10, fontweight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)
    fig.savefig(OUT_DIR / "FigPAD1_Inclusion_Flow.png")
    fig.savefig(OUT_DIR / "FigPAD1_Inclusion_Flow.pdf")
    plt.close(fig)


def fig_age() -> None:
    a = pd.read_csv(CACHE / "final_analysis.csv", keep_default_na=False)
    a["age"] = a["age"].astype(int)
    a["in_age_analysis"] = a["in_age_analysis"].astype(str) == "True"
    df = a[a["cls"].isin(["malignant", "benign"])].copy()
    df["label"] = df["cls"].map({"malignant": 1, "benign": 0}).astype(int)

    pat_age = df.groupby("patient_id")["age"].max()
    les = (df.groupby(["patient_id", "lesion_id"])
           .agg(age=("age", "max"), label=("label", "first")).reset_index())

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))

    bins = np.arange(0, 101, 5)
    axes[0].hist(pat_age, bins=bins, color="#999999", edgecolor="white", linewidth=0.6)
    axes[0].axvline(50, color="#cb181d", linestyle="--", linewidth=1.2)
    axes[0].axvline(65, color="#cb181d", linestyle="--", linewidth=1.2)
    axes[0].text(50, axes[0].get_ylim()[1] * 0.95, " 50", color="#cb181d", fontsize=8, va="top")
    axes[0].text(65, axes[0].get_ylim()[1] * 0.95, " 65", color="#cb181d", fontsize=8, va="top")
    axes[0].set_xlabel("Age at examination (years)")
    axes[0].set_ylabel("Patients")
    axes[0].set_title("Patients per 5-year bin", fontsize=9.5, fontweight="bold")

    groups = ["<50", "50-64", ">=65"]

    def in_group(ages: pd.Series, g: str) -> pd.Series:
        if g == "<50":
            return ages < 50
        if g == "50-64":
            return (ages >= 50) & (ages < 65)
        return ages >= 65

    mal = [int(les.loc[in_group(les["age"], g), "label"].sum()) for g in groups]
    tot = [int(in_group(les["age"], g).sum()) for g in groups]
    ben = [t - m for t, m in zip(tot, mal)]
    x = np.arange(len(groups))
    axes[1].bar(x, ben, color="#4292c6", label="Benign (NEV, SEK)", edgecolor="white")
    axes[1].bar(x, mal, bottom=ben, color="#cb181d", label="Malignant (BCC, SCC, MEL)",
                edgecolor="white")
    for i, (b, m) in enumerate(zip(ben, mal)):
        axes[1].text(i, b / 2, f"{b}", ha="center", va="center", fontsize=8, color="white")
        axes[1].text(i, b + m / 2, f"{m}", ha="center", va="center", fontsize=8, color="white")
        axes[1].text(i, b + m + 8, f"{100 * m / (b + m):.0f}% mal", ha="center", fontsize=7.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["<50", "50-64", ">=65"])
    axes[1].set_xlabel("Age group (years)")
    axes[1].set_ylabel("Lesions")
    axes[1].set_title("Lesions per locked age group", fontsize=9.5, fontweight="bold")
    axes[1].legend(frameon=False, fontsize=7.5, loc="upper left")

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25, linewidth=0.6)
        ax.set_axisbelow(True)

    fig.suptitle("PAD-UFES-20 age distribution after locking the criteria",
                 fontsize=10, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "FigPAD2_Age_Distribution.png")
    fig.savefig(OUT_DIR / "FigPAD2_Age_Distribution.pdf")
    plt.close(fig)


def main() -> int:
    fig_flow()
    fig_age()
    print("wrote FigPAD1_Inclusion_Flow.png/.pdf")
    print("wrote FigPAD2_Age_Distribution.png/.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
