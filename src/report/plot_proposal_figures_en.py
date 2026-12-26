"""plot_proposal_figures_en.py

Generate 3 crisp, 300-DPI English figures for the BME1323 Written Project
Proposal Report (deliverables/proposal/figures/). Reads only frozen/final
results (never retrains models).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "deliverables" / "proposal" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.titlesize"] = 11.2
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.labelsize"] = 10.0
plt.rcParams["xtick.labelsize"] = 8.8
plt.rcParams["ytick.labelsize"] = 8.8
plt.rcParams["legend.fontsize"] = 8.0

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
DARK = "#1F2937"
GRAY = "#5C6670"


def resolve_ddi_path(subpath: str) -> Path:
    """Resolve DDI output path both before and after outputs/ddi/ consolidation."""
    new_p = ROOT / "outputs" / "ddi" / subpath
    old_p = ROOT / "outputs" / subpath
    return new_p if new_p.exists() else old_p


def clean_ax(ax, grid_axis: str = "y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRAY)
    ax.spines["bottom"].set_color(GRAY)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.28, color="#94A3B8")
        ax.set_axisbelow(True)


def save_fig(fig, name: str):
    out = OUT_DIR / name
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.20, facecolor="white")
    plt.close(fig)
    print(f"Saved {out.relative_to(ROOT)} ({out.stat().st_size / 1024:.1f} KB)")


def fig1_ddi_pilot():
    oof = pd.read_csv(resolve_ddi_path("predictions/oof_probabilities.csv"))
    t2 = pd.read_csv(resolve_ddi_path("tables/Table2_SkinTone_Group_Tests.csv"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"wspace": 0.30})

    model_styles = [
        ("M1", "M1 Color Baseline (LR)", GRAY, "--"),
        ("M2", "M2 Color+Contrast (LR)", SKY, "-."),
        ("M3a", "M3a Random Forest", ORANGE, ":"),
        ("M3b", "M3b RBF-SVM", PURPLE, "-."),
        ("M4a", "M4a ResNet50 Probe", BLUE, "-"),
        ("M4b", "M4b ViT-B/16 Probe", GREEN, "-"),
    ]
    for m, label, col, ls in model_styles:
        sub = oof[oof["model"] == m]
        y = sub["malignant"].to_numpy()
        p = sub["prob"].to_numpy()
        fpr, tpr, _ = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        ax1.plot(fpr, tpr, color=col, linestyle=ls, lw=2.0 if m in ("M4a", "M4b") else 1.5,
                 label=f"{label} (AUC {auc:.3f})")
    ax1.plot([0, 1], [0, 1], color="#9CA3AF", linestyle=":", lw=1.0)
    ax1.axvline(0.20, color=RED, linestyle="--", lw=1.1, alpha=0.75)
    ax1.text(0.215, 0.36, "Target Spec = 80%\n(FPR = 0.20)", color=RED, fontsize=8.0)
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.02)
    ax1.set_xlabel("False Positive Rate (1 - Specificity)")
    ax1.set_ylabel("True Positive Rate (Sensitivity)")
    ax1.set_title("A. DDI Overall ROC Curves (n = 651, 166 Malignant)")
    clean_ax(ax1, "both")
    ax1.legend(loc="lower right", frameon=True, fontsize=7.6)

    # Right: Forest plot of Delta Sens (V-VI - I-II)
    order = ["M1", "M2", "M3a", "M3b", "M4a", "M4b"]
    labels_y = [
        "M1 Color LR",
        "M2 Color+Contrast LR",
        "M3a Random Forest",
        "M3b RBF-SVM",
        "M4a ResNet50 Probe",
        "M4b ViT-B/16 Probe",
    ]
    y_pos = np.arange(len(order))[::-1]
    t2_idx = t2.set_index("Model")
    ax2.axvline(0.0, color=DARK, linestyle="--", lw=1.1)

    for idx, m in enumerate(order):
        row = t2_idx.loc[m]
        pt = float(row["Delta Sens (V-VI - I-II)"])
        ci_s = str(row["Delta Sens 95% CI"]).replace("to", " ")
        lo, hi = [float(x) for x in ci_s.split()]
        p_raw = float(row["Delta Sens bootstrap p (raw)"])
        p_holm = float(row["Delta Sens p (Holm)"])
        if p_holm < 0.05:
            col, sig_tag = RED, "Holm p<0.05"
        elif p_raw < 0.05:
            col, sig_tag = ORANGE, "Raw p<0.05 only"
        else:
            col, sig_tag = BLUE, "NS (low power)"
        yp = y_pos[idx]
        ax2.errorbar(pt, yp, xerr=[[pt - lo], [hi - pt]], fmt="o", color=col,
                     ecolor=col, elinewidth=2.0, capsize=4, markersize=6.5, zorder=3)
        ax2.text(0.285, yp, f"{pt:+.3f} (p={p_raw:.3f}, Holm={p_holm:.3f})",
                 va="center", ha="left", fontsize=7.8, color=col if p_raw < 0.05 else DARK)

    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color=RED, marker="o", lw=2, label="Significant after Holm (M1, M3a)"),
        Line2D([0], [0], color=ORANGE, marker="o", lw=2, label="Raw p < 0.05 only (M2)"),
        Line2D([0], [0], color=BLUE, marker="o", lw=2, label="Non-significant (n_dark_mal = 48)"),
    ]
    ax2.legend(handles=handles, loc="lower left", fontsize=7.5, frameon=True)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels_y)
    ax2.set_xlim(-0.52, 0.72)
    ax2.set_ylim(-1.65, 5.6)
    ax2.set_xlabel("Sensitivity Gap Delta_Sens (FST V-VI minus I-II)")
    ax2.set_title("B. Dark-vs-Light Sensitivity Gap at 80% Specificity")
    clean_ax(ax2, "x")

    save_fig(fig, "prop_fig1_ddi_pilot_en.png")


def fig2_spectrum_and_shortcut():
    sp = json.loads((ROOT / "outputs/fairness/tables/fair_spectrum_results.json").read_text(encoding="utf-8"))["spectrum"]
    ff = json.loads((ROOT / "outputs/fairness/tables/fair_fusion_results.json").read_text(encoding="utf-8"))
    pad_sp = sp["pad_spectrum"]["models"]
    pad_d = ff["pad_demo"]["models"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"wspace": 0.30})

    # Left: PAD raw vs NEV/SEK standardized Delta Spec
    p_models = ["M1", "M2", "M4a", "M4b"]
    p_lbls = ["M1\nColor LR", "M2\nColor+Contrast", "M4a\nResNet50", "M4b\nViT-B/16"]
    x1 = np.arange(len(p_models))
    w = 0.34
    raw_g = [pad_sp[m]["raw_dspec"] for m in p_models]
    std_g = [pad_sp[m]["std_dspec"] for m in p_models]
    ax1.axhline(0.0, color=DARK, linestyle="--", lw=1.1)
    b1 = ax1.bar(x1 - w / 2, raw_g, w, label="Raw Age Spec Gap", color=BLUE, alpha=0.88)
    b2 = ax1.bar(x1 + w / 2, std_g, w, label="NEV/SEK Standardized Gap", color=RED, alpha=0.88)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2,
                     v - 0.010 if v < 0 else v + 0.006,
                     f"{v:+.3f}", ha="center", va="top" if v < 0 else "bottom",
                     fontsize=7.8, color=DARK)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(p_lbls)
    ax1.set_ylim(-0.245, 0.055)
    ax1.set_ylabel("Specificity Gap Delta_Spec (>=65 minus <50 yrs)")
    ax1.set_title("A. PAD Benign Spectrum (NEV/SEK) Standardization", fontsize=10.5)
    clean_ax(ax1, "y")
    ax1.legend(loc="lower left", frameon=True, fontsize=7.8)

    # Right: PAD Demographic Shortcut Audit (Delta Spec across arms)
    arms = [
        ("Age Only\n(D1)", "D1_AgeOnly", GRAY),
        ("ResNet50\nImage (D0)", "M4a_D0_ImageOnly", BLUE),
        ("ResNet50\n+Age (D2)", "M4a_D2_ImagePlusAge", RED),
        ("ResNet50\n+Inter (D4)", "M4a_D4_PCAInteraction", RED),
        ("ViT-B/16\nImage (D0)", "M4b_D0_ImageOnly", GREEN),
        ("ViT-B/16\n+Age (D2)", "M4b_D2_ImagePlusAge", ORANGE),
        ("ViT-B/16\n+Inter (D4)", "M4b_D4_PCAInteraction", ORANGE),
    ]
    x2 = np.arange(len(arms))
    vals = [pad_d[k]["ext_gap"]["point"] for _, k, _ in arms]
    cols = [c for _, _, c in arms]
    ax2.axhline(0.0, color=DARK, linestyle="--", lw=1.1)
    bars = ax2.bar(x2, vals, width=0.56, color=cols, alpha=0.88)
    for bar, (_, k, _) in zip(bars, arms):
        v = bar.get_height()
        auc_v = pad_d[k]["overall"]["auc"]["point"]
        ax2.text(bar.get_x() + bar.get_width() / 2, v - 0.014,
                 f"{v:+.3f}\n(AUC {auc_v:.2f})",
                 ha="center", va="top", fontsize=7.1, color=DARK)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([a for a, _, _ in arms], fontsize=7.4)
    ax2.set_ylim(-0.57, 0.06)
    ax2.set_ylabel("Specificity Gap Delta_Spec (>=65 minus <50 yrs)")
    ax2.set_title("B. Explicit Age Fusion Exploits Prevalence Shortcut", fontsize=10.5)
    clean_ax(ax2, "y")
    ax2.text(3.3, 0.015, "Adding age worsens Delta_Spec (p <= 0.003)",
             ha="center", va="bottom", fontsize=7.8, color=RED, fontweight="bold")

    save_fig(fig, "prop_fig2_spectrum_confounding_en.png")


def fig3_mitigation_tradeoff():
    ft = json.loads((ROOT / "outputs/fairness/tables/fair_training_results.json").read_text(encoding="utf-8"))
    ff = json.loads((ROOT / "outputs/fairness/tables/fair_fusion_results.json").read_text(encoding="utf-8"))
    pad_t = ft["pad"]["models"]
    pad_f = ff["pad_fusion"]["models"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"wspace": 0.30})

    # Left: PAD Fairness-aware training (M4a & M4b)
    methods = [
        ("A0_ERM", "A0 ERM (Baseline)", GRAY),
        ("A1_Reweight", "A1 Joint Reweight", SKY),
        ("A2_GroupDRO", "A2 Group DRO", ORANGE),
        ("A3_GapPenalty", "A3 Gap Penalty", GREEN),
    ]
    offs = {
        "M4a_A0_ERM": (7, 4), "M4a_A1_Reweight": (-56, 4), "M4a_A2_GroupDRO": (7, -6), "M4a_A3_GapPenalty": (7, 3),
        "M4b_A0_ERM": (7, 2), "M4b_A1_Reweight": (7, -4), "M4b_A2_GroupDRO": (8, 1), "M4b_A3_GapPenalty": (8, 0),
    }
    for feat, marker in [("M4a", "o"), ("M4b", "^")]:
        xs, ys = [], []
        for meth, lbl, col in methods:
            k = f"{feat}_{meth}"
            auc = pad_t[k]["overall"]["auc"]["point"]
            wst = pad_t[k]["worst"]["point"]
            xs.append(auc)
            ys.append(wst)
            ax1.scatter(auc, wst, s=95, color=col, marker=marker, edgecolor=DARK, lw=0.9,
                        label=lbl if feat == "M4a" else None, zorder=3)
            ax1.annotate(f"{feat}-{meth.split('_')[0]}", (auc, wst),
                         textcoords="offset points", xytext=offs[k], fontsize=7.6, color=DARK)
        ax1.plot(xs, ys, linestyle=":", color="#94A3B8", lw=1.0, zorder=1)
    ax1.annotate("Delta_Spec: -0.120 -> +0.006\n(DD p=0.001; Worst Holm p=0.156)",
                 xy=(pad_t["M4b_A2_GroupDRO"]["overall"]["auc"]["point"],
                     pad_t["M4b_A2_GroupDRO"]["worst"]["point"]),
                 xytext=(0.910, 0.793), fontsize=7.4, color=RED, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.0))
    ax1.set_xlim(0.905, 0.966)
    ax1.set_ylim(0.675, 0.818)
    ax1.set_xlabel("Overall ROC-AUC (Non-inferiority margin -0.020)")
    ax1.set_ylabel("Worst-Age-Group Specificity")
    ax1.set_title("A. PAD Fairness Training Trade-off (Circle=M4a, Tri=M4b)")
    clean_ax(ax1, "both")
    ax1.legend(loc="lower right", fontsize=7.5, frameon=True)

    # Right: PAD Traditional (M2) + Deep (M4a/M4b) Fusion
    cats = ["PAD M4a\n(ResNet50)", "PAD M4b\n(ViT-B/16)", "DDI M4a\n(ResNet50)", "DDI M4b\n(ViT-B/16)"]
    ddi_f = ff["ddi_fusion"]["models"]
    pure_auc = [pad_f["M4a"]["overall"]["auc"]["point"], pad_f["M4b"]["overall"]["auc"]["point"],
                ddi_f["M4a"]["overall"]["auc"]["point"], ddi_f["M4b"]["overall"]["auc"]["point"]]
    fus_auc = [pad_f["M2+M4a"]["overall"]["auc"]["point"], pad_f["M2+M4b"]["overall"]["auc"]["point"],
               ddi_f["M2+M4a"]["overall"]["auc"]["point"], ddi_f["M2+M4b"]["overall"]["auc"]["point"]]
    x2 = np.arange(len(cats))
    w = 0.34
    b1 = ax2.bar(x2 - w / 2, pure_auc, w, label="Pure Deep Features", color=BLUE, alpha=0.88)
    b2 = ax2.bar(x2 + w / 2, fus_auc, w, label="M2 (Color+Contrast) + Deep Fusion", color=GREEN, alpha=0.88)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.3f}",
                     ha="center", va="bottom", fontsize=7.8, color=DARK)
    ax2.annotate("AUC +0.023 (Holm p=0.002)\nDelta_Spec: -0.155 -> -0.058 (p=0.012)",
                 xy=(0 + w / 2, fus_auc[0]), xytext=(1.25, 0.992),
                 ha="center", fontsize=7.4, color=GREEN, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.1))
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats)
    ax2.set_ylim(0.55, 1.07)
    ax2.set_ylabel("Overall ROC-AUC")
    ax2.set_title("B. Traditional Color-Contrast + Deep Feature Fusion")
    clean_ax(ax2, "y")
    ax2.legend(loc="lower right", fontsize=7.6, frameon=True)

    save_fig(fig, "prop_fig3_mitigation_tradeoff_en.png")


def main() -> int:
    fig1_ddi_pilot()
    fig2_spectrum_and_shortcut()
    fig3_mitigation_tradeoff()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
