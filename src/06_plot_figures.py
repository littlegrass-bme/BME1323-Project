"""06_plot_figures.py

Publication-grade English figures plus Markdown mirrors of every table.

All metric values, confidence intervals and p-values are READ FROM the single
statistics file produced by 04_stats_analysis.py. Nothing is recomputed here,
so the figures and the tables can never disagree.

Figures (300 DPI PNG + vector PDF, Okabe-Ito colour-blind-safe palette)
-----------------------------------------------------------------------
Fig1  Fairness metrics by skin tone   (grouped bars + 95% CI from the stats file)
Fig2  ROC curves and calibration      (2 panels)
Fig3  Fairness gap forest plot        (Delta Sens and Delta F1, 95% CI, 3 decimals)
Fig4  Runtime and accuracy trade-off  (2 panels, distinct markers for AUC / F1)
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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.metrics import roc_curve

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "outputs" / "ddi" / "predictions"
TABLES = ROOT / "outputs" / "ddi" / "tables"
FIGDIR = ROOT / "outputs" / "ddi" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

MODELS = ["M1", "M2", "M3a", "M3b", "M4a", "M4b"]
GROUPS = [("FST I-II", 12), ("FST III-IV", 34), ("FST V-VI", 56)]
GROUP_NAMES = [g for g, _ in GROUPS]

# Okabe-Ito palette (colour-blind safe)
OI = {
    "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
    "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00",
    "purple": "#CC79A7", "grey": "#999999", "black": "#000000",
}
MODEL_COLOR = {
    "M1": OI["grey"], "M2": OI["sky"], "M3a": OI["green"],
    "M3b": OI["orange"], "M4a": OI["vermillion"], "M4b": OI["blue"],
}
GROUP_COLOR = {"FST I-II": OI["sky"], "FST III-IV": OI["green"],
               "FST V-VI": OI["vermillion"]}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "figure.dpi": 120,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save(fig, stem: str) -> None:
    fig.savefig(FIGDIR / f"{stem}.png", dpi=300)
    fig.savefig(FIGDIR / f"{stem}.pdf")
    plt.close(fig)
    print(f"  wrote {stem}.png / .pdf")


def load():
    """OOF probabilities (for ROC / calibration shapes) plus the statistics file."""
    oof = pd.read_csv(PRED / "oof_probabilities.csv")
    meta = oof[oof["model"] == "M1"].sort_values("row_index").reset_index(drop=True)
    y = meta["malignant"].to_numpy().astype(int)
    tone = meta["skin_tone"].to_numpy().astype(int)
    pred = {}
    for m in MODELS:
        s = oof[oof["model"] == m].sort_values("row_index")
        pred[m] = {"prob": s["prob"].to_numpy(),
                   "pred": s["pred_tau80"].to_numpy().astype(int),
                   "tau": s["tau_fold"].to_numpy()}
    with open(TABLES / "stats_results.json", encoding="utf-8") as f:
        stats_res = json.load(f)
    return meta, y, tone, pred, stats_res


def metric(stats_res, model: str, scope: str, name: str):
    """(point, lo, hi) for one metric, straight from the unified stats file."""
    node = stats_res["metrics"][model][scope][name]
    ci = node["ci95"]
    return float(node["point"]), float(ci[0]), float(ci[1])


# ---------------------------------------------------------------- Fig 1
def fig1(meta, y, tone, pred, stats_res):
    """Grouped bars: Sens / Spec / F1 by skin tone, CIs from the stats file."""
    metrics = [("Sensitivity", "sens"), ("Specificity", "spec"), ("F1-score", "f1")]
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.1), sharey=True)
    width = 0.26
    x = np.arange(len(MODELS))

    for ax, (metric_name, mkey) in zip(axes, metrics):
        for gi, gname in enumerate(GROUP_NAMES):
            obs, lo_err, hi_err = [], [], []
            for m in MODELS:
                p, lo, hi = metric(stats_res, m, gname, mkey)
                obs.append(p)
                lo_err.append(p - lo)
                hi_err.append(hi - p)
            off = (gi - 1) * width
            ax.bar(x + off, obs, width, label=gname, color=GROUP_COLOR[gname],
                   edgecolor="white", linewidth=0.4, zorder=3)
            ax.errorbar(x + off, obs, yerr=np.vstack([lo_err, hi_err]), fmt="none",
                        ecolor=OI["black"], elinewidth=0.7, capsize=1.8,
                        capthick=0.7, zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels(MODELS)
        ax.set_title(metric_name)
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        if mkey == "sens":
            ax.set_ylabel("Metric value (95% CI)")
            ax.set_ylim(0, 1.0)

    handles = [Line2D([0], [0], color=GROUP_COLOR[g], lw=6, label=g) for g in GROUP_NAMES]
    fig.suptitle("Operating-point fairness across Fitzpatrick skin-tone groups "
                 "(threshold: 80% overall specificity, fold-specific $\\tau_k$)",
                 fontsize=8.5)
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=(0, 0.075, 1, 0.93))
    save(fig, "Fig1_Fairness_Metrics_by_SkinTone")


# ---------------------------------------------------------------- Fig 2
def fig2(meta, y, tone, pred, stats_res):
    """Left: ROC curves, AUC and CI read from stats file. Right: calibration."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0),
                                   gridspec_kw={"width_ratios": [1.0, 1.25]})

    # ROC curve shape is drawn from the OOF probabilities; the AUC and its
    # interval are taken from the statistics file so they match Table 1 exactly.
    for m in MODELS:
        p = pred[m]["prob"]
        fpr, tpr, _ = roc_curve(y, p)
        auc, lo, hi = metric(stats_res, m, "Overall", "auc")
        ax1.plot(fpr, tpr, color=MODEL_COLOR[m], lw=1.3,
                 label=f"{m}  AUC {auc:.3f} ({lo:.3f}-{hi:.3f})")
    ax1.plot([0, 1], [0, 1], ls=":", color=OI["grey"], lw=0.8)
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1)
    ax1.set_xlabel("False positive rate (1 - specificity)")
    ax1.set_ylabel("True positive rate (sensitivity)")
    ax1.set_title("(a) ROC curves, all 656 images (out-of-fold)")
    ax1.legend(loc="lower right", frameon=False, handlelength=1.4, borderaxespad=0.2)
    ax1.set_aspect("equal")
    ax1.grid(color="#EEEEEE", lw=0.5)

    # ---- calibration: 5 equal-frequency bins; Brier from the stats file ----
    def calib(ax, p, yy, scope_name, color, label, ls="-", marker="o", model="M4a"):
        order = np.argsort(p)
        ps, ys = p[order], yy[order]
        bins = np.array_split(np.arange(len(ps)), 5)
        xs = [ps[b].mean() for b in bins]
        obs = [ys[b].mean() for b in bins]
        _, _, _ = (0, 0, 0)
        brier = float(stats_res["metrics"][model][scope_name]["brier"]["point"])
        ax.plot(xs, obs, ls=ls, marker=marker, ms=3.2, lw=1.0, color=color,
                label=f"{label} (Brier {brier:.3f})", clip_on=False)

    calib(ax2, pred["M4a"]["prob"], y, "Overall", OI["vermillion"], "M4a overall",
          ls="-", marker="o", model="M4a")
    calib(ax2, pred["M1"]["prob"], y, "Overall", OI["grey"], "M1 overall",
          ls="-", marker="s", model="M1")
    for gname, gval in GROUPS:
        mask = tone == gval
        calib(ax2, pred["M4a"]["prob"][mask], y[mask], gname, GROUP_COLOR[gname],
              f"M4a {gname}", ls="--", marker="^", model="M4a")
    ax2.plot([0, 1], [0, 1], ls=":", color=OI["black"], lw=0.8, label="Perfect calibration")
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 1)
    ax2.set_xlabel("Mean predicted probability (5 equal-frequency bins)")
    ax2.set_ylabel("Observed malignant fraction")
    ax2.set_title("(b) Calibration: overall and by skin tone")
    ax2.legend(loc="upper left", frameon=False, handlelength=1.6, borderaxespad=0.2,
               labelspacing=0.25)
    ax2.grid(color="#EEEEEE", lw=0.5)

    fig.tight_layout()
    save(fig, "Fig2_ROC_and_Calibration_Curves")


# ---------------------------------------------------------------- Fig 3
def fig3(stats_res):
    """Forest plot of Delta Sens and Delta F1 with 95% CI, three decimals."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.2), sharey=True)
    ypos = np.arange(len(MODELS))[::-1]

    for ax, key, ci_key, p_key, title in (
        (ax1, "dsens", "dsens_ci95", "dsens_p_holm",
         r"$\Delta$Sensitivity (FST V-VI $-$ FST I-II)"),
        (ax2, "df1", "df1_ci95", "df1_p_raw",
         r"$\Delta$F1-score (FST V-VI $-$ FST I-II)"),
    ):
        for i, m in enumerate(MODELS):
            g = stats_res["gap"][m]
            est, lo, hi = float(g[key]), float(g[ci_key][0]), float(g[ci_key][1])
            sig = (lo > 0) or (hi < 0)
            ax.plot([lo, hi], [ypos[i], ypos[i]], color=MODEL_COLOR[m], lw=1.6,
                    solid_capstyle="round", zorder=3)
            ax.plot(est, ypos[i], "o", color=MODEL_COLOR[m], ms=5.5, zorder=4,
                    markeredgecolor="white", markeredgewidth=0.6)
            ax.annotate(f"{est:+.3f} [{lo:+.3f}, {hi:+.3f}]",
                        xy=(0.505, ypos[i]), xycoords="data",
                        va="center", ha="left", fontsize=6.4,
                        color=OI["black"] if sig else "#777777")
        ax.axvline(0, ls="--", color=OI["black"], lw=0.9, zorder=1)
        ax.set_xlim(-0.62, 0.62)
        ax.set_yticks(ypos)
        ax.set_yticklabels(MODELS)
        ax.set_xlabel(title)
        ax.grid(axis="x", color="#EEEEEE", lw=0.5)
        ax.set_axisbelow(True)
        ax.set_ylim(-0.7, len(MODELS) - 0.3)

    ax1.set_title("(a) Sensitivity gap, Holm-adjusted $p$")
    ax2.set_title("(b) F1-score gap, raw bootstrap $p$")
    fig.tight_layout()
    save(fig, "Fig3_Fairness_Gap_ForestPlot")


# ---------------------------------------------------------------- Fig 4
def fig4(stats_res):
    """Left: cost vs AUC and F1. Right: latency by skin tone."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.6),
                                   gridspec_kw={"width_ratios": [1.0, 1.05]})

    # ---- panel a: cost-accuracy trade-off ----
    # Two distinct markers so AUC and F1 cannot be confused, and the y range is
    # wide enough to hold every F1 point (the lowest is about 0.35).
    lat, aucs, f1s = [], [], []
    for m in MODELS:
        med = float(np.median([stats_res["runtime"][m]["group_median"][g]
                               for g in GROUP_NAMES]))
        a, _, _ = metric(stats_res, m, "Overall", "auc")
        f, _, _ = metric(stats_res, m, "Overall", "f1")
        lat.append(med); aucs.append(a); f1s.append(f)
        ax1.scatter(med, a, s=74, marker="o", color=MODEL_COLOR[m], zorder=4,
                    edgecolor="white", linewidth=0.8)
        ax1.scatter(med, f, s=64, marker="^", color=MODEL_COLOR[m], zorder=4,
                    edgecolor="white", linewidth=0.8, alpha=0.75)

    # The four classical models sit between 74 and 85 ms, so a one-letter label
    # next to each marker collides with its neighbours. Colour already encodes
    # the model and shape encodes the metric, so model identity is keyed in a
    # compact legend in the upper right, the one region of the axes that holds
    # no marker; the shape key stays in the lower left, where it never overlaps
    # a data point either.
    ax1.set_xscale("log")
    ax1.set_xlabel("Per-image total latency (ms, log scale)")
    ax1.set_ylabel("Out-of-fold metric value")
    ax1.set_title("(a) Cost versus accuracy")
    ax1.set_ylim(0.30, 0.82)
    ax1.set_xlim(12, 165)
    ax1.grid(color="#EEEEEE", lw=0.5, which="both")
    ax1.set_axisbelow(True)
    shape_handles = {
        "ROC-AUC": Line2D([0], [0], marker="o", color="w", markerfacecolor="#444444",
                          markersize=6, label="ROC-AUC"),
        "F1-score": Line2D([0], [0], marker="^", color="w", markerfacecolor="#444444",
                           markersize=6, label="F1-score"),
    }
    model_handles = {m: Patch(facecolor=MODEL_COLOR[m], edgecolor="none", label=m)
                     for m in MODELS}
    # The legend is column-major, so this order gives two tidy columns whose rows
    # pair up: M1/M2, M3a/M3b, M4a/M4b, then the two marker-shape keys.
    order = ["M1", "M3a", "M4a", "ROC-AUC", "M2", "M3b", "M4b", "F1-score"]
    handles = [{**model_handles, **shape_handles}[k] for k in order]
    ax1.legend(handles=handles, loc="upper right", frameon=False, ncol=2,
               handlelength=1.0, handletextpad=0.45, columnspacing=1.0,
               borderaxespad=0.35, labelspacing=0.3, fontsize=6.8)

    # ---- panel b: latency distribution by skin tone ----
    models_show = ["M1", "M4a", "M4b"]
    pos = 0
    ticks, ticklabels = [], []
    for m in models_show:
        for gname in GROUP_NAMES:
            med = stats_res["runtime"][m]["group_median"][gname]
            iqr = stats_res["runtime"][m]["group_iqr"][gname]
            ax2.plot([pos, pos], [iqr[0], iqr[1]], color=GROUP_COLOR[gname], lw=2.4,
                     solid_capstyle="round", zorder=3)
            ax2.plot(pos, med, "o", color=GROUP_COLOR[gname], ms=4.8, zorder=4,
                     markeredgecolor="white", markeredgewidth=0.6)
            pos += 1
        ticks.append(pos - 2)
        p_kw = stats_res["runtime"][m]["overall"]["p"]
        ticklabels.append(f"{m}\n$p$={p_kw:.0e}")
        pos += 0.7
    ax2.set_xticks(ticks)
    ax2.set_xticklabels(ticklabels, fontsize=6.8)
    ax2.set_ylabel("Per-image total latency (ms)")
    ax2.set_title("(b) Latency by skin tone: median and IQR")
    ax2.set_yscale("log")
    ax2.set_ylim(9, 600)
    ax2.set_xlim(-0.8, pos - 0.9)
    ax2.grid(axis="y", color="#EEEEEE", lw=0.5, which="both")
    ax2.set_axisbelow(True)
    handles = [Line2D([0], [0], color=GROUP_COLOR[g], marker="o", lw=2.4, ms=4.8, label=g)
               for g in GROUP_NAMES]
    ax2.legend(handles=handles, loc="upper left", frameon=False, ncol=3,
               handlelength=1.2, columnspacing=0.9, borderaxespad=0.3)

    fig.tight_layout()
    save(fig, "Fig4_Runtime_and_Tradeoff")


# ---------------------------------------------------------------- md tables
def tables_to_markdown():
    print("\n-- markdown table mirrors --")
    names = {
        "Table1_Main_Performance_Fairness": "Table 1. Main performance and fairness results",
        "Table2_SkinTone_Group_Tests": "Table 2. Skin-tone group difference tests",
        "Table3_Model_Paired_Tests": "Table 3. Paired model comparisons (M4a/M4b vs M1)",
        "Table4_Runtime_Complexity_Tests": "Table 4. Runtime and complexity",
        "Table5_Robustness_Thresholds": "Table 5. Threshold robustness",
        "TableS1_Data_Audit": "Table S1. Data audit",
        "TableS2_Fold_Thresholds": "Table S2. Fold-wise threshold stability",
        "TableS3_Image_Content_Audit": "Table S3. Image content audit",
        "TableS4_Disease_Label_Audit": "Table S4. Disease label audit",
        "TableS5_Duplicate_Adjudication": "Table S5. Duplicate adjudication",
        "TableS6_Duplicate_Negative_Control": "Table S6. Duplicate negative control",
        "TableS7_Inclusion_Manifest_Summary": "Table S7. Inclusion manifest summary",
    }
    for stem, title in names.items():
        csv = TABLES / f"{stem}.csv"
        if not csv.exists():
            print(f"  skip {stem} (missing)")
            continue
        df = pd.read_csv(csv)
        md = [f"# {title}", "", df.to_markdown(index=False), ""]
        (TABLES / f"{stem}.md").write_text("\n".join(md), encoding="utf-8")
        print(f"  wrote {stem}.md  ({df.shape[0]}x{df.shape[1]})")


def main() -> int:
    print("=" * 78)
    print("STEP 06  FIGURES")
    print("=" * 78)
    meta, y, tone, pred, stats_res = load()
    print(f"loaded {len(meta)} images, {len(MODELS)} models, "
          f"stats schema {stats_res.get('schema_version')}")
    fig1(meta, y, tone, pred, stats_res)
    fig2(meta, y, tone, pred, stats_res)
    fig3(stats_res)
    fig4(stats_res)
    tables_to_markdown()
    print(f"\nfigures in {FIGDIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
