"""Prepare the numeric LaTeX reference and the matching values used in PowerPoint."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "outputs/ieee/results.json"
OUT = ROOT / "deliverables/ieee/presentation"
TMP = ROOT / "cache/second_review/talk"
MODELS = ("M1", "M2", "M3a", "M3b", "M4a", "M4b")
DS = ("ddi", "pad")


def ci(r, factor=1, digits=3):
    values = [factor * v for v in [r["point"], *r.get("ci95", r.get("projected95", []))]]
    z, l, h = (f"{i:+.{digits}f}" for i in values)
    return f"{z}\\;[{l},{h}]"


def matrix(head, rows, align, size="small"):
    def line(v):
        return " & ".join(v) + r" \\"
    return "\\par\n" + "\n".join(["{\\" + size, "\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}" + align + "@{}}",
                      "\\toprule", line(head), "\\midrule", *map(line, rows),
                      "\\bottomrule", "\\end{tabular*}\\par}"])


def math(z):
    return f"${z}$"


def make():
    raw = SRC.read_bytes()
    d = json.loads(raw)
    y = d["pad"]
    p = d["protocol"]
    assert p["seed"] == 42 and p["replicates"] == 50_000
    groups = y["groups"]
    shift = y["comparisons"]["training"]["M4b_A2_GroupDRO"]
    fusion = y["comparisons"]["fusion"]["M2+M4a"]
    v = [r"\documentclass[11pt,a4paper]{article}",
         r"\usepackage{amsmath,booktabs,geometry,graphicx}",
         r"\geometry{margin=20mm}",
         r"\setlength{\parindent}{0pt}\setlength{\parskip}{6pt}",
         r"\newcommand{\Sp}{\mathrm{Sp}}\newcommand{\Se}{\mathrm{Se}}\newcommand{\pp}{\,\mathrm{pp}}",
         r"\begin{document}",
         r"{\Large\bfseries Skin type, age, and errors in skin lesion classification}\par",
         r"BME1323 \hfill Mengyao Dai \hfill 30 December 2026",
         r"\section*{Cohorts and threshold selection}",
         r"DDI supplied 656 images from 570 patients. After exclusion, 651 images remained, including 166 malignant images. "
         r"PAD supplied 1,236 lesions from 966 patients. The age analysis retained 1,224 lesions from 961 patients. "
         r"The 404 eligible benign lesions came from 349 patients.",
         r"\[ \widehat y=\mathbf{1}\{p\geq\tau\},\qquad \Sp=\frac{\mathrm{TN}}{\mathrm{TN}+\mathrm{FP}},"
         r"\qquad \Se=\frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}}.\]",
         r"The primary rule uses the observed benign inner scores to reach specificity closest to 0.80 from above, including equality. "
         r"The design uses $5\times4$ validation and 50,000 paired draws conditional on the fitted predictions.",
         r"\section*{The six image classifiers}",
         r"DDI uses FST V--VI minus I--II sensitivity. PAD uses specificity at $\geq65$ minus specificity below 50. "
         r"Intervals are pointwise. $p_{\rm H}$ adjusts the six models separately per cohort."]
    rows = []
    for ds in DS:
        o = d[ds]
        for m in MODELS:
            a = o["models"][m]
            counts = [math(f"{k['correct']}/{k['n']}") for k in a["groups"].values()]
            z = o["policies"]["spec=0.80"][m]
            rows.append([ds.upper(), m, math(f"{a['auc']['point']:.4f}"), *counts,
                         math(ci(z, 100, 2)), math(f"{z['p_holm']:.4f}")])
    v.append(matrix(["Set", "Model", "AUC", "First", "Middle", "Last", "Gap [95\\% CI] (pp)", "$p_{\\rm H}$"],
                    rows, "llrrrrrr", "footnotesize"))
    v.extend([r"\subsection*{Deep features versus global color}",
        r"Five paired changes from M1 form a family for each measure. $\Delta\Delta=G_c-G_r$ is signed."])
    rows = []
    for ds in DS:
        for m in ("M4a", "M4b"):
            a = d[ds]["comparisons"]["baseline"][m]
            rows.append([ds.upper(), m, math(ci(a["auc_change"], 1, 4)), math(ci(a["signed_change"], 100, 2)),
                         math(f"{a['signed_change']['p_holm']:.4f}")])
    v.append(matrix(["Set", "Model", r"$\Delta$AUC [95\% CI]", r"$\Delta\Delta$ [95\% CI] (pp)", r"Gap $p_{\rm H}$"],
                    rows, "llrrr", "footnotesize"))
    v.extend([r"\newpage\section*{From counts to the PAD age difference}",
              r"\[\Sp_{\geq65}-\Sp_{<50}=\frac{83}{115}-\frac{157}{180}=-0.1504831\approx-15.05\pp.\]",
              r"The false-positive rates were $23/180=12.8\%$, $25/109=22.9\%$, and $32/115=27.8\%$. "
              r"Relative to M1, ResNet-50 corrected 16 errors and introduced 16 in the oldest group. "
              r"In the youngest group it corrected 20 and introduced 12.",
              r"\subsection*{Diagnosis and age}",
              r"Benign diagnoses comprised 211 nevi and 193 seborrheic keratoses. By age, the respective counts were "
              r"$(162,43,6)$ and $(18,66,109)$. Only six older patients contributed nevi.",
              r"\[\Sp_g^*=\tfrac{211}{404}\Sp_{g,\mathrm{nevus}}+\tfrac{193}{404}\Sp_{g,\mathrm{keratosis}}.\]"])
    rows = []
    for m in ("M4a", "M4b"):
        z = y["spectrum"]
        rows.append([m, math(ci(y["models"][m]["gap"], 100, 2)), math(ci(z["standardized"]["gaps"][m], 100, 2)),
                     math(ci(z["sek"]["gaps"][m], 100, 2))])
    v.append(matrix(["Model", "Observed (pp)", "Common mix (pp)", "Keratoses (pp)"], rows, "lrrr", "footnotesize"))
    v.append(r"There were 49,899 valid standardized draws. One changed older nevus would shift the standardized rate by "
             r"$100(211/404)/6=8.70\pp$. Malignancy proportions at the two endpoints were $104/284=36.6\%$ "
             r"and $403/518=77.8\%$. Age alone yielded AUC 0.706.")
    rows = []
    for m in ("M4a", "M4b"):
        for name in (m, m + "_D2_ImagePlusAge"):
            z = y["models"][name]
            comp = y["comparisons"]["demographic"].get(name)
            rows.append([m + (" + age" if comp else ""), math(f"{z['auc']['point']:.4f}"),
                         math(f"{100*z['gap']['point']:+.2f}"), math(ci(comp["signed_change"], 100, 2)) if comp else "--",
                         math(f"{comp['signed_change']['p_holm']:.5f}") if comp else "--"])
    v.append(matrix(["Input", "AUC", "Gap (pp)", r"$\Delta\Delta$ (pp)", r"$p_{\rm H}$"], rows, "lrrrr"))
    v.append(r"\subsection*{Six threshold rules in PAD}")
    rows = []
    names = {
        "spec=0.80": "Specificity floor 0.80", "sens=0.80": "Sensitivity floor 0.80",
        "acc=0.75": "Accuracy nearest 0.75", "tau=0.50": "Fixed cutoff 0.50",
        "youden_max": "Maximum Youden index", "youden_aligned_J0.50": "Index nearest 0.50",
    }
    for key, label in names.items():
        rule = y["policies"][key]
        rows.append([label, *(math(f"{val:.4f}") for m in ("M4a", "M4b")
                             for val in (100*rule[m]["point"], rule[m]["p_holm"]))])
    v.append(matrix(["Rule", "M4a (pp)", r"$p_{\rm H}$", "M4b (pp)", r"$p_{\rm H}$"], rows, "lrrrr"))
    v.append(r"\[J=\Se+\Sp-1=2\,\mathrm{Balanced\ accuracy}-1.\]")
    v.append(r"The final rule also requires inner specificity of at least 0.50.")
    v.extend([r"\newpage\section*{Paired PAD interventions}",
              r"Each comparison uses the corresponding image-only model. The middle group can have the lowest rate."])
    rows = []
    for key, label in [("M4a", "ResNet-50"), ("M2+M4a", "ResNet-50 + color"),
                       ("M4b", "ViT-B/16"), ("M4b_A2_GroupDRO", "ViT + Group DRO")]:
        a = y["models"][key]
        rows.append([label, math(f"{a['auc']['point']:.4f}"), *[math(f"{a['groups'][g]['correct']}/{n}")
                     for g, n in zip(groups, y["eligible"])],
                     *[math(f"{100*a[k]['point']:.2f}") for k in ("gap", "minimum", "range")]])
    v.append(matrix(["Input", "AUC", r"$<50$", "50--64", r"$\geq65$", "Gap", "Min.", "Range"],
                    rows, "lrrrrrrr", "footnotesize"))
    v.append(r"\[L_{95\%}(\Delta\mathrm{AUC})>-\delta,\qquad \delta\in\{0.01,0.02,0.03\}.\]")
    rows = []
    for name, c in [("Fusion", fusion), ("Group DRO", shift)]:
        for key in ("auc_change", "within_auc_change"):
            z = c[key]
            rows.append([name, "Pooled" if key == "auc_change" else "Within fold", math(ci(z, 1, 4)),
                         *["Yes" if status else "No" for status in z["ni"].values()]])
    v.append(matrix(["Intervention", "Pairs", r"$\Delta$AUC [95\% CI]", "0.01", "0.02", "0.03"],
                    rows, "llrrrr", "footnotesize"))
    v.append(r"\subsection*{Which differences got smaller?}")
    rows = []
    for key, label in (("signed_change", "Signed change"), ("absolute_reduction", "Absolute gap reduction"),
                       ("range_reduction", "Range reduction"), ("worst_gain", "Lowest-rate gain")):
        rows.append([label, math(ci(fusion[key], 100, 2)), math(ci(shift[key], 100, 2))])
    v.append(matrix(["Measure (pp)", "Fusion", "Group DRO"], rows, "lrr"))
    v.append(r"The signed changes gave $p_{\rm H}=0.26392$ and $0.00144$. The other rows use projected intervals. "
             r"Group DRO changed false-positive counts by $+5,-3,-11$ in increasing age order.")
    v.append(r"\subsection*{Matched controls and repeated fitting}")
    rows = []
    for lab, f, m in (("Fusion vs. scaled", "fusion_scaled", "M2+M4a"),
                      ("DRO vs. equal images", "dro_vs_pooled", "M4b_A2_GroupDRO"),
                      ("DRO vs. equal cells", "dro_vs_fixed", "M4b_A2_GroupDRO")):
        c = y["comparisons"][f][m]
        rows.append([lab, math(ci(c["auc_change"], 1, 4)), math(ci(c["signed_change"], 100, 2)),
                     math(f"{c['signed_change']['p_holm']:.4f}")])
    v.append(matrix(["Comparison", r"$\Delta$AUC", r"$\Delta\Delta$ (pp)", r"Gap $p_{\rm H}$"], rows, "lrrr", "footnotesize"))
    v.append(r"Under ten allocations, Group DRO reduced the range by 3.61 to 10.42 points, increased the minimum nine times, "
             r"and reduced pooled AUC ten times. Fusion increased AUC ten times and narrowed the age gap nine times.")
    v.extend([r"\newpage\section*{Calibration and precision}",
              r"A positive fold-specific temperature transforms both the logit and the cutoff. A monotone transformation "
              r"preserves ordering within a fold. With different temperatures across folds, pooled AUC can change.",
              r"\[ p_T=\frac{1}{1+\exp(-\mathrm{logit}(p)/T)},\quad"
              r" \mathrm{Brier}=\frac{1}{n}\sum_{i=1}^n (p_i-y_i)^2.\]"])
    rows = []
    for ds in DS:
        a = d[ds]
        ref = a["comparisons"]["temperature"]["Temperature"]["reference"]
        for k, m in (("raw", ref), ("temperature", "Temperature")):
            z = a["calibration"][k]
            rows.append([ds.upper(), "Raw" if k == "raw" else "Scaled", math(f"{a['models'][m]['auc']['point']:.4f}"),
                         *[math(f"{z[t]:.4f}") for t in ("brier", "ece5", "ece10", "ece15")]])
    v.append(matrix(["Set", "Scores", "AUC", "Brier", "ECE 5", "ECE 10", "ECE 15"], rows, "llrrrrr"))
    v.extend([r"Scaling changed 0 of 651 DDI and 0 of 1,236 PAD decisions.",
              r"\subsection*{Limits of the skin-type comparison}",
              r"With 45 and 48 malignant images, an independent-binomial approximation at $\alpha=0.05$ gives "
              r"30.2\% power to detect a 15-point decrease from 60\% sensitivity. The corresponding minimum "
              r"detectable deficit at 80\% power is 28.6 points.",
              r"DDI includes 26 cases of mycosis fungoides in FST V--VI. The extreme groups share eight malignant diagnoses. "
              r"Restricting to shared diagnoses leaves 33 and 43 malignant images. Removing mycosis fungoides "
              r"from that subset leaves 30 and 17.",
              r"\subsection*{Paired changes in the oldest PAD group}",
              r"For each candidate, compare its decision with the global color classifier on each of the 115 benign lesions. "
              r"An error is a false-positive decision."])
    rows = []
    for m in ("M4a", "M4b"):
        a = y["counts"][groups[-1]]["models"][m]
        rows.append([m, *[math(a[k]) for k in ("correct_both", "wrong_both", "gained_vs_M1", "lost_vs_M1", "correct")]])
    v.append(matrix(["Model", "Both correct", "Both wrong", "Corrected", "Introduced", "Correct now"], rows, "lrrrrr"))
    v.append(r"\[83/115=(67+16)/115=(68+15)/115.\]")
    v.append(r"The ResNet-50 contrast with global color in the youngest group is $157/180-149/180=+4.44\pp$. "
             r"With no net increase in the oldest group, $\Delta\Delta=-4.44\pp$.")
    v.append(r"\end{document}")
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    source = OUT / "BME1323_Slide_Math.tex"
    source.write_text("\n".join(v)+"\n", encoding="utf-8")
    cfg = dict(summary=hashlib.sha256(raw).hexdigest(), tex=hashlib.sha256(source.read_bytes()).hexdigest())
    (TMP / "math_source.json").write_text(json.dumps(cfg, indent=2)+"\n", encoding="utf-8")
    print("Numeric sources", cfg)


if __name__ == "__main__":
    make()
