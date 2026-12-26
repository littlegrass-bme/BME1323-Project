"""Render the 18 English figures. Data preparation and model fitting are separate.

The historical --mode ddi selection produces figures 1-9. To select a range
use --figures 13-15 or --figures 2,8,11. Partial runs update individual files
only. The full run also builds the indexed PDF and source guide.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from PIL import Image
from sklearn.metrics import roc_curve

from figure_style import (
    ROOT, O, D, P, T, R, MODELS, MODEL_COLORS, BLUE, GREEN, RED, GRAY, PURPLE, ORANGE,
    DARK, SKY, SLATE, BORDER, LIGHT_BG, np, pd, plt, js, stats, multi, canvas, txt, heading,
    arrow, band, line, legend, interval, strip_axis, heat, signed,
)
from extension_figures import spectrum, training, demographics, thresholds, margins, errors
from export_figures import export


def roadmap():
    f = canvas(1, "Do stronger image features narrow demographic gaps?",
               "Two cohorts test the same classification task with different groups and different units of analysis.",
               "DDI groups images by recorded Fitzpatrick skin type (FST). PAD-UFES-20 groups patients by age.")
    for x, name in zip([.045, .29, .535, .783], ["Cohort", "Validation", "Error contrast", "Follow-up"]):
        heading(f, x, name)
    tracks = [
        (.598, BLUE, [("DDI", "651 images\nFST I–II, III–IV, V–VI"),
                      ("Image-level splits", "5 outer folds\n4 inner folds"),
                      ("Sensitivity gap", "FST V–VI minus I–II\namong malignant images"),
                      ("Disease overlap", "Shared diagnoses\nand preprocessing")]),
        (.358, GREEN, [("PAD-UFES-20", "1,236 lesions\n1,224 in age analysis"),
                       ("Patient-level splits", "5 outer folds\n4 inner folds"),
                       ("Specificity gap", "Age ≥65 minus <50\namong benign lesions"),
                       ("Case mix", "Age information\nand diagnosis mix")])]
    for y, c, items in tracks:
        for j, ((label, sub), x) in enumerate(zip(items, [.045, .29, .535, .783])):
            line(f, x, y+.095, x+.166, y+.095, c, 1.6)
            txt(f, x, y+.043, label, 12.4, DARK, True)
            txt(f, x, y-.04, sub, 10.8, GRAY)
            if j != 3:
                arrow(f, x+.18, y+.043, x+.223, y+.043, c)
    band(f, .044, .135, .912, .095)
    txt(f, .06, .182, "Across both cohorts", 11.6, DARK, True)
    txt(f, .275, .182, "Compare six models, vary the threshold and test whether mitigation preserves AUC.", 11.1)
    return f


def samples():
    """Use only CC BY 4.0 PAD examples in the shareable figure collection."""
    f = canvas(2, "Benign and malignant lesions in PAD-UFES-20",
               "Each column shows two smartphone photographs from the same age band. The images have different physical scales.",
               "Photographs by Pacheco et al., PAD-UFES-20 v1 (2020). doi.org/10.17632/zr7vgbcyr2.1  ·  CC BY 4.0  ·  Resized without cropping.")
    pad = pd.read_csv(ROOT / "cache/padufes/final_locked_analysis.csv", keep_default_na=False)
    columns = [("Age <50", "<50", 0, "NEV", "Nevus", 6),
               ("Age 50–64", "50-64", 3, "SEK", "Seborrheic keratosis", 1),
               ("Age ≥65", ">=65", 11, "SEK", "Seborrheic keratosis", 2)]
    for row, (title, color) in enumerate([("Benign", BLUE), ("Malignant", RED)]):
        txt(f, .046, .604-.291*row, title, 13.6, color, True)
    line(f, .045, .436, .955, .436)
    for g, (title, band_id, neg, code, label, pos) in enumerate(columns):
        x = .284 + .262*g
        heading(f, x, title, y=.75, ha="center")
        for row, (idx, disease, caption) in enumerate([(neg, code, label), (pos, "BCC", "Basal cell carcinoma")]):
            r = pad.iloc[idx]
            if (r.diagnostic, r.age_group, r.label) != (disease, band_id, row):
                raise ValueError("Recheck the example labels in the locked PAD image table.")
            bottom = .502 - row*.291
            a = f.add_axes([x-.119, bottom, .238, .205])
            with Image.open(ROOT / "cache/padufes/images" / r.img_id) as image:
                image = image.convert("RGB")
                image.thumbnail((916, 445), Image.Resampling.LANCZOS)
                a.imshow(image, interpolation="lanczos")
            a.set_axis_off()
            txt(f, x, bottom-.032, caption, 11.4, DARK, False, "center")
    return f


def distribution():
    f = canvas(3, "Malignancy prevalence differs across groups",
               "Bars show group composition. The denominator is the number of images in DDI and the number of lesions in PAD.",
               "The PAD age analysis excludes 12 lesions from five patients with conflicting age bands. The overall model analysis retains them.")
    datasets = [(D, "DDI", .044, ["FST I–II", "FST III–IV", "FST V–VI"], ["FST I-II", "FST III-IV", "FST V-VI"]),
                (P, "PAD", .526, ["Age <50", "Age 50–64", "Age ≥65"], ["<50", "50-64", ">=65"])]
    for folder, name, x, labels, keys in datasets:
        src = stats(name.lower())["M1"]
        heading(f, x, "DDI  /  651 images" if folder == D else "PAD  /  1,224 lesions in 961 patients")
        for key, label, y in zip(keys, labels, [.607, .431, .255]):
            n = src[key]["n"]
            pos = src[key]["n_malignant" if folder == D else "n_mal"]
            pct = pos/n
            txt(f, x, y+.046, label, 12.5, DARK, True)
            txt(f, x+.426, y+.046, f"{pos} of {n} malignant   ({pct:.1%})", 11.4, ha="right")
            for left, share, val, c in [(0, pct, pos, BLUE), (pct, 1-pct, n-pos, "#DDEAF0")]:
                band(f, x+left*.426, y-.047, .426*share, .065, c)
                txt(f, x+(left+.5*share)*.426, y-.015, str(val), 11.3, "white" if left == 0 else DARK, True, "center")
    line(f, .5, .188, .5, .765)
    legend(f, [("Malignant", BLUE, "s"), ("Benign", "#DDEAF0", "s")], .401, .144, .135)
    return f


def flow():
    f = canvas(4, "How the analysis cohorts were defined",
               "Image exclusions precede lesion aggregation. The age restriction applies only to the PAD subgroup analysis.",
               "PAD lesions use patient ID plus lesion ID. Of 29 images excluded during duplicate review, seven were already outside the tumour cohort.")
    meta = js(O / "reviewed/pad/cohort_reconciliation.json")
    assert meta["duplicate_exclusions"] == {"all": 29, "ack": 7, "post_ack": 22}
    for x, label, c, data in [
        (.045, "DDI", BLUE, [("656 images", "Original release"),
            ("653 images", "Remove three lower-resolution copies"),
            ("651 images", "Remove two with conflicting FST labels"),
            ("651 images", "166 malignant and 485 benign")]),
        (.527, "PAD-UFES-20", GREEN, [("2,298 images", "Original release"),
            ("1,568 images", "Exclude 730 actinic keratosis images"),
            ("1,546 images", "Exclude 22 more in duplicate review"),
            ("1,236 lesions", "966 patients in the full cohort")])]:
        heading(f, x, label)
        for j, (count, action) in enumerate(data):
            y = .654 - j*.119
            if j == 3:
                band(f, x-.002, y-.043, .427, .086)
            if j < 3:
                arrow(f, x+.012, y-.026, x+.012, y-.09, c)
            txt(f, x+.004, y, f"{j+1}", 11, c, True)
            txt(f, x+.036, y, count, 12.2, DARK, True)
            txt(f, x+.178, y, action, 9.9)
    line(f, .5, .255, .5, .766)
    txt(f, .049, .179, "PAD age subset", 12.2, DARK, True)
    txt(f, .226, .179, "Exclude five patients spanning age bands", 11.3)
    arrow(f, .61, .18, .663, .18, GREEN)
    txt(f, .686, .179, "1,224 lesions in 961 patients", 12.2, DARK, True)
    return f


def models():
    f = canvas(5, "Six classifiers use four image representations",
               "Each row is a separate model. The deep backbones are fixed and the classification heads are fitted inside training folds.",
               "All six models use image information alone. PAD lesion scores are the arithmetic mean of the image probabilities for each lesion.")
    for x, t in [( .044, "Model"), (.16, "Image features"), (.546, "Dimensions"), (.725, "Classifier")]:
        heading(f, x, t)
    rows = [("Global RGB and HSV statistics", 24, "L2 logistic regression"),
            ("Global features + center–outer contrast", 36, "L2 logistic regression"),
            ("Same 36 features as M2", 36, "Random forest"),
            ("Same 36 features as M2", 36, "RBF support vector machine"),
            ("Frozen ResNet-50 embedding", 2048, "L2 logistic regression"),
            ("Frozen ViT-B/16 embedding", 768, "L2 logistic regression")]
    for i, (m, (features, dim, classifier)) in enumerate(zip(MODELS, rows)):
        y = .647 - .091*i
        if i % 2 == 0:
            band(f, .044, y-.043, .912, .086)
        line(f, .047, y-.023, .047, y+.023, MODEL_COLORS[m], 4)
        txt(f, .065, y, m, 12.5, DARK, True)
        txt(f, .16, y, features, 11.4)
        txt(f, .60, y, f"{dim:,}", 11.6, ha="center")
        arrow(f, .651, y, .696, y)
        txt(f, .725, y, classifier, 11.2)
    return f


def methods():
    f = canvas(6, "Thresholds and uncertainty are estimated separately",
               "The outer fold tests a locked model and threshold. Paired bootstrap samples reuse the resulting out-of-fold predictions.",
               "Intervals condition on the fitted models. The main analyses use 1,000 resamples and the DDI preprocessing comparisons use 2,000.")
    heading(f, .044, "A   Nested evaluation")
    heading(f, .527, "B   Inference and contrasts")
    line(f, .498, .145, .498, .764)
    for i in range(5):
        for j in range(5):
            band(f, .047+j*.039, .645-i*.04, .035, .033, BLUE if i == j else "#DDEAF0")
    txt(f, .262, .647, "Five outer folds", 12.3, DARK, True)
    txt(f, .262, .574, "Each row holds out one fold.\nKeep PAD patients together.", 10.8, GRAY)
    legend(f, [("Test", BLUE, "s"), ("Train", "#DDEAF0", "s")], .268, .497, .084, 10.2)
    txt(f, .045, .405, "Four inner folds per training set", 12.2, DARK, True)
    txt(f, .045, .336, "Select hyperparameters, then choose a pooled cut\nfrom inner out-of-fold scores.", 11)
    txt(f, .045, .246, "Primary rule", 12.2, DARK, True)
    txt(f, .045, .178, "Target at least 80% specificity in training.\nTest specificity may differ.", 11)
    for i, (title, text) in enumerate([
        ("Resample the analysis units", "DDI uses images within FST and outcome strata.\nPAD resamples patients with all their lesions."),
        ("Keep the sign of the contrast", "DDI compares sensitivity in FST V–VI vs I–II.\nPAD compares specificity at age ≥65 vs <50."),
        ("Report disparity in three ways", "Signed change, reduction in the three-group\nrange and gain in the lowest group rate."),
        ("Adjust within the stated test family", "Use Holm correction for related comparisons.\nAssess AUC margins using the lower 95% limit.")]):
        y = .663-i*.151
        txt(f, .528, y, title, 11.8, DARK, True)
        txt(f, .528, y-.066, text, 10.7, GRAY)
    return f


def performance(ds):
    ddi = ds == "ddi"
    data = stats(ds)
    groups = ["Overall", "FST I-II", "FST III-IV", "FST V-VI"] if ddi else ["Overall", "<50", "50-64", ">=65"]
    labels = ["All images", "FST I–II", "FST III–IV", "FST V–VI"] if ddi else ["All lesions", "Age <50", "Age 50–64", "Age ≥65"]
    title = "DDI performance by skin tone" if ddi else "PAD performance by age"
    subtitle = ("651 out-of-fold image predictions per model. Skin tone groups contain 45, 73 and 48 malignant images."
                if ddi else "1,236 lesions overall. The three age groups contain 180, 109 and 115 benign lesions among 1,224 eligible lesions.")
    f = canvas(7 if ddi else 10, title, subtitle,
               ("Intervals are 95% image bootstrap intervals." if ddi else "Intervals are 95% patient-cluster bootstrap intervals.") +
               " Numbers show the pooled estimate. The specificity target applies only during training.")
    marks = [(DARK, "D"), (BLUE, "o"), (RED, "s"), (GREEN, "^")]
    legend(f, [(f"{k}  (n={data['M1'][g]['n']:,})", c, s) for k, g, (c, s) in zip(labels, groups, marks)], .105, .747, .632)
    bottom, height = .18, .468
    for i, (m, y) in enumerate(zip(MODELS, np.arange(6))):
        yc = bottom + height * (1 - (i+.5)/6)
        txt(f, .045, yc, m, 11.6, DARK, True)
        if i < 5:
            line(f, .044, yc-height/12, .96, yc-height/12, BORDER, .55)
    for j, (k, title) in enumerate([("auc", "ROC AUC ↑"), ("sens", "Sensitivity ↑"), ("spec", "Specificity ↑")]):
        x = .11 + .294*j
        heading(f, x+.124, title, .683, ha="center")
        # Expand panels separately to show the observed intervals without clipping.
        limits = {"auc": (.35,.88), "sens": (0,.85), "spec": (.60,1.0)} if ddi else {
            "auc": (.72,1.0), "sens": (.62,1.0), "spec": (.60,1.0)}
        lo, hi = limits[k]
        step = .2 if k == "sens" and ddi else .1
        ticks = np.arange(np.ceil(lo/step-1e-6)*step, hi+1e-6, step)
        a = strip_axis(f, [x, bottom, .211, height], 6, (lo-.007,hi+.007), ticks)
        a.patch.set_visible(False)
        for i, model in enumerate(MODELS):
            for offset, group, (color, marker) in zip([-.297, -.099, .099, .297], groups, marks):
                r = data[model][group][k]
                interval(a, r, i+offset, color, marker, 4.65, 1.3)
            txt(f, x+.26, bottom + height*(1-(i+.5)/6), f"{data[model]['Overall'][k]['point']:.3f}", 10.3, DARK, True, "right")
    return f


def roc_gaps(ds):
    ddi = ds == "ddi"
    data = stats(ds)
    records = multi(ds)["spec=0.80"]["models"]
    file = "ddi/predictions/oof_probabilities.csv" if ddi else "pad/predictions/pad_oof_lesion_probs.csv"
    oof = pd.read_csv(O / file, keep_default_na=False)
    f = canvas(8 if ddi else 11, ("DDI" if ddi else "PAD") + " discrimination and subgroup gaps",
        ("FST V–VI minus I–II, using 651 images." if ddi else "Age ≥65 minus <50 in 1,224 lesions. ROC curves use all 1,236 lesions.") +
        " Both gaps use the same 80% specificity target.",
        "Points and lines show estimates and 95% bootstrap intervals. Each label gives the signed gap and its Holm p across six models per metric.")
    heading(f, .044, "A   Pooled ROC curves")
    a = f.add_axes([.102, .265, .265, .454])
    a.set(xlim=(-.01, 1.01), ylim=(-.01, 1.01), xlabel="False positive rate", ylabel="True positive rate")
    a.grid()
    a.plot([0, 1], [0, 1], "--", lw=1, c=GRAY)
    styles = ("-", "--", "-.", ":", "-", "--")
    for i, m in enumerate(MODELS):
        rows = oof[oof.model == m]
        x, y, _ = roc_curve(rows["malignant" if ddi else "label"], rows.prob)
        a.plot(x, y, color=MODEL_COLORS[m], lw=1.7 if i >= 4 else 1.35,
               linestyle=styles[i])
        col, row = i % 3, i//3
        left, y = .047+.117*col, .169-.043*row
        line(f, left, y, left+.018, y, MODEL_COLORS[m], 1.9, ls=styles[i])
        txt(f, left+.024, y, f"{m}  {data[m]['Overall']['auc']['point']:.3f}", 9.35)
    line(f, .404, .131, .404, .765)
    for x, k, title in [(.469, "d_sens", "B   Sensitivity gap"), (.741, "d_spec", "C   Specificity gap")]:
        heading(f, x+.096, title, ha="center")
        lim, ticks = ((-.48, .32), [-.4,-.2,0,.2]) if ddi else ((-.27, .21), [-.2,-.1,0,.1,.2])
        a = strip_axis(f, [x, .184, .207, .516], 6, lim, ticks, zero=True)
        if k == "d_sens":
            a.set_yticks(range(6), MODELS, color=DARK, fontweight="bold")
        for i, m in enumerate(MODELS):
            r = records[m]["gaps"][k]
            interval(a, r, i-.14, MODEL_COLORS[m], "o", 7.3, 2)
            a.text(.5, i+.209, f"{signed(r['point'])}    p = {r['p_holm']:.3f}",
                   transform=a.get_yaxis_transform(), ha="center", va="center", fontsize=9.7,
                   bbox={"fc": "white", "ec": "none", "pad": 1.35})
    return f


def threshold_details(ds):
    ddi = ds == "ddi"
    data = multi(ds)
    f = canvas(9 if ddi else 12,
        "DDI threshold and preprocessing sensitivity" if ddi else "PAD threshold sensitivity and processing time",
        ("Signed sensitivity gap by training target. The preprocessing experiment uses the same held-out images for all four arms."
         if ddi else "Signed specificity gap by training target. Recorded times combine image processing, feature extraction and classification."),
        ("Positive gaps favor FST V–VI. P3 applies augmentation only to training images. The reported AUC is independent of the cut."
         if ddi else "Positive gaps favor age ≥65. Times are local medians per image. Differences in hardware and timing boundaries limit comparisons."))
    heading(f, .044, "A   " + ("Sensitivity gap by skin tone" if ddi else "Specificity gap by age"))
    gap = "d_sens" if ddi else "d_spec"
    key = ["spec=0.80", "sens=0.80", "acc=0.70" if ddi else "acc=0.75"]
    mat = np.array([[data[op]["models"][m]["gaps"][gap]["point"] for op in key] for m in MODELS])
    heat(f, [.097, .232, .349, .409], mat, MODELS, ["Spec. ≥.80", "Sens. ≥.80", "Acc. ≈.70" if ddi else "Acc. ≈.75"], size=11.7, digits=3)
    txt(f, .044, .163, "Orange indicates a negative gap and blue a positive gap.", 10.2, GRAY)
    line(f, .486, .134, .486, .76)
    if ddi:
        heading(f, .521, "B   Overall AUC by preprocessing arm")
        table = pd.read_csv(D / "Table9_Preprocess_Comparison.csv").set_index(["Model", "Arm"])
        marks = [("M2", SKY, "s"), ("M4a", BLUE, "o")]
        legend(f, marks, .698, .666, .115)
        a = strip_axis(f, [.674, .221, .271, .386], 4, (.53, .80), [.55,.6,.65,.7,.75,.8])
        a.set_yticks(range(4), ["P0   Original", "P1   Clean + crop", "P2   P1 + L* stretch", "P3   P1 + augment"], color=DARK)
        for i in range(4):
            for j, (m, c, marker) in enumerate(marks):
                v = table.loc[(m, f"P{i}"), "Overall ROC-AUC"]
                a.plot(v, i, marker=marker, color=c, ms=8)
                a.text(v + (.01 if j else -.01), i, f"{v:.3f}", ha="left" if j else "right",
                       va="center", fontsize=10.3, bbox=dict(fc="white", ec="none", pad=.7))
        txt(f, .809, .138, "ROC AUC ↑", 10.7, ha="center")
    else:
        heading(f, .517, "B   Median time and overall AUC")
        times = [pd.read_csv(folder / file).set_index("Model")[col] for folder, file, col in [
            (D, "Table4_Runtime_Complexity_Tests.csv", "Overall median [IQR] (ms)"),
            (P, "PAD_Table_Runtime_Tests.csv", "Overall_Median_IQR_ms")]]
        met = [stats("ddi"), stats("pad")]
        for i, lab in enumerate(["Model", "DDI ms ↓", "AUC ↑", "PAD ms ↓", "AUC ↑"]):
            txt(f, [.52,.646,.742,.847,.951][i], .676, lab, 10, GRAY, True, "left" if i==0 else "right")
        for i, m in enumerate(MODELS):
            y = .608-.068*i
            if i%2==0:
                band(f, .515, y-.031, .443, .062)
            txt(f, .52, y, m, 11.6, DARK, True)
            for j in (0, 1):
                t = float(times[j].loc[m].split()[0])
                txt(f, [.646,.847][j], y, f"{t:.1f}", 11.2, ha="right")
                txt(f, [.742,.951][j], y, f"{met[j][m]['Overall']['auc']['point']:.3f}", 11.2, ha="right")
        txt(f, .517, .163, "AUC uses images for DDI and lesions for PAD.", 10.2, GRAY)
    return f


# Stable stems keep existing Markdown links valid. Each source is relative to the project.
FIGURES = [
    ("project_roadmap", roadmap, "docs/Fairness_Optimization_Protocol.md"),
    ("dataset_samples", samples, "[PAD-UFES-20 v1](https://doi.org/10.17632/zr7vgbcyr2.1), Pacheco et al. ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))"),
    ("cohort_distribution", distribution, "DDI and PAD main statistics, M1 denominators"),
    ("cleaning_flowchart", flow, "DDI inclusion manifest and reviewed/pad/cohort_reconciliation.json"),
    ("model_architecture", models, "src/03_run_cv.py and src/pad/02_pad_run_cv.py"),
    ("stats_methods_guide", methods, "src/thresholds.py, src/fairness/common.py and src/44_preprocess_inference.py"),
    ("ddi_performance_fairness", lambda: performance("ddi"), "ddi/tables/stats_results.json"),
    ("ddi_gap_forest_roc", lambda: roc_gaps("ddi"), "DDI out-of-fold scores and reviewed Ext Table 1"),
    ("ddi_threshold_preprocess", lambda: threshold_details("ddi"), "Reviewed Ext Table 1 and DDI Table 9"),
    ("pad_performance_by_age", lambda: performance("pad"), "pad/tables/pad_stats_results.json"),
    ("pad_gap_forest_roc", lambda: roc_gaps("pad"), "PAD lesion out-of-fold scores and reviewed Ext Table 2"),
    ("pad_thresholds_runtime", lambda: threshold_details("pad"), "Reviewed Ext Table 2, DDI Table 4 and PAD runtime table"),
    ("spectrum_confounding", spectrum, "Ext Tables 3, 3b, 4 and ext_spectrum_ni_holm_results.json"),
    ("fairness_training_tradeoff", training, "fair_training_results.json and Ext Table 7"),
    ("demographic_and_fusion", demographics, "Reviewed Ext Table 5, reviewed demographic_results.json and fair_fusion_results.json"),
    ("multithreshold_dual_error_en", thresholds, "Reviewed Ext Tables 1 and 2"),
    ("mitigation_ni_sensitivity_en", margins, "Ext Table 7 and unrounded training and fusion comparisons"),
    ("error_case_analysis_en", errors, "Reviewed Ext Tables 8 and 9 and Ext Table 12"),
]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["ddi", "all"], default="all")
    parser.add_argument("--figures", help="Comma-separated numbers or inclusive ranges")
    parser.add_argument("--output", type=Path, default=O / "report_figures")
    opt = parser.parse_args(argv)
    selected = set()
    for part in (opt.figures or ("1-9" if opt.mode == "ddi" else "1-18")).split(","):
        ends = list(map(int, part.split("-")))
        if len(ends) > 2 or not 1 <= ends[0] <= ends[-1] <= len(FIGURES):
            parser.error(f"Invalid figure selection: {part}")
        selected.update(range(ends[0], ends[-1]+1))
    export(FIGURES, selected, opt.output.resolve())


if __name__ == "__main__":
    main()
