"""Inference and error analysis for figures 13-18."""
from __future__ import annotations

from figure_style import (
    ROOT, O, D, P, T, R, MODELS, MODEL_COLORS, BLUE, GREEN, RED, GRAY, PURPLE, ORANGE,
    DARK, SKY, SLATE, BORDER, LIGHT_BG, np, pd, plt, js, stats, multi, canvas, txt, heading,
    arrow, band, line, legend, interval, strip_axis, heat, signed,
)


def spectrum():
    f = canvas(13, "Subgroup gaps under different diagnostic mixes",
        "DDI restricts the analysis to shared malignant diagnoses. PAD reweights benign diagnoses to a common distribution.",
        "Bars show 95% intervals. MF is mycosis fungoides. PAD weights use 211 nevi and 193 seborrheic keratoses (SEK). Only six nevi are from age ≥65.")
    spec = js(T / "ext_spectrum_ni_holm_results.json")
    for j, (x, title, labels) in enumerate([
        (.044, "A   DDI sensitivity gap", ["Full", "8 shared", "No MF"]),
        (.523, "B   PAD specificity gap", ["Raw", "Weighted", "SEK only"])]):
        heading(f, x, title)
        txt(f, x, .695, "FST V–VI minus I–II" if j == 0 else "Age ≥65 minus <50", 10.8, GRAY)
        markers = [(DARK, "D"), (BLUE, "o"), (ORANGE, "s")]
        a = strip_axis(f, [x+.045, .233, .21, .411], 6, (-.65,.355), [-.6,-.3,0,.3], zero=True)
        a.set_yticks(range(6), MODELS, color=DARK, fontweight="bold")
        for h, (name, (c, marker)) in enumerate(zip(labels, markers)):
            xc = x+.278+h*.065
            txt(f, xc, .688, name, 9.25, DARK, True, "center")
            legend(f, [("", c, marker)], xc, .654, 0)
        for i, m in enumerate(MODELS):
            if j == 0:
                values = [spec["ddi_spectrum"]["strata"][k]["models"][m]["delta_sens"]
                          for k in ("Full_Cohort", "Shared_8_Malignant", "Shared_Excl_MF")]
            else:
                values = [spec["pad_spectrum"]["models"][m][k] for k in ("raw_gap", "std_gap", "sek_gap")]
            for h, (v, (color, marker)) in enumerate(zip(values, markers)):
                interval(a, v, i + (h-1)*.256, color, marker, 5.4, 1.45)
                txt(f, x+.278+h*.065, .233+.411*(1-(i+.5)/6), signed(v["point"]), 10.05, ha="center")
        txt(f, x, .139, ("I–II / V–VI counts      45 / 48     →     33 / 43     →     30 / 17" if j == 0
                         else "Share of nevi      162/180 at age <50     ·     6/115 at age ≥65"), 10.1, GRAY)
    line(f, .498, .126, .498, .766)
    return f


METHODS = [("A0_ERM", "ERM", SLATE, "o"), ("A1_Reweight", "Reweight", BLUE, "^"),
           ("A2_GroupDRO", "Group DRO", ORANGE, "D"), ("A3_GapPenalty", "Gap penalty", PURPLE, "s")]


def training():
    f = canvas(14, "Training strategies and worst-group performance",
        "Each method uses the same image features as its reference. Points show out-of-fold estimates and lines show 95% intervals.",
        "ERM is empirical risk minimization. The worst group has the lowest rate across three groups and can change across methods or resamples.")
    obj = js(T / "fair_training_results.json")
    for x, ds, backbones, title, worst in [
        (.044, "ddi", ["M2", "M4a"], "A   DDI", "Lowest sensitivity ↑"),
        (.526, "pad", ["M4a", "M4b"], "B   PAD", "Lowest specificity ↑")]:
        heading(f, x, title)
        txt(f, x+.188, .686, "Overall AUC ↑", 10.1, DARK, True, "center")
        txt(f, x+.35, .686, worst, 10.1, DARK, True, "center")
        axes = []
        for j, x0 in enumerate([x+.129, x+.284]):
            lim = ((.455,.815), (.01,.705)) if ds == "ddi" else ((.875,.985), (.50,.915))
            ticks = ([.5,.6,.7,.8], [.1,.3,.5,.7]) if ds == "ddi" else ([.88,.93,.98], [.5,.7,.9])
            a = strip_axis(f, [x0, .188, .103, .452], 8, lim[j], ticks[j])
            a.tick_params(axis="x", labelsize=9.2)
            axes.append(a)
        for i in range(8):
            suffix, label, color, marker = METHODS[i % 4]
            model = backbones[i//4]
            item = obj[ds]["models"][f"{model}_{suffix}"]
            yc = .188+.452*(1-(i+.5)/8)
            txt(f, x, yc, model if i % 4 == 0 else "", 10, DARK, True)
            txt(f, x+.035, yc, label, 9.7)
            for j, result in enumerate([item["overall"]["auc"], item["worst"]]):
                interval(axes[j], result, i, color, marker)
                txt(f, x+.274+j*.155, yc, f"{result['point']:.3f}", 9.65, ha="right")
                if not (axes[j].get_xlim()[0] <= result["ci95"][0] <= result["ci95"][1] <= axes[j].get_xlim()[1]):
                    raise ValueError(f"Check axis range for {ds} {model} {label} {result}")
            if i == 3:
                line(f, x, yc-.028, x+.43, yc-.028, GRAY, .85, zorder=2)
    line(f, .502, .13, .502, .76)
    return f


def demographics():
    f = canvas(15, "Demographic inputs and image-feature fusion",
        "The demographic models use recorded or estimated group information. Fusion adds the M2 color and contrast features to a deep embedding.",
        "Ranges are 95% intervals for signed gaps. The FST-only model predicts every image as benign. Its zero sensitivity gap reflects zero detections.")
    dem = js(R / "demographic_results.json")
    fus = js(T / "fair_fusion_results.json")
    for x, ds, title, contrast, limits, ticks in [
        (.044, "ddi", "A   DDI", "Sensitivity, FST V–VI minus I–II", (-.37,.35), [-.3,0,.3]),
        (.527, "pad", "B   PAD", "Specificity, age ≥65 minus <50", (-.59,.16), [-.5,-.25,0])]:
        heading(f, x, title)
        txt(f, x+.086, .747, contrast, 10.35, GRAY)
        main, fusion = dem[ds+"_demo"]["models"], fus[ds+"_fusion"]["models"]
        if ds == "ddi":
            rows = [("FST only", main["D1_DemoOnly"]), ("M4a", main["D0_ImageOnly"]),
                    ("M4a + FST", main["D2_ImagePlusTrueFST"]), ("M4a + proxy FST", main["D3_ImagePlusAutoFST"]),
                    ("M4a × FST", main["D4_PCAInteraction"]), ("M2 + M4a", fusion["M2+M4a"]),
                    ("M4b", fusion["M4b"]), ("M2 + M4b", fusion["M2+M4b"])]
        else:
            rows = [("Age only", main["D1_AgeOnly"])]
            for model in ["M4a", "M4b"]:
                rows.extend([(model, main[model+"_D0_ImageOnly"]), (model+" + age", main[model+"_D2_ImagePlusAge"]),
                             (model+" × age", main[model+"_D4_PCAInteraction"]), ("M2 + "+model, fusion["M2+"+model])])
        for xc, h, align in [(x,"Inputs","left"), (x+.187,"AUC ↑","right"), (x+.28,"Signed gap","center"), (x+.426,"Gap","right")]:
            txt(f, xc, .676, h, 10.2, DARK, True, align)
        a = strip_axis(f, [x+.207,.19,.15,.453], len(rows), limits, ticks, zero=True)
        for i, (label, row) in enumerate(rows):
            y = .19+.453*(1-(i+.5)/len(rows))
            c = GREEN if label.startswith("M2 +") else SLATE if label in ["M4a","M4b"] else BLUE
            marker = ("D" if c == GREEN else "s" if c == SLATE else "o")
            txt(f, x, y, label, 10, DARK, c == SLATE)
            txt(f, x+.187, y, f"{row['overall']['auc']['point']:.3f}", 10, ha="right")
            interval(a, row["ext_gap"], i, c, marker)
            txt(f, x+.426, y, signed(row["ext_gap"]["point"]), 10, ha="right")
    line(f, .502, .128, .502, .765)
    txt(f, .045, .136, "×   Interaction with principal components", 9.6, GRAY)
    return f


def thresholds():
    f = canvas(16, "Balanced accuracy and gaps across six thresholds",
        "The first three columns use training targets. The last three use a fixed cut, maximum Youden J or the nearest J with specificity ≥0.50.",
        "Balanced accuracy = (1 + J) / 2. A and C use 651 images and 1,236 lesions. B uses 166 malignant images. D uses 404 age-eligible benign lesions.")
    for i, (ds, tag, key, desc) in enumerate([
        ("ddi", "DDI", "d_sens", "Sensitivity gap, FST V–VI minus I–II"),
        ("pad", "PAD", "d_spec", "Specificity gap, age ≥65 minus <50")]):
        data = multi(ds)
        cols = ["Spec .80", "Sens .80", "Acc .70" if i == 0 else "Acc .75",
                "Cut .50", "Max J", "J .12" if i == 0 else "J .50"]
        ops = ["spec=0.80", "sens=0.80", "acc=0.70" if i == 0 else "acc=0.75", "tau=0.50",
               "youden_max", "youden_aligned_J0.12" if i == 0 else "youden_aligned_J0.50"]
        for j, (x, name) in enumerate([(.092, "Balanced accuracy ↑"), (.574, desc)]):
            txt(f, x-.044, .752-.335*i, f"{chr(65+i*2+j)}   {tag}    /    {name}", 11.9, DARK, True)
            def cell(m, op):
                r = data[op]["models"][m]
                return r["gaps"][key]["point"] if j else r["overall"]["bacc"]["point"]
            mat = np.array([[cell(m, op) for op in ops] for m in MODELS])
            heat(f, [x,.456-.335*i,.38,.221], mat, MODELS, cols, gap=bool(j), size=10.25, digits=3)
    return f


def margins():
    train, fusion = js(T / "fair_training_results.json"), js(T / "fair_fusion_results.json")
    f = canvas(17, "AUC margins and changes in group performance",
        "Each row compares a strategy with its own image-only reference. The rate is sensitivity in DDI and specificity in PAD.",
        "Y marks a two-sided 95% interval for the AUC change with a lower limit above −δ. Intervals are pointwise. Zero marks no change.")
    cases = []
    for ds in ("ddi", "pad"):
        for label, result in train[ds]["comparisons"].items():
            model, suffix = label.split(" vs ")[0].split("_", 1)
            _, pretty, color, marker = next(v for v in METHODS if v[0] == suffix)
            cases.append((ds, model, pretty, color, marker, result))
        for label, result in fusion[ds+"_fusion"]["comparisons"].items():
            cases.append((ds, label.split(" vs ")[1], "M2 fusion", GREEN, "o", result))
    assert len(cases) == 16
    txt(f, .044,.742, "Cohort", 10.6, DARK, True)
    txt(f, .11,.742, "Model", 10.6, DARK, True)
    txt(f, .17,.742, "Strategy", 10.6, DARK, True)
    txt(f, .538, .756, "Margin δ", 10.5, DARK, True, "center")
    for j in range(3):
        txt(f, .491+.047*j, .716, f".0{j+1}", 9.65, GRAY, True, "center")
    axes = []
    for x, lab, limits, ticks in [
        (.279, "AUC change ↑", (-.105,.047), [-.1,-.05,0,.04]),
        (.631, "Range reduction ↑", (-.16,.25), [-.1,0,.1,.2]),
        (.816, "Worst-group gain ↑", (-.16,.18), [-.1,0,.1])]:
        txt(f, x+.068, .742, lab, 10.8, DARK, True, "center")
        a = strip_axis(f, [x,.178,.145,.51], len(cases), limits, ticks, zero=True)
        a.patch.set_visible(False)
        a.tick_params(axis="x", labelsize=9.3)
        axes.append(a)
    for i, (ds, model, name, c, marker, r) in enumerate(cases):
        yc = .178+.51*(1-(i+.5)/len(cases))
        if i % 8 in (0,3,6):
            if i:
                line(f,.044,yc+.51/32,.958,yc+.51/32, GRAY if i==8 else BORDER, 1.0 if i==8 else .6)
        if i%8==0:
            txt(f, .044, yc, ds.upper(), 10.4, DARK, True)
        txt(f, .11, yc, model, 9.7)
        txt(f, .17, yc, name, 9.7)
        for j, d in enumerate([.01,.02,.03]):
            passed = r["d_auc"]["ci95"][0] > -d
            txt(f, .491+.047*j, yc, "Y" if passed else "N", 10,
                GREEN if passed else RED, True, "center")
        for a, key in zip(axes, ["d_auc","d_abs_gap","d_worst"]):
            interval(a, r[key], i, c, marker, 5.15, 1.35)
    return f


def errors():
    report = js(R / "ext_error_analysis.json")
    d, p = report["ddi_dark_fn"], report["pad_older_sek_fp"]
    plus = js(T / "ext_lightweight_addons.json")["pad_fusion_sek"]["models"]["M2+M4a"]
    f = canvas(18, "Which cases did the models miss or flag?",
        "The DDI analysis examines missed malignant images. The PAD analysis counts benign lesions classified as malignant.",
        "MF is mycosis fungoides. SEK is seborrheic keratosis. Changes are paired on the same lesions and reported in percentage points (pp).")
    heading(f, .044, "A   False negatives in FST V–VI")
    heading(f, .521, "B   False positives in older adults")
    txt(f, .044, .684, f"{d['n_dark_mal']} malignant images, including {d['n_mf']} with MF", 11.2, GRAY)
    txt(f, .521, .684, f"{p['n_older_sek']} SEK lesions from {p['n_patients']} patients aged ≥65", 11.2, GRAY)
    line(f, .5, .136, .5, .767)
    mf = next(row for row in d["disease_breakdown"] if row["disease"] == "mycosis-fungoides")
    legend(f, [("MF", RED, "s"), ("Other diagnoses", BLUE, "s")], .115, .606, .093)
    n = d["n_dark_mal"]
    for i, m in enumerate(("M1", "M2", "M4a", "M4b")):
        y, total, count = .528-i*.087, d["fn_counts"][m], mf[m+"_FN"]
        txt(f,.044,y,m,11.4,DARK,True)
        for start, num, c in [(0,count,RED), (count,total-count,BLUE)]:
            band(f, .098+.319*start/n, y-.027, .319*num/n, .054, c)
            txt(f, .098+.319*(start+num/2)/n, y, str(num), 10.4, "white", True, "center")
        txt(f, .456, y, f"{total}/{n}", 11, DARK, True, "right")
    joint = d["overlap"]["fn_deep_both_M4a_M4b"]
    txt(f, .044, .172, f"M4a and M4b missed {joint} of the same images.", 11, DARK, True)
    fp, count = p["fp_counts"], p["n_older_sek"]
    rm = p["rescues"]
    for i, (label, base, after, rescue, new) in enumerate([
        ("M4a   →   M2 + M4a", fp["M4a"], plus["fp_cand"], plus["rescued_from_base_fp"], plus["tn_flipped_to_fp"]),
        ("M4b   →   Group DRO", fp["M4b"], fp["M4b_A2_GroupDRO"],
         rm["M4b_FP_rescued_by_GroupDRO"], rm["M4b_TN_flipped_FP_by_GroupDRO"])]):
        assert base - rescue + new == after
        y = .592-i*.206
        txt(f,.521,y,label,11.7,DARK,True)
        txt(f,.951,y,signed(100*(after-base)/count, 1)+" pp",12.5,BLUE,True,"right")
        for x, val in [(.522,base),(.76,after)]:
            txt(f,x,y-.065,f"{val}/{count}  ({val/count:.1%})",12)
        arrow(f,.68,y-.064,.74,y-.064)
        txt(f,.521,y-.121,f"{rescue} false positives corrected, {new} new false positive"+("s" if new!=1 else ""),10.7,GRAY)
    txt(f,.521,.172,f"Color models flagged {fp['M1']}/{count} (M1) and {fp['M2']}/{count} (M2).",10.5,GRAY)
    return f
