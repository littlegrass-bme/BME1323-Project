"""Regenerate the revised paper figures from one aggregate JSON file."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from sheet import (CORE, M, INK, LIGHT, SECONDARY, RULE, SINGLE, Sheet, pal, percent,
                   prob, setup, signed, span)

DATASETS = ("ddi", "pad")
NAMES = {"ddi": "DDI", "pad": "PAD-UFES-20"}
GROUPS = {"ddi": ("I–II", "III–IV", "V–VI"), "pad": ("<50", "50–64", "≥65")}
ENDPOINT = {"ddi": "Sensitivity", "pad": "Specificity"}
MAIN = "spec=0.80"


def cohorts(data, zh=None):
    """Keep raw files, independent units and eligible denominators separate."""
    s = Sheet(189, font=zh)
    ddi, pad = data["ddi"], data["pad"]
    raw = ddi["screen"]["screen"]
    coh = pad["cohort"]
    overall, age = coh["overall"], coh["age_cohort"]
    drop = coh["excluded_for_age_conflict"]
    contrast = (raw["n_images"] - ddi["n"], coh["duplicate_exclusions"]["post_ack"])
    assert overall["lesions"] - drop["lesions"] == age["lesions"]
    assert coh["raw_images"] - coh["ack_images"] - contrast[1] == overall["images"]
    for j, ds in enumerate(DATASETS):
        d = data[ds]
        x = 4 + 260*j
        mid = x+123
        color = pal.BLUE if not j else pal.GREEN
        if not j:
            head = "（a）DDI　图像" if zh else "(a) DDI images"
            start = f"{raw['n_images']} 张病变图像" if zh else f"{raw['n_images']} clinical images"
            excl = (f"{raw['both_le4']} 对高度相似图像，共剔除 {contrast[0]} 张" if zh else
                    f"Excluded {contrast[0]} images from {raw['both_le4']} matched pairs")
            malignant = sum(xg["malignant"] for xg in d["counts"].values())
            label = (f"{ddi['n']} 张图像，恶性 {malignant} 张" if zh else
                     f"{ddi['n']} images, {malignant} labeled malignant")
            secondary = "按图像分折，无法按患者分组" if zh else "No patient identifier for grouping"
            final = f"灵敏度分母为 {malignant} 张恶性图像" if zh else f"Sensitivity in {malignant} malignant images"
            group = ["肤色 " + g if zh else "FST " + g for g in GROUPS[ds]]
        else:
            head = "（b）PAD-UFES-20　病灶" if zh else "(b) PAD-UFES-20 lesions"
            start = f"{coh['raw_images']:,} 张病变图像" if zh else f"{coh['raw_images']:,} clinical images"
            excl = (f"排除 {coh['ack_images']} 张光化性角化病图像，去重另减 {contrast[1]} 张" if zh else
                    f"Excluded {coh['ack_images']} ACK images and {contrast[1]} more on duplicate review")
            label = (f"{overall['images']:,} 张图像，{overall['lesions']:,} 个病灶，{overall['patients']} 位患者" if zh else
                     f"{overall['images']:,} images, {overall['lesions']:,} lesions, {overall['patients']} patients")
            secondary = (f"{drop['patients']} 位患者的年龄跨组，排除其 {drop['lesions']} 个病灶" if zh else
                         f"Excluded {drop['lesions']} lesions from {drop['patients']} patients spanning age bands")
            final = (f"{age['lesions']:,} 个病灶中，{age['benign_lesions']} 个良性病灶用于计算特异度" if zh else
                     f"Specificity in {age['benign_lesions']} benign lesions out of {age['lesions']:,}")
            group = [g + (" 岁" if zh else " years") for g in GROUPS[ds]]
        s.head(x, 8, head)
        s.line(x, 18, x+246, 18, color, 1.3)
        s.text(mid, 29, start, bold=True, size=10)
        s.arrow(x+7, 37, x+7, 60)
        s.left(x+17, 48, excl, color=SECONDARY)
        s.box(x, 63, 246, 20, "#EEF3F6")
        s.text(mid, 73, label, bold=True)
        s.arrow(x+7, 86, x+7, 110)
        s.left(x+17, 97, secondary, color=SECONDARY)
        s.text(mid, 120, final, bold=True)
        for i, (g, g_label) in enumerate(zip(d["groups"], group)):
            pos = x+3+82*i
            summary = d["counts"][g]
            s.text(pos+38, 138, g_label)
            s.box(pos, 148, 76, 6, "#DCE4E9")
            s.box(pos, 148, 76*summary["eligible"]/summary["units"], 6, color)
            s.text(pos+38, 164, f"{summary['eligible']} / {summary['units']}", bold=True, size=10)
        s.text(mid, 180, ("分子为恶性图像数，分母为组内图像数" if not j else "分子为良性病灶数，分母为组内病灶数")
               if zh else ("Malignant / all images in each group" if not j else "Benign / all lesions in each group"),
               color=SECONDARY)
    return s


def nested(data, zh=None):
    """Show where held-out observations enter and where the selected cutoff comes from."""
    s = Sheet(188, font=zh)
    def node(x, y, w, h, title, detail, color="#F4F7F8"):
        s.box(x, y, w, h, color, RULE, .62)
        s.text(x+w/2, y+11, title, bold=True, size=10)
        s.text(x+w/2, y+25, detail)
    s.head(4, 8, "每轮外折，训练数据决定模型和阈值" if zh else
           "Baseline classifiers in one outer fold of 5 × 4 nested cross-validation")
    s.rule(17)
    node(4, 27, 148, 36, "先分成五个外折" if zh else "Create five outer folds",
         "DDI 按图像，PAD 按患者" if zh else "DDI by image, PAD by patient")
    node(183, 27, 140, 36, "四折训练" if zh else "Train on four folds",
         "在训练集内重新划四折" if zh else "Split training data four ways")
    node(355, 27, 155, 36, "按内折对数损失选参数" if zh else "Select by inner log loss",
         "用内折预测选特异度 ≥ 80% 的阈值" if zh else "Target ≥80% specificity")
    node(355, 83, 155, 36, "在四折训练集上重拟合" if zh else "Refit on all training data",
         "固定选好的模型和阈值" if zh else "Keep the selected cutoff fixed")
    node(4, 83, 148, 36, "一折留作测试" if zh else "Hold out one fold",
         "同一患者的病灶留在同一折" if zh else "Keep each PAD patient together", "#E8F4F0")
    node(183, 83, 140, 36, "预测留出折" if zh else "Score the held-out fold",
         "PAD 每个病灶取一个均值" if zh else "Average PAD scores per lesion", "#DFEDF5")
    for coords in [(153,45,181,45), (324,45,353,45), (433,64,433,81), (78,64,78,81),
                   (153,101,181,101), (354,101,325,101), (253,120,253,137)]:
        s.arrow(*coords)
    s.line(4, 139, 510, 139, RULE, .75)
    s.text(257, 151, "轮换测试折，合并每张图像或每个病灶的一次折外预测" if zh else
           "Rotate the test fold to obtain one out-of-fold prediction per DDI image or PAD lesion", bold=True, size=10)
    b = data["protocol"]["replicates"]
    s.text(257, 168, (f"固定预测与阈值，按图像或患者配对重抽 {b:,} 次，比较组间差和模型间差值变化" if zh else
           f"Fix predictions and cutoffs. Resample DDI images or PAD patients {b:,} times, pairing models on each draw."))
    return s


def primary(data):
    s = Sheet(262)
    for j, ds in enumerate(DATASETS):
        d = data[ds]
        y = 132*j
        a = (198, 367, -50, 50)
        title = "(a) DDI sensitivity by skin type" if j == 0 else "(b) PAD-UFES-20 specificity by age"
        s.head(4, y+8, title)
        direction = "FST V–VI minus I–II" if not j else "Age ≥65 minus <50 years"
        s.text(510, y+8, direction, "right", color=SECONDARY)
        s.rule(y+17)
        s.left(4, y+26, "Model", bold=True)
        for x, label in zip((61, 108, 155), GROUPS[ds]):
            s.text(x, y+26, label, bold=True)
        s.text(283, y+26, "Difference (percentage points)", bold=True)
        s.text(421, y+26, "Estimate [95% CI]", bold=True)
        s.text(493, y+26, "Holm p", bold=True)
        s.rule(y+34, lw=.45)
        s.axis(a, y+36, y+115, (-40, -20, 0, 20, 40))
        for i, model in enumerate(M):
            yy = y+43+13*i
            est = d["policies"][MAIN][model]
            s.left(4, yy, model, bold=True)
            for k, g in enumerate(d["groups"]):
                count = d["counts"][g]
                s.text(61+47*k, yy, f"{count['models'][model]['correct']}/{count['eligible']}")
            s.interval(yy, a, est, model)
            lo, hi = est["ci95"]
            s.text(421, yy, f"{percent(est['point'])} [{percent(lo)}, {percent(hi)}]")
            s.text(493, yy, prob(est["p_holm"]))
    return s

def versus_baseline(data):
    s = Sheet(231)
    for j, ds in enumerate(DATASETS):
        d = data[ds]
        y = j*116
        a = (48, 176, -.10, .25)
        b = (274, 397, -30, 60)
        s.head(4, y+8, ("(a) DDI" if j == 0 else "(b) PAD-UFES-20") + " relative to M1")
        s.text(510, y+8, f"M1 AUC = {d['models']['M1']['auc']['point']:.3f}", "right", color=SECONDARY)
        s.rule(y+17)
        s.left(4, y+26, "Model", bold=True)
        s.text(112, y+26, "AUC change", bold=True)
        s.text(222, y+26, "Estimate", bold=True)
        s.text(335, y+26, "Signed gap change (pp)", bold=True)
        s.text(434, y+26, "Estimate", bold=True)
        s.text(491, y+26, "Holm p", bold=True)
        s.rule(y+34, lw=.45)
        s.axis(a, y+36, y+101, (-.1, 0, .1, .2), 1)
        s.axis(b, y+36, y+101, (-30, 0, 30, 60))
        for i, model in enumerate(M[1:]):
            yy = y+43+13*i
            cmp = d["comparisons"]["baseline"][model]
            s.left(4, yy, model, bold=True)
            s.interval(yy, a, cmp["auc_change"], model, scale=1)
            s.interval(yy, b, cmp["signed_change"], model)
            s.text(222, yy, signed(cmp["auc_change"]["point"], 3))
            s.text(434, yy, percent(cmp["signed_change"]["point"]))
            s.text(491, yy, prob(cmp["signed_change"]["p_holm"]))
    return s


def errors(data):
    s = Sheet(238)
    d = data["pad"]
    s.head(4, 8, "Paired classifications of benign PAD-UFES-20 lesions")
    s.rule(17)
    s.left(4, 26, "Age (years)", bold=True)
    s.text(97, 26, "Model", bold=True)
    s.text(157, 26, "Correct", bold=True)
    s.text(256, 26, "New false positives", bold=True)
    s.text(383, 26, "Resolved false positives", bold=True)
    s.text(482, 26, "Net gain", bold=True)
    s.rule(35, lw=.45)
    base = 319
    for i, g in enumerate(d["groups"]):
        block = d["counts"][g]
        y = 49+i*58
        s.left(4, y, GROUPS["pad"][i], bold=True, size=10)
        s.left(4, y+16, f"{block['eligible']} lesions", color=SECONDARY)
        s.left(4, y+31, f"{block['patients_in_endpoint']} patients", color=SECONDARY)
        for k, m in enumerate(CORE):
            count = block["models"][m]
            a, b = count["lost_vs_M1"], count["gained_vs_M1"]
            assert count["correct"] == block["models"]["M1"]["correct"] + b - a
            yy = y+16*k
            s.text(97, yy, m, bold=True)
            s.text(157, yy, f"{count['correct']}/{block['eligible']}")
            if k == 0:
                s.text(base, yy, "Reference", color=SECONDARY, italic=True)
                s.text(482, yy, "—")
                continue
            s.box(base-4.95*a, yy-4.8, 4.95*a, 9.6, pal.RED)
            s.box(base, yy-4.8, 4.95*b, 9.6, pal.BLUE)
            s.line(base, yy-6, base, yy+6, INK, .72)
            s.text(base-4.95*a-5, yy, str(a), "right")
            s.left(base+4.95*b+5, yy, str(b))
            s.text(482, yy, signed(b-a, 0), bold=True)
        s.rule(y+44, lw=.55)
    s.text(257, 226, "Each bar counts lesions whose classification changed relative to M1 at the primary cutoff rule.",
           color=SECONDARY)
    return s


def shade(value, max_abs):
    """Blue for positive and vermilion for negative. The sign is always printed."""
    target = np.array([95, 170, 215]) if value > 0 else np.array([236, 153, 94])
    white = np.array([250., 251., 252.])
    return tuple((white + (target - white)*min(1., abs(value)/max_abs)*.84)/255.)


def rules(ds):
    acc, j = ("0.70", "0.12") if ds == "ddi" else ("0.75", "0.50")
    return {MAIN: "Spec. ≥ .80", "sens=0.80": "Sens. ≥ .80", f"acc={acc}": "Acc. ≈ "+acc[1:],
            "tau=0.50": "Cutoff .50", "youden_max": "Max. J", f"youden_aligned_J{j}": "J ≈ "+j[1:]}


def threshold_matrix(data):
    s = Sheet(167)
    for j, ds in enumerate(DATASETS):
        d = data[ds]
        x = 3 + j*260
        s.head(x, 8, "(a) DDI sensitivity gap (pp)" if not j else "(b) PAD-UFES-20 specificity gap (pp)")
        s.line(x, 17, x+247, 17)
        s.left(x, 27, "Inner rule", bold=True)
        for i, model in enumerate(M):
            s.text(x+70+i*32, 27, model, bold=True)
        for k, (name, label) in enumerate(rules(ds).items()):
            y = 43+16*k
            s.left(x, y, label, bold=k == 0)
            for i, model in enumerate(M):
                col = x+70+i*32
                value = 100*d["policies"][name][model]["point"]
                s.box(col-15.5, y-7.4, 31, 14.8, shade(value, 30))
                s.text(col, y, signed(value, 1), bold=k == 0)
        s.line(x, 134, x+247, 134)
        s.text(x+123, 145, "FST V–VI minus I–II" if not j else "Age ≥65 minus <50 years", color=SECONDARY)
    s.text(257, 159, "Orange indicates a negative difference. Blue indicates a positive difference. Color intensity increases to 30 pp.",
           color=SECONDARY)
    return s

def allocation(data):
    """A separate column per allocation avoids implying a time trend."""
    s = Sheet(203)
    for j, ds in enumerate(DATASETS):
        base = j*260
        s.head(4+base, 8, ("(a) DDI" if not j else "(b) PAD-UFES-20") + " across ten splits")
        s.line(base+4, 17, base+250, 17)
        rows = data[ds]["allocations"]
        for i, (field, models, title) in enumerate([("gap", CORE, "Signed gap (pp)"),
                                                   ("signed_change", CORE[1:], "Gap change from M1 (pp)")]):
            top, bottom = (38, 91) if i == 0 else (126, 179)
            s.left(base+4, top-11, title, bold=True)
            low, high = ((-40, 20) if i == 0 else (-20, 50))
            ticks = (-40, -20, 0, 20) if not i else (-20, 0, 20, 40)
            for tick in ticks:
                y = span(tick, bottom, top, low, high)
                s.line(base+25, y, base+250, y, LIGHT if tick else SECONDARY, .52 if tick else .8)
                s.text(base+20, y, signed(tick, 0, False), "right")
            for idx in range(1, 11):
                x = base+36+22.5*(idx-1)
                s.text(x, bottom+9, idx, bold=idx == 1)
                if idx == 1:
                    s.box(x-11, top-3, 22, bottom-top+6, "#EAF1F5")
                for k, m in enumerate(models):
                    record, = [r for r in rows if r["split"] == idx and r["model"] == m]
                    dy = span(record[field]*100, bottom, top, low, high)
                    s.mark(x+(k-(len(models)-1)/2)*6.65, dy, m, size=4.7)
    for i, m in enumerate(CORE):
        s.mark(65+50*i, 197, m, 5.3)
        s.left(72+50*i, 197, m)
    s.left(216, 197, "Split 1 is the primary analysis. Each split refits all three models.", color=SECONDARY)
    return s


def spectrum(data):
    s = Sheet(220)
    for j, ds in enumerate(DATASETS):
        d = data[ds]
        x = 3+j*260
        s.head(x, 8, "(a) DDI sensitivity gap (pp)" if not j else "(b) PAD-UFES-20 specificity gap (pp)")
        s.line(x, 17, x+247, 17)
        if ds == "ddi":
            arms = [("All", None), ("Shared", "shared"), ("No MF", "shared_without_mf")]
        else:
            arms = [("All", None), ("Fixed mix", "standardized"), ("SEK only", "sek")]
        s.left(x, 27, "Sample", bold=True)
        s.text(x+134, 27, "Difference and 95% CI", bold=True)
        s.text(x+229, 27, "Gap", bold=True)
        s.line(x, 35, x+247, 35, lw=.45)
        axis = (x+79, x+208, -50, 30)
        s.axis(axis, 37, 181, (-40, -20, 0, 20))
        for i, m in enumerate(CORE):
            y = 47+49*i
            s.left(x, y+14, m, bold=True)
            for k, (label, arm) in enumerate(arms):
                s.left(x+23, y+14*k, label)
                est = d["models"][m]["gap"] if arm is None else d["spectrum"][arm]["gaps"][m]
                s.interval(y+14*k, axis, est, m, hollow=(k != 0))
                s.text(x+229, y+14*k, percent(est["point"]))
            if i < 2:
                s.line(x, y+38, x+247, y+38, LIGHT, .58)
    ddi, pad = data["ddi"]["spectrum"], data["pad"]["spectrum"]
    a = ddi["shared"]
    n = pad["counts"][">=65"]["NEV"]
    valid = pad["standardized"]["gaps"]["M4a"]["valid"]
    s.text(126, 202, f"Shared diagnoses cover {a['n_low']} and {a['n_high']} malignant images.")
    s.text(126, 214, "No MF excludes mycosis fungoides from this subset.")
    s.text(386, 202, f"The fixed mix weights nevi at {pad['nev_weight']:.1%} in each group.")
    s.text(386, 214, f"Patients ≥65 had {n} nevi. {valid:,} draws were valid.")
    return s


def interventions(data):
    s = Sheet(345)
    label = {"A1": "Reweight", "A2": "Group DRO", "A3": "Gap penalty"}
    for j, ds in enumerate(DATASETS):
        y = 163*j
        s.head(4, y+8, "(a) DDI" if j == 0 else "(b) PAD-UFES-20")
        s.text(510, y+8, "Change from the corresponding reference model", "right", color=SECONDARY)
        s.rule(y+17)
        s.left(4, y+26, "Reference", bold=True)
        s.left(53, y+26, "Method", bold=True)
        s.text(166, y+26, "AUC change", bold=True)
        s.text(263, y+26, "Lower CI", bold=True)
        s.text(334, y+26, "Margin (× 0.01)", bold=True)
        s.text(444, y+26, "Signed gap change (pp)", bold=True)
        s.rule(y+34, lw=.45)
        a, b = (114, 229, -.1, .05), (388, 505, -20, 25)
        s.axis(a, y+36, y+147, (-.10, -.05, 0, .05), n=2)
        s.axis(b, y+36, y+147, (-20, -10, 0, 10, 20))
        ref = span(-.02, *a)
        s.line(ref, y+36, ref, y+147, pal.RED, .85, "--")
        cmp = data[ds]["comparisons"]
        for i, (name, item) in enumerate([*cmp["training"].items(), *cmp["fusion"].items()]):
            yy = y+43+13.7*i
            model = item["reference"]
            method = label[name.split("_")[1]] if "_" in name else "Add M2"
            if i in (3, 6):
                s.line(4, yy-7, 510, yy-7, LIGHT, .6)
            s.left(4, yy, model, bold=True)
            s.left(53, yy, method)
            auc = item["auc_change"]
            s.interval(yy, a, auc, model, scale=1)
            s.text(263, yy, signed(auc["ci95"][0], 4))
            met = [str(i) for i in (1, 2, 3) if auc["ni"][f"0.0{i}"]]
            s.text(334, yy, ",  ".join(met) if met else "None")
            s.interval(yy, b, item["signed_change"], model)
    s.rule(324)
    s.text(257, 336, "Listed margins satisfy lower 95% bound for AUC change > −margin. The dashed line marks −0.02.",
           color=SECONDARY)
    return s


def dro(data):
    """Separate group-specific changes from signed and unsigned disparities."""
    d = data["pad"]
    old, new = "M4b", "M4b_A2_GroupDRO"
    cmp = d["comparisons"]["training"][new]
    a, b = d["models"][old], d["models"][new]
    s = Sheet(153)
    s.head(4, 8, "PAD-UFES-20 specificity before and after Group DRO with ViT-B/16 features")
    s.rule(17)
    s.left(4, 26, "Age (years)", bold=True)
    s.text(92, 26, "M4b", bold=True)
    s.text(157, 26, "Group DRO", bold=True)
    s.text(302, 26, "Paired change (percentage points)", bold=True)
    s.text(457, 26, "Change [95% band]", bold=True)
    s.rule(34, lw=.45)
    limits = (202, 398, -12, 18)
    s.axis(limits, 36, 87, (-10, -5, 0, 5, 10, 15))
    for i, g in enumerate(d["groups"]):
        yy = 46+16*i
        s.left(4, yy, GROUPS["pad"][i], bold=True)
        for x, model in ((92, a), (157, b)):
            gr = model["groups"][g]
            s.text(x, yy, f"{gr['correct']}/{gr['n']}")
        c = cmp["changes"][g]
        s.interval(yy, limits, c, "M4b", key="simultaneous95")
        l, h = c["simultaneous95"]
        s.text(457, yy, f"{percent(c['point'])} [{percent(l)}, {percent(h)}]")
    s.rule(104)
    for i, (label, key) in enumerate((("Signed difference (pp)", "gap"), ("Three-group range (pp)", "range"),
                                       ("Pooled AUC", "auc"))):
        x = 85+171*i
        s.text(x, 116, label, bold=True)
        values = [z[key]["point"] for z in (a, b)]
        text = "  to  ".join(f"{z:.3f}" if i == 2 else signed(100*z, 1, i == 0) for z in values)
        s.text(x, 135, text, size=11)
    return s

def demographic(data):
    s = Sheet(215)
    groups = [
        (("M4a", "Image only"), ("D2_ImagePlusTrueFST", "Image + recorded FST"),
         ("D3_ImagePlusAutoFST", "Image + estimated FST"), ("D4_PCAInteraction", "Image + interactions")),
        tuple((m + suffix, label) for m in ("M4a", "M4b") for suffix, label in
              (("", "Image only"), ("_D2_ImagePlusAge", "Image + age"), ("_D4_PCAInteraction", "Image + interactions"))),
    ]
    for i, ds in enumerate(DATASETS):
        d = data[ds]
        x = i*260+3
        name = ("(a) DDI sensitivity", "(b) PAD-UFES-20 specificity")[i]
        s.head(x, 8, name)
        s.line(x, 17, x+247, 17)
        s.left(x, 27, "Features", bold=True)
        s.text(x+130, 27, "AUC", bold=True)
        s.text(x+197, 27, "Signed gap (pp)", bold=True)
        s.line(x, 35, x+247, 35, lw=.5)
        bounds = (x+158, x+244, -40, 30)
        s.axis(bounds, 36, 157, (-40, -20, 0, 20))
        for j, (key, label) in enumerate(groups[i]):
            model = "M4a" if not i else key[:3]
            y = 49+j*19
            if i and j == 3:
                s.line(x, y-10, x+247, y-10, LIGHT, .67)
            s.left(x, y, model, bold=True)
            s.left(x+24, y, label)
            r = d["models"][key]
            s.text(x+130, y, f"{r['auc']['point']:.3f}")
            s.interval(y, bounds, r["gap"], model, hollow="Image only" not in label)
        m = d["models"]["D1_DemoOnly" if not i else "D1_AgeOnly"]
        if i == 0:
            s.left(x, 134, f"FST alone gives AUC {m['auc']['point']:.3f}.", color=SECONDARY)
            s.left(x, 148, "FST alone flags no malignancy.", color=SECONDARY)
        s.line(x, 177, x+247, 177)
        if i == 0:
            assert m["sensitivity"] == 0 and m["specificity"] == 1
            s.text(x+124, 189, "FST denotes the Fitzpatrick skin type.")
            s.text(x+124, 203, "The FST classifier was fitted on training folds.")
        else:
            s.text(x+124, 189, f"Age alone gives AUC {m['auc']['point']:.3f} and a gap of {percent(m['gap']['point'])} pp.")
            s.text(x+124, 203, "Age inputs include age in years and an age band.")
    return s


def calibration(data):
    s = Sheet(217)
    for j, ds in enumerate(DATASETS):
        cal = data[ds]["calibration"]
        base = 260*j
        s.head(base+4, 8, "(a) DDI, M4a with Group DRO" if not j else "(b) PAD-UFES-20, M4b with Group DRO")
        s.line(base+4, 17, base+250, 17)
        for k, (tag, model, label) in enumerate((("raw", "M1", "Unscaled"), ("temperature", "M4a", "Scaled"))):
            v = cal[tag]
            x0, y0, side = base+25+127*k, 39, 95
            y1 = y0 + side
            s.text(x0+side/2, 28, label, bold=True)
            for t in (0, .5, 1):
                x = x0 + side * t
                y = y1 - side * t
                s.line(x, y0, x, y1, LIGHT if t else RULE, .55)
                s.line(x0, y, x0+side, y, LIGHT if t else RULE, .55)
                s.text(x, y1+9, f"{t:.1f}")
                s.text(x0-5, y, f"{t:.1f}", "right")
            s.line(x0, y1, x0+side, y0, SECONDARY, .76, "--")
            for cell in v["bins"]:
                xx = x0 + side * cell["mean"]
                yy = y1 - side * cell["frequency"]
                s.mark(xx, yy, model, 4.75, open_marker=not k, shape=("o", "^")[k])
            s.text(x0+side/2, 160, f"Brier score   {v['brier']:.4f}")
            s.text(x0+side/2, 174, f"ECE   {v['ece10']:.4f}")
    s.rule(185)
    s.text(257, 195, "Each point plots the observed malignant fraction against the mean prediction. The diagonal marks perfect calibration.")
    s.text(257, 209, "Bins with fewer than five cases are pooled for display. Expected calibration error (ECE) uses the ten original bins.")
    return s


def preprocessing(data):
    prep = {(z["model"], z["candidate"], z["metric"]): z
            for z in data["ddi"]["preprocessing"]["contrasts"] if z["reference"] == "P0"}
    s = Sheet(165)
    s.head(4, 8, "DDI preprocessing relative to unmodified images (P0)")
    s.rule(17)
    s.left(4, 26, "Model", bold=True)
    s.left(44, 26, "Preprocessing", bold=True)
    s.text(207, 26, "AUC change", bold=True)
    s.text(290, 26, "Holm p", bold=True)
    s.text(394, 26, "Sensitivity gap change (pp)", bold=True)
    s.text(490, 26, "Holm p", bold=True)
    s.rule(34, lw=.45)
    a, b = (151, 260, -.08, .08), (325, 458, -30, 40)
    s.axis(a, 36, 128, (-.08, -.04, 0, .04, .08), n=2)
    s.axis(b, 36, 128, (-20, 0, 20, 40))
    for i, m in enumerate(("M2", "M4a")):
        for j, label in enumerate(("Artifact removal", "P1 + lightness stretch", "P1 + augmentation")):
            y = 45 + i*47 + j*15
            s.left(4, y, m, bold=True)
            s.left(44, y, f"P{j+1}   {label}")
            for metric, limits, x, factor in (("auc", a, 290, 1), ("gap", b, 490, 100)):
                item = prep[m, f"P{j+1}", metric]
                s.interval(y, limits, item, m, scale=factor)
                s.text(x, y, prob(item["p_holm"]))
        if i == 0:
            s.line(4, y+8, 510, y+8, LIGHT)
    s.rule(147)
    s.text(257, 157, "Holm adjustment covers six arm pairs per model and endpoint. Only contrasts against P0 are shown.",
           color=SECONDARY)
    return s

def tradeoff(data):
    """Compare discrimination and both error rates on the pooled outer predictions."""
    s = Sheet(255)
    for j, ds in enumerate(DATASETS):
        y = 120*j
        d = data[ds]
        s.head(4, y+8, f"({chr(97+j)}) {NAMES[ds]}")
        s.text(510, y+8, f"{d['n']:,} " + ("images" if j == 0 else "lesions"), "right")
        s.rule(y+17)
        s.left(4, y+26, "Model", bold=True)
        for x, label in ((106, "Pooled AUC and 95% CI"), (202, "AUC"), (254, "Same-fold"), (303, "FNR"),
                         (349, "FPR"), (397, "BAcc"), (445, "J"), (491, "Brier")):
            s.text(x, y+26, label, bold=True)
        s.rule(y+34, lw=.45)
        axis = (45, 170, .45, 1)
        s.axis(axis, y+36, y+107, (.5, .6, .7, .8, .9, 1.), n=1, zero=.5)
        for i, m in enumerate(M):
            yy = y+42+11.9*i
            item = d["models"][m]
            r = d["rules"][MAIN][m]
            s.left(4, yy, m, bold=True)
            s.interval(yy, axis, item["auc"], m, scale=1)
            values = (item["auc"]["point"], item["within_fold_auc"]["point"], 1-r["sens"], 1-r["spec"],
                      r["bacc"], r["youden"], item["brier"])
            for x, v in zip((202, 254, 303, 349, 397, 445, 491), values):
                s.text(x, yy, f"{v:.3f}")
    s.text(257, 248, "The same-fold AUC compares only positive and negative cases scored by the same fitted model.", color=SECONDARY)
    return s


def matched(data):
    """Results against the primary and matched controls, keeping each reference explicit."""
    s = Sheet(228)
    d = data["pad"]
    s.head(4, 8, "PAD-UFES-20 comparisons with alternative reference models")
    s.rule(17)
    s.left(4, 26, "Strategy", bold=True)
    s.left(100, 26, "Reference", bold=True)
    s.text(249, 26, "AUC change", bold=True)
    s.text(325, 26, "Estimate", bold=True)
    s.text(407, 26, "Gap change (pp)", bold=True)
    s.text(490, 26, "Holm p", bold=True)
    s.rule(34, lw=.45)
    a = (198, 301, -.02, .04)
    b = (354, 460, -20, 20)
    s.axis(a, 36, 190, (-.02, 0., .02, .04), n=2)
    s.axis(b, 36, 190, (-20, -10, 0, 10, 20))
    rows = (
        ("M2 + M4a", "fusion", "M2+M4a", "M4a"),
        ("M2 + M4a", "fusion_scaled", "M2+M4a", "Scaled M4a"),
        ("M2 + M4b", "fusion", "M2+M4b", "M4b"),
        ("M2 + M4b", "fusion_scaled", "M2+M4b", "Scaled M4b"),
        ("M4a + age", "demographic", "M4a_D2_ImagePlusAge", "M4a"),
        ("M4a + age", "demographic_scaled", "M4a_D2_ImagePlusAge", "Scaled M4a"),
        ("M4b + age", "demographic", "M4b_D2_ImagePlusAge", "M4b"),
        ("M4b + age", "demographic_scaled", "M4b_D2_ImagePlusAge", "Scaled M4b"),
        ("M4b Group DRO", "training", "M4b_A2_GroupDRO", "M4b"),
        ("M4b Group DRO", "dro_vs_pooled", "M4b_A2_GroupDRO", "Adam, equal images"),
        ("M4b Group DRO", "dro_vs_fixed", "M4b_A2_GroupDRO", "Adam, equal groups"))
    for i, (label, block, model, name) in enumerate(rows):
        y = 44+13.8*i
        result = d["comparisons"][block][model]
        ref = result["reference"].split("_")[0]
        if i in (2, 4, 6, 8):
            s.line(4, y-7, 510, y-7, LIGHT)
        s.left(4, y, label)
        s.left(100, y, name)
        hollow = name != ref
        s.interval(y, a, result["auc_change"], ref, scale=1, hollow=hollow)
        s.text(325, y, signed(result["auc_change"]["point"], 3))
        s.interval(y, b, result["signed_change"], ref, hollow=hollow)
        s.text(490, y, prob(result["signed_change"]["p_holm"]))
    s.rule(207)
    s.text(257, 218, "Open markers denote matched controls. Holm p refers to the signed change in the specificity gap.", color=SECONDARY)
    return s


def mixture(data):
    """A one-column figure with a zero-based quantitative scale."""
    d = data["pad"]
    s = Sheet(146, SINGLE)
    s.head(4, 8, "Benign PAD-UFES-20 lesions by age")
    s.rule(17)
    s.left(4, 27, "Age (years)", bold=True)
    s.text(127, 27, "Nevi / all benign lesions", bold=True)
    s.text(224, 27, "Nevi", bold=True)
    for i, g in enumerate(d["groups"]):
        counts = d["spectrum"]["counts"][g]
        nev = counts["NEV"]
        total = nev + counts["SEK"]
        assert total == d["counts"][g]["eligible"]
        yy = 45+i*22
        s.left(4, yy, GROUPS["pad"][i], bold=True)
        s.box(59, yy-6, 130, 12, "#DCE4E8")
        s.box(59, yy-6, 130*nev/total, 12, pal.BLUE)
        s.text(224, yy, f"{nev}/{total}")
    for i in (0, .5, 1):
        xx = 59+130*i
        s.line(xx, 98, xx, 102)
        s.text(xx, 109, f"{i:.0%}")
    s.line(59, 98, 189, 98)
    s.rule(119)
    s.text(s.w/2, 133, "Blue denotes nevi. Gray denotes seborrheic keratoses.")
    return s


def measures(data):
    """Present signed changes and the two inequivalent unsigned summaries side by side."""
    s = Sheet(234)
    rows = [
        ("ddi", "M4a", "baseline"), ("ddi", "M4b", "baseline"), ("ddi", "M4a_FairCal", "proxy"),
        ("pad", "M3a", "baseline"), ("pad", "M3b", "baseline"), ("pad", "M4a", "baseline"),
        ("pad", "M4b", "baseline"), ("pad", "M4b_A2_GroupDRO", "training"), ("pad", "M2+M4a", "fusion"),
    ]
    s.head(4, 8, "Signed and unsigned changes in group differences (percentage points)")
    s.rule(17)
    s.left(4, 26, "Dataset", bold=True)
    s.left(48, 26, "Strategy", bold=True)
    s.text(154, 26, "Ref.", bold=True)
    axes = [(180, 277, -70, 70), (297, 393, -70, 70), (411, 507, -70, 70)]
    for a, label in zip(axes, ("Signed change", "Absolute reduction", "Range reduction")):
        s.text((a[0]+a[1])/2, 26, label, bold=True)
        s.axis(a, 36, 190, (-60, -30, 0, 30, 60))
    s.rule(34, lw=.45)
    for j, (ds, model, block) in enumerate(rows):
        y = 45+j*17
        d = data[ds]["comparisons"][block][model]
        col = model[-3:] if "+" in model else model.split("_")[0]
        s.left(4, y, "DDI" if ds == "ddi" else "PAD")
        s.left(48, y, {"M4a_FairCal": "M4a proxy", "M4b_A2_GroupDRO": "M4b Group DRO"}.get(model, model))
        s.text(154, y, d["reference"])
        if j in (3, 7):
            s.line(4, y-8.5, 510, y-8.5, LIGHT)
        for k, field in enumerate(("signed_change", "absolute_reduction", "range_reduction")):
            s.interval(y, axes[k], d[field], col, key="ci95" if not k else "projected95")
    s.rule(205)
    s.text(257, 215, "Positive values in the reduction columns indicate smaller disparities. Signed change records direction.")
    s.text(257, 228, "The first interval uses bootstrap percentiles. The other two project simultaneous 95% bands for each comparison.")
    return s

def model_map(data, zh=None):
    s = Sheet(193, font=zh)
    s.head(4, 8, "六个基准模型共用同一队列的外折划分" if zh else "Six models share the same outer folds within each dataset")
    s.rule(17)
    for x, title in zip((4, 69, 264, 418), (("编号", "从图像提取的特征", "训练的分类器", "内折调参") if zh else
                                             ("Model", "Image representation", "Fitted classifier", "Inner search"))):
        s.left(x, 28, title, bold=True)
    s.rule(37, lw=.5)
    names = (["RGB 和 HSV 的全局统计量（24 维）", "M1 加中心与周围的对比（36 维）",
              "与 M2 相同的 36 维特征", "与 M2 相同的 36 维特征",
              "冻结的 ResNet-50（2,048 维）", "冻结的 ViT-B/16（768 维）"] if zh else
             ["Global RGB and HSV statistics (24)", "M1 plus center-to-surround contrast (36)",
              "The same 36 features as M2", "The same 36 features as M2",
              "Frozen ResNet-50 (2,048)", "Frozen ViT-B/16 (768)"])
    logistic = "逻辑回归" if zh else "Logistic regression"
    for i, m in enumerate(M):
        yy = 49+i*19
        s.mark(9, yy, m)
        s.left(18, yy, m, bold=True)
        s.left(69, yy, names[i])
        s.arrow(236, yy, 254, yy)
        method = ({"M3a": "随机森林", "M3b": "径向基核支持向量机"} if zh else
                  {"M3a": "Random forest", "M3b": "RBF support vector machine"})
        s.left(264, yy, method.get(m, logistic))
        options = {"M3a": ("4 种深度 × 2 种叶大小", "4 depths × 2 leaf sizes"), "M3b": ("4 个 C 值", "4 values of C")}
        s.left(418, yy, options.get(m, ("7 个 C 值", "7 values of C"))[0 if zh else 1])
        if i in (1, 3):
            s.line(4, yy+9, 510, yy+9, LIGHT)
    s.rule(155)
    text = ("DDI 每张图像计一次。PAD 对同一病灶的多张图像取预测概率的算术平均。" if zh else
            "DDI contributes one score per image. PAD averages the scores across all images of a lesion.")
    s.text(257, 166, text)
    s.text(257, 181, "在内折预测上选阈值，所有组共用该模型在这一外折的阈值。" if zh else
           "Each model uses one cutoff across groups within an outer fold. Inner predictions determine that cutoff.")
    return s

def refits(data):
    s = Sheet(200)
    labels = (("M4b_A2_GroupDRO", "M4b", "M4b Group DRO vs. M4b"), ("M2+M4a", "M4a", "M2 + M4a vs. M4a"))
    for i, (model, m, description) in enumerate(labels):
        x = 90+214*i
        s.mark(x, 9, m)
        s.left(x+8, 9, description, bold=True, size=10)
    s.rule(19)
    metrics = (("delta_auc", "Change in AUC", -.02, .03, (-.02, 0., .03)),
               ("range_reduction", "Range reduction (pp)", -5., 15., (-5, 0, 15)),
               ("worst_gain", "Worst-group gain (pp)", -5., 10., (-5, 0, 10)))
    rows = data["pad"]["allocations"]
    for i, (field, title, lo, hi, ticks) in enumerate(metrics):
        left = 29+172*i
        s.text(left+66, 31, title, bold=True)
        for tick in ticks:
            yy = span(tick, 154, 49, lo, hi)
            s.line(left, yy, left+133, yy, LIGHT if tick else SECONDARY, .53 if tick else .82)
            s.text(left-4, yy, signed(tick, 0 if i else 2, False), "right")
        for j in range(10):
            x = left + 6 + j*13.4
            if j == 0:
                s.box(x-6.6, 45, 13.2, 113, "#EAF1F5")
            s.text(x, 165, j+1, bold=(j == 0))
            for k, (model, m, _) in enumerate(labels):
                r, = [v for v in rows if v["model"] == model and v["split"] == j+1]
                assert r["reference"] == m
                y = span(r[field]*(1 if not i else 100), 154, 49, lo, hi)
                s.mark(x + (k-.5)*6.55, y, m, 4.7)
    s.rule(178)
    s.text(257, 190, "Each column compares the same PAD patients under one five-fold allocation. Split 1 is the primary analysis.")
    return s


PLOTS = (
    ("fig01_cohorts", cohorts), ("fig02_validation", nested), ("fig03_models", model_map),
    ("fig04_performance", tradeoff), ("fig05_primary", primary), ("fig06_paired", versus_baseline),
    ("fig07_reclassified", errors), ("fig08_thresholds", threshold_matrix), ("fig09_allocations", allocation),
    ("fig10_diagnoses", mixture), ("fig11_spectrum", spectrum), ("fig12_interventions", interventions),
    ("fig13_group_dro", dro), ("fig14_input", demographic), ("fig15_controls", matched),
    ("fig16_refits", refits), ("fig17_calibration", calibration), ("fig18_preprocessing", preprocessing),
    ("fig19_disparities", measures),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--font", default="Times New Roman", help="Installed serif face, including bold")
    parser.add_argument("--font-dir", type=Path, help="Directory with licensed fonts, if needed")
    parser.add_argument("--chinese-font", help="Also create the three Chinese diagrams using this font")
    parser.add_argument("--formats", choices=("pdf", "svg", "png", "slides"), nargs="+",
                        default=("pdf", "svg", "png", "slides"))
    args = parser.parse_args()
    setup(args.font, args.chinese_font, args.font_dir)
    raw = args.results.read_bytes()
    data = json.loads(raw)
    if data["protocol"]["replicates"] != 50_000 or data["protocol"]["seed"] != 42:
        raise ValueError("Unexpected analysis settings")
    folder = args.out
    folder.mkdir(exist_ok=True, parents=True)
    meta = {"data_sha256": hashlib.sha256(raw).hexdigest(), "font": args.font, "chinese_font": args.chinese_font,
            "figures": {}}
    for i, (name, draw) in enumerate(PLOTS):
        meta["figures"][name] = draw(data).save(folder, name, args.formats)
        if args.chinese_font and i < 3:
            zh = name+"_zh"
            meta["figures"][zh] = draw(data, args.chinese_font).save(folder, zh, args.formats)
        print(name, flush=True)
    (folder/"figure_index.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
