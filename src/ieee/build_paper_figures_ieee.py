"""Build IEEE TMI / conference-grade paper figures Fig01–Fig09 (PDF only in paper dirs).

Design standard (aligned with paper-figures skill & IEEE TMI/Transactions guidelines):
- 1:1 final printed-point sizing (SINGLE = 251.06 pt, WIDTH = 514.07 pt).
- Strictly ZERO green/teal; unified 2-hue + slate semantic palette across ALL 9 figures:
    NAVY    = #1B365D (tint #EDF2F7): reference group (FST I-II / <50 yr), Outer Train,
                                      strict Stage 1, NEV, deep backbones & M2+M4a fusion
    CRIMSON = #B22222 (tint #FBF0F0): risk endpoint (FST V-VI / >=65 yr), Held-out Test,
                                      retrospective Stage 2-3, SEK, malignancy prev.,
                                      M4b+Group DRO fairness opt.
    SLATE   = #2B343C (tint #F4F5F7): neutral frame, handcrafted baselines, Inner Val,
                                      benign biopsy rate
- Grayscale-safe redundant encoding (distinct marker shapes & solid/dashed lines).
- Forest plots (Fig05, Fig07): NO crossing diagonal lines, alternating row bands,
  80% reference line on Fig07, right-aligned exact endpoint gap G (pp) column.
- Fig08: High-information-density 2-panel single-column figure combining (a) slim
  benign diagnosis mix bars and (b) co-moving prevalence, M4b specificity & biopsy rate.
- Mandatory Sheet.check() zero-overlap/zero-clipping verification before saving.
- NEVER modifies outputs/paper_figures/ (used by PPT).
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "ieee"))

from sheet import SINGLE, WIDTH, Sheet, setup, span  # noqa: E402

# Unified green-free semantic palette (identical meaning across Fig01–Fig09)
NAVY = "#1B365D"
NAVY_TINT = "#EDF2F7"
CRIMSON = "#B22222"
CRIMSON_TINT = "#FBF0F0"
SLATE = "#2B343C"
SLATE_TINT = "#F4F5F7"
ROW_BAND = "#F6F7F9"
GRAY = "#4A5560"
GRID = "#DCE0E5"
INK = "#14181C"
WHITE = "#FFFFFF"

RES_JSON = ROOT / "outputs" / "ieee" / "results.json"
REFITS_CSV = ROOT / "outputs" / "ieee" / "tables" / "refits.csv"
CA_JSON = ROOT / "outputs" / "ieee" / "course_aligned" / "course_aligned_summary.json"
SG_JSON = ROOT / "outputs" / "ieee" / "skinguard_extension" / "skinguard_extension_results.json"

OUT_PAPER = ROOT / "deliverables" / "ieee" / "paper" / "figures"
OUT_OVERLEAF = (
    ROOT
    / "deliverables"
    / "ieee"
    / "Auditing_Skin_Tone_and_Age_Errors_at_Fixed_Clinical_Thresholds"
    / "figures"
)
PREVIEW_DIR = Path(
    r"C:\Users\小草\.gemini\antigravity\brain\7b7bdb4f-2e96-4b60-ba0d-850a51bb38b4\scratch\ieee_figs_preview"
)


def box(
    s: Sheet,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str = WHITE,
    ec: str = SLATE,
    lw: float = 0.65,
    ls: str = "-",
    accent_left: str | None = None,
    accent_w: float = 2.6,
    z: int = 2,
) -> None:
    s.ax.add_patch(
        Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z)
    )
    if accent_left is not None:
        s.ax.add_patch(
            Rectangle((x, y), accent_w, h, facecolor=accent_left, edgecolor="none", zorder=z + 0.2)
        )


def arrow(
    s: Sheet,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = SLATE,
    lw: float = 0.72,
    ls: str = "-",
    scale: float = 6.5,
) -> None:
    s.ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops={
            "arrowstyle": "-|>",
            "lw": lw,
            "ls": ls,
            "color": color,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": scale,
            "joinstyle": "miter",
        },
        zorder=3,
    )


# ==============================================================================
# Fig01: CONSORT-style Symmetric Cohort Inclusion Flowchart (Double-column)
# ==============================================================================
def fig01_cohorts(res: dict) -> Sheet:
    s = Sheet(height=192, width=WIDTH)

    xs = (8.0, 266.0)
    box_w, exc_w, gap = 148.0, 80.0, 12.0
    y_head = 9.0
    y_r1, h_r1 = 21.0, 23.0
    y_r2, h_r2 = 64.0, 25.0
    y_r3, h_r3 = 109.0, 24.0
    y_rail, y_arrow_end = 144.0, 154.0
    y_gl, y_bar, h_bar = 161.5, 168.5, 6.8

    raw_ddi = res["ddi"]["screen"]["screen"]["n_images"]
    n_ddi = res["ddi"]["n"]
    ddi_excl = raw_ddi - n_ddi

    pad_c = res["pad"]["cohort"]
    pad_raw = pad_c["raw_images"]
    pad_ack = pad_c["ack_images"]
    pad_dup = pad_c["duplicate_exclusions"]["post_ack"]
    pad_ov = pad_c["overall"]
    pad_age = pad_c["age_cohort"]
    pad_drop = pad_c["excluded_for_age_conflict"]

    specs = [
        (
            xs[0],
            "(a) DDI Cohort (Image-Level)",
            NAVY,
            NAVY_TINT,
            f"Raw Images\nn = {raw_ddi}",
            f"Excluded: {ddi_excl}\n(4 dup. pairs)",
            f"Included: {n_ddi} images\n(166 mal. / 485 ben.)",
            "No patient ID in release\nImage-level splits only",
            "Sensitivity Denominator: 166 Malignant",
            [("FST I–II", 45, 204), ("III–IV", 73, 240), ("V–VI", 48, 207)],
        ),
        (
            xs[1],
            "(b) PAD-UFES-20 Cohort (Patient-Level)",
            CRIMSON,
            CRIMSON_TINT,
            f"Raw Images\nn = {pad_raw:,}",
            f"Excluded: {pad_ack + pad_dup}\n({pad_ack} ACK, {pad_dup} dup.)",
            f"Included: {pad_ov['lesions']:,} lesions\n({pad_ov['images']:,} imgs, {pad_ov['patients']} pts)",
            f"Age conflict: {pad_drop['patients']} pts\n({pad_drop['lesions']} lesions excluded*)",
            f"Specificity Denominator: {pad_age['benign_lesions']} Benign",
            [("<50 yr", 180, 284), ("50–64 yr", 109, 422), ("≥65 yr", 115, 518)],
        ),
    ]

    for (x, heading, accent, tint, r1_txt, ex1_txt, r2_txt, ex2_txt, r4_txt, bars) in specs:
        s.left(x, y_head, heading, bold=True, size=8.6, color=INK)
        xm, xe = x, x + box_w + gap
        cx = xm + box_w / 2

        box(s, xm, y_r1, box_w, h_r1, fc=WHITE, ec=SLATE, lw=0.65)
        s.text(cx, y_r1 + h_r1 / 2, r1_txt, size=7.0, color=INK)

        mid_ex1 = y_r1 + h_r1 + 10.0
        arrow(s, cx, y_r1 + h_r1, cx, y_r2, SLATE, lw=0.72)
        arrow(s, cx, mid_ex1, xe, mid_ex1, GRAY, lw=0.65)
        box(s, xe, mid_ex1 - 9.5, exc_w, 19.0, fc=WHITE, ec=GRAY, lw=0.55, ls="--")
        s.text(xe + exc_w / 2, mid_ex1, ex1_txt, size=6.1, color=GRAY)

        box(s, xm, y_r2, box_w, h_r2, fc=WHITE, ec=SLATE, lw=0.7, accent_left=accent, accent_w=2.5)
        s.text(cx + 1.0, y_r2 + h_r2 / 2, r2_txt, size=7.0, bold=True, color=INK)

        mid_ex2 = y_r2 + h_r2 + 10.0
        arrow(s, cx, y_r2 + h_r2, cx, y_r3, SLATE, lw=0.72)
        arrow(s, cx, mid_ex2, xe, mid_ex2, GRAY, lw=0.65)
        box(s, xe, mid_ex2 - 9.5, exc_w, 19.0, fc=WHITE, ec=GRAY, lw=0.55, ls="--")
        s.text(xe + exc_w / 2, mid_ex2, ex2_txt, size=6.0, color=GRAY)

        box(s, xm, y_r3, box_w, h_r3, fc=tint, ec=accent, lw=0.75, accent_left=accent, accent_w=2.5)
        s.text(cx + 1.0, y_r3 + h_r3 / 2, r4_txt, size=6.9, bold=True, color=accent)

        s.line(cx, y_r3 + h_r3, cx, y_rail, SLATE, 0.65)
        bw, bgap = 74.0, 9.0
        for i, (gl, el, tot) in enumerate(bars):
            bx = x + i * (bw + bgap)
            bcx = bx + bw / 2
            s.line(cx, y_rail, bcx, y_rail, SLATE, 0.6)
            arrow(s, bcx, y_rail, bcx, y_arrow_end, SLATE, lw=0.6)
            s.text(bcx, y_gl, gl, size=6.8, bold=True, color=INK)
            s.ax.add_patch(
                Rectangle((bx, y_bar), bw, h_bar, facecolor="#E7EAEE", edgecolor=GRID, lw=0.45, zorder=1)
            )
            s.ax.add_patch(
                Rectangle((bx, y_bar), bw * (el / tot), h_bar, facecolor=accent, edgecolor="none", zorder=2)
            )
            s.text(bcx, y_bar + h_bar + 7.2, f"{el} / {tot}", size=6.7, color=GRAY)

    return s


# ==============================================================================
# Fig02: Nested CV Schematic with Visual Focus on Held-Out Test (Double-column)
# ==============================================================================
def fig02_nested_cv() -> Sheet:
    s = Sheet(height=162, width=WIDTH)

    s.left(6, 10, "(a) Outer 5-Fold Split (DDI: by image; PAD: by patient)", bold=True, size=8.4, color=INK)
    bx0, bw, bh, bgap, rgap = 46.0, 44.0, 11.5, 2.5, 3.8
    y0_out = 21.0
    for r in range(5):
        ry = y0_out + r * (bh + rgap)
        s.text(24, ry + bh / 2, f"Fold {r+1}", size=7.1, bold=(r == 0), color=INK if r == 0 else GRAY)
        for c in range(5):
            cx = bx0 + c * (bw + bgap)
            is_test = c == r
            fc = CRIMSON if is_test else (NAVY if r == 0 else "#E3E8EE")
            ec = SLATE if r == 0 else "#96A1AC"
            s.ax.add_patch(Rectangle((cx, ry), bw, bh, facecolor=fc, edgecolor=ec, lw=0.55, zorder=2))
            if r == 0:
                s.text(cx + bw / 2, ry + bh / 2, "Test" if is_test else "Train", size=6.2, bold=True, color=WHITE)
            elif is_test:
                s.text(cx + bw / 2, ry + bh / 2, "Test", size=5.8, color=WHITE)

    tr_right = bx0 + 5 * bw + 4 * bgap
    s.line(tr_right + 3, y0_out + bh / 2, tr_right + 14, y0_out + bh / 2, NAVY, 0.8)
    s.line(tr_right + 14, y0_out + bh / 2, tr_right + 14, 46.0, NAVY, 0.8)
    arrow(s, tr_right + 14, 46.0, 304.0, 46.0, NAVY, lw=0.8)

    ix0, ibw, ibh, ibgap, irgap = 306.0, 48.0, 11.5, 2.5, 3.8
    s.left(ix0, 10, "(b) Inner 4-Fold on Outer Train (Fold 1 shown)", bold=True, size=8.4, color=INK)
    y0_in = 21.0
    for r in range(4):
        ry = y0_in + r * (ibh + irgap)
        for c in range(4):
            cx = ix0 + c * (ibw + ibgap)
            is_val = c == r
            fc = SLATE if is_val else NAVY_TINT
            s.ax.add_patch(Rectangle((cx, ry), ibw, ibh, facecolor=fc, edgecolor=SLATE, lw=0.55, zorder=2))
            if r == 0:
                s.text(
                    cx + ibw / 2,
                    ry + ibh / 2,
                    "Val" if is_val else "Fit",
                    size=6.2,
                    bold=True,
                    color=WHITE if is_val else NAVY,
                )
            elif is_val:
                s.text(cx + ibw / 2, ry + ibh / 2, "Val", size=5.8, color=WHITE)

    yb, hb = 103.0, 30.0
    steps = [
        (306.0, 98.0, "1. Tune & Cutoff", "Min log-loss; Spec ≥ 80%", NAVY_TINT, NAVY),
        (414.0, 94.0, "2. Refit Outer Train", "Lock params & cutoff τ", SLATE_TINT, SLATE),
        (6.0, 146.0, "4. Pool 5 Out-of-Fold Splits", "1 unbiased prediction / case", NAVY_TINT, NAVY),
        (164.0, 130.0, "3. Score Held-Out Test", "Zero leakage (apply locked τ)", CRIMSON_TINT, CRIMSON),
    ]
    for x, w, t1, t2, fc, ac in steps:
        box(s, x, yb, w, hb, fc=fc, ec=ac, lw=0.72, accent_left=ac, accent_w=2.6)
        s.text(x + w / 2 + 1.0, yb + 10.0, t1, bold=True, size=7.0, color=ac if ac == CRIMSON else INK)
        s.text(x + w / 2 + 1.0, yb + 21.0, t2, size=6.2, color=GRAY)

    arrow(s, 355.0, y0_in + 4 * ibh + 3 * irgap + 2.0, 355.0, yb - 1.5, NAVY, lw=0.78)
    arrow(s, 404.0, yb + hb / 2, 412.5, yb + hb / 2, SLATE, lw=0.78)
    s.line(461.0, yb + hb, 461.0, 145.0, SLATE, 0.75)
    s.line(461.0, 145.0, 229.0, 145.0, SLATE, 0.75)
    arrow(s, 229.0, 145.0, 229.0, yb + hb + 1.5, CRIMSON, lw=0.78)
    arrow(s, 164.0, yb + hb / 2, 153.5, yb + hb / 2, NAVY, lw=0.78)

    ly = 89.0
    for lx, col, txt in ((306, NAVY, "Outer Train"), (372, CRIMSON, "Outer Test"), (434, SLATE, "Inner Val")):
        s.ax.add_patch(Rectangle((lx, ly - 3.0), 7.2, 6.0, facecolor=col, edgecolor=SLATE, lw=0.45, zorder=3))
        s.left(lx + 10.0, ly, txt, size=6.5, color=INK)

    return s


# ==============================================================================
# Fig03: Semantic Left-Stripe Model & Track Map (Double-column)
# ==============================================================================
def fig03_mainline_configurations() -> Sheet:
    s = Sheet(height=208, width=WIDTH)

    c1x, c1w = 8.0, 194.0
    c2x, c2w = 216.0, 138.0
    c3x, c3w = 368.0, 140.0

    headers = [
        (c1x, c1w, "(a) Base Modules & Models", "Shared 5 × 4 Nested CV", SLATE),
        (c2x, c2w, "(b) DDI Track (Skin Tone)", "Image-level; Sens. (166 mal.)", NAVY),
        (c3x, c3w, "(c) PAD Track (Age)", "Patient-level; Spec. (404 ben.)", CRIMSON),
    ]
    for hx, hw, htitle, hsub, hcol in headers:
        s.text(hx + hw / 2, 10.0, htitle, bold=True, size=8.0, color=INK)
        s.text(hx + hw / 2, 19.5, hsub, size=6.3, color=GRAY)
        s.line(hx, 25.0, hx + hw, 25.0, hcol, 1.0)

    s.line(209.0, 29.0, 209.0, 193.0, GRID, 0.6, style="--", z=1)
    s.line(361.0, 29.0, 361.0, 193.0, GRID, 0.6, style="--", z=1)

    base_models = [
        ("M1:", "Global Color LR", "RGB/HSV global stats (24-d) + L2 LogReg", SLATE),
        ("M2:", "Local Contrast Block", "M1 (24-d) + center contrast (12-d) = 36-d", SLATE),
        ("M3a:", "Random Forest", "36-d color/contrast + Random Forest", SLATE),
        ("M4a:", "Frozen ResNet-50", "ImageNet CNN (2048-d) + L2 LogReg", NAVY),
        ("M4b:", "Frozen ViT-B/16", "ImageNet ViT (768-d) + L2 LogReg", NAVY),
    ]
    bh, bgap, y0 = 26.0, 6.2, 31.0
    for i, (code, name, desc, ac) in enumerate(base_models):
        y = y0 + i * (bh + bgap)
        box(s, c1x, y, c1w, bh, fc=WHITE, ec=GRID if ac == SLATE else ac, lw=0.65, accent_left=ac, accent_w=2.6)
        s.left(c1x + 8.0, y + 9.0, f"{code} {name}", bold=True, size=7.0, color=INK)
        s.left(c1x + 8.0, y + 19.0, desc, size=6.1, color=GRAY)

    ddi_cfgs = [
        ("M1 — Color Baseline", "5×4 nested CV", SLATE, WHITE, "-"),
        ("M3a — Tabular RF", "5×4 nested CV", SLATE, WHITE, "-"),
        ("M4a — ResNet-50 Linear", "5×4 nested CV", NAVY, WHITE, "-"),
        ("M4b — ViT-B/16 Linear", "5×4 nested CV", NAVY, WHITE, "-"),
        ("Extension: SkinGuard", "Single 5-fold F/C/D/E → Fig. 4", CRIMSON, CRIMSON_TINT, "--"),
    ]
    for i, (title, sub, ac, fc, ls) in enumerate(ddi_cfgs):
        y = y0 + i * (bh + bgap)
        is_ext = ls == "--"
        box(
            s,
            c2x,
            y,
            c2w,
            bh,
            fc=fc,
            ec=ac if (is_ext or ac == NAVY) else GRID,
            lw=0.78 if is_ext else 0.65,
            ls=ls,
            accent_left=ac,
            accent_w=2.6,
        )
        s.left(c2x + 8.0, y + 9.0, title, bold=True, size=6.9, color=CRIMSON if is_ext else INK)
        s.left(c2x + 8.0, y + 19.0, sub, size=6.0, color=GRAY)

    pad_cfgs = [
        ("M1 — Baseline", "Primary", SLATE, WHITE),
        ("M4a — ResNet-50 Linear", "Primary", NAVY, WHITE),
        ("M4b — ViT-B/16 Linear", "Primary", NAVY, WHITE),
        ("M2 + M4a — Fusion", "Intervention (AUC ↑)", NAVY, NAVY_TINT),
        ("M4b + Group DRO", "Intervention (Fairness ↑)", CRIMSON, CRIMSON_TINT),
    ]
    for i, (title, role, ac, fc) in enumerate(pad_cfgs):
        y = y0 + i * (bh + bgap)
        is_int = i >= 3
        box(
            s,
            c3x,
            y,
            c3w,
            bh,
            fc=fc,
            ec=ac if (is_int or ac == NAVY) else GRID,
            lw=0.75 if is_int else 0.65,
            accent_left=ac,
            accent_w=2.6,
        )
        s.left(c3x + 8.0, y + 9.0, title, bold=True, size=6.9, color=ac if is_int else INK)
        s.left(c3x + 8.0, y + 19.0, role, size=6.0, color=GRAY)

    # Compact bottom legend matching color semantics across all 9 figures
    ly = 200.0
    for lx, col, txt in (
        (110, SLATE, "Handcrafted / Tabular"),
        (218, NAVY, "Deep Backbone / Fusion"),
        (338, CRIMSON, "Fairness Opt. / Retrospective"),
    ):
        s.ax.add_patch(Rectangle((lx, ly - 3.0), 7.5, 6.0, facecolor=col, edgecolor="none", zorder=3))
        s.left(lx + 10.5, ly, txt, size=6.4, color=INK)

    return s


# ==============================================================================
# Fig04: SkinGuard 3-Stage Pipeline (Tinted header bands, no heavy KPI banners)
# ==============================================================================
def fig04_skinguard_pipeline(sg: dict) -> Sheet:
    s = Sheet(height=158, width=WIDTH)

    wf = sg["workflow"]
    w_b = wf["weights_pct"]["B"]
    w_q = wf["weights_pct"]["Q"]
    w_v = wf["weights_pct"]["V"]
    n_dir = wf["n_direct_exit"]
    fn_dir = wf["direct_exit_fn"]
    n_p1 = wf["n_entered_p1"]
    n_p2 = wf["n_entered_p2"]
    n_r1_exit = n_p1 - n_p2
    n_auto = wf["auto_exit_n"]
    n_ho = wf["n_handoff"]
    gz_lo, gz_hi = wf["gray_zone"][0] * 100, wf["gray_zone"][1] * 100

    y_stage, h_stage = 8.0, 134.0
    hdr_h = 20.0
    st1 = (6.0, 132.0)
    st2 = (160.0, 174.0)
    st3 = (362.0, 148.0)

    stages = [
        (st1[0], st1[1], "Stage 1: VisFusion + FC", "Strict 5-fold (no API)", NAVY, NAVY_TINT, "-"),
        (st2[0], st2[1], "Stage 2: SkinGuard P0 + FC", "Retrospective* (3-module blend)", CRIMSON, CRIMSON_TINT, "--"),
        (st3[0], st3[1], "Stage 3: SkinGuard P2 + FC", "Retrospective* (2-round review)", CRIMSON, CRIMSON_TINT, "--"),
    ]
    for sx, sw, title, sub, ec, tint, ls in stages:
        box(s, sx, y_stage, sw, h_stage, fc=WHITE, ec=ec, lw=0.8, ls=ls, z=1)
        s.ax.add_patch(
            Rectangle((sx, y_stage), sw, hdr_h, facecolor=tint, edgecolor="none", zorder=1.2)
        )
        s.line(sx, y_stage + hdr_h, sx + sw, y_stage + hdr_h, ec, 0.6, style=ls, z=1.5)
        s.text(sx + sw / 2, y_stage + 6.5, title, bold=True, size=7.3, color=INK)
        s.text(sx + sw / 2, y_stage + 14.8, sub, size=5.9, color=ec)

    # ---- Stage 1 ----
    x1, w1 = st1[0] + 9.0, st1[1] - 18.0
    box(s, x1, 36.0, 54.0, 25.0, fc=WHITE, ec=SLATE, lw=0.6)
    s.text(x1 + 27.0, 44.8, "ResNet-50", bold=True, size=6.3, color=INK)
    s.text(x1 + 27.0, 54.0, "2048-d", size=5.8, color=GRAY)
    box(s, x1 + 60.0, 36.0, 54.0, 25.0, fc=WHITE, ec=SLATE, lw=0.6)
    s.text(x1 + 87.0, 44.8, "ViT-B/16", bold=True, size=6.3, color=INK)
    s.text(x1 + 87.0, 54.0, "768-d", size=5.8, color=GRAY)

    arrow(s, x1 + 27.0, 61.0, x1 + 27.0, 71.0, NAVY, lw=0.68)
    arrow(s, x1 + 87.0, 61.0, x1 + 87.0, 71.0, NAVY, lw=0.68)

    box(s, x1, 72.0, w1, 26.0, fc=WHITE, ec=NAVY, lw=0.72, accent_left=NAVY, accent_w=2.4)
    s.text(x1 + w1 / 2 + 1.0, 81.0, "B: Dual Fusion (0.45–0.55)", bold=True, size=6.2, color=INK)
    s.text(x1 + w1 / 2 + 1.0, 90.5, "Weighted by est. skin tone", size=5.7, color=GRAY)

    arrow(s, x1 + w1 / 2, 98.0, x1 + w1 / 2, 107.0, NAVY, lw=0.68)

    box(s, x1, 108.0, w1, 24.0, fc=NAVY_TINT, ec=NAVY, lw=0.72)
    s.text(x1 + w1 / 2, 116.5, "FC: FairCal Logit Offset", bold=True, size=6.3, color=NAVY)
    s.text(x1 + w1 / 2, 125.5, "80th pct. benign calibration", size=5.7, color=GRAY)

    arrow(s, st1[0] + st1[1], 84.0, st2[0] - 1.0, 84.0, NAVY, lw=0.82)
    s.text((st1[0] + st1[1] + st2[0]) / 2, 75.5, "B + FC", bold=True, size=5.8, color=NAVY)

    # ---- Stage 2 ----
    x2_l, bw2 = st2[0] + 8.0, 94.0
    mods2 = [
        (36.0, f"B: VisFusion ({w_b:.1f}%)", NAVY),
        (63.0, f"Q: kNN 4-ref ({w_q:.1f}%)", SLATE),
        (90.0, f"V: Qwen-3.8 + Cards ({w_v:.1f}%)", CRIMSON),
    ]
    for my, mlbl, mec in mods2:
        box(s, x2_l, my, bw2, 20.0, fc=WHITE, ec=GRID if mec == SLATE else mec, lw=0.65, accent_left=mec, accent_w=2.4)
        s.text(x2_l + bw2 / 2 + 1.0, my + 10.0, mlbl, size=5.85, color=INK)
        s.line(x2_l + bw2, my + 10.0, x2_l + bw2 + 7.0, my + 10.0, SLATE, 0.65)
    bus_x = x2_l + bw2 + 7.0
    s.line(bus_x, 46.0, bus_x, 100.0, SLATE, 0.65)
    arrow(s, bus_x, 73.0, bus_x + 8.0, 73.0, SLATE, lw=0.65)

    gx, gw = bus_x + 8.5, 49.0
    box(s, gx, 55.0, gw, 36.0, fc=CRIMSON_TINT, ec=CRIMSON, lw=0.75)
    s.text(gx + gw / 2, 65.5, "Blend", bold=True, size=6.3, color=INK)
    s.text(gx + gw / 2, 74.5, "+ FC", bold=True, size=6.3, color=NAVY)
    s.text(gx + gw / 2, 83.8, f"[{gz_lo:.1f}, {gz_hi:.1f}%]", size=5.5, color=GRAY)

    arrow(s, gx + gw / 2, 91.0, gx + gw / 2, 114.5, SLATE, lw=0.65)
    s.text(gx + gw / 2 + 13.5, 103.0, "Outside", size=5.6, color=GRAY)
    box(s, x2_l, 115.5, st2[1] - 16.0, 16.5, fc=SLATE_TINT, ec=SLATE, lw=0.6)
    s.text(st2[0] + st2[1] / 2, 123.8, f"Direct Exit: n = {n_dir} ({fn_dir} mal. missed)", size=5.9, color=INK)

    arrow(s, gx + gw, 73.0, st3[0] - 1.0, 73.0, CRIMSON, lw=0.82)
    s.text((st2[0] + st2[1] + st3[0]) / 2, 65.0, f"n = {n_p1}", bold=True, size=6.0, color=CRIMSON)

    # ---- Stage 3 ----
    x3, w3 = st3[0] + 9.0, st3[1] - 18.0
    box(s, x3, 36.0, w3, 26.5, fc=WHITE, ec=CRIMSON, lw=0.7, accent_left=CRIMSON, accent_w=2.4)
    s.text(x3 + w3 / 2 + 1.0, 45.2, "R1: BiomedCLIP Review", bold=True, size=6.3, color=INK)
    s.text(x3 + w3 / 2 + 1.0, 54.8, f"n = {n_p1} → {n_r1_exit} exit, {n_p2} pass", size=5.8, color=GRAY)

    arrow(s, x3 + w3 / 2, 62.5, x3 + w3 / 2, 72.0, CRIMSON, lw=0.68)
    s.text(x3 + w3 / 2 + 16.0, 67.2, f"n = {n_p2}", size=5.7, color=CRIMSON)

    box(s, x3, 73.0, w3, 26.5, fc=WHITE, ec=CRIMSON, lw=0.7, accent_left=CRIMSON, accent_w=2.4)
    s.text(x3 + w3 / 2 + 1.0, 82.2, "R2: Crop + PAD kNN", bold=True, size=6.3, color=INK)
    s.text(x3 + w3 / 2 + 1.0, 91.8, "1,240 PAD ref. images", size=5.8, color=GRAY)

    arrow(s, x3 + 30.0, 99.5, x3 + 30.0, 110.0, SLATE, lw=0.65)
    arrow(s, x3 + 100.0, 99.5, x3 + 100.0, 110.0, SLATE, lw=0.65)

    box(s, x3, 111.0, 62.0, 21.0, fc=NAVY_TINT, ec=NAVY, lw=0.68)
    s.text(x3 + 31.0, 118.2, "Auto-Exit", bold=True, size=6.0, color=NAVY)
    s.text(x3 + 31.0, 126.2, f"n = {n_auto}", size=5.8, color=INK)

    box(s, x3 + 68.0, 111.0, 62.0, 21.0, fc=SLATE_TINT, ec=SLATE, lw=0.68)
    s.text(x3 + 99.0, 118.2, "Handoff", bold=True, size=6.0, color=SLATE)
    s.text(x3 + 99.0, 126.2, f"n = {n_ho}*", size=5.8, color=INK)

    # Minimal clean text summary below each stage (no heavy colored banner)
    for sx, sw, txt in (
        (st1[0], st1[1], "AUC 0.740  |  Acc 77.6%  |  Se 49.4%"),
        (st2[0], st2[1], "AUC 0.765  |  Acc 76.5%  |  Se 51.8%"),
        (st3[0], st3[1], "AUC 0.753  |  Acc 80.3%  |  Se 57.2%"),
    ):
        s.text(sx + sw / 2, 150.5, txt, size=6.1, color=INK)

    return s


# ==============================================================================
# Forest Plot Helper (Fig05 & Fig07): NO diagonal clutter + G (pp) column
# ==============================================================================
def _forest_dot_ci(
    rows: list[tuple[str, str]],
    models_dict: dict,
    g0: str,
    g1: str,
    l0: str,
    l1: str,
    xlab: str,
    xb: tuple[float, float, float, float],
    xticks: tuple[int, ...],
    ref_line: float | None = None,
) -> Sheet:
    top, step = 18.0, 23.0
    bot = top + len(rows) * step
    height = bot + 40.0
    s = Sheet(height=height, width=SINGLE)

    # Column headers
    s.left(4, 9.0, "Model", bold=True, size=6.9, color=INK)
    s.text(247, 9.0, "G (pp)", align="right", bold=True, size=6.9, color=INK)
    s.line(3, 14.5, 248, 14.5, SLATE, 0.7)

    # Alternating subtle row bands (groups each model visually without crossing lines)
    for i in range(len(rows)):
        y_top = top + i * step
        if i % 2 == 1:
            s.ax.add_patch(
                Rectangle((3, y_top), 245, step, facecolor=ROW_BAND, edgecolor="none", zorder=0.5)
            )

    # Hairline vertical grid
    for tk in xticks:
        xx = span(tk, *xb)
        s.line(xx, top, xx, bot, GRID, 0.5, z=1)
        s.text(xx, bot + 8.0, f"{tk}", size=7.1, color=GRAY)

    # Optional clinical/target reference line (e.g., 80% on PAD)
    if ref_line is not None:
        rx = span(ref_line, *xb)
        s.line(rx, top, rx, bot, SLATE, 0.75, style="--", z=1.5)

    s.line(xb[0], bot, xb[1], bot, SLATE, 0.72, z=2)
    s.text((xb[0] + xb[1]) / 2, bot + 19.5, xlab, bold=True, size=7.5, color=INK)

    for i, (k, lbl) in enumerate(rows):
        yc = top + (i + 0.5) * step
        d0, d1 = models_dict[k]["groups"][g0], models_dict[k]["groups"][g1]
        gap_pp = (d1["rate"] - d0["rate"]) * 100.0
        s.left(4, yc, lbl, size=6.9, color=INK, bold=(k in ("M4a", "M4b", "M2+M4a", "M4b_A2_GroupDRO")))
        # Two cleanly separated horizontal CI bars (NO diagonal connecting lines!)
        for obj, dy, col, mk in ((d0, -4.4, NAVY, "o"), (d1, 4.4, CRIMSON, "s")):
            cx = span(obj["rate"] * 100, *xb)
            lx, rx = span(obj["ci95"][0] * 100, *xb), span(obj["ci95"][1] * 100, *xb)
            s.line(lx, yc + dy, rx, yc + dy, col, 0.95, z=3)
            for t in (lx, rx):
                s.line(t, yc + dy - 1.9, t, yc + dy + 1.9, col, 0.72, z=3)
            s.ax.plot(
                cx,
                yc + dy,
                marker=mk,
                linestyle="none",
                markersize=4.5,
                mfc=col,
                mec=INK,
                mew=0.55,
                zorder=5,
            )
        # Right-aligned signed endpoint gap G (pp)
        s_txt = f"+{gap_pp:.1f}" if gap_pp > 0 else f"−{abs(gap_pp):.1f}" if gap_pp < 0 else "0.0"
        s.text(247, yc, s_txt, align="right", size=6.8, color=CRIMSON if gap_pp <= -10 else INK)

    ly = height - 7.5
    s.ax.plot(72, ly, marker="o", linestyle="none", markersize=4.5, mfc=NAVY, mec=INK, mew=0.55, zorder=5)
    s.left(79, ly, l0, size=7.1, color=INK)
    s.ax.plot(146, ly, marker="s", linestyle="none", markersize=4.5, mfc=CRIMSON, mec=INK, mew=0.55, zorder=5)
    s.left(153, ly, l1, size=7.1, color=INK)
    return s


def fig05_ddi_skin(ca: dict) -> Sheet:
    rows = [("M1", "M1 Color LR"), ("M3a", "M3a RF"), ("M4a", "M4a ResNet-50"), ("M4b", "M4b ViT-B/16")]
    return _forest_dot_ci(
        rows,
        ca["ddi"]["models"],
        "12",
        "56",
        "FST I–II",
        "FST V–VI",
        "Malignant Sensitivity (%)",
        (72, 214, 0, 85),
        (0, 20, 40, 60, 80),
        ref_line=None,
    )


def fig07_pad_age(ca: dict) -> Sheet:
    rows = [
        ("M1", "M1 Color LR"),
        ("M4a", "M4a ResNet-50"),
        ("M4b", "M4b ViT-B/16"),
        ("M2+M4a", "M2 + M4a"),
        ("M4b_A2_GroupDRO", "M4b + DRO"),
    ]
    return _forest_dot_ci(
        rows,
        ca["pad"]["models"],
        "<50",
        ">=65",
        "Age <50",
        "Age ≥65",
        "Benign Specificity (%)",
        (72, 214, 58, 96),
        (60, 70, 80, 90),
        ref_line=80.0,
    )


# ==============================================================================
# Fig06: DDI SkinGuard 2D Tradeoff — 10 Complete Points (Blue=no FC, Red=+FC)
# ==============================================================================
def fig06_ddi_skinguard(sg: dict, height: float = 176.0) -> Sheet:
    s = Sheet(height=height, width=SINGLE)
    models = sg["models"]

    def pt_xy(k: str) -> tuple[float, float]:
        m = models[k]
        r_pp = (m["range"]["point"] if isinstance(m["range"], dict) else m["range"]) * 100.0
        se_pct = (m["sens"]["point"] if isinstance(m["sens"], dict) else m["sens"]) * 100.0
        return r_pp, se_pct

    b_x = (34, 242, 5.5, 23.8)
    b_y = (122, 10, 42, 60)

    for tk in (6, 9, 12, 15, 18, 21):
        xx = span(tk, *b_x)
        s.line(xx, b_y[1], xx, b_y[0], GRID, 0.5)
        s.text(xx, b_y[0] + 7.5, f"{tk}", size=7.2, color=GRAY)
    for tk in (45, 50, 55, 60):
        yy = span(tk, *b_y)
        s.line(b_x[0], yy, b_x[1], yy, GRID, 0.5)
        s.text(b_x[0] - 4.5, yy, f"{tk}", align="right", size=7.2, color=GRAY)
    s.line(b_x[0], b_y[0], b_x[1], b_y[0], SLATE, 0.72)
    s.line(b_x[0], b_y[1], b_x[0], b_y[0], SLATE, 0.72)

    s.text((b_x[0] + b_x[1]) / 2, b_y[0] + 19.0, "3-Group Sensitivity Range, R (pp)", bold=True, size=7.6, color=INK)
    s.ax.text(
        9.0,
        (b_y[0] + b_y[1]) / 2,
        "Overall Sensitivity (%)",
        va="center",
        ha="center",
        rotation=90,
        fontsize=7.6,
        fontweight="bold",
        color=INK,
    )

    # Restrained top-left Better indicator
    arrow(s, b_x[0] + 14, b_y[1] + 13, b_x[0] + 5.5, b_y[1] + 4.5, NAVY, lw=0.85, scale=5.8)
    s.left(b_x[0] + 17, b_y[1] + 10.5, "Better", size=6.5, color=NAVY)

    # 10 points: color encodes FC status (NAVY = no FC, CRIMSON = +FC),
    # shape encodes model family uniformly!
    pts = (
        ("ResNet50_raw", NAVY, "s"),
        ("ResNet50_FC", CRIMSON, "s"),
        ("ViT_raw", NAVY, "P"),
        ("ViT_FC", CRIMSON, "P"),
        ("VisFusion_noFC", NAVY, "D"),
        ("VisFusion_FC", CRIMSON, "D"),
        ("SG_P0_noFC", NAVY, "o"),
        ("SG_P0_FC", CRIMSON, "o"),
        ("SG_P2_noFC", NAVY, "^"),
        ("SG_P2_FC", CRIMSON, "^"),
    )
    coords = {k: (span(pt_xy(k)[0], *b_x), span(pt_xy(k)[1], *b_y)) for k, *_ in pts}

    # Workflow arrows for BOTH no-FC (NAVY) and +FC (CRIMSON)
    # (NO arrows from ResNet-50 or ViT-B/16!)
    for a, b, col in (
        ("VisFusion_noFC", "SG_P0_noFC", NAVY),
        ("SG_P0_noFC", "SG_P2_noFC", NAVY),
        ("VisFusion_FC", "SG_P0_FC", CRIMSON),
        ("SG_P0_FC", "SG_P2_FC", CRIMSON),
    ):
        x0, y0 = coords[a]
        x1, y1 = coords[b]
        dx, dy = x1 - x0, y1 - y0
        d = (dx * dx + dy * dy) ** 0.5
        arrow(s, x0 + dx / d * 6.5, y0 + dy / d * 6.5, x1 - dx / d * 7.0, y1 - dy / d * 7.0, col, lw=0.78, ls="--")

    for k, col, mk in pts:
        x, y = coords[k]
        s.ax.plot(
            x,
            y,
            marker=mk,
            linestyle="none",
            markersize=5.6 if mk != "P" else 6.0,
            mfc=col,
            mec=INK,
            mew=0.55,
            zorder=5,
        )

    # Clean 2-row legend: Row 1 = Color (FC status), Row 2 = Shape (model family)
    ly1 = 153.5
    for lx, col, txt in ((72, NAVY, "no FC"), (138, CRIMSON, "+ FC")):
        s.ax.plot(lx, ly1, marker="o", linestyle="none", markersize=4.6, mfc=col, mec=INK, mew=0.5, zorder=5)
        s.left(lx + 6.5, ly1, txt, size=6.6, bold=True, color=col)

    ly2 = 165.5
    shapes_leg = (
        (10, "s", "ResNet"),
        (56, "P", "ViT"),
        (89, "D", "VisFusion"),
        (145, "o", "P0*"),
        (182, "^", "P2*"),
    )
    for lx, mk, txt in shapes_leg:
        s.ax.plot(lx, ly2, marker=mk, linestyle="none", markersize=4.3, mfc=SLATE, mec=INK, mew=0.45, zorder=5)
        s.left(lx + 5.5, ly2, txt, size=6.2, color=INK)

    return s


# ==============================================================================
# Fig08: High-Density 2-Panel PAD Clinical Shifts (Single-column, height=212)
# ==============================================================================
def fig08_pad_spectrum(res: dict, ca: dict) -> Sheet:
    s = Sheet(height=212, width=SINGLE)
    counts = res["pad"]["spectrum"]["counts"]
    by_age = res["pad"]["cohort"]["by_age"]
    groups = [("<50 yr", "<50"), ("50–64 yr", "50-64"), ("≥65 yr", ">=65")]

    # ---- Panel (a): Slim Benign Diagnosis Mix Bars ----
    s.left(6, 9.0, "(a) Benign Diagnosis Mix (n = 404)", bold=True, size=7.8, color=INK)
    bx0, bx1 = 44.0, 238.0
    top_a, bh, gap = 29.0, 12.5, 8.5

    for tk in (0, 25, 50, 75, 100):
        xx = span(tk, bx0, bx1, 0, 100)
        s.line(xx, top_a - 3, xx, top_a + 3 * bh + 2 * gap, GRID, 0.45, z=1)
        s.text(xx, top_a + 3 * bh + 2 * gap + 7.2, f"{tk}%", size=6.5, color=GRAY)
    s.line(bx0, top_a + 3 * bh + 2 * gap, bx1, top_a + 3 * bh + 2 * gap, SLATE, 0.68)

    for i, (lbl, key) in enumerate(groups):
        y = top_a + i * (bh + gap)
        nev, sek = counts[key]["NEV"], counts[key]["SEK"]
        tot = nev + sek
        p_nev = 100.0 * nev / tot
        w_nev = (bx1 - bx0) * (nev / tot)
        s.text(bx0 - 5, y + bh / 2, lbl, align="right", size=6.8, color=INK)
        s.ax.add_patch(Rectangle((bx0, y), w_nev, bh, facecolor=NAVY, edgecolor=WHITE, lw=0.6, zorder=2))
        s.ax.add_patch(
            Rectangle((bx0 + w_nev, y), (bx1 - bx0) - w_nev, bh, facecolor=CRIMSON, edgecolor=WHITE, lw=0.6, zorder=2)
        )
        if p_nev >= 22:
            s.text(bx0 + w_nev / 2, y + bh / 2, f"{nev} ({p_nev:.0f}%)", size=5.9, color=WHITE)
        if 100 - p_nev >= 22:
            s.text(
                bx0 + w_nev + ((bx1 - bx0) - w_nev) / 2,
                y + bh / 2,
                f"{sek} ({100-p_nev:.0f}%)",
                size=5.9,
                color=WHITE,
            )
        if p_nev < 22:
            s.left(bx0 + 0.5, y - 4.2, f"n={nev}", size=5.5, color=NAVY)
        if 100 - p_nev < 22:
            s.text(bx1 - 0.5, y - 4.2, f"n={sek}", align="right", size=5.5, color=CRIMSON)

    # Compact legend top-right of Panel (a)
    s.ax.add_patch(Rectangle((132, 6.2), 7.0, 5.2, facecolor=NAVY, edgecolor="none", zorder=3))
    s.left(141, 8.8, "NEV", size=6.5, color=INK)
    s.ax.add_patch(Rectangle((172, 6.2), 7.0, 5.2, facecolor=CRIMSON, edgecolor="none", zorder=3))
    s.left(181, 8.8, "SEK", size=6.5, color=INK)

    # ---- Panel (b): Co-Moving Clinical Shifts Across Age Bands ----
    s.left(6, 108.0, "(b) Co-Moving Clinical Shifts (%)", bold=True, size=7.8, color=INK)
    px0, px1 = 44.0, 238.0
    py_top, py_bot = 124.0, 184.0
    ylo, yhi = 0.0, 95.0

    for tk in (0, 25, 50, 75):
        yy = span(tk, py_bot, py_top, ylo, yhi)
        s.line(px0, yy, px1, yy, GRID, 0.45, z=1)
        s.text(px0 - 5, yy, f"{tk}", align="right", size=6.6, color=GRAY)
    s.line(px0, py_bot, px1, py_bot, SLATE, 0.68)
    s.line(px0, py_top, px0, py_bot, SLATE, 0.68)

    xs_g = [px0 + 18.0, (px0 + px1) / 2, px1 - 18.0]
    for xx, (lbl, _) in zip(xs_g, groups):
        s.text(xx, py_bot + 8.0, lbl, size=6.8, color=INK)

    prev_vals = [by_age[k]["malignant_lesions"] / by_age[k]["lesions"] * 100.0 for _, k in groups]
    sp_vals = [ca["pad"]["models"]["M4b"]["groups"][k]["rate"] * 100.0 for _, k in groups]
    bio_vals = [by_age[k]["biopsied_benign_lesions"] / by_age[k]["benign_lesions"] * 100.0 for _, k in groups]

    series_b = [
        (prev_vals, CRIMSON, "-", "s", (-6.8, 9.0, -7.2)),
        (sp_vals, NAVY, "-", "o", (-7.2, -7.8, 8.2)),
        (bio_vals, SLATE, "--", "^", (-7.2, -7.2, -7.2)),
    ]
    for vals, col, ls, mk, dys in series_b:
        ys = [span(v, py_bot, py_top, ylo, yhi) for v in vals]
        s.ax.plot(xs_g, ys, color=col, lw=1.05, ls=ls, zorder=3)
        s.ax.plot(xs_g, ys, marker=mk, linestyle="none", markersize=4.4, mfc=col, mec=INK, mew=0.5, zorder=5)
        for xx, yy, v, dy in zip(xs_g, ys, vals, dys):
            s.text(xx, yy + dy, f"{v:.1f}%", size=5.7, color=col)

    # Bottom shared 3-item legend for Panel (b)
    ly = 204.0
    leg_b = [
        (10, CRIMSON, "-", "s", "Malignancy prev."),
        (92, NAVY, "-", "o", "M4b benign Sp"),
        (166, SLATE, "--", "^", "Benign biopsy"),
    ]
    for lx, col, ls, mk, txt in leg_b:
        s.line(lx, ly, lx + 11.0, ly, col, 1.0, style=ls, z=3)
        s.ax.plot(lx + 5.5, ly, marker=mk, linestyle="none", markersize=3.8, mfc=col, mec=INK, mew=0.45, zorder=5)
        s.left(lx + 14.0, ly, txt, size=6.2, color=INK)

    return s


# ==============================================================================
# Fig09: PAD 10-Split Stability (Double-column, unified NAVY/CRIMSON)
# ==============================================================================
def fig09_pad_10split() -> Sheet:
    rf = pd.read_csv(REFITS_CSV)
    rf = rf[(rf["dataset"] == "pad") & (rf["model"].isin(["M2+M4a", "M4b_A2_GroupDRO"]))]

    s = Sheet(height=158, width=WIDTH)
    panels = [
        ((38.0, 238.0), "delta_auc", 1.0, (-0.018, 0.032), (-0.01, 0.00, 0.01, 0.02, 0.03), 2, "(a) Paired ΔAUC"),
        (
            (296.0, 496.0),
            "range_reduction",
            100.0,
            (-4.5, 12.5),
            (-4, 0, 4, 8, 12),
            0,
            "(b) 3-Group Range Reduction (pp)",
        ),
    ]
    top, bot = 24.0, 118.0
    series = [("M2+M4a", "M2 + M4a (vs M4a)", NAVY, "o"), ("M4b_A2_GroupDRO", "M4b + Group DRO (vs M4b)", CRIMSON, "s")]

    for (x0, x1), col, mult, (ylo, yhi), ticks, ndec, title in panels:
        s.text((x0 + x1) / 2, 11.0, title, bold=True, size=8.3, color=INK)
        for tk in ticks:
            yy = span(tk, bot, top, ylo, yhi)
            is0 = abs(tk) < 1e-12
            s.line(x0, yy, x1, yy, SLATE if is0 else GRID, 0.78 if is0 else 0.5, style="--" if is0 else "-")
            s.text(x0 - 4.5, yy, f"{tk:.{ndec}f}" if ndec else f"{int(tk)}", align="right", size=7.2, color=GRAY)
        s.line(x0, bot, x1, bot, SLATE, 0.72)

        xs_split = [span(sp, x0 + 8, x1 - 8, 1, 10) for sp in range(1, 11)]
        for sp, xx in zip(range(1, 11), xs_split):
            s.text(xx, bot + 8.5, f"{sp}", size=7.1, color=INK if sp == 1 else GRAY, bold=(sp == 1))
        s.text((x0 + x1) / 2, bot + 19.5, "Split Index (1 = primary split)", bold=True, size=7.5, color=INK)

        for mk_key, lbl, color, mk in series:
            sub = rf[rf["model"] == mk_key].sort_values("split")
            ys = [span(v * mult, bot, top, ylo, yhi) for v in sub[col].to_numpy()]
            s.ax.plot(xs_split, ys, color=color, lw=0.95, ls="-", alpha=0.72, zorder=3)
            s.ax.plot(xs_split, ys, marker=mk, linestyle="none", markersize=4.6, mfc=color, mec=INK, mew=0.55, zorder=5)

    ly = 149.5
    s.ax.plot(162, ly, marker="o", linestyle="none", markersize=4.6, mfc=NAVY, mec=INK, mew=0.55, zorder=5)
    s.left(169, ly, "M2 + M4a (vs M4a)", size=7.5, color=INK)
    s.ax.plot(268, ly, marker="s", linestyle="none", markersize=4.6, mfc=CRIMSON, mec=INK, mew=0.55, zorder=5)
    s.left(275, ly, "M4b + Group DRO (vs M4b)", size=7.5, color=INK)
    return s


def main() -> None:
    setup("Times New Roman", None, None)
    OUT_PAPER.mkdir(parents=True, exist_ok=True)
    OUT_OVERLEAF.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    res = json.loads(RES_JSON.read_text(encoding="utf-8"))
    ca = json.loads(CA_JSON.read_text(encoding="utf-8"))
    sg = json.loads(SG_JSON.read_text(encoding="utf-8"))

    builders = [
        ("Fig01_cohorts", lambda: fig01_cohorts(res)),
        ("Fig02_nested_cv", fig02_nested_cv),
        ("Fig03_mainline_configurations", fig03_mainline_configurations),
        ("Fig04_skinguard_pipeline", lambda: fig04_skinguard_pipeline(sg)),
        ("Fig05_ddi_skin_sensitivity", lambda: fig05_ddi_skin(ca)),
        ("Fig06_ddi_skinguard_tradeoff", lambda: fig06_ddi_skinguard(sg)),
        ("Fig07_pad_age_specificity", lambda: fig07_pad_age(ca)),
        ("Fig08_pad_benign_spectrum", lambda: fig08_pad_spectrum(res, ca)),
        ("Fig09_pad_10split_stability", fig09_pad_10split),
    ]
    for name, fn in builders:
        sh = fn()
        sh.save(PREVIEW_DIR, name, ("pdf", "slides"))
        shutil.copy2(PREVIEW_DIR / f"{name}.pdf", OUT_PAPER / f"{name}.pdf")
        shutil.copy2(PREVIEW_DIR / f"{name}.pdf", OUT_OVERLEAF / f"{name}.pdf")
        print(f"OK  {name}.pdf")


if __name__ == "__main__":
    main()
