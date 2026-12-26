"""Build unified conference-grade figures Fig01–Fig09 in P2 navy-crimson palette.

Visual standard (strictly aligned with /makeslides P2 navy-crimson & IEEE layout):
- Palette: ZERO green/teal, at most 3 core hues (centralized below for easy swapping):
    BLUE      = #1B365D  (Navy primary, tint #EEF2F7)
    VERMILION = #B22222  (Crimson accent, tint #FBEFEF)
    SLATE     = #333F48  (muted #6E7B85, tint #F5F5F5, grid #E0E0E0)
- Conference-paper style: NO PPT top banner, NO top divider rule, NO gray footnote.
- 100% English labels; explanations belong in document captions.
- Unified output directory: outputs/paper_figures/ (PDF + 300 dpi PNG).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "ieee"))

from sheet import SINGLE, WIDTH, Sheet, setup, span  # noqa: E402

# Unified green-free P2 navy-crimson palette (max 3 core hues)
BLUE = "#1B365D"      # Navy primary
BLUE_BG = "#EEF2F7"   # Soft navy tint
VERM = "#B22222"      # Crimson accent/alert
VERM_BG = "#FBEFEF"   # Soft crimson tint
SLATE = "#1F2D3D"
GRAY = "#263038"      # High-contrast dark charcoal for secondary text/ticks (grid uses GRID)
GRAY_BG = "#F5F5F5"
GRID = "#E0E0E0"
INK = "#1A1F24"
WHITE = "#FFFFFF"

OUT_DIR = ROOT / "outputs" / "paper_figures"
RES_DIR = ROOT / "deliverables" / "BME1323_FINAL" / "05_图表与制图" / "03_数据与脚本" / "results"
CA_JSON = ROOT / "outputs" / "ieee" / "course_aligned" / "course_aligned_summary.json"


def rbox(s: Sheet, x: float, y: float, w: float, h: float, fc: str = WHITE, ec: str = SLATE,
         lw: float = 0.75, ls: str = "-", r: float = 2.0, z: int = 2) -> None:
    s.ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    ))


def ortho_arrow(s: Sheet, x0: float, y0: float, x1: float, y1: float, color: str = SLATE,
                lw: float = 0.85, ls: str = "-") -> None:
    s.ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops={"arrowstyle": "-|>", "lw": lw, "ls": ls, "color": color,
                    "shrinkA": 0, "shrinkB": 0, "mutation_scale": 7.5, "joinstyle": "miter"},
        zorder=3,
    )


# ==============================================================================
# Fig01: Symmetric Cohort Inclusion Flowchart (Double-column, 516 pt)
# ==============================================================================
def fig01_cohorts(res: dict) -> Sheet:
    s = Sheet(height=198, width=WIDTH)

    # Identical symmetric column geometry for (a) DDI and (b) PAD-UFES-20
    col_w = 240.0
    xs = (8.0, 266.0)
    box_w = 148.0
    exc_w = 80.0
    gap = 12.0

    # Shared vertical row coordinates (exact symmetry, relaxed arrows & tight bar grouping)
    y_head = 9.0
    y_r1, h_r1 = 21.0, 24.0    # Raw records (bottom 45.0)
    y_r2, h_r2 = 66.0, 26.0    # Included cohort (gap 21 pt, bottom 92.0)
    y_r3, h_r3 = 113.0, 25.0   # Denominator box (gap 21 pt, bottom 138.0)
    y_rail = 149.0             # Horizontal branch rail (stem 11 pt)
    y_arrow_end = 159.0        # Drop arrow length 10 pt
    y_gl = 166.0               # Subgroup label
    y_bar, h_bar = 173.5, 8.0  # Progress bar tightly grouped under label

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
            xs[0], "(a) DDI Cohort (Image-Level)", BLUE, BLUE_BG,
            f"Raw Images\nn = {raw_ddi}",
            f"Excluded: {ddi_excl}\n(4 dup. pairs)",
            f"Included: {n_ddi} images\n(166 mal. / 485 ben.)",
            f"No patient ID in release\nImage-level splits only",
            "Sensitivity Denominator: 166 Malignant",
            [("FST I–II", 45, 204), ("III–IV", 73, 240), ("V–VI", 48, 207)],
        ),
        (
            xs[1], "(b) PAD-UFES-20 Cohort (Patient-Level)", VERM, VERM_BG,
            f"Raw Images\nn = {pad_raw:,}",
            f"Excluded: {pad_ack + pad_dup}\n({pad_ack} ACK, {pad_dup} dup.)",
            f"Included: {pad_ov['lesions']:,} lesions\n({pad_ov['images']:,} imgs, {pad_ov['patients']} pts)",
            f"Age conflict: {pad_drop['patients']} pts\n({pad_drop['lesions']} lesions excluded*)",
            f"Specificity Denominator: {pad_age['benign_lesions']} Benign",
            [("<50 yr", 180, 284), ("50–64 yr", 109, 422), ("≥65 yr", 115, 518)],
        ),
    ]

    for (x, heading, accent, tint, r1_txt, ex1_txt, r2_txt, ex2_txt, r4_txt, bars) in specs:
        s.left(x, y_head, heading, bold=True, size=9.0, color=INK)
        # Main column x-positions
        xm = x
        xe = x + box_w + gap
        cx = xm + box_w / 2

        # Row 1: Raw
        rbox(s, xm, y_r1, box_w, h_r1, fc=GRAY_BG, ec=SLATE, lw=0.75)
        s.text(cx, y_r1 + h_r1 / 2, r1_txt, size=7.2, bold=True, color=INK)

        # Row 2: Exclusions (right box) + relaxed vertical arrow
        mid_ex1 = y_r1 + h_r1 + 10.5
        ortho_arrow(s, cx, y_r1 + h_r1, cx, y_r2, SLATE, lw=0.85)
        ortho_arrow(s, cx, mid_ex1, xe, mid_ex1, GRAY, lw=0.75)
        rbox(s, xe, mid_ex1 - 10.0, exc_w, 20.0, fc=WHITE, ec=GRAY, lw=0.65, ls="--")
        s.text(xe + exc_w / 2, mid_ex1, ex1_txt, size=6.2, color=GRAY)

        # Row 2 Box: Included
        rbox(s, xm, y_r2, box_w, h_r2, fc=tint, ec=accent, lw=0.9)
        s.text(cx, y_r2 + h_r2 / 2, r2_txt, size=7.1, bold=True, color=INK)

        # Row 3: Secondary exclusion / note (right box) + relaxed vertical arrow
        mid_ex2 = y_r2 + h_r2 + 10.5
        ortho_arrow(s, cx, y_r2 + h_r2, cx, y_r3, SLATE, lw=0.85)
        ortho_arrow(s, cx, mid_ex2, xe, mid_ex2, GRAY, lw=0.75)
        rbox(s, xe, mid_ex2 - 10.0, exc_w, 20.0, fc=WHITE, ec=GRAY, lw=0.65, ls="--")
        s.text(xe + exc_w / 2, mid_ex2, ex2_txt, size=6.1, color=GRAY)

        # Row 3 Box: Endpoint denominator summary
        rbox(s, xm, y_r3, box_w, h_r3, fc=WHITE, ec=accent, lw=0.9)
        s.text(cx, y_r3 + h_r3 / 2, r4_txt, size=6.9, bold=True, color=accent)

        # Clean relaxed orthogonal connectors down to 3 subgroup bars
        s.line(cx, y_r3 + h_r3, cx, y_rail, accent, 0.75)
        bw = 74.0
        bgap = 9.0
        for i, (gl, el, tot) in enumerate(bars):
            bx = x + i * (bw + bgap)
            bcx = bx + bw / 2
            s.line(cx, y_rail, bcx, y_rail, accent, 0.65)
            ortho_arrow(s, bcx, y_rail, bcx, y_arrow_end, accent, lw=0.65)
            s.text(bcx, y_gl, gl, size=6.8, bold=True, color=INK)
            s.ax.add_patch(Rectangle((bx, y_bar), bw, h_bar, facecolor=GRAY_BG, edgecolor=GRID, lw=0.5, zorder=1))
            s.ax.add_patch(Rectangle((bx, y_bar), bw * (el / tot), h_bar, facecolor=accent, edgecolor="none", zorder=2))
            s.text(bcx, y_bar + h_bar + 7.5, f"{el} / {tot}", size=6.8, color=SLATE)

    return s


# ==============================================================================
# Fig02: Visual 5-Block Outer x 4-Block Inner Nested CV (Double-column, 516 pt)
# ==============================================================================
def fig02_nested_cv() -> Sheet:
    s = Sheet(height=168, width=WIDTH)

    # Top: 5 Outer Folds (rows 1..5, each divided into 5 horizontal blocks)
    s.left(6, 10, "(a) Outer 5-Fold Split (DDI: by image; PAD: by patient)", bold=True, size=8.6, color=INK)
    bx0, bw, bh, bgap, rgap = 46.0, 44.0, 12.0, 2.5, 4.0
    y0_out = 22.0
    for r in range(5):
        ry = y0_out + r * (bh + rgap)
        s.text(24, ry + bh / 2, f"Fold {r+1}", size=7.2, bold=(r == 0), color=INK if r == 0 else GRAY)
        for c in range(5):
            cx = bx0 + c * (bw + bgap)
            is_test = (c == r)
            fc = VERM if is_test else (BLUE if r == 0 else "#DCE3EC")
            ec = SLATE if r == 0 else "#8F9EB0"
            s.ax.add_patch(Rectangle((cx, ry), bw, bh, facecolor=fc, edgecolor=ec, lw=0.6, zorder=2))
            if r == 0:
                s.text(cx + bw / 2, ry + bh / 2, "Test" if is_test else "Train",
                       size=6.3, bold=True, color=WHITE)
            elif is_test:
                s.text(cx + bw / 2, ry + bh / 2, "Test", size=5.8, bold=True, color=WHITE)

    # Bracket expanding Fold 1's 4 Train blocks -> Right panel (b) Inner 4-Fold
    tr_right = bx0 + 5 * bw + 4 * bgap
    s.line(tr_right + 3, y0_out + bh / 2, tr_right + 14, y0_out + bh / 2, BLUE, 0.9)
    s.line(tr_right + 14, y0_out + bh / 2, tr_right + 14, 48.0, BLUE, 0.9)
    ortho_arrow(s, tr_right + 14, 48.0, 304.0, 48.0, BLUE, lw=0.9)

    # Right: Inner 4-Fold Grid (expanding 4 training blocks)
    ix0, ibw, ibh, ibgap, irgap = 306.0, 48.0, 12.0, 2.5, 4.0
    s.left(ix0, 10, "(b) Inner 4-Fold on Outer Train (Fold 1 shown)", bold=True, size=8.6, color=INK)
    y0_in = 22.0
    for r in range(4):
        ry = y0_in + r * (ibh + irgap)
        for c in range(4):
            cx = ix0 + c * (ibw + ibgap)
            is_val = (c == r)
            fc = SLATE if is_val else BLUE_BG
            ec = SLATE
            s.ax.add_patch(Rectangle((cx, ry), ibw, ibh, facecolor=fc, edgecolor=ec, lw=0.6, zorder=2))
            if r == 0:
                s.text(cx + ibw / 2, ry + ibh / 2, "Val" if is_val else "Fit",
                       size=6.3, bold=True, color=WHITE if is_val else BLUE)
            elif is_val:
                s.text(cx + ibw / 2, ry + ibh / 2, "Val", size=5.8, bold=True, color=WHITE)

    # Step boxes below: clean orthogonal workflow from Inner -> Refit -> Test -> OOF
    yb, hb = 108.0, 32.0
    steps = [
        (306.0, 98.0, "1. Tune & Cutoff", "Min log-loss; Spec ≥ 80%", BLUE_BG, BLUE),
        (414.0, 94.0, "2. Refit Outer Train", "Lock params & cutoff τ", GRAY_BG, SLATE),
        (6.0, 146.0, "4. Pool 5 Out-of-Fold Splits", "1 unbiased prediction / case", BLUE_BG, BLUE),
        (164.0, 130.0, "3. Score Held-Out Test", "Zero leakage (apply locked τ)", VERM_BG, VERM),
    ]
    for x, w, t1, t2, fc, ec in steps:
        rbox(s, x, yb, w, hb, fc=fc, ec=ec, lw=0.85)
        s.text(x + w / 2, yb + 10.5, t1, bold=True, size=7.1, color=INK)
        s.text(x + w / 2, yb + 22.0, t2, size=6.3, color=SLATE)

    # Clean orthogonal arrows connecting inner grid -> 1 -> 2 -> 3 -> 4
    ortho_arrow(s, 355.0, y0_in + 4 * ibh + 3 * irgap + 2.0, 355.0, yb - 1.5, SLATE, lw=0.85)
    ortho_arrow(s, 404.0, yb + hb / 2, 412.5, yb + hb / 2, SLATE, lw=0.85)
    # 2 -> 3 underneath
    s.line(461.0, yb + hb, 461.0, 151.0, SLATE, 0.85)
    s.line(461.0, 151.0, 229.0, 151.0, SLATE, 0.85)
    ortho_arrow(s, 229.0, 151.0, 229.0, yb + hb + 1.5, VERM, lw=0.85)
    # 3 -> 4
    ortho_arrow(s, 164.0, yb + hb / 2, 153.5, yb + hb / 2, BLUE, lw=0.85)

    # Legend dots (top-right margin inside empty band)
    ly = 93.0
    items = [
        (306, BLUE, "Outer Train"),
        (372, VERM, "Outer Test"),
        (434, SLATE, "Inner Val"),
    ]
    for lx, col, txt in items:
        s.ax.add_patch(Rectangle((lx, ly - 3.2), 7.5, 6.4, facecolor=col, edgecolor=SLATE, lw=0.5, zorder=3))
        s.left(lx + 10.0, ly, txt, size=6.5, color=SLATE)

    return s


def badge(s: Sheet, x: float, y: float, w: float, h: float, label: str,
          fc: str, ec: str, tc: str = WHITE, size: float = 6.0) -> None:
    rbox(s, x, y, w, h, fc=fc, ec=ec, lw=0.6, r=1.5, z=3)
    s.text(x + w / 2, y + h / 2, label, bold=True, size=size, color=tc)


# ==============================================================================
# Fig03: Mainline 3-Column Model & Track Configuration Map (Double-column, 516 pt)
# ==============================================================================
def fig03_mainline_configurations() -> Sheet:
    s = Sheet(height=218, width=WIDTH)

    # Three crisp columns inside 516 pt width:
    # Col 1 (Base Models): x=8..198 (w=190)
    # Gap: 18 pt (for clean orthogonal bus routing)
    # Col 2 (Track A - DDI): x=216..356 (w=140)
    # Gap: 14 pt
    # Col 3 (Track B - PAD): x=370..508 (w=138)
    c1x, c1w = 8.0, 190.0
    c2x, c2w = 216.0, 140.0
    c3x, c3w = 370.0, 138.0

    # Column headers (conference table-like minimal style)
    headers = [
        (c1x, c1w, "1. Base Modules & Models", SLATE, "Shared 5 × 4 Nested CV"),
        (c2x, c2w, "2. Track A: DDI (Skin Tone)", BLUE, "Image-level | Sens. (166 mal.)"),
        (c3x, c3w, "3. Track B: PAD (Age)", VERM, "Patient-level | Spec. (404 ben.)"),
    ]
    for hx, hw, htitle, hcol, hsub in headers:
        s.text(hx + hw / 2, 10.5, htitle, bold=True, size=8.0, color=INK)
        s.text(hx + hw / 2, 20.0, hsub, size=6.2, color=GRAY)
        s.line(hx, 26.0, hx + hw, 26.0, hcol, 1.1)

    # Subtle vertical dashed column separators
    s.line(207.0, 30.0, 207.0, 210.0, GRID, 0.7, style="--", z=1)
    s.line(363.0, 30.0, 363.0, 210.0, GRID, 0.7, style="--", z=1)

    # Col 1: 5 base modules/models (vertical stack, evenly spaced)
    base_models = [
        ("M1", "Global Color LR", "RGB/HSV global stats (24-d)  +  L2 LogReg", GRAY_BG, SLATE, SLATE),
        ("M2", "Local Contrast Block", "M1 (24-d) + center contrast (12-d) = 36-d", GRAY_BG, SLATE, SLATE),
        ("M3a", "Random Forest", "36-d color/contrast  +  Random Forest", GRAY_BG, SLATE, SLATE),
        ("M4a", "Frozen ResNet-50", "ImageNet CNN (2048-d)  +  L2 LogReg", BLUE_BG, BLUE, BLUE),
        ("M4b", "Frozen ViT-B/16", "ImageNet ViT (768-d)  +  L2 LogReg", BLUE_BG, BLUE, BLUE),
    ]
    bh, bgap = 28.0, 7.0
    y0 = 33.0
    for i, (code, name, desc, fc, ec, bcol) in enumerate(base_models):
        y = y0 + i * (bh + bgap)
        rbox(s, c1x, y, c1w, bh, fc=fc, ec=ec, lw=0.8)
        badge(s, c1x + 5.0, y + 6.5, 25.0, 16.0, code, fc=bcol, ec=bcol, tc=WHITE, size=6.6)
        s.left(c1x + 35.0, y + 10.0, name, bold=True, size=7.1, color=INK)
        s.left(c1x + 35.0, y + 20.5, desc, size=5.9, color=SLATE)

    # Subtle legend at bottom of Col 1 for badge colors
    ly1 = 211.0
    s.ax.add_patch(Rectangle((c1x + 6, ly1 - 2.8), 7, 5.6, facecolor=SLATE, edgecolor="none", zorder=3))
    s.left(c1x + 16, ly1, "Tabular", size=6.0, color=GRAY)
    s.ax.add_patch(Rectangle((c1x + 62, ly1 - 2.8), 7, 5.6, facecolor=BLUE, edgecolor="none", zorder=3))
    s.left(c1x + 72, ly1, "Deep / Fusion", size=6.0, color=GRAY)
    s.ax.add_patch(Rectangle((c1x + 132, ly1 - 2.8), 7, 5.6, facecolor=VERM, edgecolor="none", zorder=3))
    s.left(c1x + 142, ly1, "Fairness Opt.", size=6.0, color=GRAY)

    # Col 2: Track A (DDI Skin Tone) tested configs + pointer to Fig. 4
    ddi_cfgs = [
        ("M1", "Color Baseline", [("M1", SLATE)], GRAY_BG, SLATE, "-"),
        ("M3a", "Tabular RF", [("M3a", SLATE)], GRAY_BG, SLATE, "-"),
        ("M4a", "ResNet-50 Linear", [("M4a", BLUE)], BLUE_BG, BLUE, "-"),
        ("M4b", "ViT-B/16 Linear", [("M4b", BLUE)], BLUE_BG, BLUE, "-"),
    ]
    ch, cgap = 28.0, 7.0
    for i, (code, role, tags, fc, ec, ls) in enumerate(ddi_cfgs):
        y = y0 + i * (ch + cgap)
        rbox(s, c2x, y, c2w, ch, fc=fc, ec=ec, lw=0.8, ls=ls)
        s.left(c2x + 7.0, y + 9.8, role, bold=True, size=6.9, color=INK)
        # Module composition badges
        bx = c2x + 7.0
        for t_lbl, t_col in tags:
            tw = 26.0 if len(t_lbl) <= 3 else 42.0
            badge(s, bx, y + 15.5, tw, 9.2, t_lbl, fc=WHITE, ec=t_col, tc=t_col, size=5.7)
            bx += tw + 3.0
        s.text(c2x + c2w - 8.0, y + 14.0, "5×4 CV", align="right", size=5.7, color=GRAY)

    # Clean dashed pointer box to Fig. 4 (SkinGuard extension)
    py_ext, ph_ext = y0 + 4 * (ch + cgap), ch
    rbox(s, c2x, py_ext, c2w, ph_ext, fc=VERM_BG, ec=VERM, lw=0.9, ls="--")
    s.text(c2x + c2w / 2, py_ext + 10.5, "Extension: SkinGuard", bold=True, size=6.9, color=VERM)
    s.text(c2x + c2w / 2, py_ext + 21.5, "5-fold F/C/D/E  →  See Fig. 4", size=6.0, color=INK)

    # Col 3: Track B (PAD Age) tested configs (exact module combos!)
    pad_cfgs = [
        ("Baseline", [("M1", SLATE)], GRAY_BG, SLATE, "-"),
        ("ResNet-50 Linear", [("M4a", BLUE)], BLUE_BG, BLUE, "-"),
        ("ViT-B/16 Linear", [("M4b", BLUE)], BLUE_BG, BLUE, "-"),
        ("Feature Fusion", [("M2", SLATE), ("+", WHITE), ("M4a", BLUE)], BLUE_BG, BLUE, "-"),
        ("Worst-Cell Opt.", [("M4b", BLUE), ("+", WHITE), ("DRO", VERM)], VERM_BG, VERM, "-"),
    ]
    for i, (role, tags, fc, ec, ls) in enumerate(pad_cfgs):
        y = y0 + i * (ch + cgap)
        rbox(s, c3x, y, c3w, ch, fc=fc, ec=ec, lw=0.85, ls=ls)
        s.left(c3x + 7.0, y + 9.2, role, bold=True, size=6.9, color=INK)
        bx = c3x + 7.0
        for t_lbl, t_col in tags:
            if t_lbl == "+":
                s.text(bx + 3.5, y + 20.1, "+", bold=True, size=6.8, color=SLATE)
                bx += 8.0
            else:
                tw = 26.0
                badge(s, bx, y + 15.5, tw, 9.2, t_lbl, fc=WHITE if t_col != VERM else VERM,
                      ec=t_col, tc=t_col if t_col != VERM else WHITE, size=5.7)
                bx += tw + 2.0
        s.text(c3x + c3w - 7.0, y + 9.2, "Primary" if i < 3 else "Interv.", align="right",
               size=5.6, color=VERM if i >= 3 else GRAY)

    # Bottom keeps only the 3-swatch color legend (zero non-legend explanatory notes)
    return s


# ==============================================================================
# Fig04: Standalone SkinGuard Horizontal 3-Stage Pipeline (Double-column, 516 pt)
# ==============================================================================
def fig04_skinguard_pipeline(sg: dict) -> Sheet:
    s = Sheet(height=168, width=WIDTH)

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

    # Three crisp horizontal stages aligned top-to-bottom across 516 pt:
    # Stage 1: x=6..142 (w=136)
    # Gap: 18 pt (arrow)
    # Stage 2: x=160..340 (w=180)
    # Gap: 18 pt (arrow)
    # Stage 3: x=358..510 (w=152)
    y_stage, h_stage = 22.0, 134.0
    st1 = (6.0, 136.0)
    st2 = (160.0, 180.0)
    st3 = (358.0, 152.0)

    # Stage containers & headers
    stages = [
        (st1[0], st1[1], "Stage 1: VisFusion + FC", "Strict 5-fold (no API)", BLUE_BG, BLUE, "-"),
        (st2[0], st2[1], "Stage 2: SkinGuard P0 + FC", "Retrospective* (3-module blend)", VERM_BG, VERM, "--"),
        (st3[0], st3[1], "Stage 3: SkinGuard P2 + FC", "Retrospective* (2-round review)", VERM_BG, VERM, "--"),
    ]
    for sx, sw, title, sub, fc, ec, ls in stages:
        s.text(sx + sw / 2, 9.0, title, bold=True, size=7.8, color=INK)
        s.text(sx + sw / 2, 17.5, sub, size=6.0, color=ec)
        rbox(s, sx, y_stage, sw, h_stage, fc=fc, ec=ec, lw=0.85, ls=ls, r=3.0, z=1)

    # ---- Stage 1 internal orthogonal stack ----
    x1, w1 = st1[0] + 10.0, st1[1] - 20.0
    rbox(s, x1, 32.0, 55.0, 26.0, fc=WHITE, ec=SLATE, lw=0.7)
    s.text(x1 + 27.5, 41.0, "ResNet-50", bold=True, size=6.4, color=INK)
    s.text(x1 + 27.5, 50.5, "2048-d", size=5.7, color=GRAY)
    rbox(s, x1 + 61.0, 32.0, 55.0, 26.0, fc=WHITE, ec=SLATE, lw=0.7)
    s.text(x1 + 88.5, 41.0, "ViT-B/16", bold=True, size=6.4, color=INK)
    s.text(x1 + 88.5, 50.5, "768-d", size=5.7, color=GRAY)

    ortho_arrow(s, x1 + 27.5, 58.0, x1 + 27.5, 67.5, BLUE, lw=0.75)
    ortho_arrow(s, x1 + 88.5, 58.0, x1 + 88.5, 67.5, BLUE, lw=0.75)

    rbox(s, x1, 68.5, w1, 27.0, fc=WHITE, ec=BLUE, lw=0.85)
    s.text(x1 + w1 / 2, 77.5, "B: Dual Fusion (0.45–0.55)", bold=True, size=6.5, color=INK)
    s.text(x1 + w1 / 2, 87.5, "Weighted by est. skin tone", size=5.8, color=SLATE)

    ortho_arrow(s, x1 + w1 / 2, 95.5, x1 + w1 / 2, 103.5, BLUE, lw=0.75)

    rbox(s, x1, 104.5, w1, 24.0, fc=WHITE, ec=BLUE, lw=0.85)
    s.text(x1 + w1 / 2, 113.0, "FC: FairCal Logit Offset", bold=True, size=6.4, color=INK)
    s.text(x1 + w1 / 2, 121.8, "80th pct. benign calibration", size=5.7, color=SLATE)

    # Metric pill at bottom of Stage 1
    rbox(s, x1, 134.5, w1, 15.0, fc=BLUE, ec=BLUE, lw=0.6, r=2.0)
    s.text(x1 + w1 / 2, 142.0, "AUC 0.740 | Acc 77.6% | Se 49.4%", bold=True, size=5.4, color=WHITE)

    # Arrow Stage 1 -> Stage 2
    ortho_arrow(s, st1[0] + st1[1] + 1.0, 82.0, st2[0] - 1.5, 82.0, SLATE, lw=0.95)
    t_kb = s.text((st1[0] + st1[1] + st2[0]) / 2, 72.0, "Keep\nB+FC", size=5.1, bold=True, color=BLUE)
    t_kb.set_bbox({"facecolor": WHITE, "edgecolor": "none", "pad": 0.4})

    # ---- Stage 2 internal orthogonal diagram ----
    x2_l = st2[0] + 9.0
    bw2 = 96.0
    mods2 = [
        (33.0, f"B: VisFusion  ({w_b:.1f}%)", BLUE, BLUE_BG),
        (60.0, f"Q: kNN 4-ref  ({w_q:.1f}%)", SLATE, GRAY_BG),
        (87.0, f"V: Qwen-3.8 + Cards  ({w_v:.1f}%)", VERM, WHITE),
    ]
    for my, mlbl, mec, mfc in mods2:
        rbox(s, x2_l, my, bw2, 20.5, fc=mfc, ec=mec, lw=0.75)
        s.text(x2_l + bw2 / 2, my + 10.3, mlbl, bold=(mec == VERM), size=6.0, color=INK)
        # horizontal tap to collector bus
        s.line(x2_l + bw2, my + 10.3, x2_l + bw2 + 7.5, my + 10.3, SLATE, 0.75)
    # vertical collector bus
    bus_x = x2_l + bw2 + 7.5
    s.line(bus_x, 43.3, bus_x, 97.3, SLATE, 0.75)
    ortho_arrow(s, bus_x, 70.3, bus_x + 8.5, 70.3, SLATE, lw=0.75)

    # Sum + FC + Gray zone gate
    gx, gw = bus_x + 9.0, 50.0
    rbox(s, gx, 52.0, gw, 36.5, fc=WHITE, ec=VERM, lw=0.9)
    s.text(gx + gw / 2, 62.5, "Blend", bold=True, size=6.4, color=INK)
    s.text(gx + gw / 2, 71.5, "+ FC", bold=True, size=6.4, color=BLUE)
    s.text(gx + gw / 2, 81.0, f"[{gz_lo:.1f}, {gz_hi:.1f}%]", size=5.4, color=GRAY)

    # Direct Exit downward box inside Stage 2
    ortho_arrow(s, gx + gw / 2, 88.5, gx + gw / 2, 111.5, SLATE, lw=0.75)
    s.text(gx + gw / 2 + 13.5, 99.5, "Outside", size=5.4, color=GRAY)
    rbox(s, x2_l, 112.5, st2[1] - 18.0, 17.5, fc=WHITE, ec=SLATE, lw=0.7)
    s.text(st2[0] + st2[1] / 2, 121.3, f"Direct Exit: n = {n_dir}  ({fn_dir} mal. missed)", bold=True, size=5.8, color=INK)

    # Metric pill at bottom of Stage 2
    rbox(s, x2_l, 134.5, st2[1] - 18.0, 15.0, fc=VERM, ec=VERM, lw=0.6, r=2.0)
    s.text(st2[0] + st2[1] / 2, 142.0, "AUC 0.765 | Acc 76.5% | Se 51.8%", bold=True, size=5.4, color=WHITE)

    # Arrow Stage 2 -> Stage 3 (gray zone cases)
    ortho_arrow(s, gx + gw, 70.3, st3[0] - 1.5, 70.3, VERM, lw=0.95)
    t_gz = s.text((st2[0] + st2[1] + st3[0]) / 2, 60.5, f"n=\n{n_p1}", bold=True, size=4.9, color=VERM)
    t_gz.set_bbox({"facecolor": WHITE, "edgecolor": "none", "pad": 0.3})

    # ---- Stage 3 internal orthogonal diagram ----
    x3, w3 = st3[0] + 10.0, st3[1] - 20.0
    rbox(s, x3, 33.0, w3, 27.0, fc=WHITE, ec=VERM, lw=0.8)
    s.text(x3 + w3 / 2, 42.5, f"R1: BiomedCLIP Review", bold=True, size=6.4, color=INK)
    s.text(x3 + w3 / 2, 52.0, f"n = {n_p1}  →  {n_r1_exit} exit, {n_p2} pass", size=5.8, color=SLATE)

    ortho_arrow(s, x3 + w3 / 2, 60.0, x3 + w3 / 2, 68.5, VERM, lw=0.75)
    s.text(x3 + w3 / 2 + 16.0, 64.2, f"n = {n_p2}", size=5.5, color=VERM)

    rbox(s, x3, 69.5, w3, 27.0, fc=WHITE, ec=VERM, lw=0.8)
    s.text(x3 + w3 / 2, 79.0, "R2: Crop + PAD kNN", bold=True, size=6.4, color=INK)
    s.text(x3 + w3 / 2, 88.5, "1,240 PAD ref. images", size=5.8, color=SLATE)

    # Split to Auto-Exit / Handoff
    ortho_arrow(s, x3 + 31.0, 96.5, x3 + 31.0, 106.5, BLUE, lw=0.75)
    ortho_arrow(s, x3 + 101.0, 96.5, x3 + 101.0, 106.5, SLATE, lw=0.75)

    rbox(s, x3, 107.5, 63.0, 21.5, fc=BLUE_BG, ec=BLUE, lw=0.75)
    s.text(x3 + 31.5, 114.8, "Auto-Exit", bold=True, size=6.0, color=BLUE)
    s.text(x3 + 31.5, 123.0, f"n = {n_auto}", size=5.8, color=INK)

    rbox(s, x3 + 69.0, 107.5, 63.0, 21.5, fc=GRAY_BG, ec=SLATE, lw=0.75)
    s.text(x3 + 100.5, 114.8, "Handoff", bold=True, size=6.0, color=SLATE)
    s.text(x3 + 100.5, 123.0, f"n = {n_ho}*", size=5.8, color=INK)

    # Metric pill at bottom of Stage 3
    rbox(s, x3, 134.5, w3, 15.0, fc=VERM, ec=VERM, lw=0.6, r=2.0)
    s.text(x3 + w3 / 2, 142.0, "AUC 0.753 | Acc 80.3% | Se 57.2%", bold=True, size=5.4, color=WHITE)

    return s


# ==============================================================================
# Fig05: DDI Skin Tone Malignant Sensitivity (Single-column, 252 pt)
# ==============================================================================
def fig05_ddi_skin(ca: dict) -> Sheet:
    rows = [("M1", "M1 Color LR"), ("M3a", "M3a RF"), ("M4a", "M4a ResNet-50"), ("M4b", "M4b ViT-B/16")]
    return _endpoint_dot_ci(
        rows, ca["ddi"]["models"], "12", "56", "FST I–II", "FST V–VI",
        "Sensitivity (%)", (74, 242, 0, 85), (0, 20, 40, 60, 80),
    )


# ==============================================================================
# Fig06: DDI SkinGuard Minimalist 2D Trajectory (Single-column, 252 pt)
# ==============================================================================
def fig06_ddi_skinguard(ca: dict) -> Sheet:
    s = Sheet(height=176, width=SINGLE)
    models = {r["model"]: r for r in ca["skinguard_compact"]["models"]}

    b_x = (36, 240, 5, 17)
    b_y = (126, 10, 40, 62)

    for tk in (6, 8, 10, 12, 14, 16):
        xx = span(tk, *b_x)
        s.line(xx, b_y[1], xx, b_y[0], GRID, 0.5)
        s.text(xx, b_y[0] + 8.0, f"{tk}", size=7.5, color=GRAY)
    for tk in (40, 45, 50, 55, 60):
        yy = span(tk, *b_y)
        s.line(b_x[0], yy, b_x[1], yy, GRID, 0.5)
        s.text(b_x[0] - 4.5, yy, f"{tk}", align="right", size=7.5, color=GRAY)
    s.line(b_x[0], b_y[0], b_x[1], b_y[0], SLATE, 0.75)
    s.line(b_x[0], b_y[1], b_x[0], b_y[0], SLATE, 0.75)

    s.text((b_x[0] + b_x[1]) / 2, b_y[0] + 20.0, "← Fairer  |  Sensitivity Range (pp)", bold=True, size=8.0, color=INK)
    s.ax.text(9.5, (b_y[0] + b_y[1]) / 2, "Overall Sensitivity (%)  ↑",
              va="center", ha="center", rotation=90, fontsize=8.0, fontweight="bold", color=INK)

    # Diagonal vector arrow for Better (top-left)
    ortho_arrow(s, b_x[0] + 16, b_y[1] + 15, b_x[0] + 6, b_y[1] + 5, BLUE, lw=1.0)
    s.left(b_x[0] + 19, b_y[1] + 11.5, "Better", bold=True, size=7.6, color=BLUE)

    pts = (
        ("ResNet50_FC", "ResNet-50 + FC", GRAY, "s"),
        ("ViT_FC", "ViT-B/16 + FC", SLATE, "P"),
        ("VisFusion_FC", "VisFusion + FC", BLUE, "D"),
        ("SG_P0_FC", "SkinGuard P0 + FC", VERM, "o"),
        ("SG_P2_FC", "SkinGuard P2 + FC", VERM, "^"),
    )
    coords = {k: (span(models[k]["range_pp"], *b_x), span(models[k]["sens"] * 100, *b_y)) for k, *_ in pts}
    seq = ("ViT_FC", "VisFusion_FC", "SG_P0_FC", "SG_P2_FC")
    for a, b in zip(seq[:-1], seq[1:]):
        x0, y0 = coords[a]; x1, y1 = coords[b]
        dx, dy = x1 - x0, y1 - y0
        d = (dx * dx + dy * dy) ** 0.5
        ortho_arrow(s, x0 + dx / d * 7, y0 + dy / d * 7, x1 - dx / d * 7.5, y1 - dy / d * 7.5, GRAY, lw=0.85, ls="--")

    for k, lbl, col, mk in pts:
        x, y = coords[k]
        s.ax.plot(x, y, marker=mk, linestyle="none", markersize=6.4,
                  mfc=WHITE if k == "SG_P0_FC" else col, mec=VERM if k == "SG_P0_FC" else INK, mew=1.0 if k == "SG_P0_FC" else 0.7, zorder=5)

    # Compact legend (zero extra clutter)
    leg = ((14, 160, 0), (102, 160, 1), (178, 160, 2), (34, 170, 3), (138, 170, 4))
    for lx, ly, idx in leg:
        k, lbl, col, mk = pts[idx]
        s.ax.plot(lx, ly, marker=mk, linestyle="none", markersize=4.6,
                  mfc=WHITE if k == "SG_P0_FC" else col, mec=VERM if k == "SG_P0_FC" else INK, mew=0.9 if k == "SG_P0_FC" else 0.6, zorder=5)
        s.left(lx + 6.0, ly, lbl, size=6.6, color=INK)
    return s


# ==============================================================================
# Fig07: PAD Age Benign Specificity (Single-column, 252 pt)
# ==============================================================================
def fig07_pad_age(ca: dict) -> Sheet:
    rows = [
        ("M1", "M1 Color LR"),
        ("M4a", "M4a ResNet-50"),
        ("M4b", "M4b ViT-B/16"),
        ("M2+M4a", "M2 + M4a"),
        ("M4b_A2_GroupDRO", "M4b + Group DRO"),
    ]
    return _endpoint_dot_ci(
        rows, ca["pad"]["models"], "<50", ">=65", "Age <50", "Age ≥65",
        "Specificity (%)", (78, 242, 58, 96), (60, 70, 80, 90),
    )


def _endpoint_dot_ci(rows, models_dict, g0, g1, l0, l1, xlab, xb, xticks) -> Sheet:
    top, step = 14.0, 22.0
    bot = top + len(rows) * step - 6.0
    height = bot + 42.0
    s = Sheet(height=height, width=SINGLE)

    for tk in xticks:
        xx = span(tk, *xb)
        s.line(xx, top - 6, xx, bot, GRID, 0.5)
        s.text(xx, bot + 8.0, f"{tk}", size=7.5, color=GRAY)
    s.line(xb[0], bot, xb[1], bot, SLATE, 0.75)
    s.text((xb[0] + xb[1]) / 2, bot + 20.0, xlab + "  —  Higher →", bold=True, size=8.0, color=INK)

    for i, (k, lbl) in enumerate(rows):
        y = top + 5.0 + i * step
        d0, d1 = models_dict[k]["groups"][g0], models_dict[k]["groups"][g1]
        s.left(4, y, lbl, size=7.2, color=INK, bold=(k in ("M4a", "M4b", "M2+M4a", "M4b_A2_GroupDRO")))
        x0, x1 = span(d0["rate"] * 100, *xb), span(d1["rate"] * 100, *xb)
        s.line(x0, y - 3.3, x1, y + 3.3, GRID, 1.15, z=2)
        for obj, dy, col, mk in ((d0, -3.3, BLUE, "o"), (d1, 3.3, VERM, "s")):
            cx = span(obj["rate"] * 100, *xb)
            lx, rx = span(obj["ci95"][0] * 100, *xb), span(obj["ci95"][1] * 100, *xb)
            s.line(lx, y + dy, rx, y + dy, col, 0.95, z=3)
            for t in (lx, rx):
                s.line(t, y + dy - 1.8, t, y + dy + 1.8, col, 0.75, z=3)
            s.ax.plot(cx, y + dy, marker=mk, linestyle="none", markersize=4.6,
                      mfc=col, mec=INK, mew=0.6, zorder=5)

    ly = height - 8.0
    s.ax.plot(82, ly, marker="o", linestyle="none", markersize=4.6, mfc=BLUE, mec=INK, mew=0.6, zorder=5)
    s.left(89, ly, l0, size=7.5, color=INK)
    s.ax.plot(164, ly, marker="s", linestyle="none", markersize=4.6, mfc=VERM, mec=INK, mew=0.6, zorder=5)
    s.left(171, ly, l1, size=7.5, color=INK)
    return s


# ==============================================================================
# Fig08: PAD Benign Diagnosis Mix (Single-column, 252 pt)
# ==============================================================================
def fig08_pad_spectrum(res: dict) -> Sheet:
    s = Sheet(height=152, width=SINGLE)
    counts = res["pad"]["spectrum"]["counts"]
    groups = [("<50 yr", "<50"), ("50–64 yr", "50-64"), ("≥65 yr", ">=65")]
    bx0, bx1 = 44.0, 236.0
    top, bh, gap = 28.0, 24.0, 11.0

    for tk in (0, 25, 50, 75, 100):
        xx = span(tk, bx0, bx1, 0, 100)
        s.line(xx, top - 6, xx, top + 3 * bh + 2 * gap, GRID, 0.5)
        s.text(xx, top + 3 * bh + 2 * gap + 8.5, f"{tk}%", size=7.4, color=GRAY)
    s.line(bx0, top + 3 * bh + 2 * gap, bx1, top + 3 * bh + 2 * gap, SLATE, 0.75)

    for i, (lbl, key) in enumerate(groups):
        y = top + i * (bh + gap)
        nev, sek = counts[key]["NEV"], counts[key]["SEK"]
        tot = nev + sek
        p_nev = 100.0 * nev / tot
        w_nev = (bx1 - bx0) * (nev / tot)
        s.text(bx0 - 6, y + bh / 2, lbl, align="right", size=7.5, bold=True, color=INK)
        s.ax.add_patch(Rectangle((bx0, y), w_nev, bh, facecolor=BLUE, edgecolor=WHITE, lw=0.7, zorder=2))
        s.ax.add_patch(Rectangle((bx0 + w_nev, y), (bx1 - bx0) - w_nev, bh, facecolor=VERM, edgecolor=WHITE, lw=0.7, zorder=2))
        if p_nev >= 20:
            s.text(bx0 + w_nev / 2, y + bh / 2, f"{nev} ({p_nev:.0f}%)", size=6.7, bold=True, color=WHITE)
        if 100 - p_nev >= 20:
            s.text(bx0 + w_nev + ((bx1 - bx0) - w_nev) / 2, y + bh / 2, f"{sek} ({100-p_nev:.0f}%)", size=6.7, bold=True, color=WHITE)
        if p_nev < 20:
            s.left(bx0 + 1, y - 5.2, f"n={nev}", size=6.0, bold=True, color=BLUE)
        if 100 - p_nev < 20:
            s.text(bx1 - 1, y - 5.2, f"n={sek}", align="right", size=6.0, bold=True, color=VERM)

    # Clean top legend
    s.ax.add_patch(Rectangle((70, 9.5), 8.5, 6.5, facecolor=BLUE, edgecolor="none", zorder=3))
    s.left(82, 12.8, "Nevus (NEV)", size=7.5, color=INK)
    s.ax.add_patch(Rectangle((150, 9.5), 8.5, 6.5, facecolor=VERM, edgecolor="none", zorder=3))
    s.left(162, 12.8, "Keratosis (SEK)", size=7.5, color=INK)
    s.text((bx0 + bx1) / 2, 141.0, "Share of Benign Lesions (%)", bold=True, size=7.8, color=INK)
    return s


# ==============================================================================
# Fig09: PAD 10-Split Stability (Double-column, 516 pt, crystal clear 2-panel)
# ==============================================================================
def fig09_pad_10split() -> Sheet:
    rf = pd.read_csv(RES_DIR / "tables" / "refits.csv")
    rf = rf[(rf["dataset"] == "pad") & (rf["model"].isin(["M2+M4a", "M4b_A2_GroupDRO"]))]

    s = Sheet(height=158, width=WIDTH)
    panels = [
        ((38.0, 238.0), "delta_auc", 1.0, (-0.018, 0.032), (-0.01, 0.00, 0.01, 0.02, 0.03), 2,
         "(a) Paired ΔAUC (Higher is better ↑)"),
        ((296.0, 496.0), "range_reduction", 100.0, (-4.5, 12.5), (-4, 0, 4, 8, 12), 0,
         "(b) Range Reduction in pp (Higher is better ↑)"),
    ]
    top, bot = 24.0, 118.0
    series = [("M2+M4a", "M2 + M4a (vs M4a)", BLUE, "o"), ("M4b_A2_GroupDRO", "M4b + Group DRO (vs M4b)", VERM, "s")]

    for (x0, x1), col, mult, (ylo, yhi), ticks, ndec, title in panels:
        s.text((x0 + x1) / 2, 11.0, title, bold=True, size=8.4, color=INK)
        for tk in ticks:
            yy = span(tk, bot, top, ylo, yhi)
            is0 = abs(tk) < 1e-12
            s.line(x0, yy, x1, yy, SLATE if is0 else GRID, 0.85 if is0 else 0.5)
            s.text(x0 - 4.5, yy, f"{tk:.{ndec}f}" if ndec else f"{int(tk)}", align="right", size=7.2, color=GRAY)
        s.line(x0, bot, x1, bot, SLATE, 0.75)

        xs_split = [span(sp, x0 + 8, x1 - 8, 1, 10) for sp in range(1, 11)]
        for sp, xx in zip(range(1, 11), xs_split):
            s.text(xx, bot + 8.5, f"{sp}", size=7.2, color=INK if sp == 1 else GRAY, bold=(sp == 1))
        s.text((x0 + x1) / 2, bot + 19.5, "Split Index (1 = primary split)", bold=True, size=7.6, color=INK)

        for mk_key, lbl, color, mk in series:
            sub = rf[rf["model"] == mk_key].sort_values("split")
            ys = [span(v * mult, bot, top, ylo, yhi) for v in sub[col].to_numpy()]
            s.ax.plot(xs_split, ys, color=color, lw=1.0, ls="-", alpha=0.65, zorder=3)
            s.ax.plot(xs_split, ys, marker=mk, linestyle="none", markersize=4.8,
                      mfc=color, mec=INK, mew=0.6, zorder=5)

    # Single shared legend centered at bottom
    ly = 149.5
    s.ax.plot(162, ly, marker="o", linestyle="none", markersize=4.8, mfc=BLUE, mec=INK, mew=0.6, zorder=5)
    s.left(169, ly, "M2 + M4a (vs M4a)", size=7.6, color=INK)
    s.ax.plot(268, ly, marker="s", linestyle="none", markersize=4.8, mfc=VERM, mec=INK, mew=0.6, zorder=5)
    s.left(275, ly, "M4b + Group DRO (vs M4b)", size=7.6, color=INK)
    return s


SG_JSON = ROOT / "outputs" / "ieee" / "skinguard_extension" / "skinguard_extension_results.json"


def main() -> None:
    setup("Times New Roman", None, None)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old_file in OUT_DIR.glob("Fig*"):
        if old_file.suffix.lower() in (".png", ".pdf"):
            old_file.unlink()
    res = json.loads((RES_DIR / "results.json").read_text(encoding="utf-8"))
    ca = json.loads(CA_JSON.read_text(encoding="utf-8"))
    sg = json.loads(SG_JSON.read_text(encoding="utf-8"))

    builders = [
        ("Fig01_cohorts", lambda: fig01_cohorts(res)),
        ("Fig02_nested_cv", fig02_nested_cv),
        ("Fig03_mainline_configurations", fig03_mainline_configurations),
        ("Fig04_skinguard_pipeline", lambda: fig04_skinguard_pipeline(sg)),
        ("Fig05_ddi_skin_sensitivity", lambda: fig05_ddi_skin(ca)),
        ("Fig06_ddi_skinguard_tradeoff", lambda: fig06_ddi_skinguard(ca)),
        ("Fig07_pad_age_specificity", lambda: fig07_pad_age(ca)),
        ("Fig08_pad_benign_spectrum", lambda: fig08_pad_spectrum(res)),
        ("Fig09_pad_10split_stability", fig09_pad_10split),
    ]
    for name, fn in builders:
        sh = fn()
        sh.save(OUT_DIR, name, ("pdf", "slides"))
        (OUT_DIR / f"{name}_300.png").replace(OUT_DIR / f"{name}.png")
        print(f"OK  {name} (PDF + 300 dpi PNG)")


if __name__ == "__main__":
    main()
