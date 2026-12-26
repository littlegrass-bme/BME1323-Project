"""Draw clean modular architecture schematic: fig23_model_modules_overview.

Band (a): Mainline models and interventions (5x4 nested CV).
Band (b): DDI extension modular ladder (SkinGuard, 5-fold F/C/D/E).
Uses src/ieee/sheet.py typography and Okabe-Ito palette with zero gray footnotes.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "ieee"))

from matplotlib.patches import FancyBboxPatch  # noqa: E402
from sheet import INK, RULE, SECONDARY, Sheet, pal, setup  # noqa: E402

OUT_FIG = ROOT / "outputs" / "ieee" / "figures"


def card(s: Sheet, x: float, y: float, w: float, h: float, title: str, sub: str | None = None,
         fc: str = "#F5F7F9", ec: str = RULE, lw: float = 0.75, bold_title: bool = True,
         t_size: float = 8.0, s_size: float = 6.9, t_color: str = INK, s_color: str = SECONDARY,
         ls: str = "-") -> None:
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=3.2",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=2,
    )
    s.ax.add_patch(patch)
    if sub:
        s.text(x + w / 2, y + h * 0.36, title, bold=bold_title, size=t_size, color=t_color)
        s.text(x + w / 2, y + h * 0.70, sub, bold=False, size=s_size, color=s_color)
    else:
        s.text(x + w / 2, y + h / 2, title, bold=bold_title, size=t_size, color=t_color)


def chip(s: Sheet, x: float, y: float, w: float, h: float, label: str, fc: str, ec: str = INK,
         color: str = INK, size: float = 6.6) -> None:
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=2.0",
        facecolor=fc, edgecolor=ec, linewidth=0.55, zorder=3,
    )
    s.ax.add_patch(patch)
    s.text(x + w / 2, y + h / 2, label, bold=True, size=size, color=color)


def build_figure() -> Sheet:
    s = Sheet(height=252)

    # ------------------------------------------------------------------
    # Band (a): Mainline Models & Interventions (5x4 Nested CV)
    # ------------------------------------------------------------------
    s.head(4, 10, "(a) Mainline models and interventions (5 × 4 nested CV)")
    s.rule(19)

    # Left: Input Image
    card(s, 4, 52, 62, 44, "Lesion", "Image", fc="#EEF3F6", ec=SECONDARY, lw=0.85, t_size=8.2, s_size=7.4)

    # Middle-left: Two feature branches
    card(s, 84, 30, 108, 34, "Handcrafted (36-d)", "M1 Color LR  ·  M3a RF",
         fc="#FDF4E3", ec=pal.ORANGE, lw=0.85, t_size=7.7, s_size=6.6)
    card(s, 84, 79, 108, 34, "Frozen Backbones", "M4a ResNet-50  ·  M4b ViT",
         fc="#E8F2F9", ec=pal.BLUE, lw=0.85, t_size=7.7, s_size=6.6)

    # Middle-right: Interventions (branching from Frozen Backbones)
    card(s, 214, 79, 102, 34, "M2 + M4a Fusion", "Color contrast + ResNet",
         fc="#E5F4FA", ec=pal.SKY, lw=0.85, t_size=7.6, s_size=6.5)
    card(s, 214, 29, 102, 34, "M4b + Group DRO", "Worst-cell opt. (6 cells)",
         fc="#E6F5F0", ec=pal.GREEN, lw=0.85, t_size=7.6, s_size=6.5)

    # Right: Common rule -> Endpoints
    card(s, 338, 49, 80, 46, "Common Rule", "Inner Spec ≥ 80%",
         fc="#F4F6F8", ec=SECONDARY, lw=0.85, t_size=7.8, s_size=6.8)
    card(s, 434, 30, 78, 34, "DDI (Images)", "Sensitivity (FST)",
         fc="#FDF0EB", ec=pal.RED, lw=0.8, t_size=7.6, s_size=6.6)
    card(s, 434, 79, 78, 34, "PAD (Patients)", "Specificity (Age)",
         fc="#E6F5F0", ec=pal.GREEN, lw=0.8, t_size=7.6, s_size=6.6)

    # Arrows for Band (a) — unambiguous routing:
    # Handcrafted bypasses interventions cleanly along the top into Common Rule
    s.arrow(66, 66, 82, 47, SECONDARY)
    s.arrow(66, 82, 82, 96, SECONDARY)
    s.line(138, 30, 138, 23.5, pal.ORANGE, 0.9)
    s.line(138, 23.5, 378, 23.5, pal.ORANGE, 0.9)
    s.arrow(378, 23.5, 378, 47.5, pal.ORANGE)
    # Only Frozen Backbones feed into the two interventions
    s.arrow(192, 96, 212, 96, pal.SKY)
    s.arrow(192, 88, 212, 46, pal.GREEN)
    s.arrow(316, 46, 336, 64, SECONDARY)
    s.arrow(316, 96, 336, 80, SECONDARY)
    s.arrow(418, 63, 432, 47, SECONDARY)
    s.arrow(418, 81, 432, 96, SECONDARY)

    # ------------------------------------------------------------------
    # Band (b): DDI Extension Modular Ladder (SkinGuard, 5-fold F/C/D/E)
    # ------------------------------------------------------------------
    s.head(4, 134, "(b) DDI extension modular ladder — SkinGuard (5-fold F / C / D / E)")
    s.rule(143)

    # Outer container cards for the 3 ladder stages
    # Stage 1: VisFusion + FC (strict 5-fold)
    card(s, 4, 156, 132, 82, "", None, fc="#F3F9FC", ec=pal.SKY, lw=1.0)
    s.text(70, 167, "1. VisFusion + FC", bold=True, size=8.3, color=INK)
    chip(s, 14, 180, 112, 19, "B: ResNet-50 + ViT-B/16", "#D9EDF8", pal.BLUE, size=6.7)
    chip(s, 14, 205, 112, 19, "FC: FairCal Logit Offset", "#E0F2EC", pal.GREEN, size=6.7)
    s.text(70, 231, "Strict 5-fold · No API", size=6.7, color=SECONDARY)

    # Stage 2: SkinGuard P0 + FC (retrospective)
    card(s, 162, 156, 152, 82, "", None, fc="#FEF8EC", ec=pal.ORANGE, lw=1.0, ls="--")
    s.text(238, 167, "2. SkinGuard P0 + FC", bold=True, size=8.3, color=INK)
    chip(s, 172, 180, 62, 19, "B + FC (kept)", "#EBF4F8", RULE, size=6.4)
    chip(s, 240, 180, 64, 19, "Q: kNN (4 ref)", "#FDEBC8", pal.ORANGE, size=6.4)
    chip(s, 172, 205, 132, 19, "V: Qwen-3.8 + Knowledge Cards", "#FDE0B5", pal.ORANGE, size=6.6)
    s.text(238, 231, "Retrospective · Initial Triage", size=6.7, color=SECONDARY)

    # Stage 3: SkinGuard P2 + FC (retrospective, 2-round review)
    card(s, 340, 156, 172, 82, "", None, fc="#FDF1ED", ec=pal.RED, lw=1.05, ls="--")
    s.text(426, 167, "3. SkinGuard P2 + FC", bold=True, size=8.3, color=INK)
    chip(s, 350, 180, 152, 19, "Gray Zone [42.5%, 57.5%] (240 / 651)", "#F9DCD3", pal.RED, size=6.4)
    chip(s, 350, 205, 73, 19, "R1: BiomedCLIP", "#FCD4C6", pal.RED, size=6.3)
    chip(s, 429, 205, 73, 19, "R2: Crop + PAD", "#FCD4C6", pal.RED, size=6.3)
    s.text(426, 231, "633 Auto-Exit  ·  18 Handoffs", size=6.7, color=SECONDARY)

    # Progression arrows between ladder stages
    s.arrow(136, 197, 160, 197, pal.ORANGE)
    s.text(148, 187, "+ Q, V", size=6.2, bold=True, color=SECONDARY)
    s.arrow(314, 197, 338, 197, pal.RED)
    t_r = s.text(326, 187, "+ R1/R2", size=5.9, bold=True, color=SECONDARY)
    t_r.set_bbox({"facecolor": "white", "edgecolor": "none", "pad": 0.4})

    return s


def main() -> None:
    setup("Times New Roman", None, None)
    sheet = build_figure()
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    sheet.save(OUT_FIG, "fig23_model_modules_overview", ("pdf", "svg", "slides"))
    (OUT_FIG / "fig23_model_modules_overview_300.png").replace(OUT_FIG / "fig23_model_modules_overview.png")
    print("Generated fig23_model_modules_overview.png successfully.")


if __name__ == "__main__":
    main()
