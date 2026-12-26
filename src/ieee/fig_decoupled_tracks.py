"""Generate two clean, decoupled single-track figures (zero gray footnotes).

- fig21_ddi_skin_story.png: Track A (DDI Skin Tone, FST I-II vs V-VI Sensitivity)
- fig22_pad_age_story.png:  Track B (PAD Age, <50 vs >=65 Benign Specificity)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "ieee"))

from sheet import INK, LIGHT, RULE, SECONDARY, SINGLE, Sheet, pal, setup, span  # noqa: E402

SUMMARY = ROOT / "outputs" / "ieee" / "course_aligned" / "course_aligned_summary.json"
OUT_FIG = ROOT / "outputs" / "ieee" / "figures"


def draw_paired_endpoints(
    title: str,
    y_label: str,
    rows: list[tuple[str, str]],
    models_dict: dict,
    g_low: str,
    g_high: str,
    lbl_low: str,
    lbl_high: str,
    color_low: str,
    color_high: str,
    x_bounds: tuple[float, float, float, float],
    x_ticks: tuple[int, ...],
) -> Sheet:
    n_rows = len(rows)
    top = 34
    step = 24
    bot = top + n_rows * step - 6
    height = bot + 44
    s = Sheet(height=height, width=SINGLE + 40)

    s.left(6, 12, title, bold=True, size=9.6, color=INK)
    s.rule(21)

    for tk in x_ticks:
        xx = span(tk, *x_bounds)
        s.line(xx, top - 6, xx, bot, LIGHT, 0.5)
        s.text(xx, bot + 8.5, f"{tk}", size=7.8, color=SECONDARY)
    s.line(x_bounds[0], bot, x_bounds[1], bot, RULE, 0.75)
    s.text((x_bounds[0] + x_bounds[1]) / 2, bot + 20.5, y_label, bold=True, size=8.2)

    for i, (key, label) in enumerate(rows):
        y = top + 6 + i * step
        g0 = models_dict[key]["groups"][g_low]
        g1 = models_dict[key]["groups"][g_high]

        s.left(6, y, label, size=8.0, color=INK, bold=(key in ("M4a", "M4b", "M2+M4a", "M4b_A2_GroupDRO")))

        # Connect the two endpoints subtly to show the gap visually
        x0 = span(g0["rate"] * 100, *x_bounds)
        x1 = span(g1["rate"] * 100, *x_bounds)
        s.line(x0, y - 3.6, x1, y + 3.6, LIGHT, 1.1, z=2)

        for val_obj, dy, col, marker in ((g0, -3.6, color_low, "o"), (g1, 3.6, color_high, "s")):
            cx = span(val_obj["rate"] * 100, *x_bounds)
            lx = span(val_obj["ci95"][0] * 100, *x_bounds)
            rx = span(val_obj["ci95"][1] * 100, *x_bounds)
            s.line(lx, y + dy, rx, y + dy, col, 1.0, z=3)
            for t in (lx, rx):
                s.line(t, y + dy - 1.8, t, y + dy + 1.8, col, 0.75, z=3)
            s.ax.plot(cx, y + dy, marker=marker, linestyle="none", markersize=4.8,
                      mfc=col, mec=INK, mew=0.6, zorder=5)

    # Clean bottom legend (only two groups!)
    ly = height - 8.5
    s.ax.plot(88, ly, marker="o", linestyle="none", markersize=4.8, mfc=color_low, mec=INK, mew=0.6, zorder=5)
    s.left(95, ly, lbl_low, size=7.8, color=INK)
    s.ax.plot(186, ly, marker="s", linestyle="none", markersize=4.8, mfc=color_high, mec=INK, mew=0.6, zorder=5)
    s.left(193, ly, lbl_high, size=7.8, color=INK)
    return s


def main() -> None:
    setup("Times New Roman", None, None)
    data = json.loads(SUMMARY.read_text(encoding="utf-8"))
    OUT_FIG.mkdir(parents=True, exist_ok=True)

    # Track A: DDI Skin Tone (Sensitivity)
    f_ddi = draw_paired_endpoints(
        title="DDI Skin Tone: Malignant Sensitivity",
        y_label="Sensitivity (%)  —  Higher →",
        rows=[
            ("M1", "M1 Color LR"),
            ("M3a", "M3a RF"),
            ("M4a", "M4a ResNet-50"),
            ("M4b", "M4b ViT-B/16"),
        ],
        models_dict=data["ddi"]["models"],
        g_low="12",
        g_high="56",
        lbl_low="FST I–II",
        lbl_high="FST V–VI",
        color_low=pal.SKY,
        color_high=pal.RED,
        x_bounds=(82, 282, 0, 85),
        x_ticks=(0, 20, 40, 60, 80),
    )
    f_ddi.save(OUT_FIG, "fig21_ddi_skin_story", ("slides",))
    # Rename _300.png to clean basename
    (OUT_FIG / "fig21_ddi_skin_story_300.png").replace(OUT_FIG / "fig21_ddi_skin_story.png")

    # Track B: PAD Age (Benign Specificity)
    f_pad = draw_paired_endpoints(
        title="PAD-UFES-20 Age: Benign Specificity",
        y_label="Specificity (%)  —  Higher →",
        rows=[
            ("M1", "M1 Color LR"),
            ("M4a", "M4a ResNet-50"),
            ("M4b", "M4b ViT-B/16"),
            ("M2+M4a", "M2 + M4a"),
            ("M4b_A2_GroupDRO", "M4b + Group DRO"),
        ],
        models_dict=data["pad"]["models"],
        g_low="<50",
        g_high=">=65",
        lbl_low="Age <50",
        lbl_high="Age ≥65",
        color_low=pal.GREEN,
        color_high=pal.ORANGE,
        x_bounds=(82, 282, 55, 98),
        x_ticks=(60, 70, 80, 90),
    )
    f_pad.save(OUT_FIG, "fig22_pad_age_story", ("slides",))
    (OUT_FIG / "fig22_pad_age_story_300.png").replace(OUT_FIG / "fig22_pad_age_story.png")
    print("Generated fig21_ddi_skin_story.png and fig22_pad_age_story.png.")


if __name__ == "__main__":
    main()
