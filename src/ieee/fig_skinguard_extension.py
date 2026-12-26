"""Minimalist single-column IEEE Figure 20: SkinGuard DDI trade-off trajectory.

Only 5 same-split points (ResNet-50+FC, ViT-B/16+FC, VisFusion+FC, SkinGuard P0+FC,
SkinGuard P2+FC). Zero gray footnotes, zero inline number clutter, zero extra panels.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "ieee"))

from sheet import INK, LIGHT, RULE, SECONDARY, SINGLE, Sheet, pal, setup, span  # noqa: E402

RESULTS = ROOT / "outputs" / "ieee" / "skinguard_extension" / "skinguard_extension_results.json"
OUT_FIG = ROOT / "outputs" / "ieee" / "figures"
PAPER_FIG = ROOT / "deliverables" / "ieee" / "paper" / "figures"
FINAL_FIG = ROOT / "deliverables" / "BME1323_FINAL" / "05_图表与制图" / "01_英文插图"

POINTS = (
    ("ResNet50_FC", "ResNet-50 + FC", pal.MODEL_COLORS["M4a"], "s"),
    ("ViT_FC", "ViT-B/16 + FC", pal.MODEL_COLORS["M4b"], "P"),
    ("VisFusion_FC", "VisFusion + FC", pal.SKY, "D"),
    ("SG_P0_FC", "SkinGuard P0 + FC", pal.ORANGE, "o"),
    ("SG_P2_FC", "SkinGuard P2 + FC", pal.RED, "^"),
)


def build_figure(data: dict) -> Sheet:
    s = Sheet(height=192, width=SINGLE)
    models = data["models"]

    b_x = (38, 238, 5, 17)     # Range (pp)
    b_y = (142, 12, 40, 62)    # Overall Sensitivity (%)

    # Gridlines & axes
    for tk in (6, 8, 10, 12, 14, 16):
        xx = span(tk, *b_x)
        s.line(xx, b_y[1], xx, b_y[0], LIGHT, 0.5)
        s.text(xx, b_y[0] + 8.5, f"{tk}", size=7.8, color=SECONDARY)
    for tk in (40, 45, 50, 55, 60):
        yy = span(tk, *b_y)
        s.line(b_x[0], yy, b_x[1], yy, LIGHT, 0.5)
        s.text(b_x[0] - 5, yy, f"{tk}", align="right", size=7.8, color=SECONDARY)

    s.line(b_x[0], b_y[0], b_x[1], b_y[0], RULE, 0.75)
    s.line(b_x[0], b_y[1], b_x[0], b_y[0], RULE, 0.75)

    # Clean axis titles with directional arrows
    s.text((b_x[0] + b_x[1]) / 2, b_y[0] + 20.5, "← Fairer  |  Sensitivity Range (pp)", bold=True, size=8.3)
    s.ax.text(
        10, (b_y[0] + b_y[1]) / 2, "Overall Sensitivity (%)  ↑",
        va="center", ha="center", rotation=90, fontsize=8.3, fontweight="bold", color=INK,
    )

    # Crisp vector diagonal arrow + "Better" cue in empty top-left corner
    s.arrow(b_x[0] + 15, b_y[1] + 14, b_x[0] + 5.5, b_y[1] + 4.5, color=pal.GREEN)
    s.left(b_x[0] + 18, b_y[1] + 10.5, "Better", bold=True, size=8.0, color=pal.GREEN)

    # Progression arrows: ViT+FC -> VisFusion+FC -> P0+FC -> P2+FC
    coords = {}
    for key, label, color, shape in POINTS:
        m = models[key]
        coords[key] = (
            span(m["range"]["point"] * 100, *b_x),
            span(m["sens"]["point"] * 100, *b_y),
        )

    seq = ("ViT_FC", "VisFusion_FC", "SG_P0_FC", "SG_P2_FC")
    for a, b in zip(seq[:-1], seq[1:]):
        x0, y0 = coords[a]
        x1, y1 = coords[b]
        dx, dy = x1 - x0, y1 - y0
        dist = (dx * dx + dy * dy) ** 0.5
        pad_s, pad_e = 7.0, 7.5
        s.ax.annotate(
            "",
            xy=(x1 - dx / dist * pad_e, y1 - dy / dist * pad_e),
            xytext=(x0 + dx / dist * pad_s, y0 + dy / dist * pad_s),
            arrowprops={"arrowstyle": "-|>", "lw": 0.9, "color": pal.GRAY, "ls": "--", "mutation_scale": 8.0},
            zorder=3,
        )

    # Markers
    for key, label, color, shape in POINTS:
        x, y = coords[key]
        s.ax.plot(
            x, y, marker=shape, linestyle="none", markersize=6.8,
            mfc=color, mec=INK, mew=0.75, zorder=5,
        )

    # Compact two-column legend at the very bottom
    leg_pos = (
        (16, 177, 0), (104, 177, 1), (180, 177, 2),
        (36, 186.5, 3), (138, 186.5, 4),
    )
    for lx, ly, idx in leg_pos:
        key, label, color, shape = POINTS[idx]
        s.ax.plot(lx, ly, marker=shape, linestyle="none", markersize=4.8, mfc=color, mec=INK, mew=0.6, zorder=5)
        s.left(lx + 6.0, ly, label, size=6.8, color=INK)

    return s


def main() -> None:
    setup("Times New Roman", None, None)
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    sheet = build_figure(data)
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    PAPER_FIG.mkdir(parents=True, exist_ok=True)
    sheet.save(OUT_FIG, "fig20_skinguard_extension", ("pdf", "svg", "png", "slides"))

    shutil.copy2(OUT_FIG / "fig20_skinguard_extension.pdf", PAPER_FIG / "fig20_skinguard_extension.pdf")
    mapping = {
        "fig20_skinguard_extension.pdf": FINAL_FIG / "PDF" / "fig20_skinguard_extension.pdf",
        "fig20_skinguard_extension.svg": FINAL_FIG / "SVG" / "fig20_skinguard_extension.svg",
        "fig20_skinguard_extension.png": FINAL_FIG / "PNG_720dpi" / "fig20_skinguard_extension.png",
        "fig20_skinguard_extension_300.png": FINAL_FIG / "PNG_300dpi" / "fig20_skinguard_extension_300.png",
    }
    for src_name, dst in mapping.items():
        if dst.parent.exists():
            shutil.copy2(OUT_FIG / src_name, dst)
    print("Generated minimalist fig20_skinguard_extension successfully.")


if __name__ == "__main__":
    main()
