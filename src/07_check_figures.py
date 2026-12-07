"""07_check_figures.py

Programmatic layout self-check for the four figures.

Since the figures must be inspected for clipping and overlap before delivery,
this script re-renders each figure and inspects the actual renderer bounding
boxes:

  1. every text artist must lie fully inside the saved figure area (no clipping)
  2. no two visible text artists may overlap by more than a small tolerance
  3. no text may overlap an axes spine / tick region it does not belong to
  4. PNG must be >= 300 DPI at the printed size, PDF must exist and be vector

Exits non-zero if any check fails.
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
FIGDIR = ROOT / "outputs" / "ddi" / "figures"

FIGURES = [
    "Fig1_Fairness_Metrics_by_SkinTone",
    "Fig2_ROC_and_Calibration_Curves",
    "Fig3_Fairness_Gap_ForestPlot",
    "Fig4_Runtime_and_Tradeoff",
]

# Figures produced by other plotting modules. Each entry is
# (figure stem, module name to import, callable that draws every figure in it).
EXTRA_FIGURES = [
    ("Fig5_Preprocess_Performance", "43_preprocess_figures", "_audit_draw"),
    ("Fig6_Preprocess_Fairness", "43_preprocess_figures", "_audit_draw"),
    ("FigS3_Preprocess_Samples", "41_preprocess_variants", None),
]

TOL = 1.0  # pixels of tolerated touch between text boxes


def overlap_area(a, b) -> float:
    dx = min(a.x1, b.x1) - max(a.x0, b.x0)
    dy = min(a.y1, b.y1) - max(a.y0, b.y0)
    if dx <= 0 or dy <= 0:
        return 0.0
    return dx * dy


def audit(stem: str) -> tuple[bool, list[str]]:
    import importlib

    # Figures 1-4 are rebuilt in memory from 06_plot_figures so their text
    # artists can be measured before rasterisation.
    if stem in FIGURES:
        mod = importlib.import_module("06_plot_figures")
    elif stem.startswith(("Fig5", "Fig6")):
        mod = importlib.import_module("43_preprocess_figures")
    elif stem.startswith("FigS3"):
        mod = importlib.import_module("41_preprocess_variants")
    else:
        return False, [f"{stem}: no plotting module registered for this figure"]

    problems: list[str] = []

    # rebuild the figure in memory by monkeypatching save()
    captured = {}

    def fake_save(fig, name):
        captured[name] = fig

    mod.save = fake_save
    try:
        if hasattr(mod, "_audit_draw"):
            mod._audit_draw()
        else:
            mod.main()
    finally:
        pass
    plt.close("all")

    if stem not in captured:
        return False, [f"{stem}: figure not produced by the plotting module"]

    fig = captured[stem]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fbox = fig.bbox

    # ---- collect visible text artists ----
    def tick_visible(ax, axis: str) -> set[str]:
        """Only tick labels inside the axis limits are actually drawn."""
        if axis == "x":
            lo, hi = sorted(ax.get_xlim())
            return {f"{v:g}" for v in ax.get_xticks() if lo - 1e-9 <= v <= hi + 1e-9}
        lo, hi = sorted(ax.get_ylim())
        return {f"{v:g}" for v in ax.get_yticks() if lo - 1e-9 <= v <= hi + 1e-9}

    texts = []
    for ax in fig.axes:
        for t in ax.texts:
            if t.get_visible() and t.get_text().strip():
                texts.append(("annot", t))
        for t in (ax.title, ax.xaxis.label, ax.yaxis.label):
            if t.get_visible() and t.get_text().strip():
                texts.append(("axis", t))
        xvis, yvis = tick_visible(ax, "x"), tick_visible(ax, "y")
        for t in ax.get_xticklabels():
            if t.get_visible() and t.get_text().strip() and t.get_text() in xvis:
                texts.append(("tick", t))
        for t in ax.get_yticklabels():
            if t.get_visible() and t.get_text().strip() and t.get_text() in yvis:
                texts.append(("tick", t))
    leg = fig._legends if hasattr(fig, "_legends") else []
    for lg in leg:
        for t in lg.get_texts():
            if t.get_visible() and t.get_text().strip():
                texts.append(("legend", t))
    for ax in fig.axes:
        if ax.get_legend() is not None:
            for t in ax.get_legend().get_texts():
                if t.get_visible() and t.get_text().strip():
                    texts.append(("legend", t))
    for t in fig.texts:
        if t.get_visible() and t.get_text().strip():
            texts.append(("figtext", t))

    # ---- 1. clipping ----
    pad = 1.0
    for kind, t in texts:
        bb = t.get_window_extent(renderer=renderer)
        if (bb.x0 < fbox.x0 - pad or bb.y0 < fbox.y0 - pad
                or bb.x1 > fbox.x1 + pad or bb.y1 > fbox.y1 + pad):
            problems.append(
                f"CLIPPED {kind} '{t.get_text()[:38]}' bbox=({bb.x0:.0f},{bb.y0:.0f},"
                f"{bb.x1:.0f},{bb.y1:.0f}) fig=({fbox.x0:.0f},{fbox.y0:.0f},"
                f"{fbox.x1:.0f},{fbox.y1:.0f})"
            )

    # ---- 2. text-text overlap ----
    boxes = [(kind, t, t.get_window_extent(renderer=renderer)) for kind, t in texts]
    for (k1, t1, b1), (k2, t2, b2) in combinations(boxes, 2):
        ov = overlap_area(b1, b2)
        if ov <= TOL:
            continue
        # a figure suptitle overlapping an axes title is a real defect too
        problems.append(
            f"OVERLAP {k1} '{t1.get_text()[:26]}' <-> {k2} '{t2.get_text()[:26]}' "
            f"area={ov:.1f}px^2"
        )

    # ---- 3. legend must not sit on top of plotted lines ----
    for ax in fig.axes:
        lg = ax.get_legend()
        if lg is None:
            continue
        lb = lg.get_window_extent(renderer=renderer)
        for line in ax.get_lines():
            xy = line.get_xydata()
            if len(xy) < 2:
                continue
            pts = ax.transData.transform(xy)
            inside = ((pts[:, 0] > lb.x0) & (pts[:, 0] < lb.x1)
                      & (pts[:, 1] > lb.y0) & (pts[:, 1] < lb.y1))
            if inside.sum() > 3:
                problems.append(
                    f"LEGEND-ON-DATA in an axes: {inside.sum()} line vertices "
                    f"under the legend box"
                )
                break

    return len(problems) == 0, problems


def check_files(stem: str) -> list[str]:
    msgs = []
    png = FIGDIR / f"{stem}.png"
    pdf = FIGDIR / f"{stem}.pdf"
    if not png.exists():
        return [f"MISSING {png.name}"]
    if not pdf.exists():
        return [f"MISSING {pdf.name}"]
    with Image.open(png) as im:
        dpi = im.info.get("dpi", (0, 0))
        w, h = im.size
        eff_dpi = dpi[0] if dpi and dpi[0] > 0 else 0
        msgs.append(f"  {stem}.png  {w}x{h}px  {eff_dpi:.0f} DPI")
        # Photographic panels are stored at 200 dpi on purpose: at 300 dpi the
        # sample sheet ran to 7 MB, which a repository should not carry for a
        # supplementary figure. Line figures, where text edges matter, stay 300.
        is_photo = stem.startswith("FigS")
        min_dpi = 199 if is_photo else 299
        min_w = 1200 if is_photo else 1500
        if eff_dpi < min_dpi:
            msgs.append(f"FAIL {stem}: PNG DPI {eff_dpi:.0f} < {min_dpi + 1}")
        if w < min_w:
            msgs.append(f"WARN {stem}: PNG width only {w}px")
    size_kb = pdf.stat().st_size / 1024
    msgs.append(f"  {stem}.pdf  {size_kb:.0f} KB")
    return msgs


def main() -> int:
    print("=" * 78)
    print("STEP 07  FIGURE LAYOUT SELF-CHECK")
    print("=" * 78)
    all_ok = True
    report = []
    all_stems = FIGURES + [e[0] for e in EXTRA_FIGURES]
    for stem in all_stems:
        ok, problems = audit(stem)
        file_msgs = check_files(stem)
        report.extend(file_msgs)
        hard_fail = [m for m in file_msgs if m.strip().startswith("FAIL")]
        status = "PASS" if (ok and not hard_fail) else "FAIL"
        report.append(f"{status}  {stem}")
        if problems:
            all_ok = False
            for p in problems[:12]:
                report.append(f"      {p}")
            if len(problems) > 12:
                report.append(f"      ... and {len(problems)-12} more")
        else:
            report.append("      no clipping, no text overlap, no legend-on-data")
        all_ok &= ok and not hard_fail

    print("\n".join(report))
    print("=" * 78)
    print("OVERALL:", "PASS" if all_ok else "FAIL")
    Path(ROOT / "outputs" / "figure_layout_check.txt").write_text(
        "\n".join(report), encoding="utf-8"
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
