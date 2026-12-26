"""Paired PNG/PDF export, typography checks and an indexed conference proof."""
from __future__ import annotations
import json
import re
from itertools import combinations

import fitz
from PIL import Image
from pypdf import PdfReader, PdfWriter

from figure_style import ROOT, O, SIZE, DPI, plt


def text_checks(f):
    """Measure rendered text boxes, excluding ticks outside the visible limits."""
    f.canvas.draw()
    renderer = f.canvas.get_renderer()
    labels = list(f.texts)
    for ax in f.axes:
        labels.extend(ax.texts)
        if not ax.axison:
            continue
        labels.extend([ax.title, ax.xaxis.label, ax.yaxis.label])
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks():
                if lo-1e-8 <= tick.get_loc() <= hi+1e-8:
                    labels.extend([tick.label1, tick.label2])
    items = [(a.get_text(), a.get_window_extent(renderer), a.get_fontsize()) for a in labels
             if a.get_visible() and a.get_text().strip()]
    issues = []
    for s, b, _ in items:
        if re.search(r"[\u3000-\u303f\u3400-\u9fff\uff01-\uff60]", s):
            issues.append("CJK: " + s)
        if not all(f.bbox.contains(*xy) for xy in b.get_points()):
            issues.append("outside page: " + s)
    for (s, a, _), (t, b, _) in combinations(items, 2):
        if min(a.x1, b.x1) - max(a.x0, b.x0) > 1 and min(a.y1, b.y1) - max(a.y0, b.y0) > 1:
            issues.append(f"text overlap: {s!r} with {t!r}")
    return dict(labels=len(items), minimum_font_pt=min(i[2] for i in items), issues=issues)


def export(figures, selected, out):
    if (ROOT / "deliverables/proposal").resolve() in (out, *out.parents):
        raise ValueError("The proposal directory is read-only")
    pdf = out / "pdf"
    pdf.mkdir(exist_ok=True, parents=True)
    rows, results = [], {}
    for n in sorted(selected):
        suffix, draw, source = figures[n-1]
        stem = f"fig{n:02d}_{suffix}"
        f = draw()
        title = f.texts[0].get_text()
        check = text_checks(f)
        print(stem, check["issues"] or "OK", flush=True)
        png, page = out / (stem + ".png"), pdf / (stem + ".pdf")
        f.savefig(png, dpi=DPI)
        f.savefig(page, dpi=DPI, metadata=dict(Title=title, CreationDate=None, ModDate=None))
        plt.close(f)
        with Image.open(png) as im:
            check.update(pixels=list(im.size), dpi=list(im.info["dpi"]))
            assert im.size == tuple(round(v*DPI) for v in SIZE)
            assert all(abs(v - DPI) < .01 for v in im.info["dpi"])
        with fitz.open(page) as doc:
            assert len(doc) == 1 and f"FIG. {n:02d}" in doc[0].get_text()
            # Render the actual vector page for visual review.
            fonts = doc[0].get_fonts()
            assert fonts and all("TimesNewRoman" in r[3] and r[1] == "ttf" for r in fonts), fonts
            check["fonts"] = sorted({r[3].split("+")[-1] for r in fonts})
            for span in doc[0].get_text("words"):
                if not doc[0].rect.contains(fitz.Rect(span[:4])):
                    check["issues"].append("PDF clipping: " + span[4])
        results[stem] = check
        rows.append((n, title, source, page, png))
    if len(rows) == len(figures):
        writer = PdfWriter()
        guide = ["# Conference figures", "",
                 "Use the PDFs for print and the 3840 × 2160 PNGs for slides. All pages are 16:9.",
                 "Figure 2 contains six PAD-UFES-20 photographs, resized with attribution under CC BY 4.0. The collection includes no DDI photographs.",
                 "Statistical sources are in outputs/. Reviewed tables take precedence over identically named historical tables.", "",
                 "[Open the full proof](BME1323_Conference_Figures_EN.pdf)", "",
                 "| Figure | Title | Files | Evidence |", "|---|---|---|---|"]
        for n, title, source, page, png in rows:
            writer.append(str(page), outline_item=f"{n:02d}   {title}")
            guide.append(f"| {n:02d} | {title} | [PNG]({png.name}) · [PDF](pdf/{page.name}) | {source} |")
        book = out / "BME1323_Conference_Figures_EN.pdf"
        writer.add_metadata({"/Title": "Demographic fairness in skin lesion classification"})
        writer.write(book)
        writer.close()
        proof = PdfReader(book)
        assert len(proof.pages) == len(rows)
        for i, p in enumerate(proof.pages, 1):
            s = p.extract_text()
            assert f"FIG. {i:02d}" in s and not re.search(r"[\u3400-\u9fff]|PAT_\d|[\ufffd]", s)
        (out / "README.md").write_text("\n".join(guide)+"\n", encoding="utf-8")
        target = O / "audit" if out == (O / "report_figures").resolve() else out
        target.mkdir(exist_ok=True, parents=True)
        (target / "figure_checks.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    if any(r["issues"] for r in results.values()):
        raise RuntimeError("Figure text check failed. See the numbered issues above.")
