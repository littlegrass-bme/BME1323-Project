"""Drawing primitives in final printed points. Coordinates start at the upper left."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager as fm
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fairness"))
import palette as pal  # noqa: E402

WIDTH = 516 * 72 / 72.27
SINGLE = 252 * 72 / 72.27
M = tuple(pal.MODEL_COLORS)
CORE = ("M1", "M4a", "M4b")
SHAPES = dict(zip(M, ("o", "s", "^", "v", "D", "P")))
INK = "#17232B"
SECONDARY = "#354A57"
LIGHT = "#D7DFE3"
RULE = "#70838F"


def setup(font, zh, font_dir):
    if font_dir:
        for f in fm.findSystemFonts(fontpaths=[font_dir]):
            fm.fontManager.addfont(f)
    for name in (font, zh):
        if not name:
            continue
        for wt in ("normal", "bold"):
            fm.findfont(fm.FontProperties(family=[name], weight=wt), fallback_to_default=False)
    mpl.rcParams.update({
        "font.family": [font], "font.size": 9, "font.weight": "normal",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "path",
        "svg.hashsalt": "bme1323", "text.parse_math": False,
        "axes.unicode_minus": True, "figure.facecolor": "white", "savefig.facecolor": "white"
    })


def signed(x, n=1, positive=True):
    if round(abs(x), n) == 0:
        x = 0.0
    sign = ("+" if positive else "") if x > 0 else ("−" if x < 0 else "")
    return sign + f"{abs(x):.{n}f}"


def prob(p):
    if p < .001:
        return "< .001"
    if p >= .9995:
        return "1.000"
    return f"{p:.3f}".lstrip("0")


def percent(x):
    return signed(x * 100, 1)


def span(x, a, b, lo, hi):
    if x < lo - 1e-8 or x > hi + 1e-8:
        raise ValueError(f"Point {x} outside [{lo}, {hi}]")
    return a + (b - a) * (x - lo) / (hi - lo)


class Sheet:
    def __init__(self, height, width=WIDTH, font=None):
        self.h, self.w = height, width
        self.fig = Figure(figsize=(width / 72, height / 72), dpi=216)
        FigureCanvasAgg(self.fig)
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
        self.ax.set_axis_off()
        self.texts = []
        self.font = font

    def text(self, x, y, label, align="center", bold=False, size=9, color=INK, italic=False):
        args = {"fontfamily": self.font} if self.font else {}
        t = self.ax.text(x, y, str(label), va="center", ha=align, color=color, fontsize=size,
                         fontweight="bold" if bold else "normal", fontstyle="italic" if italic else "normal",
                         linespacing=1.14, zorder=6, **args)
        self.texts.append(t)
        return t

    def left(self, x, y, text, **kw):
        return self.text(x, y, text, "left", **kw)

    def head(self, x, y, text):
        self.left(x, y, text, bold=True, size=10)

    def line(self, x, y, a, b, color=RULE, lw=.6, style="-", z=2):
        self.ax.plot((x, a), (y, b), lw=lw, ls=style, color=color, zorder=z, solid_capstyle="butt")

    def box(self, x, y, w, h, color, edge="none", lw=0):
        if w > 0 and h > 0:
            self.ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor=edge, lw=lw, zorder=1))

    def mark(self, x, y, model, size=5.7, open_marker=False, shape=None):
        color = pal.MODEL_COLORS[model]
        self.ax.plot(x, y, marker=shape or SHAPES[model], linestyle="none", markersize=size,
                     mfc="white" if open_marker else color, mec=INK, mew=.65, zorder=5)

    def arrow(self, x, y, a, b, color=SECONDARY):
        self.ax.annotate("", xy=(a, b), xytext=(x, y), arrowprops={
            "arrowstyle": "-|>", "lw": .95, "color": color, "shrinkA": 0, "shrinkB": 0,
            "mutation_scale": 8.5, "joinstyle": "miter"})

    def rule(self, y, x=3, a=None, lw=.7):
        self.line(x, y, self.w-3 if a is None else a, y, lw=lw)

    def axis(self, bounds, top, bottom, ticks, n=0, show_plus=False, foot=8, zero=0):
        a, b, lo, hi = bounds
        for tick in ticks:
            x = span(tick, a, b, lo, hi)
            self.line(x, top, x, bottom, SECONDARY if tick == zero else LIGHT, .78 if tick == zero else .5)
            self.text(x, bottom+foot, signed(tick, n, show_plus), color=SECONDARY)
        self.line(a, bottom, b, bottom)

    def interval(self, y, bounds, estimate, model, scale=100, key="ci95", hollow=False, size=5.7):
        center = span(estimate["point"] * scale, *bounds)
        x, end = [span(v * scale, *bounds) for v in estimate[key]]
        self.line(x, y, end, y, SECONDARY, 1.0)
        for tick in (x, end):
            self.line(tick, y-2.05, tick, y+2.05, SECONDARY, .73)
        self.mark(center, y, model, size=size, open_marker=hollow)

    def check(self, name):
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        texts = [(t.get_text(), t.get_window_extent(renderer)) for t in self.texts]
        problems = []
        for i, (txt, bb) in enumerate(texts):
            if not self.fig.bbox.contains(bb.x0, bb.y0) or not self.fig.bbox.contains(bb.x1, bb.y1):
                problems.append(("outside", txt))
            for other, bb2 in texts[:i]:
                contact = bb.intersection(bb, bb2)
                if contact is not None and contact.width > .3 and contact.height > .3:
                    problems.append(("text", txt, other, round(contact.width/3, 1), round(contact.height/3, 1)))
        if problems:
            raise ValueError(f"{name}: {len(problems)} label conflicts: {problems[:6]}")

    def save(self, folder, name, formats):
        self.check(name)
        entry = {"width_in": round(self.w / 72, 4), "height_in": round(self.h / 72, 4),
                 "aspect": round(self.w / self.h, 3), "min_label_pt": min(t.get_fontsize() for t in self.texts),
                 "n_labels": len(self.texts), "files": {}}
        for fmt in formats:
            fmt = fmt.lower()
            p = Path(folder) / (name + ("_300.png" if fmt == "slides" else "." + fmt))
            opts = {"pdf": {"metadata": {"CreationDate": None, "ModDate": None}},
                    "svg": {"metadata": {"Date": None}}, "png": {"dpi": 720},
                    "slides": {"dpi": 300}, "proof": {"dpi": 136, "format": "png"}}[fmt]
            if fmt == "proof":
                p = p.with_suffix(".png")
            self.fig.savefig(p, **opts)
            entry["files"][p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        self.fig.clear()
        return entry
