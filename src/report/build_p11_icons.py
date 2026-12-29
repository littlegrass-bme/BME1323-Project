"""Generate 3 minimalist P2-palette icons for Slide 11 (Summary and Limitations)."""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

OUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "paper_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1B365D"
NAVY_MID = "#5E7491"
NAVY_LIGHT = "#DCE3EC"
NAVY_BG = "#EDF1F7"
CRIMSON = "#B22222"
CRIMSON_BG = "#FBECEC"
WHITE = "#FFFFFF"


def new_canvas():
    fig, ax = plt.subplots(figsize=(2.0, 2.0), dpi=300)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    return fig, ax


def build_icon_skintone():
    fig, ax = new_canvas()
    # Soft navy tint circle background
    ax.add_patch(mpatches.Circle((50, 50), 46, facecolor=NAVY_BG, edgecolor=NAVY, linewidth=2.2))
    # 3 overlapping tone circles representing FST I-II, III-IV, V-VI
    circles = [
        (34, 48, 17, NAVY_LIGHT, NAVY, 2.2),
        (50, 55, 17, NAVY_MID, WHITE, 2.4),
        (66, 48, 17, NAVY, WHITE, 2.4),
    ]
    for cx, cy, r, fc, ec, lw in circles:
        ax.add_patch(mpatches.Circle((cx, cy), r, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3))
    fig.savefig(OUT_DIR / "icon_skintone.png", dpi=300, transparent=True)
    plt.close(fig)


def build_icon_age():
    fig, ax = new_canvas()
    # Soft navy tint circle background
    ax.add_patch(mpatches.Circle((50, 50), 46, facecolor=NAVY_BG, edgecolor=NAVY, linewidth=2.2))
    # 3 ascending bars representing 3 age groups / specificity lift
    bars = [
        (25, 24, 13, 22, NAVY_LIGHT),
        (43.5, 24, 13, 33, NAVY_MID),
        (62, 24, 13, 44, NAVY),
    ]
    for x, y, w, h, fc in bars:
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0,rounding_size=2.2",
            facecolor=fc, edgecolor=NAVY, linewidth=1.6, zorder=3
        ))
    # Upward trend arrow
    ax.annotate(
        "",
        xy=(76, 78),
        xytext=(24, 52),
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color=CRIMSON, lw=3.2),
        zorder=5,
    )
    fig.savefig(OUT_DIR / "icon_age.png", dpi=300, transparent=True)
    plt.close(fig)


def build_icon_limits():
    fig, ax = new_canvas()
    # Soft crimson tint circle background
    ax.add_patch(mpatches.Circle((50, 50), 46, facecolor=CRIMSON_BG, edgecolor=CRIMSON, linewidth=2.2))
    # Target rings representing scope & future validation
    ax.add_patch(mpatches.Circle((48, 48), 26, facecolor=WHITE, edgecolor=CRIMSON, linewidth=2.6, zorder=3))
    ax.add_patch(mpatches.Circle((48, 48), 14, facecolor="none", edgecolor=CRIMSON, linewidth=2.4, zorder=4))
    ax.add_patch(mpatches.Circle((48, 48), 4.5, facecolor=CRIMSON, edgecolor=CRIMSON, linewidth=0, zorder=5))
    # Clean diagonal arrow pointing to center/future target
    ax.annotate(
        "",
        xy=(52, 52),
        xytext=(78, 78),
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color=NAVY, lw=3.2),
        zorder=6,
    )
    fig.savefig(OUT_DIR / "icon_limits.png", dpi=300, transparent=True)
    plt.close(fig)


if __name__ == "__main__":
    build_icon_skintone()
    build_icon_age()
    build_icon_limits()
    for name in ("icon_skintone.png", "icon_age.png", "icon_limits.png"):
        p = OUT_DIR / name
        print(f"WROTE: {p} ({p.stat().st_size} bytes)")
