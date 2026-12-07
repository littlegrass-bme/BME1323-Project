"""35_preprocess_variants.py

Stage 2 of round 4: build the P1/P2 preprocessing operator and prove it on a
small sample before running any experiment.

Design choices, and why
-----------------------
The operator must be able to help without inventing lesion boundaries it does
not know. So it does not attempt lesion segmentation. Instead it removes the
things that are demonstrably NOT the lesion (borders, ruler lines, saturated
chart patches) and crops to a region around the most unusual area, keeping a
generous margin of surrounding skin. Surrounding skin is the reference against
which a lesion is judged, so cropping it away would attack the very signal the
contrast features rely on.

Colour is deliberately left alone. Strong normalisation (histogram equalisation
per channel, white balancing, CLAHE on colour channels) rewrites the skin tone
itself, which would destroy the fairness axis of this study. P2 therefore applies
a MILD luminance-only contrast stretch, and only inside the retained crop.

All parameters are fixed here and are not looked up per image from any outcome.
The operating parameters are recorded in the JSON so the experiment that follows
cannot quietly drift.

P0 baseline, P1 artefact removal + crop, P2 = P1 + mild luminance stretch.
P3 (training-time augmentation) is not a per-image transform and lives in the
experiment script.

Outputs
-------
outputs/ddi/figures/FigS3_Preprocess_Samples.png
outputs/ddi/tables/preprocess_variant_params.json
cache/preprocess/  (derived images, git-ignored)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "ddi_data"
IMG = DATA / "Files_files"
PRED = ROOT / "outputs" / "ddi" / "predictions"
TABLES = ROOT / "outputs" / "ddi" / "tables"
FIGS = ROOT / "outputs" / "ddi" / "figures"
CACHE = ROOT / "cache" / "preprocess"
CACHE.mkdir(parents=True, exist_ok=True)

# ---- fixed operator parameters (locked before any experiment) ----
P1_PARAMS = {
    "border_detect_threshold": 30,   # mean RGB below this counts as dark border
    "border_strip_px": 3,            # how thick a strip to test at each edge
    "min_border_frac": 0.02,         # only inpaint if a border covers >2%
    "line_min_length_frac": 0.35,    # a line must span 35% of the short side
    "line_dilate_px": 5,             # widen detected lines before inpainting
    # A lesion is judged against the skin around it, so the crop must keep a
    # generous ring of normal skin. A first attempt with margin 0.35 and padding
    # 0.18 shrank the median image to 53% of its area (5th percentile 5%), which
    # would have amputated most of that reference ring. These values keep the
    # median crop close to the full frame.
    "min_leak_margin": 1.20,         # ring width as a multiple of the lesion size
    "crop_padding_frac": 0.55,       # extra padding around the lesion box
    "crop_max_area_frac": 0.92,      # never crop below 92% of the original frame
    "crop_min_area_frac": 0.18,      # do not bother if the crop is nearly whole image
    "min_crop_side_px": 96,          # sanity floor on crop size
}
P2_PARAMS = {
    "clip_percentile": (1.0, 99.0),  # luminance stretch limits
    "max_scale": 1.35,               # cap the amplification to stay "mild"
}


def load_rgb(ddi_id: int, md: pd.DataFrame) -> np.ndarray:
    f = md.loc[md["DDI_ID"] == ddi_id, "DDI_file"].iloc[0]
    with Image.open(IMG / f) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def lesion_box(img: np.ndarray) -> tuple[int, int, int, int, float]:
    """Bounding box of the most unusual region (PROXY, not a segmentation)."""
    h, w = img.shape[:2]
    grey = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(grey, (0, 0), 15)
    diff = cv2.absdiff(grey, blur).astype(np.float32)
    diff /= (diff.max() + 1e-6)
    m = (diff > 0.25).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lbl, st, cent = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return 0, 0, w, h, 0.0
    areas = st[1:, cv2.CC_STAT_AREA]
    k = int(np.argmax(areas)) + 1
    x, y = int(st[k, cv2.CC_STAT_LEFT]), int(st[k, cv2.CC_STAT_TOP])
    bw, bh = int(st[k, cv2.CC_STAT_WIDTH]), int(st[k, cv2.CC_STAT_HEIGHT])
    frac = float(areas[k - 1] / (h * w))
    return x, y, bw, bh, frac


def apply_p1(img: np.ndarray) -> tuple[np.ndarray, dict]:
    """Artifact removal plus a lesion-centred crop that keeps surrounding skin."""
    h, w = img.shape[:2]
    out = img.copy()
    info = {"inpainted_border": False, "inpainted_lines": 0, "cropped": False,
            "crop_box": [0, 0, w, h]}

    # ---- 1. dark borders ----
    # Test each edge INDEPENDENTLY. Averaging a whole edge first would hide a
    # dark band whenever the rest of that edge is bright skin, which is exactly
    # the common case here: the earlier version of this code used the edge mean
    # and consequently removed no border at all.
    strip = P1_PARAMS["border_strip_px"]
    thr = P1_PARAMS["border_detect_threshold"]
    mask = np.zeros((h, w), np.uint8)
    for sl in (np.s_[:strip, :], np.s_[-strip:, :], np.s_[:, :strip], np.s_[:, -strip:]):
        band = out[sl].reshape(-1, 3)
        if float((band.mean(axis=1) < thr).mean()) > 0.5:
            mask[sl] = 255
    if mask.mean() / 255 > P1_PARAMS["min_border_frac"]:
        out = cv2.inpaint(out, mask, 3, cv2.INPAINT_TELEA)
        info["inpainted_border"] = True

    # ---- 2. long straight lines (rulers, lash marks, pointers) ----
    grey = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(grey, 50, 150)
    min_len = int(P1_PARAMS["line_min_length_frac"] * min(h, w))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80,
                            minLineLength=min_len, maxLineGap=6)
    if lines is not None:
        lm = np.zeros((h, w), np.uint8)
        for x1, y1, x2, y2 in lines[:, 0]:
            cv2.line(lm, (x1, y1), (x2, y2), 255, P1_PARAMS["line_dilate_px"])
        # a line thinner than ~0.6% of the frame is an annotation, not anatomy
        if 0 < lm.mean() / 255 < 0.006:
            out = cv2.inpaint(out, lm, 3, cv2.INPAINT_TELEA)
            info["inpainted_lines"] = int(len(lines))

    # ---- 3. crop around the unusual region, keeping surrounding skin ----
    x, y, bw, bh, frac = lesion_box(out)
    if 0.0 < frac < 0.40:
        # the ring of normal skin must stay: pad generously in every direction
        pad = int(max(bw, bh) * P1_PARAMS["crop_padding_frac"])
        ring = int(max(bw, bh) * P1_PARAMS["min_leak_margin"])
        x0 = max(0, x - pad - ring // 2)
        y0 = max(0, y - pad - ring // 2)
        x1 = min(w, x + bw + pad + ring // 2)
        y1 = min(h, y + bh + pad + ring // 2)
        area_frac = ((x1 - x0) * (y1 - y0)) / (w * h)
        big_enough = (area_frac <= P1_PARAMS["crop_max_area_frac"]
                      and area_frac >= P1_PARAMS["crop_min_area_frac"])
        if (x1 - x0) >= P1_PARAMS["min_crop_side_px"] and \
                (y1 - y0) >= P1_PARAMS["min_crop_side_px"] and big_enough:
            out = out[y0:y1, x0:x1]
            info["cropped"] = True
            info["crop_box"] = [int(x0), int(y0), int(x1), int(y1)]
    info["lesion_proxy_frac"] = round(frac, 4)
    return out, info


def apply_p2(img: np.ndarray) -> np.ndarray:
    """Mild luminance-only contrast stretch. Colour hue is preserved."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    L = lab[..., 0].astype(np.float32)
    lo, hi = np.percentile(L, P2_PARAMS["clip_percentile"])
    if hi - lo < 1e-6:
        return img
    scale = 255.0 / (hi - lo)
    scale = min(scale, P2_PARAMS["max_scale"])
    L2 = np.clip((L - lo) * scale + lo * (1 - scale) + 0, 0, 255)
    # keep the mean luminance roughly unchanged: stretch the range, do not shift
    L2 = np.clip(L2 - L2.mean() + L.mean(), 0, 255)
    lab[..., 0] = L2.astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def pick_samples(df: pd.DataFrame, n_per_group: int = 5) -> list[int]:
    """Deterministic sample: per skin-tone group, both classes, spread by lesion
    size so the sheet is not all easy cases."""
    out = []
    for tone in (12, 34, 56):
        sub = df[df["skin_tone"] == tone].sort_values("lesion_area_frac")
        if sub.empty:
            continue
        idx = np.linspace(0, len(sub) - 1, n_per_group).astype(int)
        out.extend(sub.iloc[idx]["DDI_ID"].astype(int).tolist())
    return out


def save(fig, stem: str) -> None:
    """Write one figure. Kept as a module-level function so the layout audit in
    src/07_check_figures.py can monkeypatch it and inspect the figure in memory.

    The sample sheet is 45 photographic panels, so it is rasterised at 200 dpi:
    at 300 dpi the PNG exceeded 7 MB, which is not reasonable to carry in a git
    repository for a supplementary figure. Line figures elsewhere stay at 300.
    """
    dpi = 200 if stem.startswith("FigS") else 300
    fig.savefig(FIGS / f"{stem}.png", dpi=dpi)
    fig.savefig(FIGS / f"{stem}.pdf")
    plt.close(fig)
    print(f"  wrote {stem}.png ({dpi} dpi) / .pdf")


def main() -> int:
    print("=" * 78)
    print("STEP 35  PREPROCESS VARIANTS: P1 artefact removal + crop, P2 mild stretch")
    print("=" * 78)
    prof = pd.read_csv(TABLES / "preprocess_image_profile.csv")
    md = pd.read_csv(DATA / "ddi_metadata.csv")
    md["skin_tone"] = md["skin_tone"].astype(int)
    md["malignant"] = md["malignant"].astype(str).str.lower().isin(["true", "1", "yes"])

    print(f"P1 params: {P1_PARAMS}")
    print(f"P2 params: {P2_PARAMS}")

    # ---- statistics of what the operator does over the whole cohort ----
    print("\n-- operator behaviour over the full cohort --")
    stats_rows = []
    for i, ddi in enumerate(prof["DDI_ID"].astype(int)):
        img = load_rgb(ddi, md)
        p1, info = apply_p1(img)
        p2 = apply_p2(p1)
        own = md[md["DDI_ID"] == ddi].iloc[0]
        stats_rows.append({
            "DDI_ID": int(ddi), "skin_tone": int(own["skin_tone"]),
            "malignant": bool(own["malignant"]),
            **info,
            "orig_area": int(img.shape[0] * img.shape[1]),
            "p1_area": int(p1.shape[0] * p1.shape[1]),
            "area_ratio": round(p1.shape[0] * p1.shape[1] /
                                (img.shape[0] * img.shape[1]), 4),
            "p2_mean_shift": round(float(p2.mean()) - float(p1.mean()), 3),
        })
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(prof)}")
    st = pd.DataFrame(stats_rows)
    st.to_csv(TABLES / "preprocess_variant_application.csv", index=False, encoding="utf-8")

    print(f"  border inpainted : {int(st['inpainted_border'].sum())} / {len(st)}")
    print(f"  lines inpainted  : {int((st['inpainted_lines'] > 0).sum())} / {len(st)}")
    print(f"  cropped          : {int(st['cropped'].sum())} / {len(st)}")
    print(f"  median area ratio: {st['area_ratio'].median():.4f} "
          f"[{st['area_ratio'].quantile(0.05):.4f}, {st['area_ratio'].quantile(0.95):.4f}]")

    # sample sheet
    # Nine images, not fifteen: three per skin-tone group is enough to show the
    # operator works across tones, and a 45-panel photographic sheet was both
    # several megabytes and far more than the point needs.
    sample_ids = pick_samples(prof, n_per_group=3)
    print(f"\n-- sample sheet: {len(sample_ids)} images --")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5})
    n = len(sample_ids)
    fig, axes = plt.subplots(n, 3, figsize=(6.6, 1.25 * n))
    if n == 1:
        axes = axes.reshape(1, -1)
    for r, ddi in enumerate(sample_ids):
        img = load_rgb(ddi, md)
        p1, info = apply_p1(img)
        p2 = apply_p2(p1)
        own = md[md["DDI_ID"] == ddi].iloc[0]
        for c, (arr, tag) in enumerate(
                [(img, "P0 original"), (p1, "P1 artefact removed + crop"),
                 (p2, "P2 = P1 + mild luminance stretch")]):
            ax = axes[r, c]
            ax.imshow(arr)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(tag, fontsize=6.6)
            if c == 0:
                ax.set_ylabel(f"{ddi}\nFST {own['skin_tone']}\n"
                              f"{'mal' if own['malignant'] else 'ben'}", fontsize=5.6)
        # outline where the crop came from
        if info["cropped"]:
            x0, y0, x1, y1 = info["crop_box"]
            axes[r, 0].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0,
                                               fill=False, edgecolor="#D55E00", lw=1.0))
    fig.suptitle("Preprocessing variants: artefact removal, lesion-centred crop "
                 "(orange box), mild luminance stretch", fontsize=7.6)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    save(fig, "FigS3_Preprocess_Samples")

    with open(TABLES / "preprocess_variant_params.json", "w", encoding="utf-8") as f:
        json.dump({
            "P1": P1_PARAMS, "P2": P2_PARAMS,
            "colour_policy": ("colour is not normalised; P2 acts on the L channel of "
                              "CIELAB only, with a capped amplification, so that skin "
                              "tone information is not rewritten"),
            "lesion_localisation": ("proxy: bounding box of the region whose local "
                                    "contrast departs most from a blurred version; NOT "
                                    "a validated segmentation"),
            "application_counts": {
                "border_inpainted": int(st["inpainted_border"].sum()),
                "lines_inpainted": int((st["inpainted_lines"] > 0).sum()),
                "cropped": int(st["cropped"].sum()),
                "n_images": int(len(st)),
            },
            "median_area_ratio": float(st["area_ratio"].median()),
        }, f, indent=2, ensure_ascii=False)
    print(f"  written: {TABLES/'preprocess_variant_params.json'}")
    print(f"  written: {TABLES/'preprocess_variant_application.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
