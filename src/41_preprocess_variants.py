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

sys.path.insert(0, str(ROOT / "src"))
from ddi_preprocess import P1_PARAMS, P2_PARAMS, apply_p1, apply_p2  # noqa: E402


def load_rgb(ddi_id: int, md: pd.DataFrame) -> np.ndarray:
    f = md.loc[md["DDI_ID"] == ddi_id, "DDI_file"].iloc[0]
    with Image.open(IMG / f) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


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
