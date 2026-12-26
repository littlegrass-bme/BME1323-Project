"""34_preprocess_profile.py

Stage 2 of round 4: what is actually in these images, before deciding what to
remove.

The temptation in a preprocessing experiment is to apply the usual pipeline
(artifact removal, lesion crop, contrast enhancement) to every image and call it
an improvement. That is an assumption, not a measurement. This script measures
first: how many images carry rulers, annotations, colour charts, black borders
or text, how large the lesion is relative to the frame, and whether those
properties differ systematically between skin-tone groups. If they do differ, any
"preprocessing improves fairness" claim has to survive that confound, so it is
better to know it up front.

Outputs
-------
outputs/ddi/tables/preprocess_image_profile.csv     per-image measurements
outputs/ddi/tables/preprocess_profile_summary.json  aggregate + group comparison
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ["BME_DATA_ROOT"]) / "ddi_data"
IMG = DATA / "Files_files"
PRED = ROOT / "outputs" / "ddi" / "predictions"
TABLES = ROOT / "outputs" / "ddi" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)

GROUP_LABELS = {12: "FST I-II", 34: "FST III-IV", 56: "FST V-VI"}


def load_rgb(ddi_id: int, md: pd.DataFrame) -> np.ndarray:
    f = md.loc[md["DDI_ID"] == ddi_id, "DDI_file"].iloc[0]
    with Image.open(IMG / f) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def measure(img: np.ndarray) -> dict:
    """Heuristic measurements. Every one is a PROXY, not a segmentation."""
    h, w = img.shape[:2]
    grey = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

    # ---- black / uniform border ----
    # fraction of rows and columns at the edge that are near-uniform dark
    edge_rows = np.concatenate([img[:2].reshape(-1, 3), img[-2:].reshape(-1, 3)])
    edge_cols = np.concatenate([img[:, :2].reshape(-1, 3), img[:, -2:].reshape(-1, 3)])
    edge_px = np.concatenate([edge_rows, edge_cols])
    dark_border_frac = float((edge_px.mean(axis=1) < 30).mean())
    edge_std = float(edge_px.std())

    # ---- saturated colour patches (colour chart) ----
    # skin is never highly saturated across all three channels at once
    sat = hsv[..., 1].astype(np.float32)
    val = hsv[..., 2].astype(np.float32)
    vivid = (sat > 200) & (val > 200)
    vivid_frac = float(vivid.mean())

    # ---- long straight lines (ruler / lash / arrows) ----
    edges = cv2.Canny(grey, 50, 150)
    min_len = int(0.35 * min(h, w))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80,
                            minLineLength=min_len, maxLineGap=6)
    n_long_lines = 0 if lines is None else int(len(lines))

    # ---- edge density (heavy annotation raises it) ----
    edge_density = float((edges > 0).mean())

    # ---- lesion location proxy: darkest connected region ----
    # In dermatology photos the lesion is usually the region that departs most
    # from the surrounding skin in brightness or saturation. This is a PROXY:
    # it says where the most unusual region is, not where the lesion is.
    blur = cv2.GaussianBlur(grey, (0, 0), 15)
    diff = cv2.absdiff(grey, blur).astype(np.float32)
    diff /= (diff.max() + 1e-6)
    thr = (diff > 0.25).astype(np.uint8)
    thr = cv2.morphologyEx(thr, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    thr = cv2.morphologyEx(thr, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n_lbl, lbl, st, cent = cv2.connectedComponentsWithStats(thr, 8)
    if n_lbl > 1:
        areas = st[1:, cv2.CC_STAT_AREA]
        k = int(np.argmax(areas)) + 1
        area = int(areas[k - 1])
        cx, cy = cent[k]
        lesion_area_frac = float(area / (h * w))
        off_x = float(abs(cx - w / 2) / (w / 2))
        off_y = float(abs(cy - h / 2) / (h / 2))
        centre_offset = float(np.hypot(off_x, off_y))
        bw = int(st[k, cv2.CC_STAT_WIDTH]); bh = int(st[k, cv2.CC_STAT_HEIGHT])
        bbox_frac = float((bw * bh) / (h * w))
    else:
        lesion_area_frac = 0.0
        centre_offset = float("nan")
        bbox_frac = 0.0

    # ---- global contrast / brightness, and central vs border brightness ----
    l_mean = float(grey.mean())
    l_std = float(grey.std())
    ch, cw = int(h * 0.25), int(w * 0.25)
    centre = grey[ch:h - ch, cw:w - cw]
    border_mask = np.ones_like(grey, dtype=bool)
    border_mask[ch:h - ch, cw:w - cw] = False
    centre_contrast = float(centre.std())
    border_contrast = float(grey[border_mask].std())

    return {
        "height": int(h), "width": int(w),
        "megapixels": round(h * w / 1e6, 4),
        "aspect": round(w / h, 4),
        "dark_border_frac": round(dark_border_frac, 4),
        "edge_std": round(edge_std, 2),
        "vivid_frac": round(vivid_frac, 5),
        "n_long_lines": n_long_lines,
        "edge_density": round(edge_density, 5),
        "lesion_area_frac": round(lesion_area_frac, 4),
        "lesion_bbox_frac": round(bbox_frac, 4),
        "lesion_centre_offset": round(centre_offset, 4) if np.isfinite(centre_offset) else np.nan,
        "grey_mean": round(l_mean, 2),
        "grey_std": round(l_std, 2),
        "centre_contrast": round(centre_contrast, 2),
        "border_contrast": round(border_contrast, 2),
        "centre_border_contrast_ratio": round(centre_contrast / (border_contrast + 1e-6), 4),
    }


def main() -> int:
    print("=" * 78)
    print("STEP 34  PREPROCESSING FEASIBILITY PROFILE")
    print("=" * 78)

    md = pd.read_csv(DATA / "ddi_metadata.csv")
    md["malignant"] = md["malignant"].astype(str).str.lower().isin(["true", "1", "yes"])
    md["skin_tone"] = md["skin_tone"].astype(int)
    man = pd.read_csv(PRED / "inclusion_manifest.csv")
    inc = man[man["included"]]["DDI_ID"].astype(int).tolist()
    print(f"analysis cohort : {len(inc)} images (after de-duplication)")

    rows = []
    for i, ddi in enumerate(inc):
        img = load_rgb(ddi, md)
        r = measure(img)
        m = md[md["DDI_ID"] == ddi].iloc[0]
        r.update({"DDI_ID": int(ddi), "skin_tone": int(m["skin_tone"]),
                  "malignant": bool(m["malignant"])})
        rows.append(r)
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(inc)}")
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "preprocess_image_profile.csv", index=False, encoding="utf-8")

    print("\n-- distribution of the diagnostic quantities --")
    summary: dict = {"n_images": len(df), "measures": {}}
    for col in ["dark_border_frac", "vivid_frac", "n_long_lines", "edge_density",
                "lesion_area_frac", "lesion_centre_offset",
                "centre_border_contrast_ratio", "megapixels"]:
        v = df[col].dropna().to_numpy()
        q = np.percentile(v, [5, 25, 50, 75, 95])
        summary["measures"][col] = {
            "median": float(np.median(v)), "p05": float(q[0]), "p25": float(q[1]),
            "p75": float(q[3]), "p95": float(q[4]),
            "n_zero": int((v == 0).sum()), "n_missing": int(df[col].isna().sum()),
        }
        print(f"  {col:<28} median {np.median(v):9.4f}  "
              f"[p05 {q[0]:9.4f}, p95 {q[4]:9.4f}]  zeros {int((v==0).sum()):3d}")

    # ---- how many images actually need each operation? ----
    print("\n-- how many images would each preprocessing step touch? --")
    triggers = {
        "has dark border (>2% of edge dark)": df["dark_border_frac"] > 0.02,
        "has vivid colour patch (>0.2% px)": df["vivid_frac"] > 0.002,
        "has long straight lines (>=2)": df["n_long_lines"] >= 2,
        "high edge density (top decile)": df["edge_density"] > df["edge_density"].quantile(0.90),
        "lesion proxy off-centre (>=0.3)": df["lesion_centre_offset"] >= 0.3,
        "lesion proxy small (<2% area)": df["lesion_area_frac"] < 0.02,
        "lesion proxy large (>40% area)": df["lesion_area_frac"] > 0.40,
    }
    trig_summary = {}
    for name, mask in triggers.items():
        n = int(mask.sum())
        trig_summary[name] = {"n": n, "frac": round(n / len(df), 4)}
        print(f"  {name:<40} {n:4d}  ({100.0*n/len(df):5.1f}%)")
    summary["triggers"] = trig_summary

    # ---- do these properties differ between skin-tone groups? ----
    print("\n-- group comparison (Kruskal-Wallis), because a group-linked artefact"
          " would confound any fairness claim --")
    group_tests = {}
    for col in ["dark_border_frac", "vivid_frac", "n_long_lines", "edge_density",
                "lesion_area_frac", "lesion_centre_offset", "megapixels",
                "centre_border_contrast_ratio"]:
        groups = [df.loc[df["skin_tone"] == t, col].dropna().to_numpy()
                  for t in (12, 34, 56)]
        if any(len(g) < 10 for g in groups):
            continue
        H, p = stats.kruskal(*groups)
        med = [float(np.median(g)) for g in groups]
        group_tests[col] = {"H": float(H), "p": float(p),
                            "median_by_group": dict(zip([GROUP_LABELS[t] for t in (12, 34, 56)], med))}
        flag = "  <== group-linked" if p < 0.05 else ""
        print(f"  {col:<28} H={H:9.2f}  p={p:.3e}  median "
              f"{med[0]:8.4f} / {med[1]:8.4f} / {med[2]:8.4f}{flag}")
    summary["group_tests"] = group_tests
    summary["n_group_linked"] = int(sum(1 for v in group_tests.values() if v["p"] < 0.05))

    with open(TABLES / "preprocess_profile_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nwritten: {TABLES/'preprocess_image_profile.csv'} ({len(df)} rows)")
    print(f"written: {TABLES/'preprocess_profile_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
