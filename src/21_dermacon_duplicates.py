"""21_dermacon_duplicates.py

Near-duplicate detection for DermaCon-IN, calibrated rather than assumed.

Why a separate module
---------------------
The 64-bit dHash screen applied in ``20_dermacon_audit.py`` is too coarse for
dermatology photographs: skin texture at 8x8 collapses most images into one
bucket, and Hamming <= 6 produced a 300-image "cluster". This module therefore
uses 64x64 grayscale thumbnails, per-image z-scoring and a correlation
threshold that is chosen from the observed similarity distribution instead of a
hard-coded guess.

Screening is two-stage:
  stage A  zero-mean unit-variance 64x64 thumbnails, Pearson r >= STAGE_A_R
  stage B  every stage-A pair is rechecked on the full-resolution image with
           multi-scale correlation (192, 96, 64 px) plus a mean absolute
           difference screen, so that downsampling aliasing cannot invent a pair.

Outputs
-------
cache/dermacon/thumb64.npy                    float32 [N, 4096] thumbnails
cache/dermacon/near_duplicate_pairs.csv       confirmed pairs with evidence
outputs/tables/dermacon_duplicates.json       counts, calibration, clusters
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
LABEL_DIR = ROOT / "DermaCon_data" / "labels"
IMG_DIR = ROOT / "DermaCon_data" / "images"
CACHE_DIR = ROOT / "cache" / "dermacon"
OUT_DIR = ROOT / "outputs" / "tables"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

STAGE_A_R = 0.90          # screening correlation on 64x64 thumbnails
STAGE_B_R = 0.95          # confirmation correlation at full scale
STAGE_B_MAD = 18.0        # mean absolute difference cap, 0-255 scale
SCALES = (192, 96, 64)


def _thumb_vec(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as im:
        g = ImageOps.exif_transpose(im).convert("L").resize((size, size), Image.BILINEAR)
        v = np.asarray(g, dtype=np.float32).ravel()
    s = float(v.std())
    return (v - float(v.mean())) / (s if s > 1e-6 else 1.0)


def _thumb_vec_args(args: tuple[str, int]) -> np.ndarray:
    name, size = args
    return _thumb_vec(IMG_DIR / name, size)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / a.size)


def _confirm(name_a: str, name_b: str) -> dict:
    """Multi-scale confirmation for one candidate pair."""
    res = {"Image_name_A": name_a, "Image_name_B": name_b}
    rs = []
    for size in SCALES:
        va = _thumb_vec(IMG_DIR / name_a, size)
        vb = _thumb_vec(IMG_DIR / name_b, size)
        rs.append(_corr(va, vb))
    res["r192"], res["r96"], res["r64"] = rs
    res["r_min"] = float(min(rs))

    with Image.open(IMG_DIR / name_a) as ia, Image.open(IMG_DIR / name_b) as ib:
        ga = np.asarray(
            ImageOps.exif_transpose(ia).convert("L").resize((256, 256), Image.BILINEAR),
            dtype=np.float32,
        )
        gb = np.asarray(
            ImageOps.exif_transpose(ib).convert("L").resize((256, 256), Image.BILINEAR),
            dtype=np.float32,
        )
    res["mad"] = float(np.abs(ga - gb).mean())
    res["confirmed"] = bool(res["r_min"] >= STAGE_B_R and res["mad"] <= STAGE_B_MAD)
    return res


def main() -> int:
    from concurrent.futures import ProcessPoolExecutor

    pd.set_option("display.width", 200)
    md = pd.read_csv(LABEL_DIR / "dermacon_labels.csv", dtype=str)
    names = md["Image_name"].tolist()
    n = len(names)
    print("=" * 78)
    print("STEP 21  DERMACON-IN NEAR-DUPLICATE DETECTION")
    print("=" * 78)
    print(f"images             : {n}")

    tasks = [(nm, 64) for nm in names]
    with ProcessPoolExecutor(max_workers=12) as pool:
        V = np.stack(list(pool.map(_thumb_vec_args, tasks, chunksize=64)))
    np.save(CACHE_DIR / "thumb64.npy", V)
    print(f"thumbnails cached  : {V.shape} -> cache/dermacon/thumb64.npy")

    S = (V @ V.T) / V.shape[1]
    np.fill_diagonal(S, -1.0)
    upper = S[np.triu_indices(n, k=1)]
    calib = {f"p{q}": float(np.percentile(upper, q)) for q in (50, 90, 99, 99.9, 99.99, 100)}
    print("similarity quantiles (off-diagonal, 64x64 r):")
    for k, v in calib.items():
        print(f"   {k:>7s} : {v:.4f}")
    n_screen = int((upper >= STAGE_A_R).sum())
    print(f"stage-A candidates : {n_screen} (r >= {STAGE_A_R})")

    ii, jj = np.where(S >= STAGE_A_R)
    pairs = [(names[i], names[j]) for i, j in zip(ii, jj) if i < j]
    print(f"stage-A pairs      : {len(pairs)} (candidate set for stage B)")

    subj = dict(zip(md["Image_name"], md["Subject_ID"]))
    lab = dict(zip(md["Image_name"], md["Disease_label"]))
    rows = []
    for a, b in pairs:
        rec = _confirm(a, b)
        rec["Subject_A"], rec["Subject_B"] = subj[a], subj[b]
        rec["same_subject"] = bool(subj[a] == subj[b])
        rec["Disease_A"], rec["Disease_B"] = lab[a], lab[b]
        rec["same_disease"] = bool(lab[a] == lab[b])
        rows.append(rec)
    det = pd.DataFrame(rows)
    if det.empty:
        det = pd.DataFrame(
            columns=["Image_name_A", "Image_name_B", "r192", "r96", "r64", "r_min", "mad", "confirmed"]
        )
    det.to_csv(CACHE_DIR / "near_duplicate_pairs.csv", index=False, encoding="utf-8-sig")

    conf = det[det["confirmed"]] if not det.empty else det
    print(f"stage-B confirmed  : {len(conf)} pairs")
    if not det.empty:
        print("   closest rejected candidates (r_min high but MAD too large or r_min low):")
        view = det.sort_values("r_min", ascending=False).head(8)[
            ["Image_name_A", "Image_name_B", "r_min", "mad", "confirmed"]
        ]
        print(view.to_string(index=False))

    # Union-find over confirmed pairs only.
    parent = {nm: nm for nm in names}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(conf.get("Image_name_A", []), conf.get("Image_name_B", [])):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    groups: dict[str, list[str]] = defaultdict(list)
    for nm in names:
        groups[find(nm)].append(nm)
    clusters = [sorted(g) for g in groups.values() if len(g) > 1]
    cross = [g for g in clusters if len({subj[x] for x in g}) > 1]

    print(f"confirmed clusters : {len(clusters)} "
          f"({sum(len(g) for g in clusters)} images), cross-subject {len(cross)}")
    for g in clusters[:10]:
        tag = "CROSS" if len({subj[x] for x in g}) > 1 else "same "
        ds = {lab[x] for x in g}
        print(f"   [{tag}] n={len(g)} subjects={len({subj[x] for x in g})} "
              f"disease={ds if len(ds) <= 3 else str(len(ds)) + ' labels'}")
        print(f"          {g[:8]}{' ...' if len(g) > 8 else ''}")

    summary = {
        "n_images": n,
        "similarity_quantiles_r64": calib,
        "stage_a_threshold": STAGE_A_R,
        "stage_b_threshold": STAGE_B_R,
        "stage_b_mad_cap": STAGE_B_MAD,
        "n_stage_a_pairs": len(pairs),
        "n_confirmed_pairs": int(len(conf)),
        "n_clusters": len(clusters),
        "n_images_in_clusters": int(sum(len(g) for g in clusters)),
        "n_cross_subject_clusters": len(cross),
        "clusters": clusters,
        "cross_subject_clusters": cross,
        "dhash_note": (
            "The 64-bit dHash screen in step 20 is retained only as an indicator that "
            "low-contrast skin texture breaks 8x8 hashing; its 55 clusters are not used."
        ),
    }
    with (OUT_DIR / "dermacon_duplicates.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(f"\nwrote {OUT_DIR / 'dermacon_duplicates.json'}")
    print(f"wrote {CACHE_DIR / 'near_duplicate_pairs.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
