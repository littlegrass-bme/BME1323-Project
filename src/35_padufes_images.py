"""35_padufes_images.py

Image-level audit for PAD-UFES-20.

Everything in this script runs on the official PNG archive. It does not train
anything.

Checks
------
I1  file integrity       every img_id in the metadata resolves to exactly one
                         file, every file resolves to a metadata row, and every
                         file decodes fully.
I2  image properties     format, colour mode, width/height, aspect ratio,
                         megapixels, EXIF orientation, dominant border colour.
I3  letterbox / border   fraction of pixels in the thickest uniform frame around
                         the picture, and whether that frame is dark. Smartphone
                         captures sometimes carry black bars that a resized
                         network would treat as lesion context.
I4  blank / degenerate   near-constant frames, extreme exposure.
I5  exact duplicates     byte-identical files (MD5), split by same-patient and
                         cross-patient.
I6  near duplicates      calibrated two-stage screen on 64x64 z-scored
                         thumbnails plus a multi-scale full-resolution check.
                         IMPORTANT: several images of the same lesion are a
                         deliberate design feature (up to 8 per lesion), so a
                         near-duplicate pair that shares (patient_id, lesion_id)
                         is NOT counted as a duplicate defect. It is classified
                         as "same lesion, different shot" and kept. Only pairs
                         that cross a lesion boundary are treated as duplicate
                         risk, and pairs that also cross patient boundaries are
                         reported as label-conflict suspects.
I7  label conflicts      within a confirmed duplicate cluster, do the diagnosis,
                         patient or age values disagree?

Outputs
-------
cache/padufes/image_manifest.csv        per-image audit record (local only)
cache/padufes/duplicate_pairs.csv       every confirmed near-duplicate pair
outputs/pad/tables/PAD_Table14_Image_Manifest.csv      summary, no per-image rows
outputs/pad/tables/PAD_Table15_Duplicate_Audit.csv     duplicate classes and conflicts
outputs/pad/tables/PAD_Table16_Image_Properties.csv    property distributions
outputs/pad/tables/padufes_images.json
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "cache" / "padufes" / "metadata.csv"
IMG_DIR = ROOT / "cache" / "padufes" / "images"
CACHE = ROOT / "cache" / "padufes"
OUT_DIR = ROOT / "outputs" / "pad" / "tables"
CACHE.mkdir(parents=True, exist_ok=True)

TARGET_SIZE = 224
STAGE_A_R = 0.90
STAGE_B_R = 0.95
STAGE_B_MAD = 18.0


def _border_stats(arr: np.ndarray) -> tuple[float, float]:
    """Return (border fraction, border brightness 0-1) for the thickest uniform frame.

    The frame grows inward while all four edges stay within a small tolerance of
    the image's corner colour, so a black letterbox is measured but a lesion that
    happens to touch one edge is not.
    """
    h, w = arr.shape[:2]
    corner = np.median(arr[:4, :4].reshape(-1, 3), axis=0)
    tol = 12.0
    best = 0
    limit = max(1, min(h, w) // 3)
    for k in range(1, limit):
        top = arr[k - 1, :, :]
        bottom = arr[h - k, :, :]
        left = arr[:, k - 1, :]
        right = arr[:, w - k, :]
        ok = all(
            np.abs(edge.reshape(-1, 3) - corner).mean() < tol
            for edge in (top, bottom, left, right)
        )
        if ok:
            best = k
        else:
            break
    frac = (best * 2 * h + best * 2 * (w - 2 * best)) / (h * w) if best else 0.0
    return float(frac), float(corner.mean() / 255.0)


def _thumb_vec(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as im:
        g = ImageOps.exif_transpose(im).convert("L").resize((size, size), Image.BILINEAR)
        v = np.asarray(g, dtype=np.float32).ravel()
    s = float(v.std())
    return (v - float(v.mean())) / (s if s > 1e-6 else 1.0)


def _thumb_vec_args(args: tuple[str, int]) -> np.ndarray:
    """Module-level wrapper so ProcessPoolExecutor can pickle it."""
    img_id, size = args
    return _thumb_vec(IMG_DIR / img_id, size)


def _inspect(args: tuple[str, str]) -> dict:
    img_id, path_s = args
    path = Path(path_s)
    rec: dict = {"img_id": img_id, "exists": path.is_file()}
    if not path.is_file():
        rec.update(decode_ok=False, error="missing_file")
        return rec
    raw = path.read_bytes()
    rec["bytes"] = len(raw)
    rec["md5"] = hashlib.md5(raw).hexdigest()
    try:
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            rec["format"] = im.format
            rec["mode"] = im.mode
            rec["width"], rec["height"] = im.size
            exif = im.getexif()
            rec["exif_orientation"] = int(exif.get(274, 1)) if exif else 1
            arr_full = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
            arr = np.asarray(
                ImageOps.exif_transpose(im).convert("RGB").resize(
                    (TARGET_SIZE, TARGET_SIZE), Image.BILINEAR),
                dtype=np.float32) / 255.0
            rec["decode_ok"] = True
            rec["megapixels"] = round(rec["width"] * rec["height"] / 1e6, 3)
            rec["aspect"] = round(rec["width"] / rec["height"], 3)
            rec["px_mean"] = float(arr.mean())
            rec["px_std"] = float(arr.std())
            rec["dark_fraction"] = float((arr.mean(axis=2) < 0.08).mean())
            rec["overexposed_fraction"] = float((arr.mean(axis=2) > 0.97).mean())
            bfrac, bbright = _border_stats(arr_full)
            rec["border_fraction"] = round(bfrac, 4)
            rec["border_brightness"] = round(bbright, 4)
            rec["black_letterbox"] = bool(bfrac > 0.05 and bbright < 0.15)
            rec["blank_suspect"] = bool(arr.std() < 0.02)
            rec["preproc_shape_ok"] = arr.shape == (TARGET_SIZE, TARGET_SIZE, 3)
    except Exception as exc:  # noqa: BLE001
        rec.update(decode_ok=False, error=f"{type(exc).__name__}: {exc}")
    return rec


def _confirm(args: tuple[str, str, str]) -> dict:
    a, b, root = args
    pa, pb = Path(root) / a, Path(root) / b
    rs = []
    for size in (192, 96, 64):
        va, vb = _thumb_vec(pa, size), _thumb_vec(pb, size)
        rs.append(float(np.dot(va, vb) / va.size))
    with Image.open(pa) as ia, Image.open(pb) as ib:
        ga = np.asarray(ImageOps.exif_transpose(ia).convert("L").resize((256, 256), Image.BILINEAR), dtype=np.float32)
        gb = np.asarray(ImageOps.exif_transpose(ib).convert("L").resize((256, 256), Image.BILINEAR), dtype=np.float32)
    mad = float(np.abs(ga - gb).mean())
    return {"img_a": a, "img_b": b, "r_min": round(min(rs), 4), "mad": round(mad, 2),
            "confirmed": bool(min(rs) >= STAGE_B_R and mad <= STAGE_B_MAD)}


def main() -> int:
    md = pd.read_csv(META)
    print("=" * 78)
    print("STEP 35  PAD-UFES-20 IMAGE-LEVEL AUDIT")
    print("=" * 78)
    print(f"images on disk : {IMG_DIR}")

    files = sorted(p.name for p in IMG_DIR.iterdir() if p.is_file())
    meta_ids = set(md["img_id"])
    audit: dict = {}

    # --- I1 file/metadata correspondence ------------------------------------
    missing = sorted(meta_ids - set(files))
    extra = sorted(set(files) - meta_ids)
    audit["n_files"] = len(files)
    audit["n_meta_rows"] = int(len(md))
    audit["meta_without_file"] = missing[:50]
    audit["n_meta_without_file"] = len(missing)
    audit["file_without_meta"] = extra[:50]
    audit["n_file_without_meta"] = len(extra)
    print(f"metadata rows  : {len(md)}; files: {len(files)}")
    print(f"metadata without file: {len(missing)}; files without metadata: {len(extra)}")

    # --- I2/I3/I4 per-image --------------------------------------------------
    print("\ndecoding every image ...")
    tasks = [(i, str(IMG_DIR / i)) for i in files]
    workers = min(12, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        recs = list(pool.map(_inspect, tasks, chunksize=16))
    man = pd.DataFrame(recs)
    man.to_csv(CACHE / "image_manifest.csv", index=False, encoding="utf-8-sig")

    ok = man[man["decode_ok"].fillna(False)]
    audit["decode_failures"] = man.loc[~man["decode_ok"].fillna(False), "img_id"].tolist()[:50]
    audit["n_decode_failures"] = int((~man["decode_ok"].fillna(False)).sum())
    audit["formats"] = {str(k): int(v) for k, v in ok["format"].value_counts().items()}
    audit["modes"] = {str(k): int(v) for k, v in ok["mode"].value_counts().items()}
    audit["n_exif_rotated"] = int((ok["exif_orientation"] != 1).sum())
    audit["n_blank_suspect"] = int(ok["blank_suspect"].fillna(False).sum())
    audit["n_black_letterbox"] = int(ok["black_letterbox"].fillna(False).sum())
    print(f"decode failures: {audit['n_decode_failures']}")
    print(f"formats: {audit['formats']}; modes: {audit['modes']}")

    props = pd.DataFrame([
        {"property": "width", "min": int(ok["width"].min()), "median": float(ok["width"].median()),
         "max": int(ok["width"].max())},
        {"property": "height", "min": int(ok["height"].min()), "median": float(ok["height"].median()),
         "max": int(ok["height"].max())},
        {"property": "megapixels", "min": float(ok["megapixels"].min()),
         "median": float(ok["megapixels"].median()), "max": float(ok["megapixels"].max())},
        {"property": "aspect", "min": float(ok["aspect"].min()),
         "median": float(ok["aspect"].median()), "max": float(ok["aspect"].max())},
        {"property": "border_fraction", "min": float(ok["border_fraction"].min()),
         "median": float(ok["border_fraction"].median()), "max": float(ok["border_fraction"].max())},
        {"property": "dark_fraction", "min": float(ok["dark_fraction"].min()),
         "median": float(ok["dark_fraction"].median()), "max": float(ok["dark_fraction"].max())},
        {"property": "overexposed_fraction", "min": float(ok["overexposed_fraction"].min()),
         "median": float(ok["overexposed_fraction"].median()), "max": float(ok["overexposed_fraction"].max())},
        {"property": "px_std", "min": float(ok["px_std"].min()),
         "median": float(ok["px_std"].median()), "max": float(ok["px_std"].max())},
    ])
    props.to_csv(OUT_DIR / "PAD_Table16_Image_Properties.csv", index=False, encoding="utf-8-sig")
    print("\nimage properties (after EXIF transpose):")
    print(props.to_string(index=False))

    # --- I5 exact duplicates -------------------------------------------------
    subj = dict(zip(md["img_id"], md["patient_id"]))
    les_key = dict(zip(md["img_id"], md["patient_id"] + "|" + md["lesion_id"].astype(str)))
    diag = dict(zip(md["img_id"], md["diagnostic"]))
    age = dict(zip(md["img_id"], md["age"]))
    split_of = lambda n: les_key.get(n, "")

    exact = ok.groupby("md5")["img_id"].apply(list)
    exact_groups = [g for g in exact if len(g) > 1]
    audit["exact_duplicate_groups"] = len(exact_groups)
    audit["exact_duplicate_extra_files"] = int(sum(len(g) - 1 for g in exact_groups))
    audit["exact_groups_detail"] = exact_groups[:30]
    print(f"\nexact duplicate groups: {len(exact_groups)}")

    # --- I6 near duplicates --------------------------------------------------
    print("computing 64x64 thumbnails ...")
    names = ok["img_id"].tolist()
    tasks_t = [(n, 64) for n in names]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        V = np.stack(list(pool.map(_thumb_vec_args, tasks_t, chunksize=32)))
    np.save(CACHE / "thumb64.npy", V)
    S = (V @ V.T) / V.shape[1]
    np.fill_diagonal(S, -1.0)
    idx = np.where(S >= STAGE_A_R)
    cand = [(names[i], names[j]) for i, j in zip(*idx) if i < j]
    print(f"stage-A candidates (r>={STAGE_A_R}): {len(cand)}")

    pairs = []
    for a, b in cand:
        r = _confirm((a, b, str(IMG_DIR)))
        r["same_patient"] = subj.get(a) == subj.get(b)
        r["same_lesion"] = les_key.get(a) == les_key.get(b)
        r["same_diagnosis"] = diag.get(a) == diag.get(b)
        r["same_age"] = age.get(a) == age.get(b)
        pairs.append(r)
    pdf = pd.DataFrame(pairs)
    pdf.to_csv(CACHE / "duplicate_pairs.csv", index=False, encoding="utf-8-sig")
    conf = pdf[pdf["confirmed"]] if len(pdf) else pdf

    n_same_lesion = int(conf["same_lesion"].sum()) if len(conf) else 0
    cross_lesion = conf[~conf["same_lesion"]] if len(conf) else conf
    cross_patient = conf[~conf["same_patient"]] if len(conf) else conf
    audit["near_dup_confirmed_pairs"] = int(len(conf))
    audit["near_dup_same_lesion"] = n_same_lesion
    audit["near_dup_cross_lesion"] = int(len(cross_lesion))
    audit["near_dup_cross_patient"] = int(len(cross_patient))
    print(f"stage-B confirmed: {len(conf)} pairs")
    print(f"  same lesion, different shot (expected, kept): {n_same_lesion}")
    print(f"  cross lesion: {len(cross_lesion)}")
    print(f"  cross patient: {len(cross_patient)}")

    # --- I7 cluster-level label conflicts ------------------------------------
    parent = {n: n for n in names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(conf.get("img_a", []), conf.get("img_b", [])):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    groups = defaultdict(list)
    for n in names:
        groups[find(n)].append(n)
    clusters = [sorted(g) for g in groups.values() if len(g) > 1]
    cross_diag = []
    cross_age = []
    for g in clusters:
        if len({diag.get(x) for x in g}) > 1:
            cross_diag.append({"images": g,
                               "diagnoses": sorted({diag.get(x) for x in g}),
                               "patients": sorted({subj.get(x) for x in g})})
        if len({age.get(x) for x in g}) > 1:
            cross_age.append({"images": g,
                              "ages": sorted({int(age.get(x)) for x in g})})
    audit["clusters"] = len(clusters)
    audit["images_in_clusters"] = int(sum(len(g) for g in clusters))
    audit["clusters_with_diagnosis_conflict"] = cross_diag
    audit["clusters_with_age_conflict"] = cross_age

    dup_tbl = pd.DataFrame([
        {"class": "exact duplicate groups", "n": len(exact_groups),
         "handling": "keep one file per group"},
        {"class": "near-duplicate pairs, same lesion", "n": n_same_lesion,
         "handling": "kept: multiple shots of one lesion are by design"},
        {"class": "near-duplicate pairs, cross lesion", "n": len(cross_lesion),
         "handling": "flagged for review, not auto-dropped"},
        {"class": "near-duplicate pairs, cross patient", "n": len(cross_patient),
         "handling": "flagged as leakage and label-conflict suspects"},
        {"class": "clusters with diagnosis conflict", "n": len(cross_diag),
         "handling": "reported, adjudication deferred to the reviewer"},
        {"class": "clusters with age conflict", "n": len(cross_age),
         "handling": "reported"},
    ])
    dup_tbl.to_csv(OUT_DIR / "PAD_Table15_Duplicate_Audit.csv", index=False,
                   encoding="utf-8-sig")
    print("\n" + dup_tbl.to_string(index=False))

    # --- three-level sample size --------------------------------------------
    man_m = man.merge(md[["img_id", "patient_id", "lesion_id", "diagnostic", "age"]],
                      on="img_id", how="inner")
    man_m["cls"] = np.where(man_m["diagnostic"].isin(["BCC", "SCC", "MEL"]), "malignant",
                            np.where(man_m["diagnostic"].isin(["NEV", "SEK"]), "benign",
                                     "premalignant"))
    usable = man_m[man_m["decode_ok"].fillna(False) & ~man_m["blank_suspect"].fillna(False)]
    levels = pd.DataFrame([
        {"level": "image", "total": int(len(man_m)), "usable": int(len(usable)),
         "malignant": int((usable["cls"] == "malignant").sum()),
         "benign": int((usable["cls"] == "benign").sum()),
         "premalignant_ACK": int((usable["cls"] == "premalignant").sum())},
        {"level": "lesion", "total": int(man_m.groupby(["patient_id", "lesion_id"]).ngroups),
         "usable": int(usable.groupby(["patient_id", "lesion_id"]).ngroups),
         "malignant": int(usable.loc[usable["cls"] == "malignant"]
                          .groupby(["patient_id", "lesion_id"]).ngroups),
         "benign": int(usable.loc[usable["cls"] == "benign"]
                       .groupby(["patient_id", "lesion_id"]).ngroups),
         "premalignant_ACK": int(usable.loc[usable["cls"] == "premalignant"]
                                 .groupby(["patient_id", "lesion_id"]).ngroups)},
        {"level": "patient", "total": int(man_m["patient_id"].nunique()),
         "usable": int(usable["patient_id"].nunique()),
         "malignant": int(usable.loc[usable["cls"] == "malignant", "patient_id"].nunique()),
         "benign": int(usable.loc[usable["cls"] == "benign", "patient_id"].nunique()),
         "premalignant_ACK": int(usable.loc[usable["cls"] == "premalignant", "patient_id"].nunique())},
    ])
    levels.to_csv(OUT_DIR / "PAD_Table14_Image_Manifest.csv", index=False,
                  encoding="utf-8-sig")
    print("\nthree-level sample size after image check:")
    print(levels.to_string(index=False))

    audit["levels"] = levels.to_dict(orient="records")
    audit["image_properties"] = props.to_dict(orient="records")
    (OUT_DIR / "padufes_images.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT_DIR / 'padufes_images.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
