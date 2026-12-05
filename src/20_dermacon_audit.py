"""20_dermacon_audit.py

Raw-data audit for the DermaCon-IN supplementary dataset (BME1323, stage 2).

Scope
-----
This script only inspects the raw DermaCon-IN release. It never edits
DermaCon_data/ and never touches the DDI pipeline.

Checks
------
1. Provenance: official Dataverse record, release version, licence, and a
   field-by-field comparison of the local metadata against the official
   Skin_Metadata.csv (MD5 pinned below).
2. Schema: official 14 columns, local 10 derived columns, per-column missingness.
3. Identifiers: unique Image_name / Subject_ID, images per subject, conflicting
   Age / Sex / skin tone within a subject, presence or absence of a lesion ID.
4. Image integrity: every image decodes, format / mode / size, EXIF orientation,
   byte size, blank-image screen, MD5 and dHash (64-bit).
5. Duplicates: byte-identical groups and near-duplicate clusters (dHash Hamming
   distance), split into same-subject and cross-subject clusters.
6. Official split: image-level and subject-level overlap between train/test.
7. Preprocessing smoke test: EXIF transpose, RGB conversion, 224x224 resize and
   float32 [0, 1] scaling are applied to every image and channel statistics are
   recorded. No image cache is written, so no duplicate copy of the raw data
   appears on disk.

Outputs
-------
cache/dermacon/image_manifest.csv        per-image audit record (kept local)
outputs/tables/dermacon_audit.json       machine-readable audit record
outputs/tables/DermaCon_Table0_Provenance.csv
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
DATA_DIR = ROOT / "DermaCon_data"
LABEL_DIR = DATA_DIR / "labels"
IMG_DIR = DATA_DIR / "images"
REF_DIR = ROOT / "cache" / "dermacon" / "_official_ref"
CACHE_DIR = ROOT / "cache" / "dermacon"
OUT_DIR = ROOT / "outputs" / "tables"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Pinned from the Harvard Dataverse API record for doi:10.7910/DVN/W7OUZM,
# dataset version 4 (released 2025-05-16, metadata files updated 2026-01-11).
OFFICIAL_MD5 = {
    "Skin_Metadata_official.csv": "0f74f664dae01c7cf8095d91ebc1d5f6",
    "train_split_official.csv": "89ffe5aabf31b2a993c62e201a1821b6",
    "test_split_official.csv": "1f514fb4f38178c00d173935b6513dd3",
}
EXPECTED_ROWS = 5450
EXPECTED_SUBJECTS = 3002
TARGET_SIZE = 224
DHASH_SIZE = 8
NEAR_DUP_HAMMING = 6


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dhash(gray: Image.Image) -> int:
    """64-bit difference hash on a 9x8 grayscale thumbnail."""
    small = gray.resize((DHASH_SIZE + 1, DHASH_SIZE), Image.BILINEAR)
    px = np.asarray(small, dtype=np.int16)
    diff = px[:, 1:] > px[:, :-1]
    bits = np.packbits(diff.reshape(-1))
    return int.from_bytes(bits.tobytes(), "big")


def _inspect_one(name: str) -> dict:
    """Decode one image and record integrity, hash and preprocessing statistics."""
    path = IMG_DIR / name
    rec: dict = {"Image_name": name, "path_exists": path.is_file()}
    if not path.is_file():
        rec.update(decode_ok=False, error="file_missing")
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
            gray = im.convert("L")
            rec["dhash"] = _dhash(gray)

            # Preprocessing contract: EXIF transpose -> RGB -> 224x224 -> float32 [0,1]
            arr = np.asarray(
                ImageOps.exif_transpose(im).convert("RGB").resize(
                    (TARGET_SIZE, TARGET_SIZE), Image.BILINEAR
                ),
                dtype=np.float32,
            ) / 255.0
            rec["decode_ok"] = True
            rec["preproc_shape_ok"] = arr.shape == (TARGET_SIZE, TARGET_SIZE, 3)
            rec["preproc_finite"] = bool(np.isfinite(arr).all())
            rec["px_mean"] = float(arr.mean())
            rec["px_std"] = float(arr.std())
            for i, ch in enumerate("rgb"):
                rec[f"px_mean_{ch}"] = float(arr[..., i].mean())
            rec["blank_suspect"] = bool(arr.std() < 0.02)
    except Exception as exc:  # noqa: BLE001 - record and continue
        rec.update(decode_ok=False, error=f"{type(exc).__name__}: {exc}")
    return rec


def _near_dup_clusters(hashes: np.ndarray, names: list[str]) -> list[list[int]]:
    """Union-find over all pairs with Hamming distance <= NEAR_DUP_HAMMING."""
    n = len(hashes)
    bits = np.unpackbits(hashes.view(np.uint8).reshape(n, 8), axis=1).astype(np.int16)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    chunk = 512
    for start in range(0, n, chunk):
        block = bits[start : start + chunk]
        # Hamming = popcount(a) + popcount(b) - 2 * dot(a, b)
        dist = (
            block.sum(1)[:, None]
            + bits.sum(1)[None, :]
            - 2 * block @ bits.T
        )
        rows, cols = np.where(dist <= NEAR_DUP_HAMMING)
        for r, c in zip(rows, cols):
            i = start + int(r)
            j = int(c)
            if i < j:
                union(i, j)

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return [g for g in groups.values() if len(g) > 1]


def main() -> int:
    audit: dict = {}
    print("=" * 78)
    print("STEP 20  DERMACON-IN RAW DATA AUDIT")
    print("=" * 78)

    md = pd.read_csv(LABEL_DIR / "dermacon_labels.csv", dtype=str)
    md["Confidence"] = md["Confidence"].astype(int)
    print(f"labels table       : {LABEL_DIR / 'dermacon_labels.csv'}")
    print(f"rows x columns     : {md.shape[0]} x {md.shape[1]}")
    audit["n_rows"] = int(len(md))
    audit["n_columns"] = int(md.shape[1])
    audit["columns"] = list(md.columns)

    # --- 1. provenance -------------------------------------------------------
    prov_rows = []
    for fname, expected in OFFICIAL_MD5.items():
        path = REF_DIR / fname
        got = _md5(path) if path.is_file() else None
        prov_rows.append(
            {
                "file": fname,
                "local_reference_path": str(path.relative_to(ROOT)) if path.is_file() else "",
                "md5_observed": got or "",
                "md5_expected": expected,
                "match": bool(got == expected),
            }
        )
    prov = pd.DataFrame(prov_rows)
    prov["dataset"] = "DermaCon-IN Dataset Release v1.0"
    prov["dataset_version"] = 4
    prov["doi"] = "10.7910/DVN/W7OUZM"
    prov["arxiv"] = "2506.06099v2"
    prov["license"] = "CC BY-NC-SA 4.0"
    prov["publication_date"] = "2025-05-16"
    prov.to_csv(OUT_DIR / "DermaCon_Table0_Provenance.csv", index=False, encoding="utf-8-sig")
    audit["provenance"] = prov_rows
    print(f"provenance MD5 match: {prov['match'].all()}  ({int(prov['match'].sum())}/{len(prov)})")

    off = pd.read_csv(REF_DIR / "Skin_Metadata_official.csv", dtype=str)
    base_cols = [c for c in off.columns if c != "Image_name"]
    o = off.set_index("Image_name").sort_index()
    # Compare as text on both sides: the audit coerces Confidence to int above,
    # so a dtype-sensitive comparison would flag all 5450 rows as mismatched.
    l = md.set_index("Image_name").sort_index().reindex(o.index).astype(str)
    field_diffs = {c: int((o[c].fillna("<NA>") != l[c].fillna("<NA>")).sum()) for c in base_cols}
    audit["official_field_diffs"] = field_diffs
    audit["official_columns"] = list(off.columns)
    audit["derived_columns"] = [c for c in md.columns if c not in off.columns]
    print(f"official columns   : {len(off.columns)}; local derived: {len(audit['derived_columns'])}")
    print(f"field mismatches   : {sum(field_diffs.values())}")

    # --- 2. missingness ------------------------------------------------------
    nulls = {k: int(v) for k, v in md.isna().sum().items() if v}
    audit["nulls"] = nulls
    print(f"missing values     : {nulls}")

    # --- 3. identifiers ------------------------------------------------------
    files = sorted("" if p.is_dir() else p.name for p in IMG_DIR.iterdir())
    names = set(md["Image_name"])
    audit["n_image_files"] = len(files)
    audit["files_missing_in_labels"] = sorted(set(files) - names)
    audit["labels_missing_file"] = sorted(names - set(files))
    audit["duplicate_image_names"] = int(md["Image_name"].duplicated().sum())
    audit["n_subjects"] = int(md["Subject_ID"].nunique())
    per_subject = md.groupby("Subject_ID").size()
    audit["images_per_subject"] = {str(k): int(v) for k, v in per_subject.value_counts().sort_index().items()}
    audit["subjects_multi_image"] = int((per_subject > 1).sum())
    audit["max_images_per_subject"] = int(per_subject.max())
    audit["has_lesion_id_column"] = any("lesion" in c.lower() for c in md.columns)

    conflicts = {}
    for col in ["Age", "Sex", "Fitzpatrick", "Monk_skin_tone"]:
        nun = md.groupby("Subject_ID")[col].nunique(dropna=True)
        bad = nun[nun > 1]
        conflicts[col] = {
            "n_subjects": int(len(bad)),
            "subjects": bad.index.tolist()[:20],
        }
    audit["within_subject_conflicts"] = conflicts
    print(f"subjects           : {audit['n_subjects']}; multi-image: {audit['subjects_multi_image']}")
    print(f"within-subject conflicts: " + ", ".join(f"{k}={v['n_subjects']}" for k, v in conflicts.items()))

    # Lesion ID does not exist in the release; document the best available proxy.
    df_le = md.copy()
    df_le["lesion_key"] = (
        df_le["Subject_ID"].astype(str)
        + "|"
        + df_le["Disease_label"].astype(str)
    )
    lesion_sizes = df_le.groupby("lesion_key").size()
    audit["lesion_id_proxy"] = {
        "definition": "Subject_ID + '|' + Disease_label",
        "n_groups": int(len(lesion_sizes)),
        "n_groups_multi_image": int((lesion_sizes > 1).sum()),
        "max_images": int(lesion_sizes.max()),
        "note": "No official lesion identifier; proxy only, diagnoses may cover several lesions.",
    }

    # Subject-level label purity: one patient carrying several disease classes.
    subj_classes = md.groupby("Subject_ID")["Main_class"].nunique()
    audit["subjects_with_multiple_main_classes"] = int((subj_classes > 1).sum())

    # --- 4. image integrity --------------------------------------------------
    print("\nDecoding all images (integrity, hashes, preprocessing smoke test) ...")
    workers = min(12, (os.cpu_count() or 4))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(_inspect_one, files, chunksize=32))
    man = pd.DataFrame(records)
    man.to_csv(CACHE_DIR / "image_manifest.csv", index=False, encoding="utf-8-sig")

    n_bad = int((~man["decode_ok"].fillna(False)).sum())
    audit["n_decode_fail"] = n_bad
    audit["decode_failures"] = man.loc[~man["decode_ok"].fillna(False), "Image_name"].tolist()[:50]
    audit["n_preproc_fail"] = int((~man["preproc_shape_ok"].fillna(False)).sum())
    audit["n_blank_suspect"] = int(man["blank_suspect"].fillna(False).sum())
    audit["blank_suspect_images"] = man.loc[man["blank_suspect"].fillna(False), "Image_name"].tolist()[:50]
    audit["formats"] = {str(k): int(v) for k, v in man["format"].value_counts().items()}
    audit["modes"] = {str(k): int(v) for k, v in man["mode"].value_counts().items()}
    audit["exif_orientation_counts"] = {
        str(k): int(v) for k, v in man["exif_orientation"].value_counts().items()
    }
    wh = man.dropna(subset=["width", "height"])
    audit["width"] = {
        "min": int(wh["width"].min()),
        "median": float(wh["width"].median()),
        "max": int(wh["width"].max()),
    }
    audit["height"] = {
        "min": int(wh["height"].min()),
        "median": float(wh["height"].median()),
        "max": int(wh["height"].max()),
    }
    audit["megapixels_median"] = float(((wh["width"] * wh["height"]) / 1e6).median())
    audit["px_std_min"] = float(man["px_std"].min())
    print(f"decode failures    : {n_bad}")
    print(f"blank suspects     : {audit['n_blank_suspect']}")
    print(f"formats / modes    : {audit['formats']} / {audit['modes']}")
    print(f"orientation != 1   : {int((man['exif_orientation'] != 1).sum())}")
    print(f"size (median)      : {audit['width']['median']:.0f} x {audit['height']['median']:.0f}, "
          f"{audit['megapixels_median']:.2f} MP")

    # --- 5. duplicates -------------------------------------------------------
    ok = man[man["decode_ok"].fillna(False)].reset_index(drop=True)
    exact = ok.groupby("md5")["Image_name"].apply(list)
    exact_groups = [g for g in exact if len(g) > 1]
    subj_of = dict(zip(md["Image_name"], md["Subject_ID"]))
    audit["exact_duplicate_groups"] = len(exact_groups)
    audit["exact_duplicate_rows"] = int(sum(len(g) for g in exact_groups) - len(exact_groups))
    audit["exact_duplicate_cross_subject"] = [
        g for g in exact_groups if len({subj_of[n] for n in g}) > 1
    ]

    hashes = np.array(ok["dhash"].tolist(), dtype=np.uint64)
    clusters = _near_dup_clusters(hashes, ok["Image_name"].tolist())
    near_groups = [[ok.loc[i, "Image_name"] for i in c] for c in clusters]
    cross = [g for g in near_groups if len({subj_of[n] for n in g}) > 1]
    audit["near_dup_groups"] = len(near_groups)
    audit["near_dup_images"] = int(sum(len(g) for g in near_groups))
    audit["near_dup_cross_subject_groups"] = len(cross)
    audit["near_dup_cross_subject_examples"] = cross[:20]
    audit["near_dup_same_subject_groups"] = len(near_groups) - len(cross)
    print(f"exact duplicates   : {len(exact_groups)} groups, {audit['exact_duplicate_rows']} redundant rows")
    print(f"near-dup clusters  : {len(near_groups)} groups "
          f"({len(cross)} cross-subject), Hamming <= {NEAR_DUP_HAMMING}")

    # --- 6. official split ---------------------------------------------------
    tr = pd.read_csv(LABEL_DIR / "train.csv", dtype=str)
    te = pd.read_csv(LABEL_DIR / "test.csv", dtype=str)
    split = {
        "train_rows": int(len(tr)),
        "test_rows": int(len(te)),
        "covers_all": bool(len(tr) + len(te) == len(md)),
        "image_overlap": int(len(set(tr["Image_name"]) & set(te["Image_name"]))),
        "subject_overlap": int(len(set(tr["Subject_ID"]) & set(te["Subject_ID"]))),
        "train_subjects": int(tr["Subject_ID"].nunique()),
        "test_subjects": int(te["Subject_ID"].nunique()),
        "union_matches_full": bool(set(tr["Image_name"]) | set(te["Image_name"]) == names),
    }
    audit["official_split"] = split
    print(f"official split     : train {len(tr)} / test {len(te)}, "
          f"image overlap {split['image_overlap']}, subject overlap {split['subject_overlap']}")

    # --- 7. label table sanity ----------------------------------------------
    audit["age_bands"] = {str(k): int(v) for k, v in md["Age"].value_counts().items()}
    audit["n_disease_labels"] = int(md["Disease_label"].nunique())
    audit["main_class_counts"] = {str(k): int(v) for k, v in md["Main_class"].value_counts().items()}
    audit["label_length_long_tail_lt5"] = int(
        (md["Disease_label"].value_counts() < 5).sum()
    )
    audit["gradability_counts"] = {str(k): int(v) for k, v in md["Gradability"].value_counts().items()}
    audit["quality_counts"] = {str(k): int(v) for k, v in md["Quality"].value_counts().items()}
    audit["confidence_counts"] = {str(k): int(v) for k, v in md["Confidence"].value_counts().sort_index().items()}

    with (OUT_DIR / "dermacon_audit.json").open("w", encoding="utf-8") as fh:
        json.dump(audit, fh, ensure_ascii=False, indent=2)
    print(f"\nwrote {OUT_DIR / 'dermacon_audit.json'}")
    print(f"wrote {CACHE_DIR / 'image_manifest.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
