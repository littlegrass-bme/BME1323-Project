"""09_image_content_audit.py

Image content integrity audit for the BME1323 DDI pilot.

Checks
------
1. SHA-256 of the raw file bytes plus an average hash (aHash) and a dHash of the
   decoded RGB pixel data for every image.
2. Exact duplicates (identical SHA-256) and near duplicates (aHash Hamming
   distance <= 4), cross-checked against dHash.
3. Decodability of the file named in DDI_file, positive width/height, and
   per-image (width, height, mode, format).
4. Pairing between DDI_ID and the numeric stem of DDI_file.
5. Image format / mode composition by skin-tone group.

Outputs
-------
outputs/ddi/tables/image_content_audit.json          machine-readable record
outputs/ddi/tables/TableS3_Image_Content_Audit.csv   human-readable summary

Exit code is non-zero if exact duplicates exist, any image is unreadable, or the
ID / filename pairing has unexplained exceptions. Near duplicates are reported
but do not fail the run (they are not, by themselves, proof of contamination).
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "ddi_data"
META_PATH = DATA_DIR / "ddi_metadata.csv"
IMG_DIR = DATA_DIR / "Files_files"
OUT_DIR = ROOT / "outputs" / "ddi" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GROUP_LABELS = {12: "FST I-II", 34: "FST III-IV", 56: "FST V-VI"}
TONES = (12, 34, 56)
NEAR_DUP_MAX_DIST = 4


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bits_of(value: int, n_bits: int = 64) -> np.ndarray:
    """Big-endian bit vector of an unsigned integer hash."""
    return np.unpackbits(np.array([value], dtype=">u8").view(np.uint8))


def avg_hash(rgb: np.ndarray) -> int:
    """8x8 average hash: 64 bits, 1 where the pixel beats the block mean."""
    small = np.asarray(
        Image.fromarray(rgb, mode="RGB").convert("L").resize((8, 8), Image.LANCZOS),
        dtype=np.float64,
    )
    med = small.mean()
    bits = (small > med).flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


def d_hash(rgb: np.ndarray) -> int:
    """8x8 difference hash: 64 bits from horizontal gradient signs."""
    small = np.asarray(
        Image.fromarray(rgb, mode="RGB").convert("L").resize((9, 8), Image.LANCZOS),
        dtype=np.int16,
    )
    diff = small[:, 1:] > small[:, :-1]
    value = 0
    for b in diff.flatten():
        value = (value << 1) | int(b)
    return value


def hamming_matrix(hashes: list[int]) -> np.ndarray:
    """Pairwise Hamming distance matrix from 64-bit integer hashes."""
    bits = np.stack([bits_of(h) for h in hashes]).astype(np.int16)
    pop = bits.sum(axis=1).astype(np.int32)
    dist = pop[:, None] + pop[None, :] - 2 * (bits @ bits.T.astype(np.int32))
    np.fill_diagonal(dist, 0)
    return dist


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def groups(self) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {}
        for i in range(len(self.parent)):
            out.setdefault(self.find(i), []).append(i)
        return out


def main() -> int:
    audit: dict = {}
    started = datetime.now(timezone.utc)

    md = pd.read_csv(META_PATH)
    md["malignant"] = md["malignant"].astype(str).str.lower().isin(["true", "1", "yes"])
    md["skin_tone"] = md["skin_tone"].astype(int)

    print("=" * 78)
    print("STEP 09  IMAGE CONTENT INTEGRITY AUDIT")
    print("=" * 78)
    print(f"metadata file      : {META_PATH}")
    print(f"image directory    : {IMG_DIR}")
    print(f"rows               : {len(md)}")
    print(f"near-dup threshold : aHash Hamming distance <= {NEAR_DUP_MAX_DIST}")
    print("hash definitions   : aHash = 8x8 LANCZOS grayscale, bit = pixel > block mean")
    print("                     dHash = 9x8 LANCZOS grayscale, bit = pixel > left neighbour")

    # --- 1. per-image hashing and decoding ----------------------------------
    print("\n-- Hashing and decoding every image --")
    records: list[dict] = []
    unreadable: list[dict] = []
    for idx, r in md.iterrows():
        ddi_id = int(r["DDI_ID"])
        fname = str(r["DDI_file"])
        path = IMG_DIR / fname
        rec: dict = {
            "DDI_ID": ddi_id,
            "DDI_file": fname,
            "skin_tone": int(r["skin_tone"]),
            "malignant": bool(r["malignant"]),
        }
        if not path.is_file():
            unreadable.append({"DDI_ID": ddi_id, "DDI_file": fname, "error": "missing file"})
            print(f"  MISSING  {ddi_id:>4}  {fname}")
            continue
        try:
            rec["file_bytes"] = int(path.stat().st_size)
            rec["sha256"] = sha256_file(path)
            with Image.open(path) as im:
                im.load()  # force a full pixel decode, verify() alone is not enough
                width, height = im.size
                mode = im.mode
                fmt = im.format
                alpha_min = None
                if mode == "RGBA":
                    alpha_min = int(np.asarray(im.getchannel("A")).min())
                rgb = np.asarray(im.convert("RGB"))
                thumb = np.asarray(
                    Image.fromarray(rgb).convert("L").resize((64, 64), Image.LANCZOS),
                    dtype=np.float32,
                ).ravel()
            if width <= 0 or height <= 0:
                raise ValueError(f"non-positive size {width}x{height}")
            rec.update(
                {
                    "width": int(width),
                    "height": int(height),
                    "mode": mode,
                    "format": fmt,
                    "megapixels": round(width * height / 1e6, 4),
                    "alpha_min": alpha_min,
                    "ahash": f"{avg_hash(rgb):016x}",
                    "dhash": f"{d_hash(rgb):016x}",
                    "_thumb": thumb,
                }
            )
        except Exception as exc:  # noqa: BLE001
            unreadable.append({"DDI_ID": ddi_id, "DDI_file": fname, "error": repr(exc)})
            print(f"  UNREADABLE {ddi_id:>4}  {fname}  {exc!r}")
            continue
        records.append(rec)
    print(f"  decoded ok       : {len(records)} / {len(md)}")
    print(f"  unreadable       : {len(unreadable)}")

    ids = [rec["DDI_ID"] for rec in records]
    a_hashes = [int(rec["ahash"], 16) for rec in records]
    d_hashes = [int(rec["dhash"], 16) for rec in records]
    n = len(records)

    # normalised 64x64 thumbnails, used only to corroborate the hash verdicts
    thumbs: list[np.ndarray] = []
    for rec in records:
        t = np.array(rec.pop("_thumb"), dtype=np.float32)
        t -= t.mean()
        norm = float(np.linalg.norm(t))
        thumbs.append(t / norm if norm > 0 else t)
    thumb_matrix = np.stack(thumbs) if thumbs else np.zeros((0, 64 * 64), dtype=np.float32)
    ncc_matrix = thumb_matrix @ thumb_matrix.T if n else np.zeros((0, 0), dtype=np.float32)

    # --- 2. exact duplicates -------------------------------------------------
    print("\n-- Exact duplicates (SHA-256 of raw bytes) --")
    by_sha: dict[str, list[int]] = {}
    for rec in records:
        by_sha.setdefault(rec["sha256"], []).append(rec["DDI_ID"])
    exact_groups = [
        {"sha256": sha, "DDI_IDs": sorted(v), "n": len(v)}
        for sha, v in by_sha.items()
        if len(v) > 1
    ]
    exact_groups.sort(key=lambda g: -g["n"])
    exact_ids = sorted(i for g in exact_groups for i in g["DDI_IDs"])
    exact_pairs = sorted({(a, b) for g in exact_groups for i, a in enumerate(g["DDI_IDs"]) for b in g["DDI_IDs"][i + 1:]})
    print(f"  distinct SHA-256 : {len(by_sha)} / {n}")
    print(f"  exact-dup groups : {len(exact_groups)}")
    print(f"  exact-dup images : {len(exact_ids)}  {exact_ids[:20]}")
    for g in exact_groups[:10]:
        print(f"    sha {g['sha256'][:16]}...  n={g['n']}  IDs={g['DDI_IDs']}")

    # --- 3. near duplicates --------------------------------------------------
    print("\n-- Near duplicates (perceptual re-encode / edits) --")
    if n:
        dist_a = hamming_matrix(a_hashes)
        dist_d = hamming_matrix(d_hashes)
        iu, ju = np.triu_indices(n, k=1)
        da = dist_a[iu, ju]
        dd = dist_d[iu, ju]
        ncc = ncc_matrix[iu, ju]
        near_mask = da <= NEAR_DUP_MAX_DIST
        both_mask = near_mask & (dd <= NEAR_DUP_MAX_DIST)
        # a pair is corroborated when both hashes and the 64x64 pixel correlation agree
        confirmed_mask = both_mask & (ncc >= 0.98)
        near_pairs = [
            {
                "ID_a": int(ids[iu[k]]),
                "ID_b": int(ids[ju[k]]),
                "ahash_dist": int(da[k]),
                "dhash_dist": int(dd[k]),
                "pixel_ncc": round(float(ncc[k]), 4),
                "same_sha256": bool(records[iu[k]]["sha256"] == records[ju[k]]["sha256"]),
                "same_width": bool(records[iu[k]]["width"] == records[ju[k]]["width"]),
                "same_height": bool(records[iu[k]]["height"] == records[ju[k]]["height"]),
                "corroborated": bool(confirmed_mask[k]),
            }
            for k in np.where(near_mask)[0]
        ]
        near_pairs.sort(key=lambda p: (p["ahash_dist"], p["ID_a"], p["ID_b"]))
        dhash_only_pairs = int(np.sum(~near_mask & (dd <= NEAR_DUP_MAX_DIST)))
        # cluster twice: loose aHash-only candidates, and the corroborated subset
        uf = UnionFind(n)
        for k in np.where(near_mask)[0]:
            uf.union(int(iu[k]), int(ju[k]))
        near_clusters = [
            sorted(ids[i] for i in members)
            for members in uf.groups().values()
            if len(members) > 1
        ]
        near_clusters.sort(key=lambda c: (-len(c), c[0]))
        uf2 = UnionFind(n)
        for k in np.where(confirmed_mask)[0]:
            uf2.union(int(iu[k]), int(ju[k]))
        confirmed_clusters = [
            sorted(ids[i] for i in members)
            for members in uf2.groups().values()
            if len(members) > 1
        ]
        confirmed_clusters.sort(key=lambda c: (-len(c), c[0]))
    else:
        near_pairs, near_clusters, dhash_only_pairs = [], [], 0
        confirmed_clusters = []
        da = np.zeros(0, dtype=np.int32)
        dd = np.zeros(0, dtype=np.int32)
        ncc = np.zeros(0, dtype=np.float32)
        confirmed_mask = np.zeros(0, dtype=bool)
    involved = sorted({p["ID_a"] for p in near_pairs} | {p["ID_b"] for p in near_pairs})
    confirmed_pairs = [p for p in near_pairs if p["corroborated"]]
    confirmed_ids = sorted({p["ID_a"] for p in confirmed_pairs} | {p["ID_b"] for p in confirmed_pairs})
    print(f"  pairs aHash<=4   : {len(near_pairs)}  (involving {len(involved)} images)")
    print(f"  pairs dHash<=4   : {int(np.sum(dd <= NEAR_DUP_MAX_DIST))}  "
          f"(dHash-only, aHash>4: {dhash_only_pairs})")
    print(f"  pairs corroborated (both hashes<=4 and 64x64 NCC>=0.98): {len(confirmed_pairs)}  "
          f"(involving {len(confirmed_ids)} images)")
    print(f"  clusters         : aHash candidate {len(near_clusters)}, "
          f"corroborated {len(confirmed_clusters)}  sizes={[len(c) for c in confirmed_clusters]}")
    for p in near_pairs[:15]:
        print(f"    {p['ID_a']:>4} <-> {p['ID_b']:>4}  aHash={p['ahash_dist']}  "
              f"dHash={p['dhash_dist']}  ncc={p['pixel_ncc']:.3f}  "
              f"same_sha={p['same_sha256']}  "
              f"same_size={p['same_width'] and p['same_height']}  "
              f"{'CONFIRMED' if p['corroborated'] else 'candidate'}")

    # --- 4. ID / filename pairing -------------------------------------------
    print("\n-- DDI_ID / DDI_file pairing --")
    pairing_rows, pairing_exceptions = [], []
    for rec in records:
        stem = Path(rec["DDI_file"]).stem
        expected = f"{rec['DDI_ID']:06d}"
        stem_ok = stem == expected
        numeric_ok = stem.isdigit() and int(stem) == rec["DDI_ID"]
        if not (stem_ok and numeric_ok):
            pairing_exceptions.append(
                {
                    "DDI_ID": rec["DDI_ID"],
                    "DDI_file": rec["DDI_file"],
                    "expected_stem": expected,
                    "numeric_stem_matches": bool(numeric_ok),
                }
            )
        pairing_rows.append(stem_ok)
    n_pair_ok = int(sum(pairing_rows))
    n_pair_numeric = sum(1 for rec in records if Path(rec["DDI_file"]).stem.isdigit()
                         and int(Path(rec["DDI_file"]).stem) == rec["DDI_ID"])
    print(f"  filename stem == str(DDI_ID) zero-padded to 6: {n_pair_ok} / {n}")
    print(f"  numeric stem == DDI_ID (padding-agnostic)      : {n_pair_numeric} / {n}")
    print(f"  exceptions                                    : {len(pairing_exceptions)}")
    for e in pairing_exceptions[:20]:
        print(f"    ID {e['DDI_ID']:>4}  file {e['DDI_file']}  expected {e['expected_stem']}")

    # extra files in the image directory that are not referenced by metadata
    referenced = {str(f) for f in md["DDI_file"]}
    on_disk = {p.name for p in IMG_DIR.iterdir() if p.is_file()} if IMG_DIR.is_dir() else set()
    extra_files = sorted(on_disk - referenced)
    missing_files = sorted(referenced - on_disk)
    print(f"  files on disk / referenced: {len(on_disk)} / {len(referenced)}")
    print(f"  unreferenced files        : {len(extra_files)}  {extra_files[:10]}")
    print(f"  missing referenced files  : {len(missing_files)}  {missing_files[:10]}")

    # --- 5. format / mode by skin tone --------------------------------------
    print("\n-- Format and mode by skin-tone group --")
    mode_by_group: dict[str, Counter] = {GROUP_LABELS[t]: Counter() for t in TONES}
    fmt_by_group: dict[str, Counter] = {GROUP_LABELS[t]: Counter() for t in TONES}
    for rec in records:
        g = GROUP_LABELS[rec["skin_tone"]]
        mode_by_group[g][str(rec["mode"])] += 1
        fmt_by_group[g][str(rec["format"])] += 1
    total_mode = Counter(str(rec["mode"]) for rec in records)
    total_fmt = Counter(str(rec["format"]) for rec in records)

    def shares(counter: Counter, total: int) -> dict[str, float]:
        return {k: round(100.0 * v / total, 1) for k, v in counter.most_common()} if total else {}

    mode_share = {g: shares(mode_by_group[g], sum(mode_by_group[g].values())) for g in mode_by_group}
    fmt_share = {g: shares(fmt_by_group[g], sum(fmt_by_group[g].values())) for g in fmt_by_group}
    overall_mode = total_mode.most_common(1)[0][0] if total_mode else ""
    overall_mode_share = round(100.0 * total_mode[overall_mode] / n, 1) if n else 0.0
    dominant_modes = {g: (mode_by_group[g].most_common(1)[0][0] if mode_by_group[g] else "") for g in mode_by_group}
    group_dominated = {
        g: bool(dominant_modes[g] != overall_mode or abs(mode_share[g].get(dominant_modes[g], 0.0) - overall_mode_share) >= 20.0)
        for g in mode_by_group
    }
    print(f"  overall mode     : {dict(total_mode)}  ({overall_mode} {overall_mode_share}%)")
    print(f"  overall format   : {dict(total_fmt)}")
    for t in TONES:
        g = GROUP_LABELS[t]
        n_g = sum(mode_by_group[g].values())
        print(f"  {g:<11} n={n_g:>3}  mode {dict(mode_by_group[g])}")
        print(f"  {'':<11}       fmt  {dict(fmt_by_group[g])}  majority_mode={dominant_modes[g]} "
              f"share={mode_share[g].get(dominant_modes[g], 0.0):.1f}%  "
              f"{'FLAG' if group_dominated[g] else 'ok'}")
    rgba_alpha = Counter(rec["alpha_min"] for rec in records if rec["mode"] == "RGBA")
    alpha_partial = sum(v for k, v in rgba_alpha.items() if k is not None and k < 255)
    print(f"  RGBA images      : {sum(rgba_alpha.values())}  with any alpha<255: {alpha_partial}")

    # resolution profile per group, for context
    res_by_group = {}
    for t in TONES:
        g = GROUP_LABELS[t]
        sub = [rec for rec in records if rec["skin_tone"] == t]
        res_by_group[g] = {
            "n": len(sub),
            "width_median": float(np.median([r["width"] for r in sub])) if sub else None,
            "height_median": float(np.median([r["height"] for r in sub])) if sub else None,
            "megapixel_median": float(np.median([r["megapixels"] for r in sub])) if sub else None,
        }

    # --- 6. verdict ----------------------------------------------------------
    fail_reasons = []
    if exact_groups:
        fail_reasons.append(f"{len(exact_groups)} exact-duplicate group(s)")
    if unreadable:
        fail_reasons.append(f"{len(unreadable)} unreadable image(s)")
    if pairing_exceptions:
        fail_reasons.append(f"{len(pairing_exceptions)} ID/filename exception(s)")
    verdict = "PASS" if not fail_reasons else "FAIL"

    audit = {
        "generated_utc": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script": "src/09_image_content_audit.py",
        "dataset": str(META_PATH),
        "image_dir": str(IMG_DIR),
        "n_metadata_rows": int(len(md)),
        "n_decoded": int(n),
        "n_unreadable": int(len(unreadable)),
        "hash_spec": {
            "sha256": "SHA-256 over raw file bytes",
            "ahash": "8x8 LANCZOS grayscale, bit = pixel > block mean (64 bit)",
            "dhash": "9x8 LANCZOS grayscale, bit = pixel > left neighbour (64 bit)",
            "near_dup_threshold": NEAR_DUP_MAX_DIST,
        },
        "exact_duplicates": {
            "n_groups": len(exact_groups),
            "n_images": len(exact_ids),
            "n_pairs": len(exact_pairs),
            "groups": exact_groups,
            "pairs": [list(p) for p in exact_pairs],
        },
        "near_duplicates": {
            "n_pairs": len(near_pairs),
            "n_images_involved": len(involved),
            "n_clusters": len(near_clusters),
            "clusters": near_clusters,
            "pairs": near_pairs,
            "n_pairs_dhash_le4": int(np.sum(dd <= NEAR_DUP_MAX_DIST)) if len(dd) else 0,
            "n_pairs_dhash_only": int(dhash_only_pairs),
            "n_pairs_corroborated": len(confirmed_pairs),
            "n_images_corroborated": len(confirmed_ids),
            "corroborated_ids": confirmed_ids,
            "corroborated_clusters": confirmed_clusters,
            "corroboration_rule": "both aHash and dHash Hamming <= 4 AND normalised 64x64 "
                                 "grayscale thumbnail Pearson NCC >= 0.98",
            "n_pairs_ncc_ge_098": int(np.sum(ncc >= 0.98)) if len(ncc) else 0,
            "n_pairs_ncc_ge_095": int(np.sum(ncc >= 0.95)) if len(ncc) else 0,
        },
        "pairing": {
            "n_stem_matches_padded_id": n_pair_ok,
            "n_numeric_stem_matches_id": int(n_pair_numeric),
            "n_exceptions": len(pairing_exceptions),
            "exceptions": pairing_exceptions,
            "n_files_on_disk": len(on_disk),
            "n_referenced_files": len(referenced),
            "unreferenced_files": extra_files,
            "missing_referenced_files": missing_files,
        },
        "mode_format_by_group": {
            "overall_mode_counts": dict(total_mode),
            "overall_format_counts": dict(total_fmt),
            "overall_dominant_mode": overall_mode,
            "overall_dominant_mode_share_pct": overall_mode_share,
            "by_group": {
                GROUP_LABELS[t]: {
                    "n": int(sum(mode_by_group[GROUP_LABELS[t]].values())),
                    "mode_counts": dict(mode_by_group[GROUP_LABELS[t]]),
                    "mode_share_pct": mode_share[GROUP_LABELS[t]],
                    "format_counts": dict(fmt_by_group[GROUP_LABELS[t]]),
                    "format_share_pct": fmt_share[GROUP_LABELS[t]],
                    "dominant_mode": dominant_modes[GROUP_LABELS[t]],
                    "flag_group_dominated_by_other_mode": group_dominated[GROUP_LABELS[t]],
                }
                for t in TONES
            },
            "rgba_alpha_note": {
                "n_rgba": int(sum(rgba_alpha.values())),
                "n_with_alpha_below_255": int(alpha_partial),
            },
            "resolution_by_group": res_by_group,
        },
        "unreadable_detail": unreadable,
        "verdict": verdict,
        "fail_reasons": fail_reasons,
        "per_image": records,
    }

    # --- 7. write ------------------------------------------------------------
    json_path = OUT_DIR / "image_content_audit.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    csv_rows = []

    def add(section: str, metric: str, values: dict[str, object], note: str = "") -> None:
        csv_rows.append(
            {
                "section": section,
                "metric": metric,
                **{GROUP_LABELS[t]: values.get(GROUP_LABELS[t]) for t in TONES},
                "Overall": values.get("Overall"),
                "note": note,
            }
        )

    group_keys = [GROUP_LABELS[t] for t in TONES]
    add("dataset", "images in metadata",
        {**{g: sum(mode_by_group[g].values()) for g in group_keys}, "Overall": int(len(md))})
    add("dataset", "images decoded",
        {**{g: sum(mode_by_group[g].values()) for g in group_keys}, "Overall": int(n)})
    add("dataset", "unreadable images",
        {**{g: sum(1 for u in unreadable if GROUP_LABELS[int(md.loc[md['DDI_ID'] == u['DDI_ID'], 'skin_tone'].iloc[0])] == g) for g in group_keys},
         "Overall": len(unreadable)}, "missing or failed decode")
    add("duplicates", "images in exact-duplicate groups",
        {**{g: sum(1 for i in exact_ids if GROUP_LABELS[int(md.loc[md['DDI_ID'] == i, 'skin_tone'].iloc[0])] == g) for g in group_keys},
         "Overall": len(exact_ids)}, "identical SHA-256")
    add("duplicates", "images in near-duplicate pairs",
        {**{g: sum(1 for i in involved if GROUP_LABELS[int(md.loc[md['DDI_ID'] == i, 'skin_tone'].iloc[0])] == g) for g in group_keys},
         "Overall": len(involved)}, f"aHash Hamming <= {NEAR_DUP_MAX_DIST}")
    add("duplicates", "near-duplicate images (corroborated)",
        {**{g: sum(1 for i in confirmed_ids if GROUP_LABELS[int(md.loc[md['DDI_ID'] == i, 'skin_tone'].iloc[0])] == g) for g in group_keys},
         "Overall": len(confirmed_ids)},
        "both hashes <= 4 and 64x64 pixel NCC >= 0.98")
    add("duplicates", "near-duplicate pairs (corroborated)",
        {**{g: sum(1 for p in confirmed_pairs if GROUP_LABELS[int(md.loc[md['DDI_ID'] == p['ID_a'], 'skin_tone'].iloc[0])] == g) for g in group_keys},
         "Overall": len(confirmed_pairs)}, "per-column = pair anchored in that group")
    add("duplicates", "near-duplicate pairs (loose aHash)",
        {**{g: sum(1 for p in near_pairs if GROUP_LABELS[int(md.loc[md['DDI_ID'] == p['ID_a'], 'skin_tone'].iloc[0])] == g) for g in group_keys},
         "Overall": len(near_pairs)}, "upper bound, mostly false positives")
    add("pairing", "filenames matching zero-padded DDI_ID",
        {**{g: None for g in group_keys}, "Overall": f"{n_pair_ok}/{n}"},
        "stem must equal DDI_ID as 6 digits")
    add("pairing", "pairing exceptions",
        {**{g: None for g in group_keys}, "Overall": len(pairing_exceptions)}, "")
    add("format", "PNG share (%)",
        {**{g: fmt_share[g].get("PNG", 0.0) for g in group_keys},
         "Overall": round(100.0 * total_fmt.get("PNG", 0) / n, 1) if n else 0.0}, "all images are PNG")
    for m in sorted(total_mode, key=lambda k: -total_mode[k]):
        add("mode", f"mode {m} (n)",
            {**{g: mode_by_group[g].get(m, 0) for g in group_keys}, "Overall": total_mode.get(m, 0)},
            "raw counts")
        add("mode", f"mode {m} share (%)",
            {**{g: mode_share[g].get(m, 0.0) for g in group_keys},
             "Overall": round(100.0 * total_mode.get(m, 0) / n, 1) if n else 0.0},
            "share of that group's images")
    add("mode", "dominant mode",
        {**{g: dominant_modes[g] for g in group_keys}, "Overall": overall_mode},
        "flag = group dominated by a mode other than overall, or >=20 pp share shift")
    for t in TONES:
        g = GROUP_LABELS[t]
        add("resolution", f"median W x H ({g})",
            {"Overall": f"{res_by_group[g]['width_median']:.0f} x {res_by_group[g]['height_median']:.0f}"},
            "")
    add("resolution", "median megapixels",
        {**{g: round(res_by_group[g]["megapixel_median"], 3) for g in group_keys}, "Overall": None}, "")
    add("verdict", "verdict", {"Overall": verdict}, "; ".join(fail_reasons))
    for p in near_pairs:
        csv_rows.append(
            {
                "section": "near_duplicate_pair",
                "metric": f"DDI_ID {p['ID_a']} vs {p['ID_b']}",
                **{GROUP_LABELS[t]: None for t in TONES},
                "Overall": (f"aHash={p['ahash_dist']} dHash={p['dhash_dist']} "
                            f"ncc={p['pixel_ncc']:.4f} same_sha={p['same_sha256']} "
                            f"same_size={p['same_width'] and p['same_height']}"),
                "note": "CORROBORATED near duplicate" if p["corroborated"] else "candidate only (not corroborated)",
            }
        )
    for e in pairing_exceptions:
        csv_rows.append(
            {
                "section": "pairing_exception",
                "metric": f"DDI_ID {e['DDI_ID']}",
                **{GROUP_LABELS[t]: None for t in TONES},
                "Overall": e["DDI_file"],
                "note": f"expected stem {e['expected_stem']}",
            }
        )

    csv_path = OUT_DIR / "TableS3_Image_Content_Audit.csv"
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False, encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"exact duplicates        : {len(exact_groups)} group(s), {len(exact_ids)} image(s)")
    print(f"near-dup candidates     : {len(near_pairs)} pair(s), {len(involved)} image(s), "
          f"{len(near_clusters)} cluster(s)")
    print(f"near-dup corroborated   : {len(confirmed_pairs)} pair(s), {len(confirmed_ids)} image(s), "
          f"{len(confirmed_clusters)} cluster(s)")
    print(f"readable                : {n} / {len(md)}")
    print(f"ID / filename pairing   : {n_pair_ok}/{n} exact padded stem match")
    print(f"mode / format           : {dict(total_mode)} / {dict(total_fmt)}")
    print(f"group mode domination   : {group_dominated}")
    print(f"AUDIT VERDICT: {verdict}" + (f"  ({'; '.join(fail_reasons)})" if fail_reasons else ""))
    if confirmed_pairs:
        print(f"WARNING: {len(confirmed_pairs)} corroborated near-duplicate image pair(s), "
              f"IDs {confirmed_ids}; reported, not fatal")
    print(f"written: {json_path}")
    print(f"written: {csv_path}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
