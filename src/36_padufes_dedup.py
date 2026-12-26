"""Adjudicate PAD files before defining the two cohorts.

Exact matches with discordant diagnoses are excluded as groups. Keep one
lexicographic representative if labels agree. Retain distinct views of
one lesion. For near-matches across lesions of a patient, exclude pairs
whose diagnoses conflict. Step 39 alone assigns analysis age bands.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "cache" / "padufes" / "metadata.csv"
MAN = ROOT / "cache" / "padufes" / "image_manifest.csv"
PAIRS = ROOT / "cache" / "padufes" / "duplicate_pairs.csv"
CACHE = ROOT / "cache" / "padufes"
OUT_DIR = ROOT / "outputs" / "pad" / "tables"

MALIGNANT = {"BCC", "SCC", "MEL"}
BENIGN = {"NEV", "SEK"}


def main() -> int:
    md = pd.read_csv(META)
    man = pd.read_csv(MAN, usecols=["img_id", "sha256", "decode_ok", "blank_suspect"])
    pairs = pd.read_csv(PAIRS)

    if set(md.img_id) != set(man.img_id) or not man.decode_ok.all():
        raise ValueError("PAD image inventory is incomplete or unreadable")
    md = md.merge(man, on="img_id", validate="one_to_one")
    md["cls"] = np.where(md["diagnostic"].isin(MALIGNANT), "malignant",
                         np.where(md["diagnostic"].isin(BENIGN), "benign", "premalignant"))
    md["lesion_key"] = md["patient_id"] + "|" + md["lesion_id"].astype(str)

    print("=" * 78)
    print("STEP 36  DUPLICATE ADJUDICATION")
    print("=" * 78)

    # --- D1 exact duplicates ------------------------------------------------
    exact_groups = [g for _, g in md.groupby("sha256") if len(g) > 1]
    d1_rows = []
    d1_drop = set()            # redundant copies in groups WITHOUT a label conflict
    d1_conflict_drop = set()   # every row of a group WITH a label conflict
    for g in exact_groups:
        g = g.sort_values("img_id")
        keep = g.iloc[0]
        drop = g.iloc[1:]
        diags = sorted(g["diagnostic"].unique())
        conflict = len(diags) > 1
        if conflict:
            # The whole group goes; its rows must not also be counted as
            # redundant copies, otherwise the exclusion audit double counts.
            for _, r in g.iterrows():
                d1_conflict_drop.add(r["img_id"])
        else:
            for _, r in drop.iterrows():
                d1_drop.add(r["img_id"])
        d1_rows.append({
            "rule": "D1 exact duplicate",
            "group_size": len(g),
            "images": ";".join(g["img_id"]),
            "patients": ";".join(sorted(g["patient_id"].unique())),
            "lesion_keys": ";".join(sorted(g["lesion_key"].unique())),
            "diagnoses": ";".join(diags),
            "kept": "" if conflict else keep["img_id"],
            "dropped_as_redundant": "" if conflict else ";".join(drop["img_id"]),
            "label_conflict": conflict,
            "action": ("exclude whole group from main analysis (same pixels, "
                       "conflicting diagnoses)" if conflict
                       else "keep one copy only"),
        })
    assert not (d1_drop & d1_conflict_drop), "D1 exclusion sets must be disjoint"

    # --- D2/D3 near duplicates ----------------------------------------------
    conf = pairs[pairs["confirmed"]]
    d2 = conf[conf["same_lesion"]]
    d3 = conf[(~conf["same_lesion"]) & conf["same_patient"]]
    d4 = conf[~conf["same_patient"]]
    if not d4.empty:
        raise ValueError("Cross-patient image matches require review before splitting")

    info = md.set_index("img_id")
    d3_rows = []
    d3_exclude = set()
    for _, r in d3.iterrows():
        a, b = r["img_a"], r["img_b"]
        da, db = info.loc[a, "diagnostic"], info.loc[b, "diagnostic"]
        conflict = da != db
        if conflict:
            d3_exclude.update([a, b])
        d3_rows.append({
            "rule": "D3 near-duplicate across two lesions of one patient",
            "group_size": 2,
            "images": f"{a};{b}",
            "patients": info.loc[a, "patient_id"],
            "lesion_keys": f"{info.loc[a, 'lesion_key']};{info.loc[b, 'lesion_key']}",
            "diagnoses": f"{da};{db}",
            "r_min": r["r_min"],
            "mad": r["mad"],
            "label_conflict": conflict,
            "action": ("exclude both from main analysis (near-identical pixels, "
                       "different diagnoses)" if conflict
                       else "kept, flagged as two lesions of one patient"),
        })

    # --- assemble the audit table -------------------------------------------
    rows = d1_rows + d3_rows
    adjud = pd.DataFrame(rows)
    if len(d2):
        adj_d2 = pd.DataFrame([{
            "rule": "D2 near-duplicate within one lesion",
            "group_size": 2,
            "images": f"{r['img_a']};{r['img_b']}",
            "patients": info.loc[r["img_a"], "patient_id"],
            "lesion_keys": info.loc[r["img_a"], "lesion_key"],
            "diagnoses": info.loc[r["img_a"], "diagnostic"],
            "r_min": r["r_min"],
            "mad": r["mad"],
            "label_conflict": False,
            "action": "kept: multiple shots of one lesion by design",
        } for _, r in d2.iterrows()])
        adjud = pd.concat([adjud, adj_d2], ignore_index=True)
    adjud.to_csv(CACHE / "duplicate_adjudication.csv", index=False,
                 encoding="utf-8-sig")

    print(f"D1 exact duplicate groups      : {len(exact_groups)}")
    print(f"   of which label conflicts    : {sum(r['label_conflict'] for r in d1_rows)}")
    print(f"   redundant files dropped     : {len(d1_drop)}")
    print(f"D2 same-lesion near duplicates : {len(d2)} (kept)")
    print(f"D3 cross-lesion near dups      : {len(d3)}, label conflicts "
          f"{sum(r['label_conflict'] for r in d3_rows)}")
    print(f"D4 cross-patient near dups     : {len(d4)}")

    # --- build the analysis set ---------------------------------------------
    # Start from a fully populated string column. An empty string is used rather
    # than NaN because NaN in a written CSV comes back as missing and makes the
    # exclusion audit unreadable.
    md["exclude_reason"] = "kept"

    def mark(mask: pd.Series, reason: str) -> None:
        """Apply an exclusion reason where the row is still marked 'kept'."""
        sel = mask & (md["exclude_reason"] == "kept")
        md.loc[sel, "exclude_reason"] = reason

    # Order matters: the first rule that fires names the reason.
    mark(~md["decode_ok"].fillna(False), "I1_decode_failed")
    mark(md["blank_suspect"].fillna(False), "I4_blank")
    mark(md["img_id"].isin(d1_conflict_drop), "D1_label_conflict")
    mark(md["img_id"].isin(d3_exclude), "D3_label_conflict")
    mark(md["img_id"].isin(d1_drop), "D1_redundant_copy")

    kept = md[md["exclude_reason"] == "kept"]
    md.to_csv(CACHE / "analysis_set_with_exclusions.csv", index=False, encoding="utf-8-sig")

    summary = {
        "rules": {
            "D1": "byte-identical files: keep one; if diagnoses disagree, drop the whole group",
            "D2": "near-duplicate within one lesion: kept (multi-view by design)",
            "D3": "near-duplicate across two lesions of one patient: kept unless diagnoses disagree",
            "D4": "near-duplicate across patients: halt for review (none found)",
        },
        "counts": {
            "exact_duplicate_groups": len(exact_groups),
            "exact_groups_label_conflict": sum(r["label_conflict"] for r in d1_rows),
            "images_excluded_label_conflict": len(d1_conflict_drop),
            "images_excluded_redundant_copy": len(d1_drop),
            # d3_exclude overlaps d1_conflict_drop: the same duplicated pairs were
            # already removed by the exact-match rule. Only the net new rows are
            # attributable to D3.
            "images_flagged_by_d3": len(d3_exclude),
            "images_excluded_only_by_d3": len(d3_exclude - d1_conflict_drop),
            "images_excluded_total": len(d1_conflict_drop | d1_drop | d3_exclude),
            "near_dup_same_lesion_kept": int(len(d2)),
            "near_dup_cross_lesion": int(len(d3)),
            "near_dup_cross_patient": int(len(d4)),
            "reconciliation": (
                f"{len(d1_conflict_drop)} label-conflict rows + {len(d1_drop)} "
                f"redundant copies + {len(d3_exclude - d1_conflict_drop)} rows "
                f"unique to the D3 screen = "
                f"{len(d1_conflict_drop | d1_drop | d3_exclude)} rows removed from "
                f"{len(md)}, leaving {len(kept)}. The D1 and D3 sets overlap on "
                f"{len(d3_exclude & d1_conflict_drop)} rows, which are counted once."
            ),
        },
    }
    (OUT_DIR / "padufes_dedup.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT_DIR / 'padufes_dedup.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
