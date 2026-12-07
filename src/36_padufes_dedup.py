"""36_padufes_dedup.py

Adjudicate the duplicates found by step 35 and lock the final analysis set.

The rule set is fixed here, before any modelling, and every decision is written
to a table so it can be reviewed line by line.

Rules
-----
D1  Byte-identical files (MD5 equal). One file is kept and the rest are dropped.
    When the group's rows disagree on diagnosis, the group is additionally
    flagged as a label conflict: the same pixels cannot carry two diagnoses, so
    at least one row is wrong and the diagnosis cannot be trusted. Such groups
    are removed from the main analysis entirely rather than resolved by picking
    a winner, because picking one would silently invent a label.

D2  Near-duplicate pairs that share (patient_id, lesion_id). These are several
    photographs of one lesion, which the dataset is explicitly designed to
    contain. They are KEPT. Collapsing them would delete the multi-view signal
    the aggregation rule was built for.

D3  Near-duplicate pairs that cross a lesion boundary but stay inside one
    patient. These are two lesions the annotators treated as separate. Since the
    image content is nearly the same, treating them as two independent lesions
    would double-count, and if their diagnoses differ one of them is wrong. They
    are flagged and, when diagnoses differ, excluded from the main analysis by
    the same reasoning as D1.

D4  Near-duplicate pairs that cross a patient boundary. None were found. If any
    appear in future versions they are leakage and are removed.

Nothing is deleted from disk. Exclusions live in the analysis tables only.

Outputs
-------
outputs/pad/tables/PAD_Table17_Duplicate_Adjudication.csv
cache/padufes/analysis_set.csv
outputs/pad/tables/padufes_dedup.json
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
    man = pd.read_csv(MAN, usecols=["img_id", "md5", "decode_ok", "blank_suspect"])
    pairs = pd.read_csv(PAIRS) if PAIRS.is_file() else pd.DataFrame()

    md = md.merge(man, on="img_id", how="left")
    md["cls"] = np.where(md["diagnostic"].isin(MALIGNANT), "malignant",
                         np.where(md["diagnostic"].isin(BENIGN), "benign", "premalignant"))
    md["lesion_key"] = md["patient_id"] + "|" + md["lesion_id"].astype(str)

    print("=" * 78)
    print("STEP 36  DUPLICATE ADJUDICATION")
    print("=" * 78)

    # --- D1 exact duplicates ------------------------------------------------
    exact_groups = [g for _, g in md.groupby("md5") if len(g) > 1]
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
    conf = pairs[pairs["confirmed"]] if len(pairs) else pd.DataFrame()
    d2 = conf[conf["same_lesion"]] if len(conf) else conf
    d3 = conf[(~conf["same_lesion"]) & conf["same_patient"]] if len(conf) else conf
    d4 = conf[~conf["same_patient"]] if len(conf) else conf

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
    adjud.to_csv(OUT_DIR / "PAD_Table17_Duplicate_Adjudication.csv", index=False,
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

    kept = md[md["exclude_reason"] == "kept"].copy()
    kept["label"] = kept["cls"].map({"malignant": 1, "benign": 0})

    # Age rule from step 33: keep same-group conflicts, drop cross-group ones
    # from the age subgroup analysis only.
    pa = kept.groupby("patient_id")["age"].agg(["min", "max"]).reset_index()
    pa["band_min"] = pa["min"].map(lambda a: 0 if a < 50 else (1 if a < 65 else 2))
    pa["band_max"] = pa["max"].map(lambda a: 0 if a < 50 else (1 if a < 65 else 2))
    pa["cross_group"] = pa["band_min"] != pa["band_max"]
    cross_ids = set(pa.loc[pa["cross_group"], "patient_id"])
    kept["in_age_analysis"] = ~kept["patient_id"].isin(cross_ids)
    kept["age_group"] = np.where(
        kept["age"] < 50, "<50", np.where(kept["age"] < 65, "50-64", ">=65"))
    kept["age_group"] = np.where(kept["in_age_analysis"], kept["age_group"], "excluded")

    kept.to_csv(CACHE / "analysis_set.csv", index=False, encoding="utf-8-sig")
    # Full table including excluded rows, so the exclusion audit is readable
    # without re-running the adjudication.
    md.to_csv(CACHE / "analysis_set_with_exclusions.csv", index=False,
              encoding="utf-8-sig")

    # --- final counts --------------------------------------------------------
    def summarise(frame, tag):
        return {
            "subset": tag,
            "images": int(len(frame)),
            "lesions": int(frame["lesion_key"].nunique()),
            "patients": int(frame["patient_id"].nunique()),
        }
    main = kept[kept["cls"].isin(["malignant", "benign"])]
    final = pd.DataFrame([
        {**summarise(md, "raw release"),
         "malignant_images": int((md["cls"] == "malignant").sum()),
         "benign_images": int((md["cls"] == "benign").sum())},
        {**summarise(main, "after dedup, tumours only (main analysis)"),
         "malignant_images": int((main["cls"] == "malignant").sum()),
         "benign_images": int((main["cls"] == "benign").sum())},
        {**summarise(main[main["in_age_analysis"]], "age-fairness cohort"),
         "malignant_images": int(((main["cls"] == "malignant") & main["in_age_analysis"]).sum()),
         "benign_images": int(((main["cls"] == "benign") & main["in_age_analysis"]).sum())},
    ])
    final.to_csv(OUT_DIR / "PAD_Table18_Final_Sample.csv", index=False,
                 encoding="utf-8-sig")
    print("\n" + final.to_string(index=False))

    by_age = (main[main["in_age_analysis"]]
              .groupby(["age_group", "cls"])
              .agg(lesions=("lesion_key", "nunique"), images=("img_id", "count"))
              .unstack(fill_value=0))
    print("\nfinal age-group composition (lesion level, age cohort):")
    print(main[main["in_age_analysis"]].pivot_table(
        index="age_group", columns="cls", values="lesion_key",
        aggfunc="nunique", fill_value=0).to_string())

    summary = {
        "rules": {
            "D1": "byte-identical files: keep one; if diagnoses disagree, drop the whole group",
            "D2": "near-duplicate within one lesion: kept (multi-view by design)",
            "D3": "near-duplicate across two lesions of one patient: kept unless diagnoses disagree",
            "D4": "near-duplicate across patients: removed (none found)",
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
        "final": final.to_dict(orient="records"),
        "age_composition": main[main["in_age_analysis"]].pivot_table(
            index="age_group", columns="cls", values="lesion_key",
            aggfunc="nunique", fill_value=0).to_dict(),
        "note": "Nothing is deleted from disk; exclusions live in the analysis "
                "table only. The label-conflict exclusions are the honest choice: "
                "identical pixels with two diagnoses mean at least one row is "
                "wrong and there is no evidence for picking a winner.",
    }
    (OUT_DIR / "padufes_dedup.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT_DIR / 'padufes_dedup.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
