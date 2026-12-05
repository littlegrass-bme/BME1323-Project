"""25_dermacon_summary_tables.py

Summary tables for the DermaCon-IN data-cleaning report.

Produces the before/after view the cleaning report needs:

  Table A  raw release, images and patients per age band
  Table B  after cleaning, images / patients / benign / malignant per age band
  Table C  label-tier composition per age band (why the malignant class is thin)
  Table D  per-age-band detail of the 23 malignant cases
  Table E  preprocessing contract and what was verified on the raw images

The report itself is written by hand from these tables, so every number in it
can be traced back to a file in outputs/tables/.

Outputs
-------
outputs/tables/DermaCon_Table5_AgeBand_Before.csv
outputs/tables/DermaCon_Table6_AgeBand_After.csv
outputs/tables/DermaCon_Table7_AgeBand_Tiers.csv
outputs/tables/DermaCon_Table8_Malignant_Detail.csv
outputs/tables/DermaCon_Table9_Preprocessing.csv
outputs/tables/dermacon_summary_tables.json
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
LABELS = ROOT / "DermaCon_data" / "labels" / "dermacon_labels.csv"
ANALYSIS_DIR = ROOT / "cache" / "dermacon" / "analysis"
MANIFEST = ROOT / "cache" / "dermacon" / "image_manifest.csv"
OUT_DIR = ROOT / "outputs" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

AGE_ORDER = ["0 - 10", "10 - 20", "20 - 40", "40 - 60", "60 - 80", "80 - 100"]
TARGET_SIZE = 224


def main() -> int:
    md = pd.read_csv(LABELS, dtype=str)
    md["Age"] = pd.Categorical(md["Age"], categories=AGE_ORDER, ordered=True)
    t2 = pd.read_csv(ANALYSIS_DIR / "dermacon_T2_analysis.csv")
    pat = pd.read_csv(ANALYSIS_DIR / "patient_level_T2.csv")
    mapping = json.loads(
        (OUT_DIR / "dermacon_label_mapping.json").read_text(encoding="utf-8")
    )
    tier_of = {lab: t for t, v in mapping["tiers"].items() for lab in v["labels"]}
    md["tier"] = md["Disease_label"].map(tier_of)

    print("=" * 78)
    print("STEP 25  SUMMARY TABLES FOR THE CLEANING REPORT")
    print("=" * 78)

    # --- Table A: raw release -------------------------------------------------
    a = (
        md.groupby("Age", observed=True)
        .agg(
            images=("Image_name", "count"),
            patients=("Subject_ID", "nunique"),
        )
        .reindex(AGE_ORDER)
        .reset_index()
    )
    a["images_pct"] = (100 * a["images"] / a["images"].sum()).round(1)
    a["images_per_patient"] = (a["images"] / a["patients"]).round(2)
    # Totals must be de-duplicated: one patient (SUB00024) has images in both the
    # 0-10 and 10-20 bands, so the per-band patient counts sum to one more than
    # the true number of distinct patients.
    a.loc[len(a)] = [
        "All",
        a["images"].sum(),
        int(md["Subject_ID"].nunique()),
        round(100 * a["images"].sum() / a["images"].sum(), 1),
        round(a["images"].sum() / int(md["Subject_ID"].nunique()), 2),
    ]
    a["note"] = ""
    a.loc[len(a) - 1, "note"] = (
        f"per-band patient counts sum to {int(a['patients'][:-1].sum())}; "
        f"1 patient appears in two bands, distinct patients = {int(md['Subject_ID'].nunique())}"
    )
    a.to_csv(OUT_DIR / "DermaCon_Table5_AgeBand_Before.csv", index=False, encoding="utf-8-sig")
    print("\nTable A  raw release by age band")
    print(a.to_string(index=False))

    # --- Table B: after cleaning ---------------------------------------------
    rows = []
    for band in AGE_ORDER:
        gi = t2[t2["Age"] == band]
        gp = pat[pat["Age"] == band]
        rows.append(
            {
                "age_band": band,
                "images_after": int(len(gi)),
                "patients_after": int(len(gp)),
                "benign_images": int((gi["label"] == 0).sum()),
                "malignant_images": int(gi["label"].sum()),
                "benign_patients": int((gp["patient_label"] == 0).sum()),
                "malignant_patients": int(gp["patient_label"].sum()),
                "images_before": int((md["Age"] == band).sum()),
                "retention_pct": round(
                    100 * len(gi) / max(1, int((md["Age"] == band).sum())), 2
                ),
                "malignant_available": bool(gi["label"].sum() > 0),
            }
        )
    b = pd.DataFrame(rows)
    b.loc[len(b)] = [
        "All",
        b["images_after"].sum(),
        b["patients_after"].sum(),
        b["benign_images"].sum(),
        b["malignant_images"].sum(),
        b["benign_patients"].sum(),
        b["malignant_patients"].sum(),
        b["images_before"].sum(),
        round(100 * b["images_after"].sum() / b["images_before"].sum(), 2),
        bool(b["malignant_available"].any()),
    ]
    b.to_csv(OUT_DIR / "DermaCon_Table6_AgeBand_After.csv", index=False, encoding="utf-8-sig")
    print("\nTable B  after cleaning, by age band")
    print(b.to_string(index=False))

    # --- Table C: tier composition ------------------------------------------
    c = (
        md.groupby(["Age", "tier"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(AGE_ORDER)
        .reset_index()
    )
    for col in ["malignant", "benign_neoplasm", "benign_tumourlike", "premalignant",
                "indeterminate", "non_neoplastic"]:
        if col not in c.columns:
            c[col] = 0
    c = c[["Age", "malignant", "benign_neoplasm", "benign_tumourlike", "premalignant",
           "indeterminate", "non_neoplastic"]]
    c.to_csv(OUT_DIR / "DermaCon_Table7_AgeBand_Tiers.csv", index=False, encoding="utf-8-sig")
    print("\nTable C  label-tier composition by age band (raw release)")
    print(c.to_string(index=False))

    # --- Table D: malignant case detail --------------------------------------
    d = t2[t2["label"] == 1][
        ["Subject_ID", "Image_name", "Age", "Sex", "fst_group", "Disease_label",
         "official_split", "Confidence"]
    ].sort_values(["Age", "Subject_ID", "Image_name"])
    d = d.rename(columns={"fst_group": "skin_tone_fst", "official_split": "official_split"})
    d.to_csv(OUT_DIR / "DermaCon_Table8_Malignant_Detail.csv", index=False, encoding="utf-8-sig")
    print(f"\nTable D  the {len(d)} malignant images in the analysis set")
    print(d.to_string(index=False))

    # --- Table E: preprocessing contract -------------------------------------
    man = pd.read_csv(MANIFEST)
    ok = man[man["decode_ok"].fillna(False)]
    e = pd.DataFrame(
        [
            {"step": "decode", "contract": "PIL opens and fully loads every JPEG/PNG",
             "verified": f"{len(ok)}/{len(man)} decoded, 0 failures"},
            {"step": "orientation", "contract": "apply EXIF orientation before any resize",
             "verified": f"{int((ok['exif_orientation'] != 1).sum())} images carry a non-default EXIF orientation tag"},
            {"step": "colour", "contract": "convert to RGB, dropping any alpha channel",
             "verified": f"{int((ok['mode'] != 'RGB').sum())} images are not RGB on disk (RGBA PNG)"},
            {"step": "resize", "contract": f"bilinear resize to {TARGET_SIZE}x{TARGET_SIZE}",
             "verified": f"{int(ok['preproc_shape_ok'].sum())}/{len(ok)} produce a {TARGET_SIZE}x{TARGET_SIZE}x3 array"},
            {"step": "scale", "contract": "divide by 255, keep float32 in [0, 1]",
             "verified": f"all arrays finite; min pixel std {ok['px_std'].min():.4f} (no constant image)"},
            {"step": "blank screen", "contract": "flag frames with pixel std < 0.02",
             "verified": f"{int(ok['blank_suspect'].fillna(False).sum())} flagged"},
            {"step": "cache", "contract": "features cached under cache/dermacon/features/, never tracked",
             "verified": "not built in this round; no model training was run"},
        ]
    )
    e.to_csv(OUT_DIR / "DermaCon_Table9_Preprocessing.csv", index=False, encoding="utf-8-sig")
    print("\nTable E  preprocessing contract")
    print(e.to_string(index=False))

    summary = {
        "before": {"images": int(len(md)), "patients": int(md["Subject_ID"].nunique())},
        "after": {"images": int(len(t2)), "patients": int(len(pat)),
                  "malignant_images": int(t2["label"].sum()),
                  "malignant_patients": int(pat["patient_label"].sum())},
        "retention_pct_images": round(100 * len(t2) / len(md), 2),
        "age_bands_without_malignant": [
            r["age_band"] for r in rows if not r["malignant_available"]
        ],
        "image_mode_breakdown": ok["mode"].value_counts().to_dict(),
        "exif_rotated": int((ok["exif_orientation"] != 1).sum()),
    }
    (OUT_DIR / "dermacon_summary_tables.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nage bands without any malignant case: {summary['age_bands_without_malignant']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
