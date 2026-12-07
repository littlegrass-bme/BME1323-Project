"""30_padufes_audit.py

Metadata audit for PAD-UFES-20, the third candidate supplementary dataset.

Why this dataset
----------------
DermaCon-IN was rejected for the malignant-vs-benign age-fairness extension: 23
malignant images from 17 patients, and zero malignant cases below 20 years, so a
three-group comparison of sensitivity is not estimable. PAD-UFES-20 ships a
continuous age field plus patient and lesion identifiers, and a malignant class
that is entirely biopsy-proven.

Scope of this round
-------------------
Metadata only. The image archive is deliberately not downloaded until the
inclusion criteria are signed off, as instructed. Every image-level claim below
is therefore a metadata claim, not a verified file-level claim; that limitation
is carried into the report.

Checks
------
A. Provenance: DOI, version, licence, ethics approvals, metadata SHA-256.
B. Identifier hierarchy: patient / lesion / image, and whether lesion_id is
   globally unique.
C. Field completeness: which demographics are stored only on the first image of
   a patient, and which are genuinely missing.
D. Age: distribution, within-patient consistency, paediatric representation.
E. Labels: diagnostic counts, the malignant/benign/premalignant mapping, and
   biopsy status per diagnostic.
F. Reference standard: biopsy-proven share within each class, and the
   consequence for sensitivity vs specificity.
G. Skin tone: Fitzpatrick availability and distribution.
H. Duplicate risk: repeated images per lesion, and lesions shared across
   patients.

Outputs
-------
outputs/pad/tables/PAD_Table1_Provenance.csv
outputs/pad/tables/PAD_Table2_Diagnostic_Biopsy.csv
outputs/pad/tables/PAD_Table3_Age_Distribution.csv
outputs/pad/tables/padufes_audit.json
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "cache" / "padufes" / "metadata.csv"
OUT_DIR = ROOT / "outputs" / "pad" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Pinned from the Mendeley Data API record for doi:10.17632/zr7vgbcyr2.1.
EXPECTED_SHA256 = "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"

MALIGNANT = {"BCC", "SCC", "MEL"}
BENIGN = {"NEV", "SEK"}
PREMALIGNANT = {"ACK"}


def main() -> int:
    raw = META.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    df = pd.read_csv(META)
    audit: dict = {}

    print("=" * 78)
    print("STEP 30  PAD-UFES-20 METADATA AUDIT")
    print("=" * 78)

    # --- A. provenance -------------------------------------------------------
    prov = pd.DataFrame([
        {"item": "dataset", "value": "PAD-UFES-20"},
        {"item": "doi", "value": "10.17632/zr7vgbcyr2.1"},
        {"item": "version", "value": "1 (published 2020-07-07)"},
        {"item": "licence", "value": "CC BY 4.0"},
        {"item": "source", "value": "https://data.mendeley.com/datasets/zr7vgbcyr2/1"},
        {"item": "data paper", "value": "doi:10.1016/j.dib.2020.106221"},
        {"item": "ethics", "value": "UFES committee 500002/478; Plataforma Brasil 4.007.097"},
        {"item": "metadata sha256", "value": sha},
        {"item": "sha256 matches record", "value": str(sha == EXPECTED_SHA256)},
        {"item": "metadata rows x cols", "value": f"{df.shape[0]} x {df.shape[1]}"},
    ])
    prov.to_csv(OUT_DIR / "PAD_Table1_Provenance.csv", index=False, encoding="utf-8-sig")
    audit["provenance"] = prov.to_dict(orient="records")
    print(f"metadata sha256 match : {sha == EXPECTED_SHA256}")
    print(f"rows x columns        : {df.shape[0]} x {df.shape[1]}")

    # --- B. identifier hierarchy --------------------------------------------
    pairs = df.groupby(["patient_id", "lesion_id"]).size()
    ids = {
        "patients": int(df["patient_id"].nunique()),
        "lesions_global_id": int(df["lesion_id"].nunique()),
        "patient_lesion_pairs": int(len(pairs)),
        "images": int(df["img_id"].nunique()),
        "img_id_duplicates": int(df["img_id"].duplicated().sum()),
        "lesion_id_spans_patients": int(
            (df.groupby("lesion_id")["patient_id"].nunique() > 1).sum()
        ),
    }
    audit["identifiers"] = ids
    audit["lesion_id_note"] = (
        "lesion_id is NOT globally unique: 1641 distinct values cover 1891 "
        "patient-lesion pairs. The composite key (patient_id, lesion_id) must be "
        "used for any lesion-level grouping, otherwise lesions belonging to "
        "different patients are merged."
    )
    print(f"patients / lesions / images: {ids['patients']} / "
          f"{ids['patient_lesion_pairs']} / {ids['images']}")
    print(f"lesion_id values spanning >1 patient: {ids['lesion_id_spans_patients']}")

    # --- C. completeness -----------------------------------------------------
    nulls = {k: int(v) for k, v in df.isna().sum().items() if v}
    audit["nulls"] = nulls
    # Which rows carry demographics? The release stores them once per patient.
    demo = ["gender", "fitspatrick", "smoke", "drink", "pesticide",
            "skin_cancer_history", "cancer_history", "has_piped_water",
            "has_sewage_system", "background_father", "background_mother",
            "diameter_1", "diameter_2"]
    df["_n_demo"] = df[demo].notna().sum(axis=1)
    audit["demographic_fill_pattern"] = {
        str(k): int(v) for k, v in df["_n_demo"].value_counts().sort_index().items()
    }
    audit["demographic_fill_note"] = (
        "804 rows carry none of the optional demographics and 1494 carry all of "
        "them. Gender and Fitzpatrick are therefore stored once per patient, not "
        "once per image: 794/1373 patients have them at all. Age is present on "
        "every row, which is what makes this dataset usable for the extension."
    )
    audit["patients_with_gender"] = int(
        df.groupby("patient_id")["gender"].apply(lambda s: s.notna().any()).sum()
    )
    audit["patients_with_fitzpatrick"] = int(
        df.groupby("patient_id")["fitspatrick"].apply(lambda s: s.notna().any()).sum()
    )
    print(f"missing per column    : {len(nulls)} columns have gaps; "
          f"age gaps = {df['age'].isna().sum()}")
    print(f"patients with gender / FST: {audit['patients_with_gender']} / "
          f"{audit['patients_with_fitzpatrick']} of {ids['patients']}")

    # --- D. age --------------------------------------------------------------
    df["cls"] = np.where(df["diagnostic"].isin(MALIGNANT), "malignant",
                         np.where(df["diagnostic"].isin(BENIGN), "benign", "premalignant"))
    age_stats = {
        "age_missing_rows": int(df["age"].isna().sum()),
        "min": int(df["age"].min()), "max": int(df["age"].max()),
        "mean": round(float(df["age"].mean()), 1),
        "median": float(df["age"].median()),
        "patients_under_18": int(df.loc[df["age"] < 18, "patient_id"].nunique()),
        "patients_with_conflicting_age": 0,
    }
    per_patient_age = df.groupby("patient_id")["age"].agg(["min", "max", "nunique"])
    conflict = per_patient_age[per_patient_age["nunique"] > 1]
    age_stats["patients_with_conflicting_age"] = int(len(conflict))
    age_stats["max_conflict_years"] = int(
        (conflict["max"] - conflict["min"]).max()) if len(conflict) else 0
    audit["age"] = age_stats

    pat_age = df.groupby("patient_id")["age"].max()
    bands = pd.DataFrame({
        "age_band": [f"{a}-{a + 9}" for a in range(0, 100, 10)],
        "patients": [
            int(((pat_age >= a) & (pat_age < a + 10)).sum()) for a in range(0, 100, 10)
        ],
        "images": [
            int(((df["age"] >= a) & (df["age"] < a + 10)).sum()) for a in range(0, 100, 10)
        ],
    })
    bands.to_csv(OUT_DIR / "PAD_Table3_Age_Distribution.csv", index=False, encoding="utf-8-sig")
    print(f"age range             : {age_stats['min']}-{age_stats['max']}, "
          f"median {age_stats['median']:.0f}")
    print(f"patients with conflicting age: {age_stats['patients_with_conflicting_age']} "
          f"(max {age_stats['max_conflict_years']} years apart)")

    # --- E/F. labels and reference standard ---------------------------------
    per_diag = df.groupby("diagnostic").agg(
        images=("img_id", "count"),
        lesions=("lesion_id", "nunique"),
        patients=("patient_id", "nunique"),
        biopsied=("biopsed", "sum"),
    )
    per_diag["biopsied"] = per_diag["biopsied"].astype(int)
    per_diag["biopsy_pct"] = (100 * per_diag["biopsied"] / per_diag["images"]).round(1)
    per_diag["class"] = [
        "malignant" if i in MALIGNANT else ("benign" if i in BENIGN else "premalignant")
        for i in per_diag.index
    ]
    per_diag = per_diag.reset_index()
    per_diag.to_csv(OUT_DIR / "PAD_Table2_Diagnostic_Biopsy.csv", index=False,
                    encoding="utf-8-sig")
    print("\nper diagnostic:")
    print(per_diag.to_string(index=False)) 

    cls_tbl = df.groupby("cls").agg(
        images=("img_id", "count"), patients=("patient_id", "nunique"),
        biopsied=("biopsed", "sum"))
    cls_tbl["biopsied"] = cls_tbl["biopsied"].astype(int)
    cls_tbl["biopsy_pct"] = (100 * cls_tbl["biopsied"] / cls_tbl["images"]).round(1)
    audit["by_class"] = cls_tbl.reset_index().to_dict(orient="records")
    audit["reference_standard_note"] = (
        "Every malignant image (BCC 845, SCC 192, MEL 52 = 1089) is biopsy-proven. "
        "Only 75 of 479 benign images (NEV 60/244, SEK 15/235) are biopsy-proven; "
        "the rest rest on dermatologist consensus. Sensitivity therefore has a "
        "histological reference while specificity has a partly clinical one, so a "
        "low specificity must be read as possible reference-standard noise rather "
        "than pure model error."
    )
    print("\nby binary class:")
    print(cls_tbl.to_string())

    # --- G. skin tone --------------------------------------------------------
    fst_rows = df["fitspatrick"].dropna()
    audit["skin_tone"] = {
        "field": "fitspatrick (Fitzpatrick scale 1-6)",
        "rows_available": int(len(fst_rows)),
        "patients_available": audit["patients_with_fitzpatrick"],
        "distribution": {str(int(k)): int(v) for k, v in fst_rows.value_counts().sort_index().items()},
        "note": "Heavily skewed to FST 1-2 (1029 of 1494 rows). Usable as a "
                "secondary analysis on the subset that has it, not as a primary "
                "grouping: 579 of 1373 patients have no value at all.",
    }
    print(f"\nFitzpatrick rows      : {len(fst_rows)} "
          f"({100 * len(fst_rows) / len(df):.1f}% of rows)")
    print(f"FST distribution      : {audit['skin_tone']['distribution']}")

    # --- H. duplicate risk ---------------------------------------------------
    per_lesion = df.groupby(["patient_id", "lesion_id"]).size()
    audit["duplicate_risk"] = {
        "images_per_patient": {str(k): int(v) for k, v in
                               df.groupby("patient_id").size().value_counts().sort_index().items()},
        "images_per_lesion": {str(k): int(v) for k, v in
                              per_lesion.value_counts().sort_index().items()},
        "lesions_with_multiple_images": int((per_lesion > 1).sum()),
        "patients_with_multiple_lesions": int(
            (df.groupby("patient_id")["lesion_id"].nunique() > 1).sum()),
        "note": "Multiple images of the same lesion are the main leakage risk and "
                "are expected by design (up to 8 images per lesion). Grouping must "
                "be done at patient level; a lesion-level split alone would still "
                "leak across a patient's other lesions. Exact-duplicate detection "
                "on file content is pending the image download.",
    }
    print(f"\nlesions with >1 image: {audit['duplicate_risk']['lesions_with_multiple_images']}")
    print(f"patients with >1 lesion: {audit['duplicate_risk']['patients_with_multiple_lesions']}")

    with (OUT_DIR / "padufes_audit.json").open("w", encoding="utf-8") as fh:
        json.dump(audit, fh, ensure_ascii=False, indent=2)
    print(f"\nwrote {OUT_DIR / 'padufes_audit.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
