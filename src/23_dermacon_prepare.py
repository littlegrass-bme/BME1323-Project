"""23_dermacon_prepare.py

Apply the reproducible inclusion/exclusion pipeline to DermaCon-IN and produce
the analysis-ready tables for the age-fairness extension.

The pipeline is staged so that every exclusion is counted and attributable.
Counts are reported in images and in distinct patients at each stage; a patient
is only removed from a stage when that stage removes all of their images.

Stages
------
S0  raw release                                         5450 images / 3002 patients
S1  drop images the annotator judged non-diagnostic      (Quality = insufficient)
S2  drop images with no discernible pathology            (Quality = looks normal)
S3  restrict to the neoplastic label tiers (T2 eligibility)
S4  drop premalignant labels (sensitivity-analysis set)
S5  drop indeterminate labels (pseudolymphoma)
S6  drop exact byte-identical duplicates (keep first by filename)
S7  require a usable age band (no missing, no within-patient conflict)

Nothing is deleted from disk. The cleaned tables are derived CSVs written to
cache/dermacon/analysis/, which is outside version control along with the rest
of the raw data.

Outputs
-------
cache/dermacon/analysis/dermacon_T2_analysis.csv      per-image analysis table
cache/dermacon/analysis/dermacon_T1_analysis.csv      strict-neoplasm variant
cache/dermacon/analysis/patient_level_T2.csv          one row per patient
outputs/tables/DermaCon_Table1_Inclusion_Flow.csv     stage-by-stage counts
outputs/tables/dermacon_inclusion_flow.json           same, machine-readable
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "DermaCon_data" / "labels" / "dermacon_labels.csv"
TRAIN = ROOT / "DermaCon_data" / "labels" / "train.csv"
TEST = ROOT / "DermaCon_data" / "labels" / "test.csv"
MANIFEST = ROOT / "cache" / "dermacon" / "image_manifest.csv"
ANALYSIS_DIR = ROOT / "cache" / "dermacon" / "analysis"
OUT_DIR = ROOT / "outputs" / "tables"
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

Q_BAD = "No, the quality is insufficient for me or another colleague to make a diagnosis"
Q_NORMAL_PREFIX = "The quality is sufficient, and NO DISCERNIBLE PATHOLOGY"

# Age band ordering, low to high.
AGE_ORDER = ["0 - 10", "10 - 20", "20 - 40", "40 - 60", "60 - 80", "80 - 100"]


def _stage(df: pd.DataFrame, name: str, keep: pd.Series, reason: str) -> tuple[pd.DataFrame, dict]:
    """Drop rows failing `keep` and record the delta in images and patients."""
    before = df
    after = df[keep]
    removed = before[~keep]
    rec = {
        "stage": name,
        "rule": reason,
        "images_before": int(len(before)),
        "patients_before": int(before["Subject_ID"].nunique()),
        "images_removed": int(len(removed)),
        "patients_removed": int(removed["Subject_ID"].nunique()),
        "images_after": int(len(after)),
        "patients_after": int(after["Subject_ID"].nunique()),
        "removed_labels": (
            removed["Disease_label"].value_counts().to_dict() if len(removed) else {}
        ),
    }
    return after, rec


def main() -> int:
    md = pd.read_csv(LABELS, dtype=str)
    md["Confidence"] = md["Confidence"].astype(int)
    mapping = json.loads(
        (OUT_DIR / "dermacon_label_mapping.json").read_text(encoding="utf-8")
    )
    tier_of = {lab: t for t, v in mapping["tiers"].items() for lab in v["labels"]}
    md["tier"] = md["Disease_label"].map(tier_of)
    assert md["tier"].notna().all(), "unmapped Disease_label present"

    # Official split membership travels with the rows.
    tr = pd.read_csv(TRAIN, dtype=str, usecols=["Image_name"])
    te = pd.read_csv(TEST, dtype=str, usecols=["Image_name"])
    split_of = {**{n: "train" for n in tr["Image_name"]}, **{n: "test" for n in te["Image_name"]}}
    md["official_split"] = md["Image_name"].map(split_of)

    print("=" * 78)
    print("STEP 23  DERMACON-IN INCLUSION / EXCLUSION")
    print("=" * 78)

    flow: list[dict] = []
    df = md
    flow.append(
        {
            "stage": "S0",
            "rule": "raw release, all rows",
            "images_before": int(len(df)),
            "patients_before": int(df["Subject_ID"].nunique()),
            "images_removed": 0,
            "patients_removed": 0,
            "images_after": int(len(df)),
            "patients_after": int(df["Subject_ID"].nunique()),
            "removed_labels": {},
        }
    )

    df, rec = _stage(
        df, "S1", df["Quality"].str.strip() != Q_BAD,
        "exclude images the annotator judged non-diagnostic (Quality = insufficient)",
    )
    flow.append(rec)

    df, rec = _stage(
        df, "S2", ~df["Quality"].str.strip().str.startswith(Q_NORMAL_PREFIX),
        "exclude images with no discernible pathology (Quality = looks normal)",
    )
    flow.append(rec)

    df, rec = _stage(
        df, "S3", df["tier"].isin(["malignant", "benign_neoplasm", "benign_tumourlike",
                                   "premalignant", "indeterminate"]),
        "restrict to neoplastic label tiers; non-neoplastic dermatoses leave the task",
    )
    flow.append(rec)

    df, rec = _stage(
        df, "S4", df["tier"] != "premalignant",
        "exclude premalignant labels from the main analysis (kept for sensitivity analysis)",
    )
    flow.append(rec)

    df, rec = _stage(
        df, "S5", df["tier"] != "indeterminate",
        "exclude indeterminate diagnoses that cannot be called benign or malignant",
    )
    flow.append(rec)

    # S6: exact duplicate. Keep the lexicographically first Image_name.
    man = pd.read_csv(MANIFEST, usecols=["Image_name", "md5"])
    md5_of = dict(zip(man["Image_name"], man["md5"]))
    df = df.copy()
    df["md5"] = df["Image_name"].map(md5_of)
    dup_keep = (
        df.sort_values("Image_name")
        .drop_duplicates("md5", keep="first")["Image_name"]
    )
    df, rec = _stage(
        df, "S6", df["Image_name"].isin(set(dup_keep)),
        "exclude byte-identical duplicate images, keeping the first filename",
    )
    flow.append(rec)

    # S7: usable age. Missing age is impossible here (Age has no nulls), but a
    # patient whose band changes between visits cannot be assigned reliably.
    per_subject_age = md.groupby("Subject_ID")["Age"].nunique()
    conflicted = set(per_subject_age[per_subject_age > 1].index)
    df, rec = _stage(
        df, "S7", ~df["Subject_ID"].isin(conflicted),
        "exclude patients whose recorded age band differs between images",
    )
    flow.append(rec)

    flow_df = pd.DataFrame(flow)
    flow_df.to_csv(OUT_DIR / "DermaCon_Table1_Inclusion_Flow.csv", index=False, encoding="utf-8-sig")
    (OUT_DIR / "dermacon_inclusion_flow.json").write_text(
        json.dumps({"stages": flow, "conflicted_age_patients": sorted(conflicted)},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for r in flow:
        print(f"{r['stage']:3s} {r['images_after']:5d} img / {r['patients_after']:4d} pt "
              f"(-{r['images_removed']:4d} img, -{r['patients_removed']:3d} pt)  {r['rule'][:56]}")

    # --- final analysis tables ----------------------------------------------
    df["label"] = df["tier"].map(
        {"malignant": 1, "benign_neoplasm": 0, "benign_tumourlike": 0}
    ).astype(int)
    df["age_band"] = pd.Categorical(df["Age"], categories=AGE_ORDER, ordered=True)
    df["age_mid"] = (df["age_min"].astype(int) + df["age_max"].astype(int)) / 2.0
    df["n_images_patient"] = df.groupby("Subject_ID")["Image_name"].transform("count")

    cols = [
        "Image_name", "Subject_ID", "official_split", "Age", "age_band", "age_min",
        "age_max", "age_mid", "Sex", "Fitzpatrick", "fst_group", "Monk_skin_tone",
        "mst_group", "Main_class", "Sub_class", "Disease_label", "Confidence",
        "tier", "label", "n_images_patient",
    ]
    df["mst_group"] = pd.cut(
        pd.to_numeric(df["mst_num"], errors="coerce"),
        bins=[3.5, 5.5, 6.5, 9.5],
        labels=["MST 4-5", "MST 6", "MST 7-9"],
    ).astype(str)
    t2 = df[cols].sort_values(["Subject_ID", "Image_name"]).reset_index(drop=True)
    t2.to_csv(ANALYSIS_DIR / "dermacon_T2_analysis.csv", index=False, encoding="utf-8-sig")

    # Strict variant: benign_neoplasm only.
    t1 = t2[t2["tier"].isin(["malignant", "benign_neoplasm"])].copy()
    t1.to_csv(ANALYSIS_DIR / "dermacon_T1_analysis.csv", index=False, encoding="utf-8-sig")

    # --- patient level -------------------------------------------------------
    pat = (
        t2.groupby("Subject_ID")
        .agg(
            Age=("Age", "first"),
            age_band=("age_band", "first"),
            age_mid=("age_mid", "first"),
            Sex=("Sex", "first"),
            fst_group=("fst_group", "first"),
            mst_group=("mst_group", "first"),
            official_split=("official_split", "first"),
            n_images=("Image_name", "count"),
            n_malignant_images=("label", "sum"),
            labels=("Disease_label", lambda s: ";".join(sorted(set(s)))),
        )
        .reset_index()
    )
    pat["patient_label"] = (pat["n_malignant_images"] > 0).astype(int)
    pat["mixed_label"] = (pat["n_malignant_images"] > 0) & (
        pat["n_malignant_images"] < pat["n_images"]
    )
    pat.to_csv(ANALYSIS_DIR / "patient_level_T2.csv", index=False, encoding="utf-8-sig")

    mixed = pat[pat["mixed_label"]]
    print(f"\nT2 analysis set    : {len(t2)} images / {len(pat)} patients, "
          f"{int(t2['label'].sum())} malignant images")
    print(f"T1 strict set      : {len(t1)} images")
    print(f"multi-image patients: {int((pat['n_images'] > 1).sum())} "
          f"(max {int(pat['n_images'].max())} images)")
    print(f"patients with both malignant and benign neoplasm images: {len(mixed)}")
    if len(mixed):
        print(mixed[["Subject_ID", "Age", "n_images", "n_malignant_images", "labels"]].to_string(index=False))

    # Cross-check that the label is patient-consistent where it matters.
    incons = t2.groupby("Subject_ID")["label"].nunique()
    print(f"patients whose images disagree on the binary label: {int((incons > 1).sum())}")

    summary = {
        "t2_images": int(len(t2)),
        "t2_patients": int(len(pat)),
        "t2_malignant_images": int(t2["label"].sum()),
        "t2_benign_images": int((t2["label"] == 0).sum()),
        "t2_malignant_patients": int(pat["patient_label"].sum()),
        "t1_images": int(len(t1)),
        "t1_patients": int(t1["Subject_ID"].nunique()),
        "multi_image_patients": int((pat["n_images"] > 1).sum()),
        "max_images_per_patient": int(pat["n_images"].max()),
        "mixed_patients": int(len(mixed)),
        "label_inconsistent_patients": int((incons > 1).sum()),
        "by_age_band": {},
    }
    for band, g in t2.groupby("age_band", observed=True):
        summary["by_age_band"][str(band)] = {
            "images": int(len(g)),
            "patients": int(g["Subject_ID"].nunique()),
            "malignant_images": int(g["label"].sum()),
            "benign_images": int((g["label"] == 0).sum()),
            "malignant_patients": int(g[g["label"] == 1]["Subject_ID"].nunique()),
        }
    (OUT_DIR / "dermacon_analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nwrote {ANALYSIS_DIR / 'dermacon_T2_analysis.csv'}")
    print(f"wrote {OUT_DIR / 'DermaCon_Table1_Inclusion_Flow.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
