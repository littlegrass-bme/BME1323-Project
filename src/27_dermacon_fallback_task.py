"""27_dermacon_fallback_task.py

Prepare the fallback task on DermaCon-IN: infectious vs inflammatory dermatoses.

Why this task exists
--------------------
The malignant-vs-benign task on this dataset retains only 23 malignant images
from 17 patients, and the two bands below 20 years contain no malignant case at
all. A three-group age comparison of sensitivity is therefore not estimable.
The infectious-vs-inflammatory task uses the two largest Main_class groups and
supports the same fairness analysis with usable precision. It is a different
clinical question and must never be presented as external validation of the DDI
malignancy results.

Ambiguities that must be handled explicitly, not silently
---------------------------------------------------------
1. Four "Mycosis fungoides" images sit in Main_class "Infectious Disorders"
   although the disease is a cutaneous T-cell lymphoma. They are removed here;
   a malignant lymphoma cannot serve as an infectious-class exemplar.
2. 117 images carry the composite Sub_class
   "Inflammatory skin diseases + Infectious skin conditions - ..." and are filed
   under Infectious. Their outcome is genuinely both, so they are excluded from
   the main analysis and counted separately.
3. Two "Epidermodysplasia Verruciformis" images are a premalignant viral
   genodermatosis; kept in the infectious class but flagged, since dropping them
   changes nothing at this sample size.
4. One "Pseudo lymphoma" image is filed under Inflammatory but is an
   indeterminate lymphoid infiltrate; it is excluded like the composite rows.

Outputs
-------
cache/dermacon/analysis/dermacon_inf_infl_analysis.csv
cache/dermacon/analysis/patient_level_inf_infl.csv
outputs/tables/DermaCon_Table11_Fallback_Flow.csv
outputs/tables/DermaCon_Table12_Fallback_AgeGroups.csv
outputs/tables/dermacon_fallback_task.json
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
OUT_DIR = ROOT / "outputs" / "tables"
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

AGE_ORDER = ["0 - 10", "10 - 20", "20 - 40", "40 - 60", "60 - 80", "80 - 100"]
Q_BAD = "No, the quality is insufficient for me or another colleague to make a diagnosis"
Q_NORMAL_PREFIX = "The quality is sufficient, and NO DISCERNIBLE PATHOLOGY"

# Age groupings evaluated for this task.
SCHEMES = {
    "A_<20_20-59_60+": {"0 - 10": "<20", "10 - 20": "<20", "20 - 40": "20-59",
                        "40 - 60": "20-59", "60 - 80": ">=60", "80 - 100": ">=60"},
    "B_<40_40-60_60+": {"0 - 10": "<40", "10 - 20": "<40", "20 - 40": "<40",
                        "40 - 60": "40-60", "60 - 80": ">=60", "80 - 100": ">=60"},
    "C_<20_20-39_40+": {"0 - 10": "<20", "10 - 20": "<20", "20 - 40": "20-39",
                        "40 - 60": ">=40", "60 - 80": ">=40", "80 - 100": ">=40"},
}


def wilson(k: int, n: int, z: float = 1.959963985) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def main() -> int:
    md = pd.read_csv(LABELS, dtype=str)
    md["Confidence"] = md["Confidence"].astype(int)
    mapping = json.loads(
        (OUT_DIR / "dermacon_label_mapping.json").read_text(encoding="utf-8")
    )
    tier_of = {lab: t for t, v in mapping["tiers"].items() for lab in v["labels"]}
    md["tier"] = md["Disease_label"].map(tier_of)

    print("=" * 78)
    print("STEP 27  FALLBACK TASK: INFECTIOUS vs INFLAMMATORY")
    print("=" * 78)

    flow = []
    df = md[md["Main_class"].isin(["Infectious Disorders", "Inflammatory Disorders"])].copy()
    df["y"] = (df["Main_class"] == "Infectious Disorders").astype(int)
    flow.append({"stage": "F0", "rule": "Main_class in {Infectious, Inflammatory}",
                 "images": int(len(df)), "patients": int(df["Subject_ID"].nunique())})

    def step(frame, keep, stage, rule):
        removed = frame[~keep]
        kept = frame[keep]
        flow.append({
            "stage": stage, "rule": rule,
            "images": int(len(kept)), "patients": int(kept["Subject_ID"].nunique()),
            "removed_images": int(len(removed)),
            "removed_patients": int(removed["Subject_ID"].nunique()),
        })
        return kept

    df = step(df, df["Quality"].str.strip() != Q_BAD, "F1",
              "exclude non-diagnostic images")
    df = step(df, ~df["Quality"].str.strip().str.startswith(Q_NORMAL_PREFIX), "F2",
              "exclude images with no discernible pathology")
    df = step(df, ~df["Disease_label"].eq("Mycosis fungoides"), "F3",
              "exclude mycosis fungoides: a cutaneous T-cell lymphoma misfiled as infectious")
    df = step(df, ~df["Sub_class"].str.contains(r"Inflammatory skin diseases \+ Infectious"),
              "F4", "exclude composite inflammation+infection labels: outcome is both")
    df = step(df, df["tier"] != "indeterminate", "F5",
              "exclude indeterminate lymphoid infiltrate")

    # Duplicate bytes: keep the first filename.
    man = pd.read_csv(ROOT / "cache" / "dermacon" / "image_manifest.csv",
                      usecols=["Image_name", "md5"])
    md5_of = dict(zip(man["Image_name"], man["md5"]))
    df["md5"] = df["Image_name"].map(md5_of)
    keep = set(df.sort_values("Image_name").drop_duplicates("md5", keep="first")["Image_name"])
    df = step(df, df["Image_name"].isin(keep), "F6", "exclude byte-identical duplicates")

    # Age conflict patients.
    per_age = md.groupby("Subject_ID")["Age"].nunique()
    conflicted = set(per_age[per_age > 1].index)
    df = step(df, ~df["Subject_ID"].isin(conflicted), "F7",
              "exclude patients whose age band differs between images")

    flow_df = pd.DataFrame(flow)
    flow_df.to_csv(OUT_DIR / "DermaCon_Table11_Fallback_Flow.csv", index=False,
                   encoding="utf-8-sig")
    print(flow_df.to_string(index=False))

    df["age_band"] = pd.Categorical(df["Age"], categories=AGE_ORDER, ordered=True)
    df["age_mid"] = (df["age_min"].astype(int) + df["age_max"].astype(int)) / 2
    tr = pd.read_csv(ROOT / "DermaCon_data" / "labels" / "train.csv", dtype=str,
                     usecols=["Image_name"])
    te = pd.read_csv(ROOT / "DermaCon_data" / "labels" / "test.csv", dtype=str,
                     usecols=["Image_name"])
    split_of = {**{n: "train" for n in tr["Image_name"]},
                **{n: "test" for n in te["Image_name"]}}
    df["official_split"] = df["Image_name"].map(split_of)

    cols = ["Image_name", "Subject_ID", "official_split", "Age", "age_band", "age_mid",
            "Sex", "Fitzpatrick", "fst_group", "Monk_skin_tone", "Main_class",
            "Sub_class", "Disease_label", "Confidence", "tier", "y"]
    out = df[cols].sort_values(["Subject_ID", "Image_name"]).reset_index(drop=True)
    out.to_csv(ANALYSIS_DIR / "dermacon_inf_infl_analysis.csv", index=False,
               encoding="utf-8-sig")

    pat = (
        out.groupby("Subject_ID")
        .agg(Age=("Age", "first"), age_band=("age_band", "first"),
             Sex=("Sex", "first"), fst_group=("fst_group", "first"),
             official_split=("official_split", "first"),
             n_images=("Image_name", "count"), n_pos=("y", "sum"))
        .reset_index()
    )
    pat["patient_label"] = (pat["n_pos"] > 0).astype(int)
    pat.to_csv(ANALYSIS_DIR / "patient_level_inf_infl.csv", index=False,
               encoding="utf-8-sig")

    rows = []
    for name, mp in SCHEMES.items():
        g_img = out["Age"].map(mp)
        g_pat = pat["Age"].map(mp)
        for g in sorted(g_img.dropna().unique()):
            m = g_img == g
            pm = g_pat == g
            n_img, k_img = int(m.sum()), int(out.loc[m, "y"].sum())
            n_pat, k_pat = int(pm.sum()), int(pat.loc[pm, "patient_label"].sum())
            lo, hi = wilson(k_img, n_img)
            rows.append({
                "scheme": name, "age_group": g,
                "images": n_img, "positive_images": k_img,
                "positive_pct": round(100 * k_img / n_img, 1) if n_img else 0.0,
                "patients": n_pat, "positive_patients": k_pat,
                "wilson_ci_low": round(100 * lo, 1),
                "wilson_ci_high": round(100 * hi, 1),
                "wilson_width": round(100 * (hi - lo), 1),
                "images_per_patient": round(n_img / n_pat, 2) if n_pat else 0.0,
            })
    tbl = pd.DataFrame(rows)
    tbl.to_csv(OUT_DIR / "DermaCon_Table12_Fallback_AgeGroups.csv", index=False,
               encoding="utf-8-sig")
    print("\nAge groups under each scheme:")
    print(tbl.to_string(index=False))

    summary = {
        "task": "infectious (Main_class=Infectious Disorders) vs inflammatory "
                "(Main_class=Inflammatory Disorders)",
        "images": int(len(out)),
        "patients": int(len(pat)),
        "positive_images": int(out["y"].sum()),
        "positive_patients": int(pat["patient_label"].sum()),
        "images_per_patient_mean": round(len(out) / len(pat), 2),
        "multi_image_patients": int((pat["n_images"] > 1).sum()),
        "max_images_per_patient": int(pat["n_images"].max()),
        "patient_label_inconsistent": int((pat["n_pos"] > 0).sum() - (pat["n_pos"] == pat["n_images"]).sum()),
        "worst_group_ci_width_by_scheme": {
            s: float(tbl.loc[tbl["scheme"] == s, "wilson_width"].max())
            for s in SCHEMES
        },
        "excluded_by_design": {
            "mycosis_fungoides_images": 4,
            "composite_inflammation_infection_images": int(
                md["Sub_class"].str.contains(r"Inflammatory skin diseases \+ Infectious").sum()
            ),
            "indeterminate_pseudolymphoma_images": 1,
            "note": "Epidermodysplasia verruciformis (2 images) is retained in the "
                    "infectious class as a viral genodermatosis and flagged in the "
                    "per-image table via the tier column.",
        },
        "clinical_caveat": (
            "This is an infection-vs-inflammation classification task. It is not a "
            "malignancy task and cannot serve as external validation of the DDI "
            "malignant-vs-benign results. Disease-spectrum differences between age "
            "groups are a competing explanation for any measured gap."
        ),
    }
    (OUT_DIR / "dermacon_fallback_task.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n{len(out)} images / {len(pat)} patients, {int(out['y'].sum())} infectious images")
    print(f"multi-image patients: {summary['multi_image_patients']} "
          f"(max {summary['max_images_per_patient']})")
    print(f"worst-group CI width by scheme: {summary['worst_group_ci_width_by_scheme']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
