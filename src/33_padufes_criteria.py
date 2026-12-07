"""33_padufes_criteria.py

Lock the inclusion criteria and the age grouping exactly as approved, and
re-tabulate what the approved age-conflict rule actually costs.

Approved decisions (2026-12-06)
-------------------------------
  dataset        PAD-UFES-20, independent training and evaluation from DDI
  labels         BCC/SCC/MEL malignant, NEV/SEK benign, ACK excluded from the
                 main analysis
  age groups     <50 / 50-64 / >=65, fixed, not to be retuned after any model
                 result is seen
  age conflict   a patient whose recorded ages straddle a group boundary and
                 cannot be reconciled is excluded from the per-age-group
                 analysis but stays in the overall classification experiment.
                 "Keep the maximum age" and "drop every conflicted patient" are
                 retained as sensitivity alternatives.

The earlier draft used max-age by default and reported the conflict as harmless.
That was wrong in one respect: max-age silently pushes a patient whose ages
straddle a boundary into the older group. This script measures how many patients
that affects under the approved rule.

Outputs
-------
outputs/pad/tables/PAD_Table11_AgeConflict_Locked.csv
outputs/pad/tables/PAD_Table12_Analysis_Cohorts.csv
outputs/pad/tables/padufes_criteria.json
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
OUT_DIR = ROOT / "outputs" / "pad" / "tables"

MALIGNANT = {"BCC", "SCC", "MEL"}
BENIGN = {"NEV", "SEK"}
CUTS = (50, 65)


def band(age: float) -> str:
    if age < CUTS[0]:
        return "<50"
    if age < CUTS[1]:
        return "50-64"
    return ">=65"


def band_code(age: float) -> int:
    return 0 if age < CUTS[0] else (1 if age < CUTS[1] else 2)


def wilson(k: int, n: int, z: float = 1.959963985) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def ci_width(n: int, p: float) -> float:
    if n == 0:
        return float("nan")
    lo, hi = wilson(int(round(p * n)), n)
    return round(100 * (hi - lo), 1)


def main() -> int:
    df = pd.read_csv(META)
    df["cls"] = np.where(df["diagnostic"].isin(MALIGNANT), "malignant",
                         np.where(df["diagnostic"].isin(BENIGN), "benign", "premalignant"))
    work = df[df["cls"] != "premalignant"].copy()

    print("=" * 78)
    print("STEP 33  LOCKED CRITERIA AND AGE-CONFLICT COST")
    print("=" * 78)

    # --- patient-level age landscape ----------------------------------------
    pa = work.groupby("patient_id")["age"].agg(
        age_min="min", age_max="max", age_mean="mean", n_values="nunique").reset_index()
    pa["band_min"] = pa["age_min"].map(band_code)
    pa["band_max"] = pa["age_max"].map(band_code)
    pa["band_mean"] = pa["age_mean"].round().map(band_code)
    pa["conflict"] = pa["n_values"] > 1
    pa["cross_group"] = pa["band_min"] != pa["band_max"]

    print(f"analysis-set patients        : {len(pa)}")
    print(f"patients with >1 recorded age: {int(pa['conflict'].sum())}")
    print(f"  ... straddling a group cut : {int(pa['cross_group'].sum())}")
    print(f"  ... same group both sides  : {int((pa['conflict'] & ~pa['cross_group']).sum())}")

    # --- the four handling rules --------------------------------------------
    rules = {}
    # R1 approved rule: same-group conflict kept, cross-group conflicted dropped
    #    from the age-subgroup analysis only.
    r1 = pa.copy()
    r1["age_for_group"] = np.where(r1["cross_group"], np.nan, r1["age_mean"].round())
    r1["included_in_age_analysis"] = ~r1["cross_group"]
    # R2 sensitivity: keep maximum age.
    r2 = pa.copy()
    r2["age_for_group"] = r2["age_max"]
    r2["included_in_age_analysis"] = True
    # R3 sensitivity: drop every conflicted patient.
    r3 = pa.copy()
    r3["age_for_group"] = np.where(r3["conflict"], np.nan, r3["age_max"])
    r3["included_in_age_analysis"] = ~r3["conflict"]
    # R4 sensitivity: keep minimum age (worst-case direction check).
    r4 = pa.copy()
    r4["age_for_group"] = r4["age_min"]
    r4["included_in_age_analysis"] = True

    for name, rule in [("R1_approved", r1), ("R2_max_age", r2),
                       ("R3_drop_conflicted", r3), ("R4_min_age", r4)]:
        rules[name] = rule

    les = (work.groupby(["patient_id", "lesion_id"])
           .agg(cls=("cls", "first"), n_images=("img_id", "count"))
           .reset_index())

    rows = []
    for name, rule in rules.items():
        m = les.merge(rule[["patient_id", "age_for_group", "included_in_age_analysis"]],
                      on="patient_id", how="left")
        inc = m[m["included_in_age_analysis"]].dropna(subset=["age_for_group"])
        for b in ["<50", "50-64", ">=65"]:
            s = inc[inc["age_for_group"].map(band) == b]
            nmal = int((s["cls"] == "malignant").sum())
            nben = int((s["cls"] == "benign").sum())
            rows.append({
                "rule": name, "age_group": b,
                "lesions": int(len(s)),
                "malignant_lesions": nmal, "benign_lesions": nben,
                "patients": int(s["patient_id"].nunique()),
                "malignant_patients": int(s.loc[s["cls"] == "malignant", "patient_id"].nunique()),
                "benign_patients": int(s.loc[s["cls"] == "benign", "patient_id"].nunique()),
                "sens_ci_width_at_0.80": ci_width(nmal, 0.80),
                "spec_ci_width_at_0.80": ci_width(nben, 0.80),
                "excluded_lesions_total": int(
                    m["included_in_age_analysis"].notna().sum() - len(inc)),
            })
    tbl = pd.DataFrame(rows)
    tbl.to_csv(OUT_DIR / "PAD_Table11_AgeConflict_Locked.csv", index=False,
               encoding="utf-8-sig")
    print("\n--- group counts under each age rule ---")
    print(tbl[["rule", "age_group", "lesions", "malignant_lesions", "benign_lesions",
               "patients", "sens_ci_width_at_0.80"]].to_string(index=False))

    # --- cohort definitions --------------------------------------------------
    appr = rules["R1_approved"]
    n_cross = int(appr["cross_group"].sum())
    print(f"\ncross-group conflicted patients excluded from the age analysis: {n_cross}")
    print(end="")
    detail = appr[appr["cross_group"]][["patient_id", "age_min", "age_max"]]
    print(detail.to_string(index=False) if len(detail) else "  (none)")

    total_pat = int(len(pa))
    cohorts = pd.DataFrame([
        {"cohort": "overall_classification",
         "definition": "all analysis-set patients; used for the overall model "
                       "evaluation and for threshold calibration",
         "patients": total_pat,
         "lesions": int(len(les)),
         "images": int(les["n_images"].sum())},
        {"cohort": "age_fairness",
         "definition": "patients with a single age group; cross-group conflicted "
                       "patients removed from the subgroup comparison only",
         "patients": total_pat - n_cross,
         "lesions": int(les.merge(appr[appr["included_in_age_analysis"]],
                                  on="patient_id")["lesion_id"].nunique()),
         "images": int(les.merge(appr[appr["included_in_age_analysis"]],
                                 on="patient_id")["n_images"].sum())},
    ])
    cohorts.to_csv(OUT_DIR / "PAD_Table12_Analysis_Cohorts.csv", index=False,
                   encoding="utf-8-sig")
    print("\n--- cohorts ---")
    print(cohorts.to_string(index=False))

    # --- does the approved rule change any conclusion? ----------------------
    cmp_r1_r2 = []
    for b in ["<50", "50-64", ">=65"]:
        a = tbl[(tbl["rule"] == "R1_approved") & (tbl["age_group"] == b)].iloc[0]
        c = tbl[(tbl["rule"] == "R2_max_age") & (tbl["age_group"] == b)].iloc[0]
        cmp_r1_r2.append({
            "age_group": b,
            "r1_lesions": int(a["lesions"]), "r2_lesions": int(c["lesions"]),
            "delta_lesions": int(c["lesions"] - a["lesions"]),
            "r1_malignant": int(a["malignant_lesions"]),
            "r2_malignant": int(c["malignant_lesions"]),
            "delta_malignant": int(c["malignant_lesions"] - a["malignant_lesions"]),
        })
    cmpd = pd.DataFrame(cmp_r1_r2)
    print("\n--- approved rule vs max-age rule ---")
    print(cmpd.to_string(index=False))

    summary = {
        "locked": {
            "labels": {"malignant": sorted(MALIGNANT), "benign": sorted(BENIGN),
                       "excluded_main": ["ACK"]},
            "age_cuts": list(CUTS),
            "age_groups": ["<50", "50-64", ">=65"],
            "age_rule": "same-group conflict kept (rounded mean), cross-group "
                        "conflict excluded from the age-subgroup analysis but kept "
                        "in the overall classification experiment",
            "lesion_key": "patient_id + lesion_id",
            "note": "Cut points are locked and must not be revised after any model "
                    "result is observed.",
        },
        "counts": {
            "patients_total": total_pat,
            "patients_age_analysis": total_pat - n_cross,
            "patients_cross_group_conflict": n_cross,
            "patients_multiple_ages": int(pa["conflict"].sum()),
            "patients_same_group_conflict": int((pa["conflict"] & ~pa["cross_group"]).sum()),
            "lesions_total": int(len(les)),
            "images_total": int(les["n_images"].sum()),
        },
        "cross_group_patients": detail.to_dict(orient="records"),
        "rule_comparison": tbl.to_dict(orient="records"),
        "approved_vs_maxage": cmpd.to_dict(orient="records"),
        "sensitivity_alternatives": ["R2_max_age", "R3_drop_conflicted", "R4_min_age"],
    }
    (OUT_DIR / "padufes_criteria.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT_DIR / 'padufes_criteria.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
