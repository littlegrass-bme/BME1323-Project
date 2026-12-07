"""31_padufes_inclusion.py

Inclusion/exclusion design, age grouping candidates and feasibility estimate for
PAD-UFES-20. Metadata only; no images downloaded, no model trained.

Analysis units
--------------
Three units are reported together because they answer different questions:

  image    what the classifier actually sees
  lesion   the diagnostic unit, the key that must not be split
  patient  the independence unit for any confidence interval

The primary counts in this round are at lesion level, with patient-level counts
alongside, because a patient contributes several lesions and the effective
sample size sits much closer to the patient count than to the image count.

Age conflicts
-------------
90 of 1373 patients carry more than one recorded age, up to 30 years apart. The
release records age per image, presumably at capture. Three rules are evaluated
and the choice is left to the reviewer:

  max      use the oldest recorded age (closest to the most recent visit)
  mean     use the patient mean, rounded
  drop     exclude the 90 patients entirely

Outputs
-------
outputs/pad/tables/PAD_Table4_Inclusion_Flow.csv
outputs/pad/tables/PAD_Table5_Age_Schemes.csv
outputs/pad/tables/PAD_Table6_CI_Projection.csv
outputs/pad/tables/PAD_Table7_AgeConflict_Sensitivity.csv
outputs/pad/tables/padufes_inclusion.json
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
PREMALIGNANT = {"ACK"}

# Candidate three-group schedules, all with clinically standard cut points.
SCHEMES = {
    "A_40_60": ("<40 / 40-59 / >=60", [(0, 40), (40, 60), (60, 200)],
                "Paediatric-and-young-adult vs middle-aged vs older adult. The "
                "60 cut matches the conventional geriatric threshold."),
    "B_45_65": ("<45 / 45-64 / >=65", [(0, 45), (45, 65), (65, 200)],
                "Cut at 45 and 65; 65 is the usual older-adult threshold in "
                "oncology reporting."),
    "C_50_70": ("<50 / 50-69 / >=70", [(0, 50), (50, 70), (70, 200)],
                "Cut at 50 and 70; most balanced on patient counts but the "
                "youngest group is small."),
    "D_40_65": ("<40 / 40-64 / >=65", [(0, 40), (40, 65), (65, 200)],
                "Cut at 40 and 65; keeps the frail elderly separate."),
    "E_50_65": ("<50 / 50-64 / >=65", [(0, 50), (50, 65), (65, 200)],
                "Cut at 50 and 65."),
}


def wilson(k: int, n: int, z: float = 1.959963985) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def ci_width_prop(n: int, p: float = 0.8) -> float:
    """95% Wilson width for an observed proportion p with n cases, in pp."""
    if n == 0:
        return float("nan")
    lo, hi = wilson(int(round(p * n)), n)
    return round(100 * (hi - lo), 1)


def main() -> int:
    df = pd.read_csv(META)
    df["cls"] = np.where(df["diagnostic"].isin(MALIGNANT), "malignant",
                         np.where(df["diagnostic"].isin(BENIGN), "benign", "premalignant"))

    print("=" * 78)
    print("STEP 31  PAD-UFES-20 INCLUSION DESIGN AND FEASIBILITY")
    print("=" * 78)

    # --- S. inclusion flow ---------------------------------------------------
    flow = []
    flow.append({"stage": "P0", "rule": "raw release",
                 "images": int(len(df)), "lesions": int(len(df.groupby(["patient_id", "lesion_id"]))),
                 "patients": int(df["patient_id"].nunique())})

    def rec(frame, stage, rule, keep):
        sub = frame[keep]
        flow.append({"stage": stage, "rule": rule,
                     "images": int(len(sub)),
                     "lesions": int(len(sub.groupby(["patient_id", "lesion_id"]))),
                     "patients": int(sub["patient_id"].nunique()),
                     "removed_images": int(len(frame) - len(sub)),
                     "removed_patients": int(frame["patient_id"].nunique() - sub["patient_id"].nunique())})
        return sub

    work = rec(df, "P1", "exclude ACK: premalignant, reserved for sensitivity analysis",
               df["cls"] != "premalignant")
    flow_df = pd.DataFrame(flow)
    flow_df.to_csv(OUT_DIR / "PAD_Table4_Inclusion_Flow.csv", index=False, encoding="utf-8-sig")
    print(flow_df.to_string(index=False))

    # --- lesion-level table --------------------------------------------------
    # Age is recorded per image, so the conflict is between images of the same
    # patient, not within a single lesion. Resolve it at patient level first and
    # then carry the chosen age down to that patient's lesions.
    pat_age = work.groupby("patient_id")["age"].agg(
        age_min="min", age_max="max", age_mean="mean", n_age="nunique")
    pat_age["age_conflict"] = pat_age["n_age"] > 1

    les = (work.groupby(["patient_id", "lesion_id"])
           .agg(diag=("diagnostic", "first"), cls=("cls", "first"),
                biopsed=("biopsed", "first"), n_images=("img_id", "count"))
           .reset_index())
    les = les.merge(pat_age.reset_index(), on="patient_id", how="left")
    les["age"] = les["age_max"]           # default rule
    les["age_conflict"] = les["age_conflict"].fillna(False)

    print(f"\nlesion-level analysis set: {len(les)} lesions, "
          f"{les['patient_id'].nunique()} patients, {int(les['n_images'].sum())} images")
    print(f"  malignant lesions {int((les['cls'] == 'malignant').sum())}, "
          f"benign lesions {int((les['cls'] == 'benign').sum())}")
    print(f"  patients with conflicting age: "
          f"{int(pat_age['age_conflict'].sum())} "
          f"(affecting {int(les.loc[les['age_conflict'], 'patient_id'].nunique())} patients, "
          f"{int(les['age_conflict'].sum())} lesions)")
    print(f"  patients with both malignant and benign lesions: "
          f"{int((les.groupby('patient_id')['cls'].nunique() > 1).sum())}")

    # --- age schemes ---------------------------------------------------------
    rows = []
    for key, (label, bins, note) in SCHEMES.items():
        for lo, hi in bins:
            m = (les["age"] >= lo) & (les["age"] < hi)
            s = les[m]
            nmal = int((s["cls"] == "malignant").sum())
            nben = int((s["cls"] == "benign").sum())
            rows.append({
                "scheme": key, "groups_label": label, "age_group": f"{lo}-{hi - 1}",
                "lesions": int(len(s)), "malignant_lesions": nmal,
                "benign_lesions": nben,
                "patients": int(s["patient_id"].nunique()),
                "malignant_patients": int(s.loc[s["cls"] == "malignant", "patient_id"].nunique()),
                "benign_patients": int(s.loc[s["cls"] == "benign", "patient_id"].nunique()),
                "images": int(s["n_images"].sum()),
                "prevalence_pct": round(100 * nmal / len(s), 1) if len(s) else 0.0,
                "prev_ci_width_pp": ci_width_prop(len(s)),
                "clinical_note": note,
            })
    tbl = pd.DataFrame(rows)
    tbl.to_csv(OUT_DIR / "PAD_Table5_Age_Schemes.csv", index=False, encoding="utf-8-sig")
    print("\n--- age schemes (lesion level) ---")
    print(tbl[["scheme", "age_group", "lesions", "malignant_lesions", "benign_lesions",
               "patients", "malignant_patients", "benign_patients",
               "prev_ci_width_pp"]].to_string(index=False))

    verdict = (tbl.groupby(["scheme", "groups_label"])
               .agg(min_malignant_patients=("malignant_patients", "min"),
                    min_benign_patients=("benign_patients", "min"),
                    min_patients=("patients", "min"),
                    worst_prev_ci=("prev_ci_width_pp", "max"))
               .reset_index()
               .sort_values(["min_malignant_patients", "worst_prev_ci"],
                            ascending=[False, True]))
    print("\n--- scheme verdict ---")
    print(verdict.to_string(index=False))

    # --- CI projection for sensitivity and specificity ----------------------
    proj = []
    for key, (label, bins, _) in SCHEMES.items():
        for lo, hi in bins:
            m = (les["age"] >= lo) & (les["age"] < hi)
            s = les[m]
            nmal = int((s["cls"] == "malignant").sum())
            nben = int((s["cls"] == "benign").sum())
            proj.append({
                "scheme": key, "age_group": f"{lo}-{hi - 1}",
                "malignant_lesions": nmal, "benign_lesions": nben,
                "sens_ci_width_pp_at_0.80": ci_width_prop(nmal),
                "sens_ci_width_pp_at_0.90": ci_width_prop(nmal, 0.90),
                "spec_ci_width_pp_at_0.80": ci_width_prop(nben),
                "spec_ci_width_pp_at_0.90": ci_width_prop(nben, 0.90),
            })
    pj = pd.DataFrame(proj)
    pj.to_csv(OUT_DIR / "PAD_Table6_CI_Projection.csv", index=False, encoding="utf-8-sig")
    print("\n--- projected 95% CI width (pp) at observed sensitivity/specificity ---")
    print(pj.to_string(index=False))

    # Combined ranking: the worst of the sensitivity and specificity intervals
    # inside a scheme. Sensitivity is the binding constraint in every scheme
    # because benign lesions outnumber malignant ones in the youngest group and
    # under-represent them in the oldest.
    rank = (pj.assign(worst_pp=pj[["sens_ci_width_pp_at_0.80",
                                 "spec_ci_width_pp_at_0.80"]].max(axis=1))
            .groupby("scheme")
            .agg(worst_group_pp=("worst_pp", "max"),
                 min_malignant_lesions=("malignant_lesions", "min"),
                 min_benign_lesions=("benign_lesions", "min"))
            .reset_index()
            .sort_values("worst_group_pp"))
    rank["groups_label"] = rank["scheme"].map({k: v[0] for k, v in SCHEMES.items()})
    rank.to_csv(OUT_DIR / "PAD_Table10_Scheme_Ranking.csv", index=False,
                encoding="utf-8-sig")
    print("\n--- scheme ranking by worst-case CI width at sensitivity/specificity 0.80 ---")
    print(rank[["scheme", "groups_label", "worst_group_pp",
                "min_malignant_lesions", "min_benign_lesions"]].to_string(index=False))

    # --- age conflict sensitivity -------------------------------------------
    sens_rows = []
    for rule in ["max", "mean", "drop"]:
        tmp = les.copy()
        if rule == "max":
            tmp["age_use"] = tmp["age_max"]
        elif rule == "mean":
            tmp["age_use"] = tmp["age_mean"].round()
        else:
            tmp = tmp[~tmp["age_conflict"]]
            tmp["age_use"] = tmp["age_max"]
        for lo, hi in SCHEMES["A_40_60"][1]:
            m = (tmp["age_use"] >= lo) & (tmp["age_use"] < hi)
            s = tmp[m]
            nmal = int((s["cls"] == "malignant").sum())
            nben = int((s["cls"] == "benign").sum())
            sens_rows.append({
                "age_rule": rule, "age_group": f"{lo}-{hi - 1}",
                "lesions": int(len(s)), "malignant_lesions": nmal,
                "benign_lesions": nben,
                "patients": int(s["patient_id"].nunique()),
            })
    sc = pd.DataFrame(sens_rows)
    sc.to_csv(OUT_DIR / "PAD_Table7_AgeConflict_Sensitivity.csv", index=False,
              encoding="utf-8-sig")
    print("\n--- effect of the age-conflict rule on scheme A_40_60 ---")
    print(sc.to_string(index=False))

    summary = {
        "analysis_set": {
            "lesions": int(len(les)),
            "patients": int(les["patient_id"].nunique()),
            "images": int(les["n_images"].sum()),
            "malignant_lesions": int((les["cls"] == "malignant").sum()),
            "benign_lesions": int((les["cls"] == "benign").sum()),
            "excluded_ack_images": int((df["cls"] == "premalignant").sum()),
            "excluded_ack_lesions": int(df.loc[df["cls"] == "premalignant"]
                                        .groupby(["patient_id", "lesion_id"]).ngroups),
            "patients_with_both_classes": int(
                (les.groupby("patient_id")["cls"].nunique() > 1).sum()),
        },
        "schemes": {k: v[0] for k, v in SCHEMES.items()},
        "best_scheme_by_coverage": verdict.iloc[0]["scheme"],
        "age_conflict": {
            "patients_affected": int(pat_age["age_conflict"].sum()),
            "lesions_affected": int(les["age_conflict"].sum()),
            "max_gap_years": int((pat_age["age_max"] - pat_age["age_min"]).max()),
            "default_rule": "max (oldest recorded age)",
            "note": "The rule is left open for the reviewer; Table 7 shows the "
                    "effect of max / mean / drop on group counts under scheme A.",
        },
        "reference_standard_dependency": (
            "Sensitivity rests on 100% biopsy-proven malignant lesions. Specificity "
            "rests on benign lesions of which only 15.7% are biopsy-proven, so the "
            "specificity estimate carries reference-standard uncertainty that no "
            "sample size fixes."
        ),
        "not_verified": [
            "Image readability, exact duplicates and near duplicates require the "
            "image archive, which has not been downloaded in this round.",
            "The report must not claim file-level integrity checks until then.",
        ],
    }
    (OUT_DIR / "padufes_inclusion.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT_DIR / 'padufes_inclusion.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
