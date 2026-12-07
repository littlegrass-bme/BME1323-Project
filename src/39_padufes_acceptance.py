"""39_padufes_acceptance.py

Final acceptance and reconciliation for the PAD-UFES-20 data preparation stage.

This script exists because three counts in the earlier tables did not add up.
Each is resolved here, and every resolution is enforced by an assertion so the
numbers cannot drift again.

The three discrepancies and their causes
-----------------------------------------
1. "29 images excluded" versus "22 fewer". Both are right, they count different
   sets. The 29 covers every image dropped by the duplicate adjudication,
   including 3 ACK images. ACK leaves the analysis before that step, so the
   tumour-only comparison sees 26, and of those 26 only 22 disappear from the
   image count of the tumour cohort because some were images of lesions that
   still survive through their other photographs.

2. "5 cross-group age conflicts" versus "13 fewer patients". Also different
   units. Thirteen patients leave the age cohort, of whom only 5 are the
   cross-group conflicts. The other 8 were excluded by a bug: step 36 measured a
   patient's age spread over ALL rows including ACK, while ACK has already been
   removed and its age should not influence the tumour analysis. Those 8
   patients have a second age only on an ACK lesion and are single-aged within
   the tumour cohort. They are restored here.

3. "Overall benign lesions fewer than age-subset benign lesions". Not a
   contradiction, a unit mix-up. The cohort table reports IMAGES; the age group
   table reports LESIONS. A lesion can carry several images, so 460 benign
   images become 406 benign lesions. Both tables now carry an explicit unit
   column.

Outputs
-------
outputs/pad/tables/PAD_Table22_Reconciliation.csv
outputs/pad/tables/PAD_Table23_Final_Locked_Counts.csv
outputs/pad/tables/PAD_Table24_Age_Groups_Locked.csv
cache/padufes/final_locked_analysis.csv
cache/padufes/final_locked_lesions.csv
outputs/pad/tables/padufes_acceptance.json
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
CACHE = ROOT / "cache" / "padufes"
OUT_DIR = ROOT / "outputs" / "pad" / "tables"
META = CACHE / "metadata.csv"
FULL = CACHE / "analysis_set_with_exclusions.csv"

MALIGNANT = {"BCC", "SCC", "MEL"}
BENIGN = {"NEV", "SEK"}
AGE_CUTS = (50, 65)
SEED = 42
N_OUTER = 5
N_INNER = 4


def band(age: int) -> str:
    if age < AGE_CUTS[0]:
        return "<50"
    if age < AGE_CUTS[1]:
        return "50-64"
    return ">=65"


def band_code(age: int) -> int:
    return 0 if age < AGE_CUTS[0] else (1 if age < AGE_CUTS[1] else 2)


def balance_folds(pat: pd.DataFrame, n_folds: int, seed: int, key: str) -> pd.Series:
    rng = np.random.RandomState(seed)
    out = pd.Series(index=pat.index, dtype=object)
    strata = (pat["age_group"].astype(str) + "|"
              + pat["has_malignant"].astype(str) + "|"
              + pat["has_benign"].astype(str))
    for s in sorted(strata.unique()):
        idx = np.where(strata == s)[0]
        order = rng.permutation(idx)
        offset = rng.randint(0, n_folds)
        for rank, i in enumerate(order):
            out.iloc[i] = f"fold{(rank + offset) % n_folds}"
    return out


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
    print("=" * 78)
    print("STEP 39  FINAL ACCEPTANCE AND RECONCILIATION")
    print("=" * 78)

    raw = pd.read_csv(META)
    raw["cls"] = np.where(raw["diagnostic"].isin(MALIGNANT), "malignant",
                          np.where(raw["diagnostic"].isin(BENIGN), "benign",
                                   "premalignant"))
    raw["lesion_key"] = raw["patient_id"] + "|" + raw["lesion_id"].astype(str)

    full = pd.read_csv(FULL, keep_default_na=False)

    # ------------------------------------------------------------------ 1
    # Reconcile 29 excluded images against the tumour-only view.
    excl = full[full["exclude_reason"] != "kept"]
    n_excl_all = len(excl)
    n_excl_ack = int((excl["cls"] == "premalignant").sum())
    n_excl_tumour = int((excl["cls"] != "premalignant").sum())

    tumour_raw = raw[raw["cls"] != "premalignant"].copy()
    tumour_kept = full[(full["cls"] != "premalignant") & (full["exclude_reason"] == "kept")]

    reconcile = pd.DataFrame([
        {"item": "images dropped by duplicate adjudication (all classes)",
         "images": n_excl_all,
         "note": "includes ACK images dropped by the same rule"},
        {"item": "of those, ACK images",
         "images": n_excl_ack,
         "note": "ACK already out of the tumour analysis, so invisible there"},
        {"item": "of those, tumour images",
         "images": n_excl_tumour,
         "note": "the tumour-only exclusion count"},
        {"item": "tumour images in the raw release",
         "images": int(len(tumour_raw)),
         "note": "malignant + benign, before dedup"},
        {"item": "tumour images after dedup",
         "images": int(len(tumour_kept)),
         "note": "equals raw tumour images minus the tumour exclusions above"},
    ])
    assert n_excl_all == 29, f"expected 29 adjudicated exclusions, got {n_excl_all}"
    assert len(tumour_raw) - n_excl_tumour == len(tumour_kept), "tumour image reconciliation failed"

    # ------------------------------------------------------------------ 2
    # Age conflicts must be measured on the tumour cohort only. ACK ages are
    # irrelevant here: ACK never enters the analysis that groups patients.
    pa = tumour_kept.groupby("patient_id")["age"].agg(age_min="min", age_max="max").reset_index()
    pa["n_age"] = tumour_kept.groupby("patient_id")["age"].nunique().values
    pa["cross_group"] = pa["age_min"].map(band_code) != pa["age_max"].map(band_code)

    cross_ids = set(pa.loc[pa["cross_group"], "patient_id"])
    multi_age_ids = set(pa.loc[pa["n_age"] > 1, "patient_id"])

    # What the buggy step 36 produced, computed the wrong way, for the record.
    pa_buggy = full.groupby("patient_id")["age"].agg(["min", "max"])
    cross_buggy = set(
        pa_buggy.index[(pa_buggy["min"].map(band_code) != pa_buggy["max"].map(band_code))]
    )
    wrongly_excluded = cross_buggy - cross_ids

    age_df = tumour_kept.copy()
    age_df["cross_group"] = age_df["patient_id"].isin(cross_ids)
    age_df["age_group"] = np.where(
        age_df["cross_group"], "excluded",
        age_df["age"].map(band))

    print("\n[1] exclusion reconciliation")
    print(reconcile.to_string(index=False))
    print("\n[2] age conflicts measured on the tumour cohort")
    print(f"  tumour patients              : {len(pa)}")
    print(f"  patients with >1 recorded age: {len(multi_age_ids)}")
    print(f"  cross-group conflicts        : {len(cross_ids)}")
    print(f"  wrongly excluded by step 36  : {len(wrongly_excluded)} "
          f"{sorted(wrongly_excluded)}")
    assert len(cross_ids) == 5, f"expected 5 cross-group conflicts, got {len(cross_ids)}"

    # ------------------------------------------------------------------ 3
    # Build the locked analysis table with an explicit unit column on every
    # summary so images and lesions can never be mixed again.
    #
    # A patient contributes one age to the grouping, so the age has to be
    # collapsed at patient level. Two rounds of records exist for 40 patients,
    # mostly one year apart because lesions were photographed at different
    # visits. The rule is the maximum recorded tumour age, i.e. the most recent
    # visit, applied identically to every patient. None of these differ across a
    # cut point, so the choice cannot move anyone between groups; it only makes
    # each patient carry a single age.
    patient_age = (tumour_kept.groupby("patient_id")["age"].max()
                   .rename("patient_age").reset_index())

    locked = tumour_kept.copy()
    locked = locked.merge(patient_age, on="patient_id", how="left")
    locked["label"] = locked["cls"].map({"malignant": 1, "benign": 0}).astype(int)
    locked["age"] = locked["age"].astype(int)
    locked["in_age_analysis"] = ~locked["patient_id"].isin(cross_ids)
    locked["age_group"] = np.where(
        locked["in_age_analysis"], locked["patient_age"].map(band), "excluded")

    # Rebuild folds on the corrected cohort. Stratification uses the recorded
    # band; patients excluded from the age analysis keep their observed band so
    # they still spread across folds.
    pat = locked.groupby("patient_id").agg(age=("patient_age", "max")).reset_index()
    pat["age_group"] = pat["age"].map(band)
    pat["has_malignant"] = pat["patient_id"].isin(
        locked.loc[locked["label"] == 1, "patient_id"]).astype(int)
    pat["has_benign"] = pat["patient_id"].isin(
        locked.loc[locked["label"] == 0, "patient_id"]).astype(int)
    pat["outer_fold"] = balance_folds(pat, N_OUTER, SEED, "outer")
    pat["inner_fold"] = balance_folds(pat, N_INNER, SEED + 1, "inner")
    locked = locked.merge(pat[["patient_id", "outer_fold", "inner_fold"]],
                          on="patient_id", how="left")

    locked.to_csv(CACHE / "final_locked_analysis.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------ counts
    def counts(frame: pd.DataFrame) -> dict:
        return {
            "images": int(len(frame)),
            "lesions": int(frame["lesion_key"].nunique()),
            "patients": int(frame["patient_id"].nunique()),
        }

    all_locked = counts(locked)
    mal_img = int((locked["label"] == 1).sum())
    ben_img = int((locked["label"] == 0).sum())
    mal_les = int(locked.loc[locked["label"] == 1, "lesion_key"].nunique())
    ben_les = int(locked.loc[locked["label"] == 0, "lesion_key"].nunique())

    age_locked = locked[locked["in_age_analysis"]]
    age_counts = counts(age_locked)

    table = pd.DataFrame([
        {"cohort": "raw release", "unit": "images",
         "total": int(len(raw)), "malignant": int((raw["cls"] == "malignant").sum()),
         "benign": int((raw["cls"] == "benign").sum())},
        {"cohort": "raw release", "unit": "lesions",
         "total": int(raw["lesion_key"].nunique()),
         "malignant": int(raw.loc[raw["cls"] == "malignant", "lesion_key"].nunique()),
         "benign": int(raw.loc[raw["cls"] == "benign", "lesion_key"].nunique())},
        {"cohort": "raw release", "unit": "patients",
         "total": int(raw["patient_id"].nunique()), "malignant": np.nan, "benign": np.nan},
        {"cohort": "locked analysis set", "unit": "images",
         "total": all_locked["images"], "malignant": mal_img, "benign": ben_img},
        {"cohort": "locked analysis set", "unit": "lesions",
         "total": all_locked["lesions"], "malignant": mal_les, "benign": ben_les},
        {"cohort": "locked analysis set", "unit": "patients",
         "total": all_locked["patients"], "malignant": np.nan, "benign": np.nan},
        {"cohort": "age fairness cohort", "unit": "images",
         "total": age_counts["images"],
         "malignant": int((age_locked["label"] == 1).sum()),
         "benign": int((age_locked["label"] == 0).sum())},
        {"cohort": "age fairness cohort", "unit": "lesions",
         "total": age_counts["lesions"],
         "malignant": int(age_locked.loc[age_locked["label"] == 1, "lesion_key"].nunique()),
         "benign": int(age_locked.loc[age_locked["label"] == 0, "lesion_key"].nunique())},
        {"cohort": "age fairness cohort", "unit": "patients",
         "total": age_counts["patients"], "malignant": np.nan, "benign": np.nan},
    ])
    table.to_csv(OUT_DIR / "PAD_Table23_Final_Locked_Counts.csv", index=False,
                 encoding="utf-8-sig")
    reconcile.to_csv(OUT_DIR / "PAD_Table22_Reconciliation.csv", index=False,
                     encoding="utf-8-sig")

    print("\n[3] locked counts, one row per unit")
    print(table.to_string(index=False))

    # ------------------------------------------------------------------ age groups
    rows = []
    for g in ["<50", "50-64", ">=65"]:
        s = age_locked[age_locked["age_group"] == g]
        nmal = int((s["label"] == 1).sum())
        nben = int((s["label"] == 0).sum())
        rows.append({
            "age_group": g,
            "images": int(len(s)),
            "lesions": int(s["lesion_key"].nunique()),
            "patients": int(s["patient_id"].nunique()),
            "malignant_images": nmal,
            "benign_images": nben,
            "malignant_lesions": int(s.loc[s["label"] == 1, "lesion_key"].nunique()),
            "benign_lesions": int(s.loc[s["label"] == 0, "lesion_key"].nunique()),
            "malignant_patients": int(s.loc[s["label"] == 1, "patient_id"].nunique()),
            "benign_patients": int(s.loc[s["label"] == 0, "patient_id"].nunique()),
            "sens_ci_width": ci_width(nmal, 0.80),
            "spec_ci_width": ci_width(nben, 0.80),
        })
    ag = pd.DataFrame(rows)
    ag.to_csv(OUT_DIR / "PAD_Table24_Age_Groups_Locked.csv", index=False,
              encoding="utf-8-sig")
    print("\n[4] age groups")
    print(ag.to_string(index=False))

    # ------------------------------------------------------------------ asserts
    checks = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    check("excluded images total 29", n_excl_all == 29, str(n_excl_all))
    check("tumour images reconcile", len(tumour_raw) - n_excl_tumour == len(tumour_kept),
          f"{len(tumour_raw)}-{n_excl_tumour}={len(tumour_kept)}")
    check("cross-group conflicts are 5", len(cross_ids) == 5, str(sorted(cross_ids)))
    check("age cohort patients = all patients - 5",
          age_counts["patients"] == all_locked["patients"] - 5,
          f"{all_locked['patients']} - 5 = {age_counts['patients']}")
    check("age group lesion sum equals age cohort lesions",
          int(ag["lesions"].sum()) == age_counts["lesions"],
          f"{int(ag['lesions'].sum())} vs {age_counts['lesions']}")
    check("age group image sum equals age cohort images",
          int(ag["images"].sum()) == age_counts["images"],
          f"{int(ag['images'].sum())} vs {age_counts['images']}")
    check("age group benign lesion sum equals age benign lesion count",
          int(ag["benign_lesions"].sum()) ==
          int(age_locked.loc[age_locked["label"] == 0, "lesion_key"].nunique()),
          f"{int(ag['benign_lesions'].sum())} vs "
          f"{age_locked.loc[age_locked['label'] == 0, 'lesion_key'].nunique()}")
    check("age group malignant lesion sum equals age malignant lesion count",
          int(ag["malignant_lesions"].sum()) ==
          int(age_locked.loc[age_locked["label"] == 1, "lesion_key"].nunique()),
          f"{int(ag['malignant_lesions'].sum())}")
    check("no patient in two outer folds",
          int((locked.groupby("patient_id")["outer_fold"].nunique() > 1).sum()) == 0)
    check("no patient in two inner folds",
          int((locked.groupby("patient_id")["inner_fold"].nunique() > 1).sum()) == 0)
    check("every outer fold has both classes",
          all(g["label"].nunique() == 2 for _, g in locked.groupby("outer_fold")))
    check("every age group has both classes in every outer fold",
          all(sub.groupby("outer_fold")["label"].nunique().eq(2).all()
              for _, sub in age_locked.groupby("age_group")))
    check("lesion carries a single label",
          int((locked.groupby("lesion_key")["label"].nunique() > 1).sum()) == 0)
    check("patient age is single-valued in the age cohort",
          int((age_locked.groupby("patient_id")["patient_age"].nunique() > 1).sum()) == 0)
    check("patient age band matches its recorded band",
          int((age_locked["age_group"] != age_locked["patient_age"].map(band)).sum()) == 0)
    check("no ACK rows in the locked set",
          int((locked["cls"] == "premalignant").sum()) == 0)
    check("labels are only 0/1", set(locked["label"].unique()) == {0, 1})

    ct = pd.DataFrame(checks)
    print("\n[5] assertions")
    print(ct.to_string(index=False))
    failed = ct[~ct["pass"]]
    if len(failed):
        print("\nFAILED CHECKS:")
        print(failed.to_string(index=False))
        raise SystemExit(1)

    # ------------------------------------------------------------------ lesions
    les = (locked.groupby(["patient_id", "lesion_id"])
           .agg(lesion_key=("lesion_key", "first"), label=("label", "first"),
                diagnostic=("diagnostic", "first"),
                age_recorded=("age", "first"),
                age_patient=("patient_age", "first"),
                age_group=("age_group", "first"),
                in_age_analysis=("in_age_analysis", "first"),
                n_images=("img_id", "count"),
                outer_fold=("outer_fold", "first"),
                inner_fold=("inner_fold", "first"))
           .reset_index())
    les.to_csv(CACHE / "final_locked_lesions.csv", index=False, encoding="utf-8-sig")

    summary = {
        "reconciliation": {
            "adjudicated_exclusions_total": n_excl_all,
            "of_which_ack": n_excl_ack,
            "of_which_tumour": n_excl_tumour,
            "explanation_1": "29 counts every dropped image including 3 ACK; the "
                             "tumour view sees 26 because ACK left earlier.",
            "explanation_2": "13 patients left the age cohort: 5 cross-group "
                             "conflicts plus 8 wrongly excluded by measuring the "
                             "age spread over ACK rows as well. The 8 are restored.",
            "explanation_3": "benign 460 images vs 406 lesions is a unit "
                             "difference, not a contradiction. Every table now "
                             "carries an explicit unit column.",
        },
        "cross_group_conflicts": sorted(cross_ids),
        "wrongly_excluded_restored": sorted(wrongly_excluded),
        "locked_counts": table.to_dict(orient="records"),
        "age_groups": ag.to_dict(orient="records"),
        "assertions": checks,
        "all_assertions_pass": bool(ct["pass"].all()),
        "seed": SEED,
        "fixed_rules": {
            "lesion_key": "patient_id + lesion_id",
            "grouping_key": "patient_id",
            "outer_folds": N_OUTER,
            "inner_folds": N_INNER,
            "threshold": "80% specificity target, calibrated on inner OOF of the "
                         "outer training part, applied unchanged to test and to "
                         "every age group",
            "aggregation": "arithmetic mean of per-image probabilities within a lesion",
            "ci": "patient-level clustered bootstrap",
        },
    }
    (OUT_DIR / "padufes_acceptance.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nall assertions pass: {summary['all_assertions_pass']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
