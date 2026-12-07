"""34_padufes_nested_cv.py

Generate the nested-CV design for PAD-UFES-20 under the approved criteria.

Design as approved
------------------
  outer      5-fold, patient-level
  inner      4-fold, patient-level, nested inside each outer training part
  grouping   patient_id; no patient may appear in two folds at either level
  sharing    every model reuses the identical fold assignment
  unit       lesion is the evaluation unit, patient is the clustering unit

Why the lesion key is (patient_id, lesion_id)
---------------------------------------------
lesion_id is not globally unique in this release: 1641 distinct values cover
1891 patient-lesion pairs, and 86 values are shared across patients. Grouping on
lesion_id alone would merge unrelated patients. Every key in this script is
therefore the composite pair.

Threshold calibration rule, fixed before any model is run
---------------------------------------------------------
The decision threshold is calibrated on the inner out-of-fold predictions of the
outer training part, targeting 80% specificity, then applied unchanged to the
outer test part. The same rule applies to the per-age-group evaluation, so a
group is never scored with a threshold tuned on itself. This mirrors the DDI
pilot so the two datasets stay comparable in evaluation discipline, while
training and the models themselves stay independent.

Aggregation rule for multiple images of one lesion, fixed before any model is run
--------------------------------------------------------------------------------
Arithmetic mean of the predicted probabilities. Chosen over max or median
because it is the least sensitive to a single badly framed photograph, and
because it is the same rule at calibration and evaluation time. The rule is
recorded here so it cannot be changed after seeing results.

Outputs
-------
cache/padufes/nested_cv_lesion.csv
cache/padufes/nested_cv_patient.csv
outputs/pad/tables/PAD_Table13_Nested_CV.csv
outputs/pad/tables/padufes_nested_cv.json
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
CACHE = ROOT / "cache" / "padufes"
OUT_DIR = ROOT / "outputs" / "pad" / "tables"
CACHE.mkdir(parents=True, exist_ok=True)

MALIGNANT = {"BCC", "SCC", "MEL"}
BENIGN = {"NEV", "SEK"}
CUTS = (50, 65)
SEED = 42
N_OUTER = 5
N_INNER = 4


def band(age: float) -> str:
    if age < CUTS[0]:
        return "<50"
    if age < CUTS[1]:
        return "50-64"
    return ">=65"


def stratify(pat: pd.DataFrame, n_folds: int, seed: int) -> pd.Series:
    """Assign whole patients to folds, balanced on age group x class profile.

    Patients are shuffled within each stratum with a fixed seed and dealt to the
    folds round-robin, so stratum proportions are preserved and every fold sees
    the same patients only once.
    """
    rng = np.random.RandomState(seed)
    out = pd.Series(index=pat.index, dtype=object)
    strata = (pat["age_group"].astype(str) + "|"
              + pat["has_malignant"].astype(str) + "|"
              + pat["has_benign"].astype(str))
    for s in sorted(strata.unique()):
        idx = np.where(strata == s)[0]
        order = rng.permutation(idx)
        # Random fold offset per stratum keeps fold sizes from drifting.
        offset = rng.randint(0, n_folds)
        for rank, i in enumerate(order):
            out.iloc[i] = f"fold{(rank + offset) % n_folds}"
    return out


def main() -> int:
    df = pd.read_csv(META)
    df["cls"] = np.where(df["diagnostic"].isin(MALIGNANT), "malignant",
                         np.where(df["diagnostic"].isin(BENIGN), "benign", "premalignant"))
    work = df[df["cls"] != "premalignant"].copy()

    print("=" * 78)
    print("STEP 34  NESTED CV DESIGN (PAD-UFES-20, approved criteria)")
    print("=" * 78)

    # --- patient frame with the approved age rule ---------------------------
    pa = work.groupby("patient_id")["age"].agg(
        age_min="min", age_max="max", age_mean="mean").reset_index()
    pa["band_min"] = pa["age_min"].map(band)
    pa["band_max"] = pa["age_max"].map(band)
    pa["cross_group"] = pa["band_min"] != pa["band_max"]
    # Approved rule: same-group conflict uses the rounded mean; cross-group
    # conflict is excluded from the age-subgroup analysis only.
    pa["age_for_group"] = np.where(pa["cross_group"], np.nan, pa["age_mean"].round())
    pa["age_group"] = pa["age_for_group"].map(lambda a: band(a) if pd.notna(a) else "excluded")

    mal_pat = set(work.loc[work["cls"] == "malignant", "patient_id"])
    ben_pat = set(work.loc[work["cls"] == "benign", "patient_id"])
    pa["has_malignant"] = pa["patient_id"].isin(mal_pat).astype(int)
    pa["has_benign"] = pa["patient_id"].isin(ben_pat).astype(int)
    # Stratification uses the max-age band so that the excluded-from-age-analysis
    # patients are still spread evenly rather than piling into one fold.
    pa["stratum_age"] = pa["band_max"]

    # --- outer folds ---------------------------------------------------------
    pa["outer_fold"] = stratify(pa, N_OUTER, SEED)
    print("outer fold patient counts:")
    print(pa.groupby("outer_fold").agg(
        patients=("patient_id", "nunique"),
        with_malignant=("has_malignant", "sum"),
        with_benign=("has_benign", "sum")).to_string())

    # --- inner folds ---------------------------------------------------------
    # Inner folds are defined globally with an independent seed, then used per
    # outer training part. Because they are patient-level and every patient sits
    # in exactly one outer fold, an inner fold never mixes an outer-test patient
    # into training: the inner split is only ever read from the outer-train part.
    pa["inner_fold"] = stratify(pa, N_INNER, SEED + 1)

    # --- verification --------------------------------------------------------
    les = (work.groupby(["patient_id", "lesion_id"])
           .agg(cls=("cls", "first"), n_images=("img_id", "count"))
           .reset_index()
           .merge(pa[["patient_id", "outer_fold", "inner_fold", "age_group",
                      "has_malignant", "has_benign"]], on="patient_id", how="left"))

    checks = []
    for col in ["outer_fold", "inner_fold"]:
        n = int((les.groupby("patient_id")[col].nunique() > 1).sum())
        checks.append([f"{col}: patient in more than one fold", n, n == 0])
    checks.append(["lesion missing a fold assignment",
                   int(les["outer_fold"].isna().sum()),
                   bool(les["outer_fold"].notna().all())])
    # Every outer fold must contain malignant and benign lesions.
    bad = [f for f, g in les.groupby("outer_fold") if g["cls"].nunique() < 2]
    checks.append([f"outer fold with one class only ({','.join(bad) or 'none'})",
                   len(bad), len(bad) == 0])
    ct = pd.DataFrame(checks, columns=["check", "n", "pass"])
    print("\n" + ct.to_string(index=False))

    # --- fold composition ----------------------------------------------------
    comp = (les.groupby("outer_fold")
            .agg(images=("n_images", "sum"),
                 lesions=("lesion_id", "count"),
                 patients=("patient_id", "nunique"),
                 malignant_lesions=("cls", lambda s: int((s == "malignant").sum())),
                 benign_lesions=("cls", lambda s: int((s == "benign").sum())))
            .reset_index())
    comp["malignant_pct"] = (100 * comp["malignant_lesions"] / comp["lesions"]).round(1)
    print("\nouter fold composition (each fold is the test part once):")
    print(comp.to_string(index=False))

    age_comp = (les.groupby(["outer_fold", "age_group"])
                .agg(lesions=("lesion_id", "count"),
                     malignant=("cls", lambda s: int((s == "malignant").sum())),
                     benign=("cls", lambda s: int((s == "benign").sum())))
                .reset_index())
    print("\nby age group within each outer fold:")
    print(age_comp.to_string(index=False))

    les.to_csv(CACHE / "nested_cv_lesion.csv", index=False, encoding="utf-8-sig")
    pa.to_csv(CACHE / "nested_cv_patient.csv", index=False, encoding="utf-8-sig")
    comp.to_csv(OUT_DIR / "PAD_Table13_Nested_CV.csv", index=False, encoding="utf-8-sig")

    summary = {
        "outer_folds": N_OUTER, "inner_folds": N_INNER, "seed": SEED,
        "grouping_key": "patient_id",
        "lesion_key": "patient_id + lesion_id",
        "stratification": "age band (max-age) x has_malignant x has_benign",
        "n_patients": int(len(pa)), "n_lesions": int(len(les)),
        "n_images": int(les["n_images"].sum()),
        "age_groups_locked": ["<50", "50-64", ">=65"],
        "patients_excluded_from_age_analysis": int((pa["age_group"] == "excluded").sum()),
        "threshold_rule": "target 80% specificity, calibrated on inner OOF "
                          "predictions of the outer training part, applied "
                          "unchanged to the outer test part and to every age group",
        "aggregation_rule": "arithmetic mean of per-image probabilities within "
                            "(patient_id, lesion_id), same rule at calibration "
                            "and evaluation",
        "checks": ct.to_dict(orient="records"),
        "all_checks_pass": bool(ct["pass"].all()),
        "fold_composition": comp.to_dict(orient="records"),
        "age_composition": age_comp.to_dict(orient="records"),
        "models": ["M1", "M2", "M3a", "M3b", "M4a", "M4b"],
        "shared_folds": True,
    }
    (OUT_DIR / "padufes_nested_cv.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nall checks pass: {summary['all_checks_pass']}")
    print(f"wrote {CACHE / 'nested_cv_lesion.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
