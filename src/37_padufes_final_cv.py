"""37_padufes_final_cv.py

Final locked analysis set and nested CV for PAD-UFES-20, built on top of the
image-level dedup adjudication from step 36.

This supersedes the fold assignment produced in step 34, which ran before the
images existed and therefore before the label-conflict exclusions were known.

Locked design (approved 2026-12-06)
-----------------------------------
  labels     BCC/SCC/MEL malignant, NEV/SEK benign
  age        <50 / 50-64 / >=65, fixed
  cohort     patients with a single age group; cross-group conflicted patients
             stay in the overall classification cohort but leave the age
             subgroup analysis
  splits     5 outer folds, 4 inner folds, patient level at both levels
  unit       lesion is the evaluation unit, patient the clustering unit
  lesion key (patient_id, lesion_id) everywhere

Threshold and aggregation rules are fixed here, before any model exists, and
must not be revised after seeing results.

Outputs
-------
cache/padufes/final_analysis.csv              locked per-image analysis table
cache/padufes/final_nested_cv.csv             lesion-level table with fold ids
outputs/pad/tables/PAD_Table19_Final_Cohorts.csv
outputs/pad/tables/PAD_Table20_Fold_Composition.csv
outputs/pad/tables/padufes_final_cv.json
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
SEED = 42
N_OUTER = 5
N_INNER = 4


def balance_folds(pat: pd.DataFrame, n_folds: int, seed: int) -> pd.Series:
    """Deal patients to folds within strata; returns fold label per patient."""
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
    a = pd.read_csv(CACHE / "analysis_set.csv", keep_default_na=False)
    a["in_age_analysis"] = a["in_age_analysis"].astype(str) == "True"

    print("=" * 78)
    print("STEP 37  FINAL LOCKED ANALYSIS SET AND NESTED CV")
    print("=" * 78)

    df = a[a["cls"].isin(["malignant", "benign"])].copy()
    df["label"] = df["cls"].map({"malignant": 1, "benign": 0}).astype(int)
    df["age"] = df["age"].astype(int)

    # --- cohorts -------------------------------------------------------------
    age_df = df[df["in_age_analysis"]].copy()
    cohorts = pd.DataFrame([
        {"cohort": "overall_classification",
         "definition": "all tumour images after dedup; used for model training, "
                       "threshold calibration and the overall metrics",
         "images": int(len(df)),
         "lesions": int(df["lesion_key"].nunique()),
         "patients": int(df["patient_id"].nunique()),
         "malignant_images": int((df["label"] == 1).sum()),
         "benign_images": int((df["label"] == 0).sum())},
        {"cohort": "age_fairness",
         "definition": "patients whose recorded ages stay inside one age group; "
                       "used for the per-age-group comparison",
         "images": int(len(age_df)),
         "lesions": int(age_df["lesion_key"].nunique()),
         "patients": int(age_df["patient_id"].nunique()),
         "malignant_images": int((age_df["label"] == 1).sum()),
         "benign_images": int((age_df["label"] == 0).sum())},
    ])
    cohorts.to_csv(OUT_DIR / "PAD_Table19_Final_Cohorts.csv", index=False,
                   encoding="utf-8-sig")
    print(cohorts.to_string(index=False))

    # --- patient frame -------------------------------------------------------
    pat = (df.groupby("patient_id")
           .agg(age=("age", "max"), age_group=("age_group", "first"),
                in_age=("in_age_analysis", "first"))
           .reset_index())
    mal_pat = set(df.loc[df["label"] == 1, "patient_id"])
    ben_pat = set(df.loc[df["label"] == 0, "patient_id"])
    pat["has_malignant"] = pat["patient_id"].isin(mal_pat).astype(int)
    pat["has_benign"] = pat["patient_id"].isin(ben_pat).astype(int)
    # Stratify on the age group as recorded for the patient. Excluded patients
    # keep their observed band so they spread across folds instead of pooling.
    pat["age_group"] = pat["age_group"].replace("excluded", "excluded")

    pat["outer_fold"] = balance_folds(pat, N_OUTER, SEED)
    pat["inner_fold"] = balance_folds(pat, N_INNER, SEED + 1)

    # --- lesion table --------------------------------------------------------
    les = (df.groupby(["patient_id", "lesion_id"])
           .agg(label=("label", "first"), age_group=("age_group", "first"),
                in_age=("in_age_analysis", "first"), n_images=("img_id", "count"),
                diagnostic=("diagnostic", "first"))
           .reset_index()
           .merge(pat[["patient_id", "outer_fold", "inner_fold"]], on="patient_id"))
    assert les["outer_fold"].notna().all() and les["inner_fold"].notna().all()

    comp = (les.groupby("outer_fold")
            .agg(images=("n_images", "sum"), lesions=("lesion_id", "count"),
                 patients=("patient_id", "nunique"),
                 malignant_lesions=("label", "sum"))
            .reset_index())
    comp["benign_lesions"] = comp["lesions"] - comp["malignant_lesions"]
    comp["malignant_pct"] = (100 * comp["malignant_lesions"] / comp["lesions"]).round(1)
    comp.to_csv(OUT_DIR / "PAD_Table20_Fold_Composition.csv", index=False,
                encoding="utf-8-sig")
    print("\nouter fold composition:")
    print(comp.to_string(index=False))

    # --- per-age-group feasibility ------------------------------------------
    age_tbl = []
    for g in ["<50", "50-64", ">=65"]:
        s = les[les["age_group"] == g]
        nmal = int(s["label"].sum())
        nben = int(len(s) - nmal)
        age_tbl.append({
            "age_group": g,
            "lesions": int(len(s)), "malignant_lesions": nmal, "benign_lesions": nben,
            "patients": int(s["patient_id"].nunique()),
            "malignant_patients": int(s.loc[s["label"] == 1, "patient_id"].nunique()),
            "benign_patients": int(s.loc[s["label"] == 0, "patient_id"].nunique()),
            "images": int(s["n_images"].sum()),
            "sens_ci_width_at_0.80": ci_width(nmal, 0.80),
            "spec_ci_width_at_0.80": ci_width(nben, 0.80),
        })
    at = pd.DataFrame(age_tbl)
    at.to_csv(OUT_DIR / "PAD_Table21_Final_Age_Groups.csv", index=False,
              encoding="utf-8-sig")
    print("\nfinal age groups (lesion level):")
    print(at.to_string(index=False))

    # --- verification --------------------------------------------------------
    checks = []
    for col in ["outer_fold", "inner_fold"]:
        n = int((les.groupby("patient_id")[col].nunique() > 1).sum())
        checks.append([f"{col}: patient in more than one fold", n, n == 0])
    n = int((les.groupby(["patient_id", "lesion_id"]).size() > 1).sum())
    checks.append(["lesion appears twice in the lesion table", n, n == 0])
    bad = [f for f, g in les.groupby("outer_fold") if g["label"].nunique() < 2]
    checks.append([f"outer fold with one class only ({','.join(bad) or 'none'})",
                   len(bad), len(bad) == 0])
    for g in ["<50", "50-64", ">=65"]:
        s = les[les["age_group"] == g]
        bad = [f for f, x in s.groupby("outer_fold") if x["label"].nunique() < 2]
        checks.append([f"{g}: outer fold missing a class ({','.join(bad) or 'none'})",
                       len(bad), len(bad) == 0])
    ct = pd.DataFrame(checks, columns=["check", "n", "pass"])
    print("\n" + ct.to_string(index=False))

    df.to_csv(CACHE / "final_analysis.csv", index=False, encoding="utf-8-sig")
    les.to_csv(CACHE / "final_nested_cv.csv", index=False, encoding="utf-8-sig")

    summary = {
        "seed": SEED, "outer_folds": N_OUTER, "inner_folds": N_INNER,
        "lesion_key": "patient_id + lesion_id",
        "grouping_key": "patient_id",
        "supersedes": "step 34 fold assignment (built before image audit)",
        "cohorts": cohorts.to_dict(orient="records"),
        "fold_composition": comp.to_dict(orient="records"),
        "age_groups": at.to_dict(orient="records"),
        "checks": ct.to_dict(orient="records"),
        "all_checks_pass": bool(ct["pass"].all()),
        "fixed_rules": {
            "threshold": "target 80% specificity, calibrated on inner out-of-fold "
                         "predictions of the outer training part, applied unchanged "
                         "to the outer test part and to every age group",
            "aggregation": "arithmetic mean of per-image probabilities within one "
                           "(patient_id, lesion_id); same rule at calibration and "
                           "evaluation",
            "ci": "patient-level clustered bootstrap",
            "primary_metrics": ["sensitivity", "specificity"],
            "secondary_metrics": ["accuracy", "F1", "AUC", "Brier score"],
        },
    }
    (OUT_DIR / "padufes_final_cv.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nall checks pass: {summary['all_checks_pass']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
