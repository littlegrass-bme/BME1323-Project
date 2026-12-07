"""32_padufes_split.py

Patient-level split design and leakage analysis for PAD-UFES-20, at metadata
level. The image archive is deliberately absent, so this script verifies the
identifier structure and the split logic, not file-level image integrity.

Leakage sources specific to this dataset
----------------------------------------
L1 patient    one patient contributes up to 8 lesions and up to 10 images; the
              independence unit is the patient.
L2 lesion     one lesion contributes up to 8 images, so a lesion-level split
              would still leave images of the same lesion on both sides.
L3 id collision lesion_id is not globally unique (1641 values over 1891
              patient-lesion pairs). Grouping on lesion_id alone would merge
              unrelated patients into one "group" and could silently place two
              different patients on the same side for the wrong reason.

The script proves L1/L2/L3 are avoided by grouping on patient_id and checking
afterwards, and it projects the test-set confidence-interval width for the
chosen age scheme so the reviewer can see whether the split leaves enough
malignant and benign cases per group.

Outputs
-------
cache/padufes/split_patient.csv
cache/padufes/folds_patient.csv
outputs/pad/tables/PAD_Table8_Split_Verification.csv
outputs/pad/tables/PAD_Table9_TestSet_Projection.csv
outputs/pad/tables/padufes_split.json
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
SEED = 42
TEST_FRAC = 0.20
N_FOLDS = 5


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
    print("STEP 32  PAD-UFES-20 PATIENT-LEVEL SPLIT DESIGN")
    print("=" * 78)

    # --- patient-level frame -------------------------------------------------
    pat = (work.groupby("patient_id")
           .agg(age_max=("age", "max"), age_min=("age", "min"),
                n_images=("img_id", "count"),
                n_lesions=("lesion_id", "nunique"))
           .reset_index())
    mal_pat = set(work.loc[work["cls"] == "malignant", "patient_id"])
    ben_pat = set(work.loc[work["cls"] == "benign", "patient_id"])
    pat["has_malignant"] = pat["patient_id"].isin(mal_pat).astype(int)
    pat["has_benign"] = pat["patient_id"].isin(ben_pat).astype(int)
    pat["age"] = pat["age_max"]

    # Age group used for stratification: scheme A (<40 / 40-59 / >=60), the
    # clinically conventional cut. Recorded here; the final scheme is the
    # reviewer's call and the split function is scheme-agnostic.
    def band(a: float) -> str:
        if a < 40:
            return "<40"
        if a < 60:
            return "40-59"
        return ">=60"

    pat["age_group"] = pat["age"].map(band)

    print(f"patients with a malignant lesion : {len(mal_pat)}")
    print(f"patients with a benign lesion    : {len(ben_pat)}")
    print(f"patients with both               : {int(((pat['has_malignant'] == 1) & (pat['has_benign'] == 1)).sum())}")
    print(f"analysis-set patients            : {len(pat)}")

    # --- stratified patient split -------------------------------------------
    rng = np.random.RandomState(SEED)
    assign: dict[str, str] = {}
    strata = pat["age_group"] + "|" + pat["has_malignant"].astype(str) + "|" + pat["has_benign"].astype(str)
    for s in sorted(strata.unique()):
        ids = sorted(pat.loc[strata == s, "patient_id"])
        rng.shuffle(ids)
        n_test = int(round(TEST_FRAC * len(ids)))
        if len(ids) >= 2:
            n_test = max(1, min(len(ids) - 1, n_test))
        for i, pid in enumerate(ids):
            assign[pid] = "test" if i < n_test else "train"

    pat["part"] = pat["patient_id"].map(assign)
    pat[["patient_id", "age", "age_group", "n_images", "n_lesions",
         "has_malignant", "has_benign", "part"]].to_csv(
        CACHE / "split_patient.csv", index=False, encoding="utf-8-sig")

    fold_rng = np.random.RandomState(SEED + 1)
    fold: dict[str, str] = {}
    for s in sorted(strata.unique()):
        ids = sorted(pat.loc[strata == s, "patient_id"])
        fold_rng.shuffle(ids)
        for i, pid in enumerate(ids):
            fold[pid] = f"fold{i % N_FOLDS}"
    pat["outer_fold"] = pat["patient_id"].map(fold)
    pat[["patient_id", "outer_fold"]].to_csv(CACHE / "folds_patient.csv", index=False,
                                             encoding="utf-8-sig")

    img = work[["img_id", "patient_id", "lesion_id", "age", "cls", "biopsed"]].copy()
    img["part"] = img["patient_id"].map(assign)
    img["outer_fold"] = img["patient_id"].map(fold)
    img["age_group"] = img["age"].map(band)

    # --- verification --------------------------------------------------------
    checks = []

    n = int((img.groupby("patient_id")["part"].nunique() > 1).sum())
    checks.append(["L1 patient crosses train/test", n, n == 0])

    n = int(((img.groupby(["patient_id", "lesion_id"])["part"].nunique() > 1)).sum())
    checks.append(["L2 lesion crosses train/test", n, n == 0])

    # L3: does grouping on lesion_id alone create cross-patient groups?
    lesion_groups = img.groupby("lesion_id")["patient_id"].nunique()
    n = int((lesion_groups > 1).sum())
    checks.append(["L3 lesion_id shared by more than one patient (would merge "
                   "unrelated patients if id were used as the group key)", n, True])

    n = int((img.groupby("patient_id")["outer_fold"].nunique() > 1).sum())
    checks.append([f"L4 patient in more than one of {N_FOLDS} folds", n, n == 0])

    n = int(img["img_id"].duplicated().sum())
    checks.append(["L5 duplicate image id", n, n == 0])

    # Every age group must retain both classes in the test part.
    short = []
    for g, sub in img.groupby("age_group"):
        t = sub[sub["part"] == "test"]
        if t["cls"].nunique() < 2:
            short.append(g)
    checks.append([f"L6 age group with one class only in test ({','.join(short) or 'none'})",
                   len(short), len(short) == 0])

    ct = pd.DataFrame(checks, columns=["check", "n", "pass"])
    ct.to_csv(OUT_DIR / "PAD_Table8_Split_Verification.csv", index=False, encoding="utf-8-sig")
    print("\n" + ct.to_string(index=False))
    print("\nNote on L3: the non-zero count is expected and is the reason the split "
          "groups on patient_id. It is listed as informational, not as a failure.")

    # --- composition ---------------------------------------------------------
    comp = (img.groupby(["part", "age_group"])
            .agg(images=("img_id", "count"),
                 lesions=("lesion_id", "nunique"),
                 patients=("patient_id", "nunique"),
                 malignant_lesions=("cls", lambda s: int((s == "malignant").sum())),
                 benign_lesions=("cls", lambda s: int((s == "benign").sum())))
            .reset_index())
    print("\nComposition:")
    print(comp.to_string(index=False))

    # --- test-set CI projection ---------------------------------------------
    proj = []
    for g, sub in comp.groupby("age_group"):
        t = sub[sub["part"] == "test"].iloc[0]
        proj.append({
            "age_group": g,
            "test_patients": int(t["patients"]),
            "test_images": int(t["images"]),
            "test_malignant_lesions": int(t["malignant_lesions"]),
            "test_benign_lesions": int(t["benign_lesions"]),
            "sens_ci_width_pp_at_0.80": ci_width(int(t["malignant_lesions"]), 0.80),
            "sens_ci_width_pp_at_0.90": ci_width(int(t["malignant_lesions"]), 0.90),
            "spec_ci_width_pp_at_0.80": ci_width(int(t["benign_lesions"]), 0.80),
            "spec_ci_width_pp_at_0.90": ci_width(int(t["benign_lesions"]), 0.90),
        })
    pj = pd.DataFrame(proj).sort_values("age_group")
    pj.to_csv(OUT_DIR / "PAD_Table9_TestSet_Projection.csv", index=False,
              encoding="utf-8-sig")
    print("\nProjected 95% CI width on the single 20% test split (pp):")
    print(pj.to_string(index=False))

    print("\nFold sizes (patients):")
    print(pat.groupby("outer_fold").agg(
        patients=("patient_id", "nunique"),
        with_malignant=("has_malignant", "sum")).to_string())

    summary = {
        "seed": SEED, "test_fraction": TEST_FRAC, "n_folds": N_FOLDS,
        "group_key": "patient_id",
        "stratification": "age_group x has_malignant x has_benign",
        "patients": int(len(pat)),
        "patients_with_malignant": len(mal_pat),
        "patients_with_benign": len(ben_pat),
        "patients_with_both": int(((pat["has_malignant"] == 1) & (pat["has_benign"] == 1)).sum()),
        "leakage_checks": ct.to_dict(orient="records"),
        "all_required_checks_pass": bool(
            ct.loc[~ct["check"].str.startswith("L3"), "pass"].all()),
        "composition": comp.to_dict(orient="records"),
        "test_projection": pj.to_dict(orient="records"),
        "known_risk_not_yet_verified": (
            "Repeated photographs of the same lesion are the dominant duplicate "
            "risk (361 lesions carry 2-8 images). Metadata cannot show whether two "
            "images are near-identical; exact and near-duplicate detection needs "
            "the image archive and is scheduled before any modelling."
        ),
        "single_split_caveat": (
            "A single 20% test split leaves few malignant lesions in the youngest "
            "group, so the per-group sensitivity interval will be wide. Patient-"
            "level cross-validation over all 969 patients gives a tighter estimate "
            "and is the recommended primary analysis; the held-out split is best "
            "used as a secondary confirmation."
        ),
    }
    (OUT_DIR / "padufes_split.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nrequired leakage checks pass: {summary['all_required_checks_pass']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
