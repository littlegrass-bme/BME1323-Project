"""28_dermacon_fallback_split.py

Patient-level split and leakage verification for the infectious-vs-inflammatory
fallback task, mirroring the checks applied to the tumour task.

Outputs
-------
cache/dermacon/analysis/split_inf_infl.csv
cache/dermacon/analysis/folds_inf_infl.csv
outputs/tables/DermaCon_Table13_Fallback_Split.csv
outputs/tables/dermacon_fallback_split.json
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
ANALYSIS_DIR = ROOT / "cache" / "dermacon" / "analysis"
OUT_DIR = ROOT / "outputs" / "tables"
SEED = 42
TEST_FRAC = 0.20
N_FOLDS = 5
GROUP = {"0 - 10": "<40", "10 - 20": "<40", "20 - 40": "<40",
         "40 - 60": "40-60", "60 - 80": ">=60", "80 - 100": ">=60"}


def assign(pat: pd.DataFrame, cols: list[str], frac: float, seed: int) -> pd.Series:
    rng = np.random.RandomState(seed)
    out = pd.Series(index=pat.index, dtype=object)
    for _, g in pat.groupby(cols, dropna=False):
        ids = sorted(g["Subject_ID"])
        rng.shuffle(ids)
        n = int(round(frac * len(ids)))
        if len(ids) >= 2:
            n = max(1, min(len(ids) - 1, n))
        mp = {s: ("test" if i < n else "train") for i, s in enumerate(ids)}
        out.loc[g.index] = g["Subject_ID"].map(mp)
    return out


def folds(pat: pd.DataFrame, cols: list[str], k: int, seed: int) -> pd.Series:
    rng = np.random.RandomState(seed)
    out = pd.Series(index=pat.index, dtype=object)
    for _, g in pat.groupby(cols, dropna=False):
        ids = sorted(g["Subject_ID"])
        rng.shuffle(ids)
        mp = {s: f"fold{i % k}" for i, s in enumerate(ids)}
        out.loc[g.index] = g["Subject_ID"].map(mp)
    return out


def main() -> int:
    img = pd.read_csv(ANALYSIS_DIR / "dermacon_inf_infl_analysis.csv")
    pat = pd.read_csv(ANALYSIS_DIR / "patient_level_inf_infl.csv")
    dup = json.loads((OUT_DIR / "dermacon_duplicates.json").read_text(encoding="utf-8"))
    clusters = dup["clusters"]

    print("=" * 78)
    print("STEP 28  FALLBACK TASK: SPLIT AND LEAKAGE VERIFICATION")
    print("=" * 78)
    print(f"{len(img)} images / {len(pat)} patients, "
          f"{int(img['y'].sum())} infectious images\n")

    pat["age_group"] = pat["Age"].map(GROUP)
    pat["assigned"] = assign(pat, ["age_group", "patient_label"], TEST_FRAC, SEED)
    pat["outer_fold"] = folds(pat, ["age_group", "patient_label"], N_FOLDS, SEED + 1)
    img["age_group"] = img["Age"].map(GROUP)

    part_of = dict(zip(pat["Subject_ID"], pat["assigned"]))
    fold_of = dict(zip(pat["Subject_ID"], pat["outer_fold"]))
    img["part"] = img["Subject_ID"].map(part_of)
    img["outer_fold"] = img["Subject_ID"].map(fold_of)
    img[["Image_name", "Subject_ID", "age_group", "y", "part"]].to_csv(
        ANALYSIS_DIR / "split_inf_infl.csv", index=False, encoding="utf-8-sig")
    img[["Image_name", "Subject_ID", "outer_fold"]].to_csv(
        ANALYSIS_DIR / "folds_inf_infl.csv", index=False, encoding="utf-8-sig")

    checks = []
    n_straddle = int((img.groupby("Subject_ID")["part"].nunique() > 1).sum())
    checks.append(["V1 patient crosses parts", n_straddle, n_straddle == 0])
    n_dupimg = int(img["Image_name"].duplicated().sum())
    checks.append(["V2 image in more than one part", n_dupimg, n_dupimg == 0])
    cross = 0
    for cl in clusters:
        parts = {part_of.get(n) for n in cl if n in part_of}
        parts.discard(None)
        if len(parts) > 1:
            cross += 1
    checks.append(["V3 near-duplicate cluster spans parts", cross, cross == 0])
    n_age = int((pat.groupby("Subject_ID")["Age"].nunique() > 1).sum())
    checks.append(["V4 patient with more than one age band", n_age, n_age == 0])
    n_fold = int((img.groupby("Subject_ID")["outer_fold"].nunique() > 1).sum())
    checks.append([f"V5 patient in more than one of {N_FOLDS} folds", n_fold, n_fold == 0])

    # Every age group must retain both classes in the test part.
    short = []
    for g, sub in img.groupby("age_group"):
        t = sub[sub["part"] == "test"]
        if t["y"].nunique() < 2:
            short.append(g)
    checks.append([f"V6 age group with a single class in test ({','.join(short) or 'none'})",
                   len(short), len(short) == 0])

    ct = pd.DataFrame(checks, columns=["check", "violations", "pass"])
    print(ct.to_string(index=False))

    comp = (
        img.groupby(["part", "age_group"])
        .agg(images=("Image_name", "count"),
             patients=("Subject_ID", "nunique"),
             infectious_images=("y", "sum"))
        .reset_index()
    )
    comp["non_infectious_images"] = comp["images"] - comp["infectious_images"]
    print("\nComposition:")
    print(comp.to_string(index=False))
    print("\nFold sizes (patients):")
    print(pat.groupby("outer_fold").agg(patients=("Subject_ID", "nunique"),
                                        infectious=("patient_label", "sum")).to_string())

    ct.to_csv(OUT_DIR / "DermaCon_Table13_Fallback_Split.csv", index=False,
              encoding="utf-8-sig")
    summary = {
        "seed": SEED, "test_fraction": TEST_FRAC, "n_folds": N_FOLDS,
        "unit": "patient (Subject_ID)",
        "stratification": ["age_group", "patient_label"],
        "all_checks_pass": bool(ct["pass"].all()),
        "checks": ct.to_dict(orient="records"),
        "composition": comp.to_dict(orient="records"),
    }
    (OUT_DIR / "dermacon_fallback_split.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nall checks pass: {summary['all_checks_pass']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
