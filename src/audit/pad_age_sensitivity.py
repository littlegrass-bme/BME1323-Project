"""Re-evaluate age inputs without changing the patients, labels, folds or evaluation bands."""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE_PRED = ROOT / "outputs" / "fairness" / "predictions" / "pad_demo_lesion_oof.csv"
OUTPUT = ROOT / "outputs" / "audit" / "pad_age_sensitivity.json"
ARMS = (
    "D1_AgeOnly", "M4a_D2_ImagePlusAge", "M4a_D4_PCAInteraction",
    "M4b_D2_ImagePlusAge", "M4b_D4_PCAInteraction",
)

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from inference import compute_metrics
from fairness import common as cm


def age_rules(rows, band):
    ages = rows.groupby("patient_id")["age"].agg(
        minimum="min", maximum="max", arithmetic_mean="mean", n_age="nunique"
    )
    low_band = ages["minimum"].map(band)
    max_band = ages["maximum"].map(band)
    cross = low_band.ne(max_band)
    average = ages["arithmetic_mean"].round()
    restored = average.where(~cross, ages["maximum"])
    changed = restored.ne(ages["maximum"])
    changed_rows = rows.loc[rows["patient_id"].isin(ages.index[changed])]
    distinct_average = rows.drop_duplicates(["patient_id", "age"]).groupby("patient_id")["age"].mean().round()
    summary = {
        "patients": len(ages),
        "images": len(rows),
        "lesions": len(rows[["patient_id", "lesion_id"]].drop_duplicates()),
        "age_analysis_patients": int((~cross).sum()),
        "patients_with_multiple_ages": int(ages["n_age"].gt(1).sum()),
        "same_band_patients_with_multiple_ages": int((ages["n_age"].gt(1) & ~cross).sum()),
        "cross_band_patients": int(cross.sum()),
        "patients_with_different_encoded_age": int(changed.sum()),
        "images_of_patients_with_different_encoded_age": len(changed_rows),
        "lesions_of_patients_with_different_encoded_age": len(changed_rows[["patient_id", "lesion_id"]].drop_duplicates()),
        "patients_with_different_age_band": int(restored.map(band).ne(max_band).sum()),
        "patients_where_distinct_age_weighting_changes_rounded_age": int((~cross & average.ne(distinct_average)).sum()),
    }
    return ages["maximum"], restored, cross, summary


def measure(rows):
    def metrics(sample):
        return compute_metrics(sample["label"].to_numpy(),
                                  sample["prob"].to_numpy(), sample["pred_spec80"].to_numpy())

    age = rows.loc[rows["in_age_analysis"]]
    spec = {g: metrics(part)["spec"] for g, part in age.groupby("age_group")}
    overall = metrics(rows)
    actual = [overall["acc"], overall["auc"], spec[">=65"] - spec["<50"], min(spec.values())]
    return dict(zip(("accuracy", "auc", "specificity_gap_ge65_minus_lt50", "worst_group_specificity"), actual))


def load_paired(path):
    return pd.read_csv(path, float_precision="round_trip").set_index(["arm", "lesion_key"], verify_integrity=True)


def compare_arm(base, latest, changed_patients):
    assert set(base.index) == set(latest.index)
    latest = latest.loc[base.index]
    metadata = ["patient_id", "label", "age_group", "in_age_analysis", "outer_fold"]
    pd.testing.assert_frame_equal(base[metadata], latest[metadata])
    before, after = measure(base), measure(latest)
    flip = base["pred_spec80"].ne(latest["pred_spec80"])
    changed = base["patient_id"].isin(changed_patients)
    return {
        "maximum_age": before,
        "variant": after,
        "variant_minus_maximum": {metric: after[metric] - before[metric] for metric in before},
        "flips": {
            "lesions": int(flip.sum()),
            "patients": int(base.loc[flip, "patient_id"].nunique()),
            "age_analysis_lesions": int((flip & base["in_age_analysis"]).sum()),
            "benign": int((flip & base["label"].eq(0)).sum()),
            "malignant": int((flip & base["label"].eq(1)).sum()),
            "negative_to_positive": int((flip & latest["pred_spec80"].eq(1)).sum()),
            "positive_to_negative": int((flip & latest["pred_spec80"].eq(0)).sum()),
            "lesions_of_patients_with_different_encoded_age": int((flip & changed).sum()),
        },
        "paired_scores": {
            "lesions": len(base),
            "mean_abs_probability_difference": float(base["prob"].sub(latest["prob"]).abs().mean()),
            "max_abs_probability_difference": float(base["prob"].sub(latest["prob"]).abs().max()),
        },
    }


def main():
    early = importlib.import_module("39_padufes_acceptance")
    demo = importlib.import_module("fairness.03_demographic_and_feature_fusion")
    pad = cm.load_pad_bundle()
    raw = pd.read_csv(early.META)
    tumour_raw = raw.loc[raw["diagnostic"].isin(early.MALIGNANT | early.BENIGN)]
    _, _, _, raw_counts = age_rules(tumour_raw, early.band)

    rows = pad["df"]
    maximum, variant, cross, locked_counts = age_rules(rows, early.band)
    by_patient = rows.groupby("patient_id")["patient_age"]
    assert by_patient.nunique().eq(1).all()
    np.testing.assert_array_equal(by_patient.first().loc[maximum.index], maximum)
    np.testing.assert_array_equal(rows["in_age_analysis"], ~rows["patient_id"].map(cross))
    np.testing.assert_array_equal(
        rows.loc[rows["in_age_analysis"], "age_group"],
        rows.loc[rows["in_age_analysis"], "patient_id"].map(variant).map(early.band),
    )
    assert locked_counts["patients_with_different_age_band"] == 0
    base = load_paired(BASE_PRED)
    result = {
        "seed": cm.SEED,
        "raw_tumour_before_deduplication": raw_counts,
        "locked_tumour_after_deduplication": locked_counts,
        "protocol": "The analysis age band, patient splits and lesions stay fixed. Only age inputs change. "
                    "All age arms are tuned and refitted in training folds. The main rule uses patient maximum "
                    "age and encodes no band for cross-band patients.",
        "variants": {},
    }
    for name, features in (
        ("same_band_rounded_mean", rows.assign(patient_age=rows.patient_id.map(variant))),
        ("recorded_per_image", rows.assign(patient_age=rows.age, age_group=rows.age.map(early.band))),
    ):
        matrix = demo.make_pad_demo(features)
        changed = np.any(matrix != demo.make_pad_demo(rows), axis=1)
        patients = rows.loc[changed, "patient_id"].unique()
        current = demo.pad_demographic_predictions(pad, matrix)
        latest = current.set_index(["arm", "lesion_key"], verify_integrity=True)
        result["variants"][name] = {
            "images_with_changed_input": int(changed.sum()),
            "patients_with_changed_input": len(patients),
            "comparisons": {
                arm: compare_arm(base.loc[arm], latest.loc[arm], patients)
                for arm in ARMS
            },
        }
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
