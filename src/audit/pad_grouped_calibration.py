"""Compare locked PAD M3b results with patient-grouped sigmoid calibration."""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from thresholds import specificity_floor_cut

cv = importlib.import_module("pad.02_pad_run_cv")

MODEL = "M3b"
SEED = 42
N_CALIBRATION_FOLDS = 5
OUT = ROOT / "outputs" / "audit" / "pad_grouped_calibration.json"
MATCH = ["patient_id", "label", "age_group", "in_age_analysis", "outer_fold", "n_images"]


def verify_partition(rows, fit, holdout):
    """Check both actual row and patient assignments before the fit."""
    assert len(fit) + len(holdout) == len(rows)
    assert np.array_equal(np.sort(np.r_[fit, holdout]), np.arange(len(rows)))
    fit_patients = set(rows["patient_id"].iloc[fit])
    holdout_patients = set(rows["patient_id"].iloc[holdout])
    assert fit_patients.isdisjoint(holdout_patients)
    return len(fit_patients), len(holdout_patients)


def calibration_splits(rows, features):
    y = rows["label"].to_numpy()
    splitter = StratifiedGroupKFold(n_splits=N_CALIBRATION_FOLDS, shuffle=True, random_state=SEED)
    splits = list(splitter.split(features, y, rows["patient_id"]))
    np.testing.assert_array_equal(
        np.sort(np.concatenate([held for _, held in splits])), np.arange(len(rows))
    )
    counts = []
    for fold, (fit, held) in enumerate(splits):
        n_fit, n_held = verify_partition(rows, fit, held)
        assert set(y[fit]) == set(y[held]) == {0, 1}
        counts.append({
            "fold": fold,
            "train_patients": n_fit,
            "held_out_patients": n_held,
            "train_images": len(fit),
            "held_out_images": len(held),
            "patient_overlap": 0,
        })
    return splits, counts


def fit_predict(params, splits, features, y, held_features):
    pipeline = cv.build_estimator(MODEL, params).set_params(clf__probability=False)
    est = CalibratedClassifierCV(
        estimator=pipeline, cv=splits, method="sigmoid", ensemble=False, n_jobs=1
    )
    return est.fit(features, y).predict_proba(held_features)[:, 1]


def refit_m3b(rows, features):
    y = rows["label"].to_numpy()
    fold_records, lesion_predictions = [], []
    for outer, train, test, partitions in cv.outer_splits(rows, cv.PAD_CACHE):
        n_train_patients, n_test_patients = verify_partition(rows, train, test)
        train_rows = rows.iloc[train]
        x_train, y_train = features[train], y[train]

        inner_splits = []
        inner_records = {}
        for j, (fit, valid) in enumerate(partitions):
            inner = f"fold{j}"
            n_train, n_valid = verify_partition(train_rows, fit, valid)
            splits, breakdown = calibration_splits(train_rows.iloc[fit], x_train[fit])
            inner_splits.append((fit, valid, splits))
            inner_records[inner] = {
                "train_patients": n_train,
                "validation_patients": n_valid,
                "patient_overlap": 0,
                "calibration_folds": breakdown,
            }

        candidates = []
        for params in cv.param_grid(MODEL):
            scores = np.full(len(train), np.nan)
            for fit, valid, splits in inner_splits:
                scores[valid] = fit_predict(params, splits, x_train[fit], y_train[fit], x_train[valid])
            assert np.isfinite(scores).all()
            lesions = cv.aggregate_lesion(train_rows, scores)
            loss = log_loss(lesions["label"], lesions["prob"], labels=[0, 1])
            candidates.append((float(loss), params, lesions))
        best_loss, best_params, inner_lesions = min(candidates, key=lambda fit: fit[0])
        p = inner_lesions["prob"].to_numpy()
        labels = inner_lesions["label"].to_numpy()
        tau = specificity_floor_cut(p[labels == 0], cv.SPEC_TARGET)["tau"]
        cut = cv.cutoff_record(p, labels, tau, primary=True)

        splits, breakdown = calibration_splits(train_rows, x_train)
        scores = fit_predict(best_params, splits, x_train, y_train, features[test])
        assert np.isfinite(scores).all() and np.all((scores >= 0) & (scores <= 1))
        lesions = cv.aggregate_lesion(rows.iloc[test], scores)
        lesions["tau_spec80"] = cut["tau"]
        lesions["pred_spec80"] = (lesions["prob"] >= cut["tau"]).astype(int)
        lesion_predictions.append(lesions)
        fold_records.append({
            "outer_fold": outer,
            "train_patients": n_train_patients,
            "test_patients": n_test_patients,
            "patient_overlap": 0,
            "grouped_best_params": best_params,
            "grouped_inner_log_loss": best_loss,
            "grouped_inner_grid": [{"params": p, "lesion_log_loss": loss} for loss, p, _ in candidates],
            "grouped_spec80": cut,
            "locked_inner_partitions": inner_records,
            "outer_training_calibration_folds": breakdown,
        })
        print(f"{outer}: grouped C={best_params['C']} spec80 cut={cut['tau']:.8f}", flush=True)

    return pd.concat(lesion_predictions).set_index("lesion_key", verify_integrity=True), fold_records


def counts(rows):
    return {
        "images": int(rows["n_images"].sum()),
        "lesions": len(rows),
        "patients": int(rows["patient_id"].nunique()),
        "malignant_lesions": int(rows["label"].sum()),
        "benign_lesions": int((rows["label"] == 0).sum()),
    }


def summarize_paired(historical, grouped):
    age = historical["in_age_analysis"].to_numpy()
    cohorts = {"full": historical, "age_analysis": historical.loc[age]}
    cohorts.update({g: historical.loc[age & historical["age_group"].eq(g)] for g in ("<50", "50-64", ">=65")})
    comparisons = {}
    for name, cohort in cohorts.items():
        old = cohort["pred_spec80"].to_numpy()
        new = grouped.loc[cohort.index, "pred_spec80"].to_numpy()
        labels = cohort["label"].to_numpy()
        benign = labels == 0
        diff = grouped.loc[cohort.index, "prob"].to_numpy() - cohort["prob"].to_numpy()
        comparisons[name] = {
            "cohort": counts(cohort),
            "scores": {
                "mean_change": float(np.mean(diff)),
                "mean_absolute_change": float(np.mean(np.abs(diff))),
                "max_absolute_change": float(np.max(np.abs(diff))),
            },
            "specificity": {
                "historical_true_negative_lesions": int(np.sum(benign & (old == 0))),
                "grouped_true_negative_lesions": int(np.sum(benign & (new == 0))),
                "historical": float(np.mean(old[benign] == 0)),
                "grouped": float(np.mean(new[benign] == 0)),
            },
            "threshold_flips": {
                "total": int(np.sum(old != new)),
                "patients_with_flip": int(cohort.loc[old != new, "patient_id"].nunique()),
                "by_label": {
                    label: {
                        "negative_to_positive": int(np.sum((labels == code) & (old == 0) & (new == 1))),
                        "positive_to_negative": int(np.sum((labels == code) & (old == 1) & (new == 0))),
                    }
                    for label, code in [("benign", 0), ("malignant", 1)]
                },
            },
        }
    return comparisons


def main():
    analysis_file = cv.PAD_CACHE / "final_locked_analysis.csv"
    lesions_file = cv.PAD_CACHE / "final_locked_lesions.csv"
    feature_file = cv.FEAT_DIR / cv.FEATURE_FILES[MODEL]
    index_file = cv.FEAT_DIR / "feature_index.csv"
    oof_file = cv.PRED_DIR / "pad_oof_lesion_probs.csv"
    fold_file = cv.PRED_DIR / "pad_fold_params.json"

    rows = pd.read_csv(analysis_file, keep_default_na=False)
    features = np.load(feature_file)
    pd.testing.assert_series_equal(
        rows["img_id"], pd.read_csv(index_file, keep_default_na=False)["img_id"]
    )
    assert len(rows) == len(features) and np.isfinite(features).all()
    grouped, folds = refit_m3b(rows, features)

    historical = pd.read_csv(oof_file, keep_default_na=False, float_precision="round_trip")
    historical = historical.loc[historical["model"] == MODEL].set_index("lesion_key", verify_integrity=True)
    reference = pd.read_csv(lesions_file, keep_default_na=False).set_index("lesion_key", verify_integrity=True)
    assert set(reference.index) == set(historical.index) == set(grouped.index)
    historical, grouped = historical.loc[reference.index], grouped.loc[reference.index]
    pd.testing.assert_frame_equal(reference[MATCH], historical[MATCH])
    pd.testing.assert_frame_equal(reference[MATCH], grouped[MATCH])
    for scheme in (historical, grouped):
        np.testing.assert_array_equal(scheme["pred_spec80"], scheme["prob"] >= scheme["tau_spec80"])

    historical_folds = json.loads(fold_file.read_text(encoding="utf-8"))[MODEL]["folds"]
    historical_by_fold = {f["outer_fold"]: f for f in historical_folds}
    for fold in folds:
        outer = fold["outer_fold"]
        old, new = historical.loc[historical["outer_fold"] == outer], grouped.loc[grouped["outer_fold"] == outer]
        fold["historical_best_params"] = historical_by_fold[outer]["best_params"]
        assert old["tau_spec80"].nunique() == 1
        fold["historical_tau_spec80"] = float(old["tau_spec80"].iloc[0])
        fold["lesions"] = len(old)
        fold["threshold_flips"] = int((old["pred_spec80"] != new["pred_spec80"]).sum())

    grouped.to_csv(OUT.with_name("pad_svm_grouped_oof.csv"))
    result = {
        "model": MODEL,
        "seed": SEED,
        "software": {"python": sys.version.split()[0], "scikit_learn": sklearn.__version__},
        "inputs_sha256": {
            str(path.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (analysis_file, lesions_file, feature_file, index_file, oof_file, fold_file)
        },
        "protocol": {
            "historical": "Locked lesion OOF outputs from StandardScaler + SVC(probability=True).",
            "grouped": "Each fit uses CalibratedClassifierCV(method='sigmoid', ensemble=False) wrapping "
                       "StandardScaler + SVC(probability=False); five stratified patient-grouped folds.",
            "selection": "Locked outer and inner folds; same C grid; mean image scores by lesion; "
                         "minimize inner OOF lesion log-loss; set each primary cut on these same inner "
                         "lesions with the historical specificity floor rule (target 0.80).",
            "checked_calibration_partitions": 5 * (4 + 1) * N_CALIBRATION_FOLDS,
            "patient_overlap_across_checked_partitions": 0,
            "calibrated_estimator_fits": 5 * (4 * len(cv.param_grid(MODEL)) + 1),
            "limitation": "Workflow sensitivity comparison. The sigmoid implementation and scaling "
                          "within calibration folds also change alongside grouping.",
        },
        "paired_comparisons": summarize_paired(historical, grouped),
        "outer_folds": folds,
    }
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
