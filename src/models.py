"""Shared image classifiers and inner selection. Evaluation units differ by cohort."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42
C_GRID = (1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0)
SVM_C_GRID = (0.1, 1.0, 10.0, 50.0)


def build_estimator(model: str, params: dict):
    if model in ("M1", "M2", "M4a", "M4b"):
        clf = LogisticRegression(
            penalty="l2",
            C=params["C"],
            max_iter=4000,
            solver="lbfgs",
            random_state=SEED,
        )
    elif model == "M3a":
        clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            random_state=SEED,
            n_jobs=1,
        )
    elif model == "M3b":
        clf = SVC(
            kernel="rbf",
            C=params["C"],
            gamma="scale",
            probability=True,
            random_state=SEED,
        )
    else:
        raise ValueError(model)
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def param_grid(model: str) -> list[dict]:
    if model in ("M1", "M2", "M4a", "M4b"):
        return [{"C": c} for c in C_GRID]
    if model == "M3a":
        return [
            {"max_depth": d, "min_samples_leaf": l}
            for d in (3, 5, 8, 12)
            for l in (2, 5)
        ]
    if model == "M3b":
        return [{"C": c} for c in SVM_C_GRID]
    raise ValueError(model)


def aggregate_lesion(df_sub: pd.DataFrame, probs: np.ndarray) -> pd.DataFrame:
    tmp = pd.DataFrame({
        "lesion_key": df_sub["lesion_key"].values,
        "patient_id": df_sub["patient_id"].values,
        "label": df_sub["label"].values,
        "age_group": df_sub["age_group"].values,
        "in_age_analysis": df_sub["in_age_analysis"].values,
        "outer_fold": df_sub["outer_fold"].values,
        "prob": probs,
    })
    agg = (
        tmp.groupby("lesion_key", sort=False)
        .agg(
            patient_id=("patient_id", "first"),
            label=("label", "first"),
            age_group=("age_group", "first"),
            in_age_analysis=("in_age_analysis", "first"),
            outer_fold=("outer_fold", "first"),
            n_images=("prob", "count"),
            prob=("prob", "mean"),
        )
        .reset_index()
    )
    return agg


def select_model(model, X, y, splits, *, pad_rows=None, extra=None):
    """Retain the winning validation scores instead of fitting the same candidate twice.

    DDI minimizes the mean of four fold losses. PAD minimizes the loss of the
    pooled validation lesions after averaging the views of each lesion.
    """
    expected = np.arange(len(y))
    covered = np.concatenate([va for _, va in splits])
    np.testing.assert_array_equal(np.sort(covered), expected)
    for fit, valid in splits:
        np.testing.assert_array_equal(np.sort(np.concatenate((fit, valid))), expected)
    # Each augmentation has one matching original. It can enter only the
    # training rows for that original and never an inner validation set.
    if extra is not None:
        if X.shape != extra.shape or pad_rows is not None:
            raise ValueError("Expected one augmented feature vector per DDI training image")
        x_fit, y_fit = np.vstack((X, extra)), np.tile(y, 2)
    else:
        x_fit, y_fit = X, y
    best = None
    for params in param_grid(model):
        scores = np.full(len(y), np.nan)
        fold_losses = []
        for fit, valid in splits:
            idx = np.r_[fit, fit + len(y)] if extra is not None else fit
            estimator = build_estimator(model, params).fit(x_fit[idx], y_fit[idx])
            scores[valid] = estimator.predict_proba(X[valid])[:, 1]
            if pad_rows is None:
                fold_losses.append(log_loss(y[valid], scores[valid], labels=[0, 1]))
        if not np.isfinite(scores).all():
            raise ValueError(f"Nonfinite inner predictions for {model}")
        if pad_rows is None:
            loss = float(np.mean(fold_losses))
        else:
            lesions = aggregate_lesion(pad_rows, scores)
            loss = float(log_loss(lesions.label, lesions.prob, labels=[0, 1]))
        if best is None or loss < best[0]:
            best = loss, params, scores
    return best
