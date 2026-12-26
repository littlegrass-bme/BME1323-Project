"""Patient-level PAD partitions. The inner split sees the outer training set only."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_OUTER, N_INNER = 5, 4


def band(age):
    return "<50" if age < 50 else ("50-64" if age < 65 else ">=65")


def patients_from_images(rows):
    patients = rows.groupby("patient_id").agg(
        age=("patient_age", "max"), has_malignant=("label", "max"), minimum=("label", "min")
    ).reset_index()
    patients["has_benign"] = 1 - patients.pop("minimum")
    patients["age_group"] = patients.age.map(band)
    return patients


def balance_folds(patients: pd.DataFrame, n_folds: int, seed: int) -> pd.Series:
    """Random-order round robin within age by patient outcome-composition strata."""
    rng = np.random.RandomState(seed)
    strata = (patients["age_group"] + "|" + patients["has_malignant"].astype(str)
              + "|" + patients["has_benign"].astype(str))
    result = np.empty(len(patients), dtype=object)
    for key in sorted(strata.unique()):
        order = rng.permutation(np.flatnonzero(strata == key))
        offset = rng.randint(n_folds)
        result[order] = [f"fold{(j + offset) % n_folds}" for j in range(len(order))]
    return pd.Series(result, index=patients.index)


def build_inner(patients: pd.DataFrame, seed: int = SEED + 1) -> pd.DataFrame:
    """Return one row per training patient per outer fit, keyed by the held-out fold."""
    parts = []
    for fold in sorted(patients.outer_fold.unique()):
        training = patients.loc[patients.outer_fold != fold].sort_values("patient_id")
        inner = balance_folds(training, N_INNER, seed)
        parts.append(training[["patient_id"]].assign(held_out_fold=fold, inner_fold=inner))
    return pd.concat(parts, ignore_index=True)


def outer_splits(rows: pd.DataFrame, cache: Path):
    """Yield global outer and train-local inner row indices in the input's own order."""
    inner = pd.read_csv(cache / "inner_assignments.csv", keep_default_na=False)
    return partitions(rows, inner)


def partitions(rows, inner):
    """Use patient keys. Image order may change without changing assignments."""
    manifest = inner.set_index(["held_out_fold", "patient_id"], verify_integrity=True).inner_fold
    outer = sorted(rows.outer_fold.unique())
    if (len(outer) != N_OUTER or len(manifest) != (N_OUTER - 1) * rows.patient_id.nunique()
            or rows.groupby("patient_id").outer_fold.nunique().max() != 1):
        raise ValueError("Invalid patient-level outer partition or inner manifest size")
    for held in outer:
        train = np.flatnonzero(rows.outer_fold != held)
        test = np.flatnonzero(rows.outer_fold == held)
        ids = rows.iloc[train].patient_id
        by_id = manifest.loc[held]
        if (set(by_id.index) != set(ids) or set(by_id) != {f"fold{j}" for j in range(N_INNER)}):
            raise ValueError(f"Wrong training patients or inner fold labels for {held}")
        labels = ids.map(by_id).to_numpy()
        splits = [(np.flatnonzero(labels != k), np.flatnonzero(labels == k)) for k in sorted(set(labels))]
        yield held, train, test, splits
