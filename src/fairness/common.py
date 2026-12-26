"""Reconstruct training partitions, read cached features and select primary cutoffs."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pad_folds import outer_splits as pad_partitions
from models import aggregate_lesion as aggregate_pad_lesions  # noqa: F401
from thresholds import specificity_floor_cut

SEED = 42


def load_ddi_bundle() -> dict:
    """Load exact locked 651-image DDI sample, cached features, and 5x4 splits."""
    man = pd.read_csv(ROOT / "outputs" / "ddi" / "predictions" / "inclusion_manifest.csv")
    man["included"] = man["included"].astype(str).str.lower().isin(["true", "1"])
    man["malignant"] = man["malignant"].astype(str).str.lower().isin(["true", "1"])
    inc = man[man["included"]].reset_index(drop=True)
    assert len(inc) == 651

    key = pd.read_csv(ROOT / "cache" / "feature_ids.csv")
    row_of = {int(v): i for i, v in enumerate(key["DDI_ID"].astype(int))}
    cache_rows = np.array([row_of[int(v)] for v in inc["DDI_ID"].astype(int)], dtype=int)

    feats = {
        "M1": np.load(ROOT / "cache" / "m1_features.npy")[cache_rows],
        "M2": np.load(ROOT / "cache" / "m2_features.npy")[cache_rows],
        "M4a": np.load(ROOT / "cache" / "resnet50_features.npy")[cache_rows],
        "M4b": np.load(ROOT / "cache" / "vit_b16_features.npy")[cache_rows],
    }
    y = inc["malignant"].to_numpy().astype(int)
    tone = inc["skin_tone"].to_numpy().astype(int)
    strat = np.array([f"{t}_{bool(m)}" for t, m in zip(tone, y)])

    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    outer_splits = []
    for k, (tr_idx, te_idx) in enumerate(outer.split(feats["M1"], strat), start=1):
        inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
        inner_splits = list(inner.split(tr_idx, strat[tr_idx]))
        outer_splits.append((k, tr_idx, te_idx, inner_splits))

    return {
        "meta": inc, "y": y, "group": tone, "strat": strat,
        "feats": feats, "outer_splits": outer_splits,
        "groups": [12, 34, 56], "group_labels": {12: "FST I-II", 34: "FST III-IV", 56: "FST V-VI"},
    }


def load_pad_bundle() -> dict:
    """Load exact locked 1546-image / 1236-lesion PAD data, features, and folds."""
    df = pd.read_csv(ROOT / "cache" / "padufes" / "final_locked_analysis.csv", keep_default_na=False)
    df["label"] = df["label"].astype(int)
    df["in_age_analysis"] = df["in_age_analysis"].astype(str) == "True"
    df["patient_age"] = df["patient_age"].astype(float)
    assert len(df) == 1546

    idx_df = pd.read_csv(ROOT / "cache" / "padufes" / "features" / "feature_index.csv", keep_default_na=False)
    assert np.array_equal(df["img_id"].values, idx_df["img_id"].values)

    fdir = ROOT / "cache" / "padufes" / "features"
    feats = {
        "M1": np.load(fdir / "m1_features.npy"),
        "M2": np.load(fdir / "m2_features.npy"),
        "M4a": np.load(fdir / "resnet50_features.npy"),
        "M4b": np.load(fdir / "vit_b16_features.npy"),
    }

    les_ref = pd.read_csv(ROOT / "cache" / "padufes" / "final_locked_lesions.csv", keep_default_na=False)
    les_ref["label"] = les_ref["label"].astype(int)
    les_ref["in_age_analysis"] = les_ref["in_age_analysis"].astype(str) == "True"
    assert len(les_ref) == 1236

    outer_splits = list(pad_partitions(df, ROOT / "cache" / "padufes"))

    return {
        "df": df, "les_ref": les_ref, "y_img": df["label"].to_numpy(),
        "feats": feats, "outer_splits": outer_splits,
        "groups": ["<50", "50-64", ">=65"],
    }


def primary_cut(p: np.ndarray, y: np.ndarray) -> float:
    """Use the benign inner scores only, with p >= cut classified as positive."""
    return specificity_floor_cut(p[y == 0], 0.80)["tau"]


def ece_and_bias(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        if i < n_bins - 1:
            msk = (p >= bins[i]) & (p < bins[i + 1])
        else:
            msk = (p >= bins[i]) & (p <= bins[i + 1])
        cnt = int(msk.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(p[msk].mean()) - float(y[msk].mean()))
    bias = float(p.mean() - y.mean())
    return float(ece), bias
