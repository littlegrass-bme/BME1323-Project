"""03_demographic_and_feature_fusion.py

Two controlled experiments on the locked 5x4 nested CV splits:
1. Demographic-aware classification & shortcut audit:
   - D0: Image-only reference from the main analysis
   - D1: Demographics only (quantifies shortcut predictability)
   - D2: Image + ground-truth demographics (block-scaled, inner CV tuned)
   - D3 (DDI only): Image + cross-fitted automatic skin-tone probabilities
     (trained on frozen ResNet50 inside inner folds; evaluated on ground-truth FST)
   - D4: In-fold PCA(32) + regularized demographic interaction terms
2. Traditional (M2: 36-d color+contrast) + Deep (M4a/M4b) block-normalized fusion.

All hyper-parameters, block weights, PCA projections, FST detectors, and 80%-spec
thresholds are fitted strictly inside training folds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from fairness import common as cm
from models import C_GRID

ALPHA_GRID = [0.1, 0.3, 1.0]
FUSION_ALPHA_GRID = [0.2, 0.5, 1.0]


def make_ddi_demo(tone: np.ndarray) -> np.ndarray:
    return np.column_stack([(tone == 12), (tone == 34), (tone == 56)]).astype(float)


def make_pad_demo(df: pd.DataFrame) -> np.ndarray:
    ag = df["age_group"].to_numpy()
    return np.column_stack([
        df["patient_age"].to_numpy(dtype=float),
        (ag == "<50").astype(float),
        (ag == "50-64").astype(float),
        (ag == ">=65").astype(float),
    ])


def block_concat(X1: np.ndarray, X2: np.ndarray, sc1: StandardScaler | None,
                 sc2: StandardScaler | None, fit: bool):
    if fit:
        sc1 = StandardScaler()
        sc2 = StandardScaler()
        Z1 = sc1.fit_transform(X1)
        Z2 = sc2.fit_transform(X2)
    else:
        Z1 = sc1.transform(X1)
        Z2 = sc2.transform(X2)
    Z1n = Z1 / np.sqrt(Z1.shape[1])
    Z2n = Z2 / np.sqrt(Z2.shape[1])
    return np.hstack([Z1n, Z2n]), sc1, sc2


def build_interaction_features(
    X_img: np.ndarray, X_demo: np.ndarray, sc_img: StandardScaler | None,
    sc_demo: StandardScaler | None, pca: PCA | None, gamma: float, fit: bool,
    demo_onehot_cols: slice
) -> tuple[np.ndarray, StandardScaler, StandardScaler, PCA]:
    if fit:
        sc_img = StandardScaler()
        sc_demo = StandardScaler()
        pca = PCA(n_components=32, random_state=cm.SEED)
        Zi = sc_img.fit_transform(X_img)
        Zd = sc_demo.fit_transform(X_demo)
        Zp = pca.fit_transform(Zi)
        # Fit this scalar once. Transforming a single test case or any batch
        # must give the same interaction features for that case.
        pca.interaction_scale_ = np.sqrt(Zp.shape[1]) * (Zp.std() + 1e-8)
    else:
        Zi = sc_img.transform(X_img)
        Zd = sc_demo.transform(X_demo)
        Zp = pca.transform(Zi)

    Zp_n = Zp / pca.interaction_scale_
    oh = X_demo[:, demo_onehot_cols]
    inters = [Zp_n * oh[:, j:j + 1] for j in range(oh.shape[1])]
    Z_inter = np.hstack(inters) * gamma
    X_out = np.hstack([
        Zi / np.sqrt(Zi.shape[1]),
        (Zd / np.sqrt(Zd.shape[1])) * 0.3,
        Z_inter,
    ])
    return X_out, sc_img, sc_demo, pca


def block_cv(X, y, test, splits, *, extra=None, extra_test=None, grid=(1.,), rows=None,
             interaction=False, cross_fitted=None):
    """Compare block weights and C using the same training-only transforms.

    With no extra block, fit a standard logistic model on X alone. For D3 the
    FST features of each inner train/validation pair are themselves cross-fitted.
    """
    one_hot = slice(0, 3) if rows is None else slice(1, 4)
    configs = {(a, c): np.full(len(y), np.nan) for a in grid for c in C_GRID}

    def features(train, valid, z, v):
        if z is None:
            scaler = StandardScaler()
            return scaler.fit_transform(train), scaler.transform(valid), train.shape[1]
        if interaction:
            a, si, sd, pca = build_interaction_features(train, z, None, None, None, 1., True, one_hot)
            b, _, _, _ = build_interaction_features(valid, v, si, sd, pca, 1., False, one_hot)
            return a, b, train.shape[1] + z.shape[1]
        a, si, sd = block_concat(train, z, None, None, True)
        b, _, _ = block_concat(valid, v, si, sd, False)
        return a, b, train.shape[1]

    def fit(a, labels, b, c):
        clf = LogisticRegression(C=c, max_iter=4000, random_state=cm.SEED)
        return clf.fit(a, labels).predict_proba(b)[:, 1]

    if cross_fitted is None:
        cross_fitted = [(tr, va, None if extra is None else extra[tr],
                         None if extra is None else extra[va]) for tr, va in splits]
    for tr, va, z, v in cross_fitted:
        a, b, start = features(X[tr], X[va], z, v)
        orig_a, orig_b = a[:, start:].copy(), b[:, start:].copy()
        for scale in grid:
            a[:, start:] = orig_a * scale
            b[:, start:] = orig_b * scale
            for c in C_GRID:
                configs[scale, c][va] = fit(a, y[tr], b, c)
    best_loss = float("inf")
    for config, pin in configs.items():
        if rows is None:
            p_eval, y_eval = pin, y
        else:
            lesions = cm.aggregate_pad_lesions(rows, pin)
            p_eval, y_eval = lesions.prob.to_numpy(), lesions.label.to_numpy()
        loss = log_loss(y_eval, p_eval, labels=[0, 1])
        if loss < best_loss:
            best_loss, best, scores = loss, config, (p_eval, y_eval)
    scale, c = best
    a, b, start = features(X, test, extra, extra_test)
    a[:, start:] *= scale
    b[:, start:] *= scale
    return fit(a, y, b, c), scores, {"multiplier": scale, "C": c}


def crossfit_ddi_fst(X_tr: np.ndarray, tone_tr: np.ndarray,
                     inner_splits: list, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Tune a three-class FST predictor on inner folds."""
    classes = np.array([12, 34, 56])
    best_ll = float("inf")
    for c in [0.01, 0.1, 1.0, 10.0]:
        pin = np.full((len(X_tr), 3), np.nan)
        for itr, iva in inner_splits:
            sc = StandardScaler()
            clf = LogisticRegression(penalty="l2", C=c, max_iter=2000, random_state=cm.SEED)
            clf.fit(sc.fit_transform(X_tr[itr]), tone_tr[itr])
            pin[iva] = clf.predict_proba(sc.transform(X_tr[iva]))
        ll = float(log_loss(tone_tr, pin, labels=classes))  # sklearn clips internally
        if ll < best_ll:
            best_ll, best_c, best_pin = ll, c, pin

    sc_f = StandardScaler()
    clf_f = LogisticRegression(penalty="l2", C=best_c, max_iter=2000, random_state=cm.SEED)
    clf_f.fit(sc_f.fit_transform(X_tr), tone_tr)
    p_te = clf_f.predict_proba(sc_f.transform(X_te))
    return best_pin, p_te, {"best_C": best_c, "inner_fst_logloss": best_ll}


def nested_fst_features(X, tone, y, inner_splits):
    """Build new first-stage features *inside* each second-stage training fold."""
    blocks = []
    for itr, iva in inner_splits:
        strata = 2 * tone[itr] + y[itr]
        cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=cm.SEED)
        subfolds = list(cv.split(X[itr], strata))
        # AutoFST tuning and cross-fitting here never use the second-stage
        # validation rows, even as labels for a different training row.
        train, valid, _ = crossfit_ddi_fst(X[itr], tone[itr], subfolds, X[iva])
        blocks.append((itr, iva, train, valid))
    return blocks


def ddi_demographic_predictions(ddi):
    """D1–D4 for DDI. Fit a separate FST predictor inside each D3 split."""
    image, tone, y = ddi["feats"]["M4a"], ddi["group"], ddi["y"]
    demo = make_ddi_demo(tone)
    parts = []
    for arm in ("D1_DemoOnly", "D2_ImagePlusTrueFST", "D3_ImagePlusAutoFST", "D4_PCAInteraction"):
        for fold, tr, te, splits in ddi["outer_splits"]:
            if arm == "D1_DemoOnly":
                p, scores, cfg = block_cv(demo[tr], y[tr], demo[te], splits)
            else:
                z, v, nested = demo[tr], demo[te], None
                if arm == "D3_ImagePlusAutoFST":
                    z, v, _ = crossfit_ddi_fst(image[tr], tone[tr], splits, image[te])
                    nested = nested_fst_features(image[tr], tone[tr], y[tr], splits)
                p, scores, cfg = block_cv(
                    image[tr], y[tr], image[te], splits, extra=z, extra_test=v, grid=ALPHA_GRID,
                    interaction=arm == "D4_PCAInteraction", cross_fitted=nested)
            cut = cm.primary_cut(*scores)
            part = ddi["meta"].iloc[te][["DDI_ID", "skin_tone", "malignant"]]
            parts.append(part.assign(arm=arm, outer_fold=fold, prob=p, cutoff=cut, **cfg,
                                     pred_spec80=(p >= cut).astype(int)))
    return pd.concat(parts, ignore_index=True)


def pad_demographic_predictions(pad, features):
    """D1 once, D2 and D4 for each encoder. Tune and threshold at lesion level."""
    df, y = pad["df"], pad["y_img"]
    arms = [(None, "D1_AgeOnly")] + [
        (m, m + "_" + arm) for m in ("M4a", "M4b") for arm in ("D2_ImagePlusAge", "D4_PCAInteraction")
    ]
    parts = []
    for model, arm in arms:
        for fold, tr, te, splits in pad["outer_splits"]:
            rows = df.iloc[tr].reset_index(drop=True)
            if model is None:
                p, scores, cfg = block_cv(features[tr], y[tr], features[te], splits, rows=rows)
            else:
                image = pad["feats"][model]
                p, scores, cfg = block_cv(
                    image[tr], y[tr], image[te], splits, extra=features[tr], extra_test=features[te],
                    grid=ALPHA_GRID, rows=rows, interaction=arm.endswith("D4_PCAInteraction"))
            cut = cm.primary_cut(*scores)
            part = cm.aggregate_pad_lesions(df.iloc[te], p)
            parts.append(part.assign(arm=arm, outer_fold=fold, cutoff=cut, **cfg,
                                     pred_spec80=(part.prob >= cut).astype(int)))
    return pd.concat(parts, ignore_index=True)
