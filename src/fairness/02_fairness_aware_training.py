"""Fit reweighted, group-robust and gap-penalized logistic heads, with matched controls.

All tuning and operating-point selection use only the outer training fold.
The predictor never reads a demographic variable at test time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

from fairness import common as cm
from models import C_GRID

FAIR_C_GRID = [1e-3, 1e-2, 0.1, 1.0, 10.0]
DRO_ETA_GRID = [0.05, 0.2]
PEN_LAM_GRID = [0.2, 1.0, 3.0, 8.0]


def make_joint_weights(y: np.ndarray, grp: np.ndarray, in_fair: np.ndarray, groups: list) -> np.ndarray:
    """Balance demographic group weights within each label class without altering class prior."""
    w = np.ones(len(y), dtype=float)
    for cls in (0, 1):
        cls_fair = (y == cls) & in_fair
        n_cls_fair = int(cls_fair.sum())
        target_per_grp = n_cls_fair / float(len(groups))
        for g in groups:
            m = cls_fair & (grp == g)
            cnt = int(m.sum())
            if cnt == 0:
                raise ValueError(f"Empty class {cls} in group {g}")
            w[m] = target_per_grp / float(cnt)
    return w


def subgroup_ids(y: np.ndarray, grp: np.ndarray, in_fair: np.ndarray, groups: list) -> np.ndarray:
    """Map (group, label) to 0..5; excluded PAD rows get -1."""
    sg = np.full(len(y), -1, dtype=int)
    idx = 0
    for g in groups:
        for cls in (0, 1):
            sg[(in_fair) & (grp == g) & (y == cls)] = idx
            idx += 1
    return sg


def fit_torch_fair_logreg(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sg_tr: np.ndarray,
    grp_tr: np.ndarray,
    in_fair_tr: np.ndarray,
    mode: str,
    C: float,
    param2: float,  # eta_q for dro, lam for penalty
    groups: list,
) -> tuple[StandardScaler, np.ndarray, float]:
    """Fit L2-regularized linear logistic model with Group DRO or gap penalty."""
    torch.manual_seed(cm.SEED)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_tr)
    Xt = torch.tensor(Xs, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.float32)
    sgt = torch.tensor(sg_tr, dtype=torch.long)

    n, d = Xs.shape
    w = torch.zeros(d, dtype=torch.float32, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.015)

    q = torch.ones(6, dtype=torch.float32) / 6.0
    l2_coef = 1.0 / (2.0 * C * n)

    if mode == "penalty_ddi":
        m_dark = torch.tensor((in_fair_tr) & (y_tr == 1) & (grp_tr == 56), dtype=torch.bool)
        m_light = torch.tensor((in_fair_tr) & (y_tr == 1) & (grp_tr == 12), dtype=torch.bool)
    elif mode == "penalty_pad":
        ben_masks = [
            torch.tensor((in_fair_tr) & (y_tr == 0) & (grp_tr == g), dtype=torch.bool)
            for g in groups
        ]

    sg_masks = [sgt == s for s in range(6)]
    valid_sgs = list(range(6))
    if not all(bool(m.any()) for m in sg_masks):
        raise ValueError("Each fit requires six nonempty group-by-label strata")
    included = sgt >= 0

    steps = 300
    for _ in range(steps):
        opt.zero_grad()
        logits = Xt @ w + b
        bce = F.binary_cross_entropy_with_logits(logits, yt, reduction="none")

        if mode == "pooled":
            obj = bce[included].mean()
        elif mode == "fixed":
            obj = torch.stack([bce[m].mean() for m in sg_masks]).mean()
        elif mode == "dro":
            sg_losses = torch.stack([bce[sg_masks[s]].mean() for s in valid_sgs])
            with torch.no_grad():
                for idx_s, s in enumerate(valid_sgs):
                    q[s] = q[s] * torch.exp(param2 * sg_losses[idx_s])
                q_valid = q[valid_sgs]
                q[valid_sgs] = q_valid / q_valid.sum()
            obj = (q[valid_sgs] * sg_losses).sum()
        elif mode == "penalty_ddi":
            probs = torch.sigmoid(logits)
            gap = probs[m_dark].mean() - probs[m_light].mean()
            obj = bce.mean() + param2 * (gap ** 2)
        elif mode == "penalty_pad":
            probs = torch.sigmoid(logits)
            means = torch.stack([probs[mk].mean() for mk in ben_masks])
            obj = bce.mean() + param2 * torch.var(means, unbiased=False)
        else:
            raise ValueError(mode)

        loss = obj + l2_coef * torch.sum(w * w)
        loss.backward()
        opt.step()

    return scaler, w.detach().numpy(), float(b.detach().item())


def predict_torch_linear(scaler: StandardScaler, w: np.ndarray, b: float, X: np.ndarray) -> np.ndarray:
    Xs = scaler.transform(X)
    z = np.clip(Xs @ w + b, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def inner_loss(
    p_inner_img: np.ndarray,
    y_tr: np.ndarray,
    sg_tr: np.ndarray,
    dataset: str,
    df_tr: pd.DataFrame | None = None,
) -> tuple[float, tuple[np.ndarray, np.ndarray]]:
    """Score a candidate and keep the evaluation-unit predictions for the cutoff."""
    if dataset == "PAD":
        les_in = cm.aggregate_pad_lesions(df_tr, p_inner_img)
        p_eval = les_in["prob"].to_numpy()
        y_eval = les_in["label"].to_numpy()
        # subgroup at lesion level
        sg_eval = subgroup_ids(
            y_eval, les_in["age_group"].to_numpy(),
            les_in["in_age_analysis"].to_numpy(), ["<50", "50-64", ">=65"]
        )
    else:
        p_eval, y_eval, sg_eval = p_inner_img, y_tr, sg_tr

    overall_ll = float(log_loss(y_eval, np.clip(p_eval, 1e-7, 1 - 1e-7), labels=[0, 1]))
    sg_lls = []
    for s in range(6):
        m = sg_eval == s
        if m.sum() > 0:
            y_s = y_eval[m]
            p_s = np.clip(p_eval[m], 1e-7, 1 - 1e-7)
            ll = float(-np.mean(y_s * np.log(p_s) + (1 - y_s) * np.log(1 - p_s)))
            sg_lls.append(ll)
    assert len(sg_lls) == 6
    return (overall_ll + max(sg_lls)) / 2, (p_eval, y_eval)


def fit_intervention(method, X, y, group, eligible, groups, splits, X_test, rows=None):
    """Tune a training strategy using only this outer training set.

    The pooled and fixed-group controls use the DRO optimizer, training mask,
    regularization grid, selection criterion and cutoff rule.
    """
    dataset = "DDI" if rows is None else "PAD"
    subgroup = subgroup_ids(y, group, eligible, groups)
    if method == "A1_Reweight":
        configs = [{"C": c} for c in C_GRID]
    elif method == "A2_GroupDRO":
        configs = [{"C": c, "eta": t} for c in FAIR_C_GRID for t in DRO_ETA_GRID]
    elif method == "A3_GapPenalty":
        configs = [{"C": c, "lam": t} for c in FAIR_C_GRID for t in PEN_LAM_GRID]
    elif method in ("pooled", "fixed"):
        configs = [{"C": c} for c in FAIR_C_GRID]
    else:
        raise ValueError(method)

    def predict(cfg, tr, test):
        c = cfg["C"]
        if method == "A1_Reweight":
            sc = StandardScaler()
            weights = make_joint_weights(y[tr], group[tr], eligible[tr], groups)
            clf = LogisticRegression(C=c, max_iter=4000, solver="lbfgs", random_state=cm.SEED)
            clf.fit(sc.fit_transform(X[tr]), y[tr], sample_weight=weights)
            return clf.predict_proba(sc.transform(test))[:, 1]
        if method == "A2_GroupDRO":
            mode, param = "dro", cfg["eta"]
        elif method == "A3_GapPenalty":
            mode, param = "penalty_" + dataset.lower(), cfg["lam"]
        else:
            mode, param = method, 0.
        scaler, w, b = fit_torch_fair_logreg(
            X[tr], y[tr], subgroup[tr], group[tr], eligible[tr], mode, c, param, groups)
        return predict_torch_linear(scaler, w, b, test)

    best = float("inf")
    for cfg in configs:
        pin = np.full(len(y), np.nan)
        for tr, va in splits:
            pin[va] = predict(cfg, tr, X[va])
        score, evaluated = inner_loss(pin, y, subgroup, dataset, rows)
        if score < best:
            best, chosen, selected = score, cfg, evaluated
    return predict(chosen, slice(None), X_test), chosen, selected
