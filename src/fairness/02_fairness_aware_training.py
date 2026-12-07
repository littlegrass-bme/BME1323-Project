"""02_fairness_aware_training.py

Fairness-aware training comparison (no demographic inputs at test time):
- A0: Baseline ERM (L2 Logistic Regression)
- A1: Joint Group x Label Reweighting (preserves natural overall class prior)
- A2: Group DRO (Sagawa et al. 2020 exponentiated-gradient over 6 subgroups)
- A3: Differentiable Fairness Gap Penalty (Lin et al. 2023-inspired relaxed
      parity penalty on malignant dark-vs-light probs for DDI, and benign
      across-age variance for PAD)

Evaluated on:
- DDI (n=651): M2 (36-d), M4a (2048-d)
- PAD (1546 imgs -> 1236 lesions): M4a (2048-d), M4b (768-d)

All hyper-parameters and 80%-specificity thresholds are chosen strictly inside
the 4-fold inner CV of each outer training fold.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

warnings.filterwarnings("ignore", category=ConvergenceWarning)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "fairness"))
import common as cm  # noqa: E402

PRED_DIR = ROOT / "outputs" / "fairness" / "predictions"
TAB_DIR = ROOT / "outputs" / "fairness" / "tables"
PRED_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

C_GRID = [1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0]
DRO_C_GRID = [1e-3, 1e-2, 0.1, 1.0, 10.0]
DRO_ETA_GRID = [0.05, 0.2]
PEN_C_GRID = [1e-3, 1e-2, 0.1, 1.0, 10.0]
PEN_LAM_GRID = [0.2, 1.0, 3.0, 8.0]


def make_joint_weights(y: np.ndarray, grp: np.ndarray, in_fair: np.ndarray, groups: list) -> np.ndarray:
    """Balance demographic group weights within each label class without altering class prior."""
    w = np.ones(len(y), dtype=float)
    for cls in (0, 1):
        cls_fair = (y == cls) & in_fair
        n_cls_fair = int(cls_fair.sum())
        if n_cls_fair == 0:
            continue
        target_per_grp = n_cls_fair / float(len(groups))
        for g in groups:
            m = cls_fair & (grp == g)
            cnt = int(m.sum())
            if cnt > 0:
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
    mode: str,  # "dro" or "penalty_ddi" or "penalty_pad"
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
    valid_sgs = [s for s in range(6) if bool(sg_masks[s].any())]

    steps = 300
    for _ in range(steps):
        opt.zero_grad()
        logits = Xt @ w + b
        bce = F.binary_cross_entropy_with_logits(logits, yt, reduction="none")

        if mode == "dro":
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


def eval_inner_score_and_calibrate(
    p_inner_img: np.ndarray,
    y_tr: np.ndarray,
    sg_tr: np.ndarray,
    dataset: str,
    df_tr: pd.DataFrame | None = None,
) -> tuple[float, float, dict]:
    """Compute overall + worst-subgroup inner log-loss and calibrate thresholds."""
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
    worst_ll = max(sg_lls) if sg_lls else overall_ll
    cal = cm.calibrate_operating_points(p_eval, y_eval)
    return overall_ll, worst_ll, cal


def run_ddi_fairness_training(ddi: dict) -> dict:
    y = ddi["y"]
    grp = ddi["group"]
    in_fair = np.ones(len(y), dtype=bool)
    groups = ddi["groups"]
    sg_all = subgroup_ids(y, grp, in_fair, groups)

    preds = {}
    configs = {}
    oof_rows = []

    for feat_name in ("M2", "M4a"):
        X = ddi["feats"][feat_name]
        for method in ("A0_ERM", "A1_Reweight", "A2_GroupDRO", "A3_GapPenalty"):
            key = f"{feat_name}_{method}"
            probs = np.full(len(y), np.nan)
            pred80 = np.zeros(len(y), dtype=int)
            pred_sens80 = np.zeros(len(y), dtype=int)
            pred_acc = np.zeros(len(y), dtype=int)
            fold_info = []

            for k, tr_idx, te_idx, inner_splits in ddi["outer_splits"]:
                X_tr, y_tr = X[tr_idx], y[tr_idx]
                X_te = X[te_idx]
                grp_tr, sg_tr, inf_tr = grp[tr_idx], sg_all[tr_idx], in_fair[tr_idx]

                if method in ("A0_ERM", "A1_Reweight"):
                    best_score, best_cfg, best_pin = float("inf"), None, None
                    for c in C_GRID:
                        p_in = np.full(len(tr_idx), np.nan)
                        for itr, iva in inner_splits:
                            sc = StandardScaler()
                            X_itr = sc.fit_transform(X_tr[itr])
                            X_iva = sc.transform(X_tr[iva])
                            sw = None
                            if method == "A1_Reweight":
                                sw = make_joint_weights(y_tr[itr], grp_tr[itr], inf_tr[itr], groups)
                            clf = LogisticRegression(penalty="l2", C=c, max_iter=4000, solver="lbfgs", random_state=cm.SEED)
                            clf.fit(X_itr, y_tr[itr], sample_weight=sw)
                            p_in[iva] = clf.predict_proba(X_iva)[:, 1]
                        oll, wll, _ = eval_inner_score_and_calibrate(p_in, y_tr, sg_tr, "DDI")
                        score = oll if method == "A0_ERM" else (0.5 * oll + 0.5 * wll)
                        if score < best_score:
                            best_score, best_cfg, best_pin = score, {"C": c}, p_in
                    _, _, cal = eval_inner_score_and_calibrate(best_pin, y_tr, sg_tr, "DDI")
                    sc_full = StandardScaler()
                    sw_full = make_joint_weights(y_tr, grp_tr, inf_tr, groups) if method == "A1_Reweight" else None
                    clf_full = LogisticRegression(penalty="l2", C=best_cfg["C"], max_iter=4000, solver="lbfgs", random_state=cm.SEED)
                    clf_full.fit(sc_full.fit_transform(X_tr), y_tr, sample_weight=sw_full)
                    p_te = clf_full.predict_proba(sc_full.transform(X_te))[:, 1]

                elif method == "A2_GroupDRO":
                    best_score, best_cfg, best_pin = float("inf"), None, None
                    for c in DRO_C_GRID:
                        for eta in DRO_ETA_GRID:
                            p_in = np.full(len(tr_idx), np.nan)
                            for itr, iva in inner_splits:
                                sc, w, b = fit_torch_fair_logreg(
                                    X_tr[itr], y_tr[itr], sg_tr[itr], grp_tr[itr], inf_tr[itr],
                                    "dro", c, eta, groups
                                )
                                p_in[iva] = predict_torch_linear(sc, w, b, X_tr[iva])
                            oll, wll, _ = eval_inner_score_and_calibrate(p_in, y_tr, sg_tr, "DDI")
                            score = 0.5 * oll + 0.5 * wll
                            if score < best_score:
                                best_score, best_cfg, best_pin = score, {"C": c, "eta": eta}, p_in
                    _, _, cal = eval_inner_score_and_calibrate(best_pin, y_tr, sg_tr, "DDI")
                    sc_f, w_f, b_f = fit_torch_fair_logreg(
                        X_tr, y_tr, sg_tr, grp_tr, inf_tr, "dro", best_cfg["C"], best_cfg["eta"], groups
                    )
                    p_te = predict_torch_linear(sc_f, w_f, b_f, X_te)

                else:  # A3_GapPenalty
                    best_score, best_cfg, best_pin = float("inf"), None, None
                    for c in PEN_C_GRID:
                        for lam in PEN_LAM_GRID:
                            p_in = np.full(len(tr_idx), np.nan)
                            for itr, iva in inner_splits:
                                sc, w, b = fit_torch_fair_logreg(
                                    X_tr[itr], y_tr[itr], sg_tr[itr], grp_tr[itr], inf_tr[itr],
                                    "penalty_ddi", c, lam, groups
                                )
                                p_in[iva] = predict_torch_linear(sc, w, b, X_tr[iva])
                            oll, wll, _ = eval_inner_score_and_calibrate(p_in, y_tr, sg_tr, "DDI")
                            score = 0.5 * oll + 0.5 * wll
                            if score < best_score:
                                best_score, best_cfg, best_pin = score, {"C": c, "lam": lam}, p_in
                    _, _, cal = eval_inner_score_and_calibrate(best_pin, y_tr, sg_tr, "DDI")
                    sc_f, w_f, b_f = fit_torch_fair_logreg(
                        X_tr, y_tr, sg_tr, grp_tr, inf_tr, "penalty_ddi", best_cfg["C"], best_cfg["lam"], groups
                    )
                    p_te = predict_torch_linear(sc_f, w_f, b_f, X_te)

                probs[te_idx] = p_te
                pred80[te_idx] = (p_te >= cal["tau_spec80"]).astype(int)
                pred_sens80[te_idx] = (p_te >= cal["tau_sens80"]).astype(int)
                pred_acc[te_idx] = (p_te >= cal["tau_acc"]).astype(int)
                fold_info.append({"fold": k, "cfg": best_cfg, "tau80": round(cal["tau_spec80"], 5)})

            preds[key] = (probs, pred80)
            configs[key] = fold_info
            for idx_i in range(len(y)):
                oof_rows.append({
                    "key": key, "DDI_ID": int(ddi["meta"].loc[idx_i, "DDI_ID"]),
                    "skin_tone": int(grp[idx_i]), "malignant": int(y[idx_i]),
                    "prob": float(probs[idx_i]), "pred_spec80": int(pred80[idx_i]),
                    "pred_sens80": int(pred_sens80[idx_i]), "pred_acc": int(pred_acc[idx_i]),
                })
            print(f"  DDI {key}: sens={np.mean(pred80[y==1]):.3f} spec={np.mean(pred80[y==0]==0):.3f} auc={cm.fast_auc(y, probs):.3f}")

    pd.DataFrame(oof_rows).to_csv(PRED_DIR / "ddi_fair_training_oof.csv", index=False, encoding="utf-8")

    boot_idx = cm.make_ddi_boot_indices(ddi["strat"], cm.N_BOOT, cm.SEED)
    cmps = [
        (f"{feat}_{meth} vs {feat}_A0_ERM", f"{feat}_{meth}", f"{feat}_A0_ERM")
        for feat in ("M2", "M4a")
        for meth in ("A1_Reweight", "A2_GroupDRO", "A3_GapPenalty")
    ]
    res = cm.summarize_dataset_eval(
        y=y, group_arr=grp, in_fair_mask=in_fair,
        groups=groups, hi_grp=56, lo_grp=12,
        primary_metric="sens", boot_indices=boot_idx,
        preds=preds, comparisons=cmps,
    )
    res["configs"] = configs
    return res


def run_pad_fairness_training(pad: dict) -> dict:
    df = pad["df"]
    les_ref = pad["les_ref"]
    y_img = pad["y_img"]
    grp_img = df["age_group"].to_numpy()
    in_fair_img = df["in_age_analysis"].to_numpy()
    groups = pad["groups"]
    sg_all = subgroup_ids(y_img, grp_img, in_fair_img, groups)

    preds = {}
    configs = {}
    oof_les_parts = []

    for feat_name in ("M4a", "M4b"):
        X = pad["feats"][feat_name]
        for method in ("A0_ERM", "A1_Reweight", "A2_GroupDRO", "A3_GapPenalty"):
            key = f"{feat_name}_{method}"
            les_parts = []
            fold_info = []

            for of, tr_idx, te_idx, inner_splits in pad["outer_splits"]:
                df_tr = df.iloc[tr_idx].reset_index(drop=True)
                df_te = df.iloc[te_idx].reset_index(drop=True)
                X_tr, y_tr = X[tr_idx], y_img[tr_idx]
                X_te = X[te_idx]
                grp_tr, sg_tr, inf_tr = grp_img[tr_idx], sg_all[tr_idx], in_fair_img[tr_idx]

                if method in ("A0_ERM", "A1_Reweight"):
                    best_score, best_cfg, best_pin = float("inf"), None, None
                    for c in C_GRID:
                        p_in = np.full(len(tr_idx), np.nan)
                        for itr, iva in inner_splits:
                            sc = StandardScaler()
                            X_itr = sc.fit_transform(X_tr[itr])
                            X_iva = sc.transform(X_tr[iva])
                            sw = make_joint_weights(y_tr[itr], grp_tr[itr], inf_tr[itr], groups) if method == "A1_Reweight" else None
                            clf = LogisticRegression(penalty="l2", C=c, max_iter=4000, solver="lbfgs", random_state=cm.SEED)
                            clf.fit(X_itr, y_tr[itr], sample_weight=sw)
                            p_in[iva] = clf.predict_proba(X_iva)[:, 1]
                        oll, wll, _ = eval_inner_score_and_calibrate(p_in, y_tr, sg_tr, "PAD", df_tr)
                        score = oll if method == "A0_ERM" else (0.5 * oll + 0.5 * wll)
                        if score < best_score:
                            best_score, best_cfg, best_pin = score, {"C": c}, p_in
                    _, _, cal = eval_inner_score_and_calibrate(best_pin, y_tr, sg_tr, "PAD", df_tr)
                    sc_full = StandardScaler()
                    sw_full = make_joint_weights(y_tr, grp_tr, inf_tr, groups) if method == "A1_Reweight" else None
                    clf_full = LogisticRegression(penalty="l2", C=best_cfg["C"], max_iter=4000, solver="lbfgs", random_state=cm.SEED)
                    clf_full.fit(sc_full.fit_transform(X_tr), y_tr, sample_weight=sw_full)
                    p_te_img = clf_full.predict_proba(sc_full.transform(X_te))[:, 1]

                elif method == "A2_GroupDRO":
                    best_score, best_cfg, best_pin = float("inf"), None, None
                    for c in DRO_C_GRID:
                        for eta in DRO_ETA_GRID:
                            p_in = np.full(len(tr_idx), np.nan)
                            for itr, iva in inner_splits:
                                sc, w, b = fit_torch_fair_logreg(
                                    X_tr[itr], y_tr[itr], sg_tr[itr], grp_tr[itr], inf_tr[itr],
                                    "dro", c, eta, groups
                                )
                                p_in[iva] = predict_torch_linear(sc, w, b, X_tr[iva])
                            oll, wll, _ = eval_inner_score_and_calibrate(p_in, y_tr, sg_tr, "PAD", df_tr)
                            score = 0.5 * oll + 0.5 * wll
                            if score < best_score:
                                best_score, best_cfg, best_pin = score, {"C": c, "eta": eta}, p_in
                    _, _, cal = eval_inner_score_and_calibrate(best_pin, y_tr, sg_tr, "PAD", df_tr)
                    sc_f, w_f, b_f = fit_torch_fair_logreg(
                        X_tr, y_tr, sg_tr, grp_tr, inf_tr, "dro", best_cfg["C"], best_cfg["eta"], groups
                    )
                    p_te_img = predict_torch_linear(sc_f, w_f, b_f, X_te)

                else:  # A3_GapPenalty
                    best_score, best_cfg, best_pin = float("inf"), None, None
                    for c in PEN_C_GRID:
                        for lam in PEN_LAM_GRID:
                            p_in = np.full(len(tr_idx), np.nan)
                            for itr, iva in inner_splits:
                                sc, w, b = fit_torch_fair_logreg(
                                    X_tr[itr], y_tr[itr], sg_tr[itr], grp_tr[itr], inf_tr[itr],
                                    "penalty_pad", c, lam, groups
                                )
                                p_in[iva] = predict_torch_linear(sc, w, b, X_tr[iva])
                            oll, wll, _ = eval_inner_score_and_calibrate(p_in, y_tr, sg_tr, "PAD", df_tr)
                            score = 0.5 * oll + 0.5 * wll
                            if score < best_score:
                                best_score, best_cfg, best_pin = score, {"C": c, "lam": lam}, p_in
                    _, _, cal = eval_inner_score_and_calibrate(best_pin, y_tr, sg_tr, "PAD", df_tr)
                    sc_f, w_f, b_f = fit_torch_fair_logreg(
                        X_tr, y_tr, sg_tr, grp_tr, inf_tr, "penalty_pad", best_cfg["C"], best_cfg["lam"], groups
                    )
                    p_te_img = predict_torch_linear(sc_f, w_f, b_f, X_te)

                les_te = cm.aggregate_pad_lesions(df_te, p_te_img)
                les_te["key"] = key
                les_te["pred_spec80"] = (les_te["prob"] >= cal["tau_spec80"]).astype(int)
                les_te["pred_sens80"] = (les_te["prob"] >= cal["tau_sens80"]).astype(int)
                les_te["pred_acc"] = (les_te["prob"] >= cal["tau_acc"]).astype(int)
                les_parts.append(les_te)
                fold_info.append({"fold": of, "cfg": best_cfg, "tau80": round(cal["tau_spec80"], 5)})

            les_all = les_ref[["lesion_key"]].merge(pd.concat(les_parts, ignore_index=True), on="lesion_key", how="left")
            assert len(les_all) == 1236
            oof_les_parts.append(les_all)
            probs_l = les_all["prob"].to_numpy()
            pred80_l = les_all["pred_spec80"].to_numpy()
            y_l = les_all["label"].to_numpy()
            preds[key] = (probs_l, pred80_l)
            configs[key] = fold_info
            print(f"  PAD {key}: sens={np.mean(pred80_l[y_l==1]):.3f} spec={np.mean(pred80_l[y_l==0]==0):.3f} auc={cm.fast_auc(y_l, probs_l):.3f}")

    pd.concat(oof_les_parts, ignore_index=True).to_csv(
        PRED_DIR / "pad_fair_training_lesion_oof.csv", index=False, encoding="utf-8"
    )

    boot_idx = cm.make_pad_boot_indices(les_ref, cm.N_BOOT, cm.SEED)
    cmps = [
        (f"{feat}_{meth} vs {feat}_A0_ERM", f"{feat}_{meth}", f"{feat}_A0_ERM")
        for feat in ("M4a", "M4b")
        for meth in ("A1_Reweight", "A2_GroupDRO", "A3_GapPenalty")
    ]
    res = cm.summarize_dataset_eval(
        y=les_ref["label"].to_numpy(),
        group_arr=les_ref["age_group"].to_numpy(),
        in_fair_mask=les_ref["in_age_analysis"].to_numpy(),
        groups=groups, hi_grp=">=65", lo_grp="<50",
        primary_metric="spec", boot_indices=boot_idx,
        preds=preds, comparisons=cmps,
    )
    res["configs"] = configs
    return res


def build_summary_table(ddi_res: dict, pad_res: dict) -> pd.DataFrame:
    rows = []
    for ds_name, res, base_feats, grp_lbl in [
        ("DDI", ddi_res, ("M2", "M4a"), "Sens"),
        ("PAD", pad_res, ("M4a", "M4b"), "Spec"),
    ]:
        # Holm adjust across the 6 comparisons per dataset
        cmp_keys = list(res["comparisons"].keys())
        h_worst = cm.holm_bonferroni(
            {c: res["comparisons"][c]["d_worst"]["p_raw"] for c in cmp_keys},
            f"F_{ds_name.lower()}_train_worst", f"{ds_name} fairness training dWorst"
        )
        h_abs = cm.holm_bonferroni(
            {c: res["comparisons"][c]["d_abs_gap"]["p_raw"] for c in cmp_keys},
            f"F_{ds_name.lower()}_train_absgap", f"{ds_name} fairness training d|Gap|"
        )
        for c in cmp_keys:
            res["comparisons"][c]["d_worst"]["p_holm"] = h_worst["p_holm"][c]
            res["comparisons"][c]["d_abs_gap"]["p_holm"] = h_abs["p_holm"][c]

        for feat in base_feats:
            for meth in ("A0_ERM", "A1_Reweight", "A2_GroupDRO", "A3_GapPenalty"):
                key = f"{feat}_{meth}"
                m = res["models"][key]
                ov = m["overall"]
                cmp_lbl = f"{key} vs {feat}_A0_ERM"
                cr = res["comparisons"].get(cmp_lbl)
                rows.append({
                    "Dataset": ds_name,
                    "Backbone": feat,
                    "Method": meth,
                    "AUC": f"{ov['auc']['point']:.3f} ({ov['auc']['ci95'][0]:.3f}-{ov['auc']['ci95'][1]:.3f})",
                    "Sens": f"{ov['sens']['point']:.3f}",
                    "Spec": f"{ov['spec']['point']:.3f}",
                    "F1": f"{ov['f1']['point']:.3f}",
                    "Brier": f"{ov['brier']['point']:.3f}",
                    f"Worst_{grp_lbl}": f"{m['worst']['point']:.3f} ({m['worst']['ci95'][0]:.3f}-{m['worst']['ci95'][1]:.3f})",
                    f"MaxAbsGap_{grp_lbl}": f"{m['max_abs_gap']['point']:.3f} ({m['max_abs_gap']['ci95'][0]:.3f}-{m['max_abs_gap']['ci95'][1]:.3f})",
                    f"ExtGap_{grp_lbl}": f"{m['ext_gap']['point']:+.3f} ({m['ext_gap']['ci95'][0]:+.3f} to {m['ext_gap']['ci95'][1]:+.3f})",
                    "Delta_AUC_vs_A0": f"{cr['d_auc']['point']:+.3f} ({cr['d_auc']['ci95'][0]:+.3f} to {cr['d_auc']['ci95'][1]:+.3f})" if cr else "ref",
                    "AUC_NI_ge_-0.02": str(cr["auc_non_inferior"]) if cr else "ref",
                    "DD_ExtGap_vs_A0": f"{cr['dd_ext_gap']['point']:+.3f} (p={cr['dd_ext_gap']['p_raw']:.3f})" if cr else "ref",
                    "Delta_AbsGap_vs_A0": f"{cr['d_abs_gap']['point']:+.3f} (p={cr['d_abs_gap']['p_raw']:.3f}/Holm={cr['d_abs_gap']['p_holm']:.3f})" if cr else "ref",
                    "Delta_Worst_vs_A0": f"{cr['d_worst']['point']:+.3f} (p={cr['d_worst']['p_raw']:.3f}/Holm={cr['d_worst']['p_holm']:.3f})" if cr else "ref",
                })
    return pd.DataFrame(rows)


def main() -> int:
    t0 = time.perf_counter()
    print("=" * 78)
    print("FAIRNESS STEP 02  FAIRNESS-AWARE TRAINING EXPERIMENTS")
    print("=" * 78)
    ddi = cm.load_ddi_bundle()
    pad = cm.load_pad_bundle()

    print("\n-- Running DDI fairness-aware training --")
    ddi_res = run_ddi_fairness_training(ddi)
    print("\n-- Running PAD fairness-aware training --")
    pad_res = run_pad_fairness_training(pad)

    tbl = build_summary_table(ddi_res, pad_res)
    cm.save_csv_md(tbl, TAB_DIR, "Fair_Table3_Fairness_Training")
    (TAB_DIR / "fair_training_results.json").write_text(
        json.dumps({"ddi": ddi_res, "pad": pad_res}, indent=2), encoding="utf-8"
    )
    print("\n-- Fair_Table3_Fairness_Training --")
    print(tbl[["Dataset", "Backbone", "Method", "AUC", "Sens", "Spec", "ExtGap_Sens" if "ExtGap_Sens" in tbl else tbl.columns[10], "Delta_Worst_vs_A0"]].to_string(index=False))
    print(f"\ncompleted in {time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
