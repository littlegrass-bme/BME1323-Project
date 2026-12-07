"""03_demographic_and_feature_fusion.py

Two controlled experiments on the locked 5x4 nested CV splits:
1. Demographic-aware classification & shortcut audit:
   - D0: Image features only (baseline)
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

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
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
                 sc2: StandardScaler | None, alpha: float, fit: bool):
    if fit:
        sc1 = StandardScaler()
        sc2 = StandardScaler()
        Z1 = sc1.fit_transform(X1)
        Z2 = sc2.fit_transform(X2)
    else:
        Z1 = sc1.transform(X1)
        Z2 = sc2.transform(X2)
    Z1n = Z1 / np.sqrt(max(1, Z1.shape[1]))
    Z2n = (Z2 / np.sqrt(max(1, Z2.shape[1]))) * alpha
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
    else:
        Zi = sc_img.transform(X_img)
        Zd = sc_demo.transform(X_demo)
        Zp = pca.transform(Zi)

    # Normalize Zp columns to unit-ish scale
    Zp_n = Zp / (np.sqrt(Zp.shape[1]) * (Zp.std() + 1e-8))
    oh = X_demo[:, demo_onehot_cols]
    inters = [Zp_n * oh[:, j:j + 1] for j in range(oh.shape[1])]
    Z_inter = np.hstack(inters) * gamma
    X_out = np.hstack([
        Zi / np.sqrt(Zi.shape[1]),
        (Zd / np.sqrt(max(1, Zd.shape[1]))) * 0.3,
        Z_inter,
    ])
    return X_out, sc_img, sc_demo, pca


def crossfit_ddi_fst(X_tr: np.ndarray, tone_tr: np.ndarray,
                     inner_splits: list, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Train 3-class skin-tone predictor inside inner folds (no leakage)."""
    classes = np.array([12, 34, 56])
    best_ll, best_c, best_pin = float("inf"), 0.1, None
    for c in [0.01, 0.1, 1.0, 10.0]:
        pin = np.full((len(X_tr), 3), np.nan)
        for itr, iva in inner_splits:
            sc = StandardScaler()
            clf = LogisticRegression(penalty="l2", C=c, max_iter=2000, random_state=cm.SEED)
            clf.fit(sc.fit_transform(X_tr[itr]), tone_tr[itr])
            pin[iva] = clf.predict_proba(sc.transform(X_tr[iva]))
        ll = float(log_loss(tone_tr, np.clip(pin, 1e-7, 1 - 1e-7), labels=classes))
        if ll < best_ll:
            best_ll, best_c, best_pin = ll, c, pin

    sc_f = StandardScaler()
    clf_f = LogisticRegression(penalty="l2", C=best_c, max_iter=2000, random_state=cm.SEED)
    clf_f.fit(sc_f.fit_transform(X_tr), tone_tr)
    p_te = clf_f.predict_proba(sc_f.transform(X_te))
    return best_pin, p_te, {"best_C": best_c, "inner_fst_logloss": best_ll}


def run_ddi_demographic_and_fusion(ddi: dict) -> tuple[dict, dict]:
    y = ddi["y"]
    tone = ddi["group"]
    X_demo_all = make_ddi_demo(tone)
    in_fair = np.ones(len(y), dtype=bool)
    groups = ddi["groups"]

    # 1. Demographic-aware on M4a
    X_m4a = ddi["feats"]["M4a"]
    preds_demo = {}
    fst_pred_te = np.full((len(y), 3), np.nan)
    oof_rows = []

    for arm in ("D0_ImageOnly", "D1_DemoOnly", "D2_ImagePlusTrueFST", "D3_ImagePlusAutoFST", "D4_PCAInteraction"):
        probs = np.full(len(y), np.nan)
        pred80 = np.zeros(len(y), dtype=int)
        pred_sens80 = np.zeros(len(y), dtype=int)
        pred_acc = np.zeros(len(y), dtype=int)

        for k, tr_idx, te_idx, inner_splits in ddi["outer_splits"]:
            X_tr, y_tr = X_m4a[tr_idx], y[tr_idx]
            X_te = X_m4a[te_idx]
            Xd_tr, Xd_te = X_demo_all[tr_idx], X_demo_all[te_idx]

            if arm == "D3_ImagePlusAutoFST":
                pfst_in, pfst_te, _ = crossfit_ddi_fst(X_tr, tone[tr_idx], inner_splits, X_te)
                fst_pred_te[te_idx] = pfst_te
                Xd_tr_use, Xd_te_use = pfst_in, pfst_te
            else:
                Xd_tr_use, Xd_te_use = Xd_tr, Xd_te

            if arm in ("D0_ImageOnly", "D1_DemoOnly"):
                Xin_tr = X_tr if arm == "D0_ImageOnly" else Xd_tr
                Xin_te = X_te if arm == "D0_ImageOnly" else Xd_te
                best_ll, best_c, best_pin = float("inf"), None, None
                for c in C_GRID:
                    pin = np.full(len(tr_idx), np.nan)
                    for itr, iva in inner_splits:
                        sc = StandardScaler()
                        clf = LogisticRegression(penalty="l2", C=c, max_iter=4000, random_state=cm.SEED)
                        clf.fit(sc.fit_transform(Xin_tr[itr]), y_tr[itr])
                        pin[iva] = clf.predict_proba(sc.transform(Xin_tr[iva]))[:, 1]
                    ll = float(log_loss(y_tr, pin, labels=[0, 1]))
                    if ll < best_ll:
                        best_ll, best_c, best_pin = ll, c, pin
                cal = cm.calibrate_operating_points(best_pin, y_tr)
                sc_f = StandardScaler()
                clf_f = LogisticRegression(penalty="l2", C=best_c, max_iter=4000, random_state=cm.SEED)
                clf_f.fit(sc_f.fit_transform(Xin_tr), y_tr)
                p_te = clf_f.predict_proba(sc_f.transform(Xin_te))[:, 1]

            elif arm in ("D2_ImagePlusTrueFST", "D3_ImagePlusAutoFST"):
                best_ll, best_cfg, best_pin = float("inf"), None, None
                for alpha in ALPHA_GRID:
                    for c in C_GRID:
                        pin = np.full(len(tr_idx), np.nan)
                        for itr, iva in inner_splits:
                            Z_itr, sc1, sc2 = block_concat(X_tr[itr], Xd_tr_use[itr], None, None, alpha, fit=True)
                            Z_iva, _, _ = block_concat(X_tr[iva], Xd_tr_use[iva], sc1, sc2, alpha, fit=False)
                            clf = LogisticRegression(penalty="l2", C=c, max_iter=4000, random_state=cm.SEED)
                            clf.fit(Z_itr, y_tr[itr])
                            pin[iva] = clf.predict_proba(Z_iva)[:, 1]
                        ll = float(log_loss(y_tr, pin, labels=[0, 1]))
                        if ll < best_ll:
                            best_ll, best_cfg, best_pin = ll, (alpha, c), pin
                cal = cm.calibrate_operating_points(best_pin, y_tr)
                alpha, c = best_cfg
                Z_tr, sc1, sc2 = block_concat(X_tr, Xd_tr_use, None, None, alpha, fit=True)
                Z_te, _, _ = block_concat(X_te, Xd_te_use, sc1, sc2, alpha, fit=False)
                clf_f = LogisticRegression(penalty="l2", C=c, max_iter=4000, random_state=cm.SEED)
                clf_f.fit(Z_tr, y_tr)
                p_te = clf_f.predict_proba(Z_te)[:, 1]

            else:  # D4_PCAInteraction
                best_ll, best_cfg, best_pin = float("inf"), None, None
                for gamma in ALPHA_GRID:
                    for c in C_GRID:
                        pin = np.full(len(tr_idx), np.nan)
                        for itr, iva in inner_splits:
                            Z_itr, sc_i, sc_d, pca = build_interaction_features(
                                X_tr[itr], Xd_tr[itr], None, None, None, gamma, True, slice(0, 3)
                            )
                            Z_iva, _, _, _ = build_interaction_features(
                                X_tr[iva], Xd_tr[iva], sc_i, sc_d, pca, gamma, False, slice(0, 3)
                            )
                            clf = LogisticRegression(penalty="l2", C=c, max_iter=4000, random_state=cm.SEED)
                            clf.fit(Z_itr, y_tr[itr])
                            pin[iva] = clf.predict_proba(Z_iva)[:, 1]
                        ll = float(log_loss(y_tr, pin, labels=[0, 1]))
                        if ll < best_ll:
                            best_ll, best_cfg, best_pin = ll, (gamma, c), pin
                cal = cm.calibrate_operating_points(best_pin, y_tr)
                gamma, c = best_cfg
                Z_tr, sc_i, sc_d, pca = build_interaction_features(
                    X_tr, Xd_tr, None, None, None, gamma, True, slice(0, 3)
                )
                Z_te, _, _, _ = build_interaction_features(
                    X_te, Xd_te, sc_i, sc_d, pca, gamma, False, slice(0, 3)
                )
                clf_f = LogisticRegression(penalty="l2", C=c, max_iter=4000, random_state=cm.SEED)
                clf_f.fit(Z_tr, y_tr)
                p_te = clf_f.predict_proba(Z_te)[:, 1]

            probs[te_idx] = p_te
            pred80[te_idx] = (p_te >= cal["tau_spec80"]).astype(int)
            pred_sens80[te_idx] = (p_te >= cal["tau_sens80"]).astype(int)
            pred_acc[te_idx] = (p_te >= cal["tau_acc"]).astype(int)

        preds_demo[arm] = (probs, pred80)
        for idx_i in range(len(y)):
            oof_rows.append({
                "arm": arm, "DDI_ID": int(ddi["meta"].loc[idx_i, "DDI_ID"]),
                "skin_tone": int(tone[idx_i]), "malignant": int(y[idx_i]),
                "prob": float(probs[idx_i]), "pred_spec80": int(pred80[idx_i]),
                "pred_sens80": int(pred_sens80[idx_i]), "pred_acc": int(pred_acc[idx_i]),
            })
        print(f"  DDI {arm}: sens={np.mean(pred80[y==1]):.3f} spec={np.mean(pred80[y==0]==0):.3f} auc={cm.fast_auc(y, probs):.3f}")

    # Auto FST accuracy & macro F1
    pred_fst = np.array([12, 34, 56])[np.argmax(fst_pred_te, axis=1)]
    auto_fst_metrics = {
        "accuracy": float(accuracy_score(tone, pred_fst)),
        "macro_f1": float(f1_score(tone, pred_fst, average="macro")),
    }
    print(f"  DDI Auto-FST detector OOF: acc={auto_fst_metrics['accuracy']:.3f}, macro_F1={auto_fst_metrics['macro_f1']:.3f}")

    boot_idx = cm.make_ddi_boot_indices(ddi["strat"], cm.N_BOOT, cm.SEED)
    demo_res = cm.summarize_dataset_eval(
        y=y, group_arr=tone, in_fair_mask=in_fair, groups=groups, hi_grp=56, lo_grp=12,
        primary_metric="sens", boot_indices=boot_idx, preds=preds_demo,
        comparisons=[
            ("D1_DemoOnly vs D0", "D1_DemoOnly", "D0_ImageOnly"),
            ("D2_TrueFST vs D0", "D2_ImagePlusTrueFST", "D0_ImageOnly"),
            ("D3_AutoFST vs D0", "D3_ImagePlusAutoFST", "D0_ImageOnly"),
            ("D4_PCAInter vs D0", "D4_PCAInteraction", "D0_ImageOnly"),
        ],
    )
    demo_res["auto_fst_metrics"] = auto_fst_metrics

    # 2. Traditional (M2) + Deep (M4a/M4b) feature fusion
    preds_fus = {}
    X_m2 = ddi["feats"]["M2"]
    for deep_name in ("M4a", "M4b"):
        X_d = ddi["feats"][deep_name]
        # Pure deep baseline
        p_base = np.full(len(y), np.nan)
        d_base = np.zeros(len(y), dtype=int)
        p_fus = np.full(len(y), np.nan)
        d_fus = np.zeros(len(y), dtype=int)

        for k, tr_idx, te_idx, inner_splits in ddi["outer_splits"]:
            # Base
            best_ll, best_c, best_pin = float("inf"), None, None
            for c in C_GRID:
                pin = np.full(len(tr_idx), np.nan)
                for itr, iva in inner_splits:
                    sc = StandardScaler()
                    clf = LogisticRegression(penalty="l2", C=c, max_iter=4000, random_state=cm.SEED)
                    clf.fit(sc.fit_transform(X_d[tr_idx][itr]), y[tr_idx][itr])
                    pin[iva] = clf.predict_proba(sc.transform(X_d[tr_idx][iva]))[:, 1]
                ll = float(log_loss(y[tr_idx], pin, labels=[0, 1]))
                if ll < best_ll:
                    best_ll, best_c, best_pin = ll, c, pin
            cal_b = cm.calibrate_operating_points(best_pin, y[tr_idx])
            sc_b = StandardScaler()
            clf_b = LogisticRegression(penalty="l2", C=best_c, max_iter=4000, random_state=cm.SEED)
            clf_b.fit(sc_b.fit_transform(X_d[tr_idx]), y[tr_idx])
            pb_te = clf_b.predict_proba(sc_b.transform(X_d[te_idx]))[:, 1]
            p_base[te_idx] = pb_te
            d_base[te_idx] = (pb_te >= cal_b["tau_spec80"]).astype(int)

            # Fusion M2 + Deep
            best_ll, best_cfg, best_pin = float("inf"), None, None
            for alpha in FUSION_ALPHA_GRID:
                for c in C_GRID:
                    pin = np.full(len(tr_idx), np.nan)
                    for itr, iva in inner_splits:
                        Z_itr, sc1, sc2 = block_concat(X_d[tr_idx][itr], X_m2[tr_idx][itr], None, None, alpha, True)
                        Z_iva, _, _ = block_concat(X_d[tr_idx][iva], X_m2[tr_idx][iva], sc1, sc2, alpha, False)
                        clf = LogisticRegression(penalty="l2", C=c, max_iter=4000, random_state=cm.SEED)
                        clf.fit(Z_itr, y[tr_idx][itr])
                        pin[iva] = clf.predict_proba(Z_iva)[:, 1]
                    ll = float(log_loss(y[tr_idx], pin, labels=[0, 1]))
                    if ll < best_ll:
                        best_ll, best_cfg, best_pin = ll, (alpha, c), pin
            cal_f = cm.calibrate_operating_points(best_pin, y[tr_idx])
            alpha, c = best_cfg
            Z_tr, sc1, sc2 = block_concat(X_d[tr_idx], X_m2[tr_idx], None, None, alpha, True)
            Z_te, _, _ = block_concat(X_d[te_idx], X_m2[te_idx], sc1, sc2, alpha, False)
            clf_f = LogisticRegression(penalty="l2", C=c, max_iter=4000, random_state=cm.SEED)
            clf_f.fit(Z_tr, y[tr_idx])
            pf_te = clf_f.predict_proba(Z_te)[:, 1]
            p_fus[te_idx] = pf_te
            d_fus[te_idx] = (pf_te >= cal_f["tau_spec80"]).astype(int)

        preds_fus[deep_name] = (p_base, d_base)
        preds_fus[f"M2+{deep_name}"] = (p_fus, d_fus)
        print(f"  DDI Fusion M2+{deep_name}: auc={cm.fast_auc(y, p_fus):.3f} vs {cm.fast_auc(y, p_base):.3f}")

    fus_res = cm.summarize_dataset_eval(
        y=y, group_arr=tone, in_fair_mask=in_fair, groups=groups, hi_grp=56, lo_grp=12,
        primary_metric="sens", boot_indices=boot_idx, preds=preds_fus,
        comparisons=[("M2+M4a vs M4a", "M2+M4a", "M4a"), ("M2+M4b vs M4b", "M2+M4b", "M4b")],
    )
    pd.DataFrame(oof_rows).to_csv(PRED_DIR / "ddi_demo_oof.csv", index=False, encoding="utf-8")
    return demo_res, fus_res


def run_pad_demographic_and_fusion(pad: dict) -> tuple[dict, dict]:
    df = pad["df"]
    les_ref = pad["les_ref"]
    y_img = pad["y_img"]
    X_demo_all = make_pad_demo(df)
    groups = pad["groups"]

    # 1. Demographic-aware classification on M4a & M4b (plus D1_AgeOnly once)
    preds_demo = {}
    oof_parts = []

    # D1_AgeOnly (shared)
    les_parts = []
    for of, tr_idx, te_idx, inner_splits in pad["outer_splits"]:
        df_tr = df.iloc[tr_idx].reset_index(drop=True)
        df_te = df.iloc[te_idx].reset_index(drop=True)
        Xd_tr, Xd_te = X_demo_all[tr_idx], X_demo_all[te_idx]
        y_tr = y_img[tr_idx]
        best_ll, best_c, best_pin = float("inf"), None, None
        for c in C_GRID:
            pin = np.full(len(tr_idx), np.nan)
            for itr, iva in inner_splits:
                sc = StandardScaler()
                clf = LogisticRegression(penalty="l2", C=c, max_iter=4000, random_state=cm.SEED)
                clf.fit(sc.fit_transform(Xd_tr[itr]), y_tr[itr])
                pin[iva] = clf.predict_proba(sc.transform(Xd_tr[iva]))[:, 1]
            les_in = cm.aggregate_pad_lesions(df_tr, pin)
            ll = float(log_loss(les_in["label"], les_in["prob"], labels=[0, 1]))
            if ll < best_ll:
                best_ll, best_c, best_pin = ll, c, pin
        les_in = cm.aggregate_pad_lesions(df_tr, best_pin)
        cal = cm.calibrate_operating_points(les_in["prob"].to_numpy(), les_in["label"].to_numpy())
        sc_f = StandardScaler()
        clf_f = LogisticRegression(penalty="l2", C=best_c, max_iter=4000, random_state=cm.SEED)
        clf_f.fit(sc_f.fit_transform(Xd_tr), y_tr)
        p_te_img = clf_f.predict_proba(sc_f.transform(Xd_te))[:, 1]
        les_te = cm.aggregate_pad_lesions(df_te, p_te_img)
        les_te["arm"] = "D1_AgeOnly"
        les_te["pred_spec80"] = (les_te["prob"] >= cal["tau_spec80"]).astype(int)
        les_parts.append(les_te)
    les_d1 = les_ref[["lesion_key"]].merge(pd.concat(les_parts, ignore_index=True), on="lesion_key", how="left")
    preds_demo["D1_AgeOnly"] = (les_d1["prob"].to_numpy(), les_d1["pred_spec80"].to_numpy())
    oof_parts.append(les_d1)
    y_l = les_ref["label"].to_numpy()
    print(f"  PAD D1_AgeOnly: sens={np.mean(preds_demo['D1_AgeOnly'][1][y_l==1]):.3f} spec={np.mean(preds_demo['D1_AgeOnly'][1][y_l==0]==0):.3f} auc={cm.fast_auc(y_l, preds_demo['D1_AgeOnly'][0]):.3f}")

    for feat_name in ("M4a", "M4b"):
        X_all = pad["feats"][feat_name]
        for arm_short in ("D0_ImageOnly", "D2_ImagePlusAge", "D4_PCAInteraction"):
            arm = f"{feat_name}_{arm_short}"
            les_parts = []
            for of, tr_idx, te_idx, inner_splits in pad["outer_splits"]:
                df_tr = df.iloc[tr_idx].reset_index(drop=True)
                df_te = df.iloc[te_idx].reset_index(drop=True)
                X_tr, y_tr = X_all[tr_idx], y_img[tr_idx]
                X_te = X_all[te_idx]
                Xd_tr, Xd_te = X_demo_all[tr_idx], X_demo_all[te_idx]

                if arm_short == "D0_ImageOnly":
                    best_ll, best_c, best_pin = float("inf"), None, None
                    for c in C_GRID:
                        pin = np.full(len(tr_idx), np.nan)
                        for itr, iva in inner_splits:
                            sc = StandardScaler()
                            clf = LogisticRegression(penalty="l2", C=c, max_iter=4000, random_state=cm.SEED)
                            clf.fit(sc.fit_transform(X_tr[itr]), y_tr[itr])
                            pin[iva] = clf.predict_proba(sc.transform(X_tr[iva]))[:, 1]
                        les_in = cm.aggregate_pad_lesions(df_tr, pin)
                        ll = float(log_loss(les_in["label"], les_in["prob"], labels=[0, 1]))
                        if ll < best_ll:
                            best_ll, best_c, best_pin = ll, c, pin
                    les_in = cm.aggregate_pad_lesions(df_tr, best_pin)
                    cal = cm.calibrate_operating_points(les_in["prob"].to_numpy(), les_in["label"].to_numpy())
                    sc_f = StandardScaler()
                    clf_f = LogisticRegression(penalty="l2", C=best_c, max_iter=4000, random_state=cm.SEED)
                    clf_f.fit(sc_f.fit_transform(X_tr), y_tr)
                    p_te_img = clf_f.predict_proba(sc_f.transform(X_te))[:, 1]

                elif arm_short == "D2_ImagePlusAge":
                    best_ll, best_cfg, best_pin = float("inf"), None, None
                    for alpha in ALPHA_GRID:
                        for c in C_GRID:
                            pin = np.full(len(tr_idx), np.nan)
                            for itr, iva in inner_splits:
                                Z_itr, sc1, sc2 = block_concat(X_tr[itr], Xd_tr[itr], None, None, alpha, True)
                                Z_iva, _, _ = block_concat(X_tr[iva], Xd_tr[iva], sc1, sc2, alpha, False)
                                clf = LogisticRegression(penalty="l2", C=c, max_iter=4000, random_state=cm.SEED)
                                clf.fit(Z_itr, y_tr[itr])
                                pin[iva] = clf.predict_proba(Z_iva)[:, 1]
                            les_in = cm.aggregate_pad_lesions(df_tr, pin)
                            ll = float(log_loss(les_in["label"], les_in["prob"], labels=[0, 1]))
                            if ll < best_ll:
                                best_ll, best_cfg, best_pin = ll, (alpha, c), pin
                    les_in = cm.aggregate_pad_lesions(df_tr, best_pin)
                    cal = cm.calibrate_operating_points(les_in["prob"].to_numpy(), les_in["label"].to_numpy())
                    alpha, c = best_cfg
                    Z_tr, sc1, sc2 = block_concat(X_tr, Xd_tr, None, None, alpha, True)
                    Z_te, _, _ = block_concat(X_te, Xd_te, sc1, sc2, alpha, False)
                    clf_f = LogisticRegression(penalty="l2", C=c, max_iter=4000, random_state=cm.SEED)
                    clf_f.fit(Z_tr, y_tr)
                    p_te_img = clf_f.predict_proba(Z_te)[:, 1]

                else:  # D4_PCAInteraction
                    best_ll, best_cfg, best_pin = float("inf"), None, None
                    for gamma in ALPHA_GRID:
                        for c in C_GRID:
                            pin = np.full(len(tr_idx), np.nan)
                            for itr, iva in inner_splits:
                                Z_itr, sc_i, sc_d, pca = build_interaction_features(
                                    X_tr[itr], Xd_tr[itr], None, None, None, gamma, True, slice(1, 4)
                                )
                                Z_iva, _, _, _ = build_interaction_features(
                                    X_tr[iva], Xd_tr[iva], sc_i, sc_d, pca, gamma, False, slice(1, 4)
                                )
                                clf = LogisticRegression(penalty="l2", C=c, max_iter=4000, random_state=cm.SEED)
                                clf.fit(Z_itr, y_tr[itr])
                                pin[iva] = clf.predict_proba(Z_iva)[:, 1]
                            les_in = cm.aggregate_pad_lesions(df_tr, pin)
                            ll = float(log_loss(les_in["label"], les_in["prob"], labels=[0, 1]))
                            if ll < best_ll:
                                best_ll, best_cfg, best_pin = ll, (gamma, c), pin
                    les_in = cm.aggregate_pad_lesions(df_tr, best_pin)
                    cal = cm.calibrate_operating_points(les_in["prob"].to_numpy(), les_in["label"].to_numpy())
                    gamma, c = best_cfg
                    Z_tr, sc_i, sc_d, pca = build_interaction_features(
                        X_tr, Xd_tr, None, None, None, gamma, True, slice(1, 4)
                    )
                    Z_te, _, _, _ = build_interaction_features(
                        X_te, Xd_te, sc_i, sc_d, pca, gamma, False, slice(1, 4)
                    )
                    clf_f = LogisticRegression(penalty="l2", C=c, max_iter=4000, random_state=cm.SEED)
                    clf_f.fit(Z_tr, y_tr)
                    p_te_img = clf_f.predict_proba(Z_te)[:, 1]

                les_te = cm.aggregate_pad_lesions(df_te, p_te_img)
                les_te["arm"] = arm
                les_te["pred_spec80"] = (les_te["prob"] >= cal["tau_spec80"]).astype(int)
                les_parts.append(les_te)

            les_all = les_ref[["lesion_key"]].merge(pd.concat(les_parts, ignore_index=True), on="lesion_key", how="left")
            preds_demo[arm] = (les_all["prob"].to_numpy(), les_all["pred_spec80"].to_numpy())
            oof_parts.append(les_all)
            print(f"  PAD {arm}: sens={np.mean(preds_demo[arm][1][y_l==1]):.3f} spec={np.mean(preds_demo[arm][1][y_l==0]==0):.3f} auc={cm.fast_auc(y_l, preds_demo[arm][0]):.3f}")

    boot_idx = cm.make_pad_boot_indices(les_ref, cm.N_BOOT, cm.SEED)
    demo_res = cm.summarize_dataset_eval(
        y=y_l, group_arr=les_ref["age_group"].to_numpy(),
        in_fair_mask=les_ref["in_age_analysis"].to_numpy(),
        groups=groups, hi_grp=">=65", lo_grp="<50", primary_metric="spec",
        boot_indices=boot_idx, preds=preds_demo,
        comparisons=[
            ("D1_AgeOnly vs M4a_D0", "D1_AgeOnly", "M4a_D0_ImageOnly"),
            ("M4a_D2_Age vs M4a_D0", "M4a_D2_ImagePlusAge", "M4a_D0_ImageOnly"),
            ("M4a_D4_PCAInter vs M4a_D0", "M4a_D4_PCAInteraction", "M4a_D0_ImageOnly"),
            ("M4b_D2_Age vs M4b_D0", "M4b_D2_ImagePlusAge", "M4b_D0_ImageOnly"),
            ("M4b_D4_PCAInter vs M4b_D0", "M4b_D4_PCAInteraction", "M4b_D0_ImageOnly"),
        ],
    )

    # 2. Traditional (M2) + Deep (M4a/M4b) fusion
    X_m2 = pad["feats"]["M2"]
    preds_fus = {
        "M4a": preds_demo["M4a_D0_ImageOnly"],
        "M4b": preds_demo["M4b_D0_ImageOnly"],
    }
    for deep_name in ("M4a", "M4b"):
        X_d = pad["feats"][deep_name]
        les_parts = []
        for of, tr_idx, te_idx, inner_splits in pad["outer_splits"]:
            df_tr = df.iloc[tr_idx].reset_index(drop=True)
            df_te = df.iloc[te_idx].reset_index(drop=True)
            y_tr = y_img[tr_idx]
            best_ll, best_cfg, best_pin = float("inf"), None, None
            for alpha in FUSION_ALPHA_GRID:
                for c in C_GRID:
                    pin = np.full(len(tr_idx), np.nan)
                    for itr, iva in inner_splits:
                        Z_itr, sc1, sc2 = block_concat(X_d[tr_idx][itr], X_m2[tr_idx][itr], None, None, alpha, True)
                        Z_iva, _, _ = block_concat(X_d[tr_idx][iva], X_m2[tr_idx][iva], sc1, sc2, alpha, False)
                        clf = LogisticRegression(penalty="l2", C=c, max_iter=4000, random_state=cm.SEED)
                        clf.fit(Z_itr, y_tr[itr])
                        pin[iva] = clf.predict_proba(Z_iva)[:, 1]
                    les_in = cm.aggregate_pad_lesions(df_tr, pin)
                    ll = float(log_loss(les_in["label"], les_in["prob"], labels=[0, 1]))
                    if ll < best_ll:
                        best_ll, best_cfg, best_pin = ll, (alpha, c), pin
            les_in = cm.aggregate_pad_lesions(df_tr, best_pin)
            cal = cm.calibrate_operating_points(les_in["prob"].to_numpy(), les_in["label"].to_numpy())
            alpha, c = best_cfg
            Z_tr, sc1, sc2 = block_concat(X_d[tr_idx], X_m2[tr_idx], None, None, alpha, True)
            Z_te, _, _ = block_concat(X_d[te_idx], X_m2[te_idx], sc1, sc2, alpha, False)
            clf_f = LogisticRegression(penalty="l2", C=c, max_iter=4000, random_state=cm.SEED)
            clf_f.fit(Z_tr, y_tr)
            p_te_img = clf_f.predict_proba(Z_te)[:, 1]
            les_te = cm.aggregate_pad_lesions(df_te, p_te_img)
            les_te["pred_spec80"] = (les_te["prob"] >= cal["tau_spec80"]).astype(int)
            les_parts.append(les_te)
        les_all = les_ref[["lesion_key"]].merge(pd.concat(les_parts, ignore_index=True), on="lesion_key", how="left")
        preds_fus[f"M2+{deep_name}"] = (les_all["prob"].to_numpy(), les_all["pred_spec80"].to_numpy())
        print(f"  PAD Fusion M2+{deep_name}: auc={cm.fast_auc(y_l, preds_fus[f'M2+{deep_name}'][0]):.3f} vs {cm.fast_auc(y_l, preds_fus[deep_name][0]):.3f}")

    fus_res = cm.summarize_dataset_eval(
        y=y_l, group_arr=les_ref["age_group"].to_numpy(),
        in_fair_mask=les_ref["in_age_analysis"].to_numpy(),
        groups=groups, hi_grp=">=65", lo_grp="<50", primary_metric="spec",
        boot_indices=boot_idx, preds=preds_fus,
        comparisons=[("M2+M4a vs M4a", "M2+M4a", "M4a"), ("M2+M4b vs M4b", "M2+M4b", "M4b")],
    )
    pd.concat(oof_parts, ignore_index=True).to_csv(PRED_DIR / "pad_demo_lesion_oof.csv", index=False, encoding="utf-8")
    return demo_res, fus_res


def format_demo_table(ddi_demo: dict, pad_demo: dict) -> pd.DataFrame:
    rows = []
    # DDI Holm across D2..D4
    ddi_cmps = ["D2_TrueFST vs D0", "D3_AutoFST vs D0", "D4_PCAInter vs D0"]
    h_ddi = cm.holm_bonferroni({c: ddi_demo["comparisons"][c]["d_worst"]["p_raw"] for c in ddi_cmps},
                               "F_ddi_demo_worst", "DDI demo fusion dWorst")
    for arm, cmp_lbl in [
        ("D0_ImageOnly", None), ("D1_DemoOnly", "D1_DemoOnly vs D0"),
        ("D2_ImagePlusTrueFST", "D2_TrueFST vs D0"),
        ("D3_ImagePlusAutoFST", "D3_AutoFST vs D0"),
        ("D4_PCAInteraction", "D4_PCAInter vs D0"),
    ]:
        m = ddi_demo["models"][arm]
        ov = m["overall"]
        cr = ddi_demo["comparisons"].get(cmp_lbl) if cmp_lbl else None
        if cr and cmp_lbl in h_ddi["p_holm"]:
            cr["d_worst"]["p_holm"] = h_ddi["p_holm"][cmp_lbl]
        rows.append({
            "Dataset": "DDI (M4a)", "Arm": arm,
            "AUC": f"{ov['auc']['point']:.3f} ({ov['auc']['ci95'][0]:.3f}-{ov['auc']['ci95'][1]:.3f})",
            "Sens": f"{ov['sens']['point']:.3f}", "Spec": f"{ov['spec']['point']:.3f}",
            "F1": f"{ov['f1']['point']:.3f}", "Brier": f"{ov['brier']['point']:.3f}",
            "Worst_Group": f"{m['worst']['point']:.3f} ({m['worst']['ci95'][0]:.3f}-{m['worst']['ci95'][1]:.3f})",
            "ExtGap": f"{m['ext_gap']['point']:+.3f} ({m['ext_gap']['ci95'][0]:+.3f} to {m['ext_gap']['ci95'][1]:+.3f})",
            "Delta_AUC_vs_D0": f"{cr['d_auc']['point']:+.3f} (p={cr['d_auc']['p_raw']:.3f})" if cr else "ref",
            "DD_ExtGap_vs_D0": f"{cr['dd_ext_gap']['point']:+.3f} (p={cr['dd_ext_gap']['p_raw']:.3f})" if cr else "ref",
            "Delta_Worst_vs_D0": f"{cr['d_worst']['point']:+.3f} (p={cr['d_worst']['p_raw']:.3f})" if cr else "ref",
        })

    pad_cmps = ["M4a_D2_Age vs M4a_D0", "M4a_D4_PCAInter vs M4a_D0", "M4b_D2_Age vs M4b_D0", "M4b_D4_PCAInter vs M4b_D0"]
    h_pad = cm.holm_bonferroni({c: pad_demo["comparisons"][c]["d_worst"]["p_raw"] for c in pad_cmps},
                               "F_pad_demo_worst", "PAD demo fusion dWorst")
    for arm, cmp_lbl in [
        ("D1_AgeOnly", "D1_AgeOnly vs M4a_D0"),
        ("M4a_D0_ImageOnly", None), ("M4a_D2_ImagePlusAge", "M4a_D2_Age vs M4a_D0"),
        ("M4a_D4_PCAInteraction", "M4a_D4_PCAInter vs M4a_D0"),
        ("M4b_D0_ImageOnly", None), ("M4b_D2_ImagePlusAge", "M4b_D2_Age vs M4b_D0"),
        ("M4b_D4_PCAInteraction", "M4b_D4_PCAInter vs M4b_D0"),
    ]:
        m = pad_demo["models"][arm]
        ov = m["overall"]
        cr = pad_demo["comparisons"].get(cmp_lbl) if cmp_lbl else None
        if cr and cmp_lbl in h_pad["p_holm"]:
            cr["d_worst"]["p_holm"] = h_pad["p_holm"][cmp_lbl]
        rows.append({
            "Dataset": "PAD", "Arm": arm,
            "AUC": f"{ov['auc']['point']:.3f} ({ov['auc']['ci95'][0]:.3f}-{ov['auc']['ci95'][1]:.3f})",
            "Sens": f"{ov['sens']['point']:.3f}", "Spec": f"{ov['spec']['point']:.3f}",
            "F1": f"{ov['f1']['point']:.3f}", "Brier": f"{ov['brier']['point']:.3f}",
            "Worst_Group": f"{m['worst']['point']:.3f} ({m['worst']['ci95'][0]:.3f}-{m['worst']['ci95'][1]:.3f})",
            "ExtGap": f"{m['ext_gap']['point']:+.3f} ({m['ext_gap']['ci95'][0]:+.3f} to {m['ext_gap']['ci95'][1]:+.3f})",
            "Delta_AUC_vs_D0": f"{cr['d_auc']['point']:+.3f} (p={cr['d_auc']['p_raw']:.3f})" if cr else "ref",
            "DD_ExtGap_vs_D0": f"{cr['dd_ext_gap']['point']:+.3f} (p={cr['dd_ext_gap']['p_raw']:.3f})" if cr else "ref",
            "Delta_Worst_vs_D0": f"{cr['d_worst']['point']:+.3f} (p={cr['d_worst']['p_raw']:.3f})" if cr else "ref",
        })
    return pd.DataFrame(rows)


def format_fusion_table(ddi_fus: dict, pad_fus: dict) -> pd.DataFrame:
    rows = []
    for ds, res in [("DDI", ddi_fus), ("PAD", pad_fus)]:
        h_auc = cm.holm_bonferroni({c: res["comparisons"][c]["d_auc"]["p_raw"] for c in res["comparisons"]},
                                   f"F_{ds.lower()}_fus_auc", f"{ds} M2+Deep dAUC")
        for model_name in ("M4a", "M2+M4a", "M4b", "M2+M4b"):
            m = res["models"][model_name]
            ov = m["overall"]
            cmp_lbl = f"{model_name} vs {model_name.split('+')[1]}" if "+" in model_name else None
            cr = res["comparisons"].get(cmp_lbl) if cmp_lbl else None
            rows.append({
                "Dataset": ds, "Model": model_name,
                "AUC": f"{ov['auc']['point']:.3f} ({ov['auc']['ci95'][0]:.3f}-{ov['auc']['ci95'][1]:.3f})",
                "Sens": f"{ov['sens']['point']:.3f}", "Spec": f"{ov['spec']['point']:.3f}",
                "F1": f"{ov['f1']['point']:.3f}", "Brier": f"{ov['brier']['point']:.3f}",
                "Worst_Group": f"{m['worst']['point']:.3f}",
                "ExtGap": f"{m['ext_gap']['point']:+.3f} ({m['ext_gap']['ci95'][0]:+.3f} to {m['ext_gap']['ci95'][1]:+.3f})",
                "Delta_AUC": f"{cr['d_auc']['point']:+.3f} (p={cr['d_auc']['p_raw']:.3f}/Holm={h_auc['p_holm'][cmp_lbl]:.3f})" if cr else "ref",
                "DD_ExtGap": f"{cr['dd_ext_gap']['point']:+.3f} (p={cr['dd_ext_gap']['p_raw']:.3f})" if cr else "ref",
                "Delta_Worst": f"{cr['d_worst']['point']:+.3f} (p={cr['d_worst']['p_raw']:.3f})" if cr else "ref",
            })
    return pd.DataFrame(rows)


def main() -> int:
    t0 = time.perf_counter()
    print("=" * 78)
    print("FAIRNESS STEP 03  DEMOGRAPHIC AWARENESS & TRADITIONAL+DEEP FUSION")
    print("=" * 78)
    ddi = cm.load_ddi_bundle()
    pad = cm.load_pad_bundle()

    print("\n-- Running DDI demographic & fusion experiments --")
    ddi_demo, ddi_fus = run_ddi_demographic_and_fusion(ddi)
    print("\n-- Running PAD demographic & fusion experiments --")
    pad_demo, pad_fus = run_pad_demographic_and_fusion(pad)

    t4 = format_demo_table(ddi_demo, pad_demo)
    t5 = format_fusion_table(ddi_fus, pad_fus)
    cm.save_csv_md(t4, TAB_DIR, "Fair_Table4_Demographic_Fusion")
    cm.save_csv_md(t5, TAB_DIR, "Fair_Table5_Feature_Fusion")
    (TAB_DIR / "fair_fusion_results.json").write_text(
        json.dumps({"ddi_demo": ddi_demo, "ddi_fusion": ddi_fus,
                    "pad_demo": pad_demo, "pad_fusion": pad_fus}, indent=2),
        encoding="utf-8",
    )
    print("\n-- Fair_Table4_Demographic_Fusion --")
    print(t4[["Dataset", "Arm", "AUC", "Worst_Group", "ExtGap", "Delta_AUC_vs_D0", "DD_ExtGap_vs_D0"]].to_string(index=False))
    print("\n-- Fair_Table5_Feature_Fusion --")
    print(t5[["Dataset", "Model", "AUC", "Worst_Group", "ExtGap", "Delta_AUC", "DD_ExtGap"]].to_string(index=False))
    print(f"\ncompleted in {time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
