"""02_pad_run_cv.py

Nested 5x4 patient-level cross-validation for PAD-UFES-20 across all 6 models
(M1, M2, M3a, M3b, M4a, M4b) using the locked splits in final_locked_analysis.csv.

Key rules:
- Patient-level grouping: outer_fold (5) and inner_fold (4) from locked CSV.
- Image-level fitting, lesion-level arithmetic-mean probability aggregation.
- Hyperparameter selection by inner lesion-level log-loss minimisation.
- Threshold calibration strictly inside inner OOF lesion predictions:
    * Primary: specificity >= 0.80 floor (thresholds.specificity_floor_cut)
    * Sensitivity >= 0.80 floor
    * Accuracy = 0.75 target
    * Fixed tau = 0.50
    * Max Youden's J
- No class_weight='balanced', no oversampling; n_jobs=1 everywhere.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from thresholds import (  # noqa: E402
    achievable_points,
    specificity_floor_cut,
    youden_point,
)

PAD_CACHE = ROOT / "cache" / "padufes"
FEAT_DIR = PAD_CACHE / "features"
PRED_DIR = ROOT / "outputs" / "pad" / "predictions"
TAB_DIR = ROOT / "outputs" / "pad" / "tables"
PRED_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
N_JOBS = 1
SPEC_TARGET = 0.80
SENS_TARGET = 0.80
ACC_TARGET = 0.75
TOL = 1e-12

C_GRID = [1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0]
SVM_C_GRID = [0.1, 1.0, 10.0, 50.0]
MODELS = ["M1", "M2", "M3a", "M3b", "M4a", "M4b"]

FEATURE_FILES = {
    "M1": "m1_features.npy",
    "M2": "m2_features.npy",
    "M3a": "m2_features.npy",
    "M3b": "m2_features.npy",
    "M4a": "resnet50_features.npy",
    "M4b": "vit_b16_features.npy",
}

DESCRIPTIONS = {
    "M1": "RGB+HSV statistics (24-d) + L2 logistic regression",
    "M2": "M1 + center-outer contrast (36-d) + L2 logistic regression",
    "M3a": "M2 features + random forest",
    "M3b": "M2 features + RBF-SVM (Platt scaling)",
    "M4a": "frozen ResNet50 features (2048-d) + L2 logistic regression",
    "M4b": "frozen ViT-B/16 features (768-d) + L2 logistic regression",
}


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
            n_jobs=N_JOBS,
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


def calibrate_all_thresholds(p_les: np.ndarray, y_les: np.ndarray) -> dict:
    # 1. Primary: specificity >= 0.80
    cal_spec = specificity_floor_cut(p_les[y_les == 0], SPEC_TARGET)
    tau_spec80 = float(cal_spec["tau"])

    points = achievable_points(p_les, y_les)

    # 2. Sensitivity >= 0.80
    feas_sens = [pt for pt in points if pt.sens >= SENS_TARGET - TOL]
    if feas_sens:
        pt_sens = max(feas_sens, key=lambda pt: (pt.spec, pt.sens))
        sens_feasible = True
    else:
        pt_sens = max(points, key=lambda pt: pt.sens)
        sens_feasible = False

    # 3. Accuracy = 0.75 (closest, tie -> higher sens)
    errs = [abs(pt.acc - ACC_TARGET) for pt in points]
    err_min = min(errs)
    closest_acc = [pt for pt, e in zip(points, errs) if e <= err_min + TOL]
    pt_acc = max(closest_acc, key=lambda pt: (pt.sens, -abs(pt.acc - ACC_TARGET)))

    # 4. Youden's J
    pt_youden = youden_point(points)

    return {
        "spec80": {
            "tau": tau_spec80,
            "inner_spec": float(np.mean(p_les[y_les == 0] < tau_spec80)),
            "inner_sens": float(np.mean(p_les[y_les == 1] >= tau_spec80)),
            "floor_met": bool(cal_spec["specificity_floor_met"]),
            "ties": int(cal_spec["tied_benign_at_cut"]),
        },
        "sens80": {
            "tau": float(pt_sens.cut),
            "inner_spec": float(pt_sens.spec),
            "inner_sens": float(pt_sens.sens),
            "floor_met": bool(sens_feasible),
        },
        "acc75": {
            "tau": float(pt_acc.cut),
            "inner_acc": float(pt_acc.acc),
            "inner_spec": float(pt_acc.spec),
            "inner_sens": float(pt_acc.sens),
        },
        "tau05": {"tau": 0.50},
        "youden": {
            "tau": float(pt_youden.cut),
            "inner_youden": float(pt_youden.youden),
            "inner_spec": float(pt_youden.spec),
            "inner_sens": float(pt_youden.sens),
        },
    }


def main() -> int:
    t_all = time.perf_counter()
    print("=" * 78)
    print("PAD STEP 02  NESTED 5x4 PATIENT-LEVEL CROSS-VALIDATION")
    print("=" * 78)

    df = pd.read_csv(PAD_CACHE / "final_locked_analysis.csv", keep_default_na=False)
    df["label"] = df["label"].astype(int)
    df["in_age_analysis"] = df["in_age_analysis"].astype(str) == "True"

    idx_df = pd.read_csv(FEAT_DIR / "feature_index.csv", keep_default_na=False)
    if not np.array_equal(df["img_id"].values, idx_df["img_id"].values):
        raise RuntimeError("feature_index.csv img_id order does not match final_locked_analysis.csv")

    les_ref = pd.read_csv(PAD_CACHE / "final_locked_lesions.csv", keep_default_na=False)
    les_ref["label"] = les_ref["label"].astype(int)
    les_ref["in_age_analysis"] = les_ref["in_age_analysis"].astype(str) == "True"

    n_img = len(df)
    n_les = len(les_ref)
    assert n_img == 1546 and n_les == 1236
    outer_folds = sorted(df["outer_fold"].unique())
    inner_folds = sorted(df["inner_fold"].unique())
    print(f"images: {n_img}, lesions: {n_les}, patients: {df['patient_id'].nunique()}")
    print(f"outer folds: {outer_folds}, inner folds: {inner_folds}")

    # Verify zero patient leakage across outer & inner folds upfront
    for of in outer_folds:
        tr_mask = (df["outer_fold"] != of).values
        te_mask = (df["outer_fold"] == of).values
        assert set(df.loc[tr_mask, "patient_id"]).isdisjoint(set(df.loc[te_mask, "patient_id"]))
        df_tr = df.loc[tr_mask]
        for inf in inner_folds:
            itr_p = set(df_tr.loc[df_tr["inner_fold"] != inf, "patient_id"])
            iva_p = set(df_tr.loc[df_tr["inner_fold"] == inf, "patient_id"])
            assert itr_p.isdisjoint(iva_p)

    y_all = df["label"].to_numpy()

    oof_img_rows = []
    oof_les_rows = []
    fold_records = {m: [] for m in MODELS}
    train_times = {m: [] for m in MODELS}

    for model in MODELS:
        feats = np.load(FEAT_DIR / FEATURE_FILES[model])
        assert feats.shape[0] == n_img and np.isfinite(feats).all()
        grid = param_grid(model)

        print("\n" + "-" * 78)
        print(f"{model}: {DESCRIPTIONS[model]} (dim={feats.shape[1]}, configs={len(grid)})")
        t_model = time.perf_counter()

        img_probs = np.full(n_img, np.nan)
        img_tau_spec80 = np.full(n_img, np.nan)
        les_oof_parts = []

        for of in outer_folds:
            tr_idx = np.flatnonzero((df["outer_fold"] != of).values)
            te_idx = np.flatnonzero((df["outer_fold"] == of).values)
            df_tr = df.iloc[tr_idx].reset_index(drop=True)
            df_te = df.iloc[te_idx].reset_index(drop=True)
            X_tr, y_tr = feats[tr_idx], y_all[tr_idx]
            X_te = feats[te_idx]

            inner_splits = []
            for inf in inner_folds:
                itr = np.flatnonzero((df_tr["inner_fold"] != inf).values)
                iva = np.flatnonzero((df_tr["inner_fold"] == inf).values)
                inner_splits.append((itr, iva))

            # 1. Inner CV hyperparameter selection by lesion-level log-loss
            best_loss = float("inf")
            best_params = None
            best_p_inner_img = None

            for params in grid:
                p_in = np.full(len(tr_idx), np.nan)
                for itr, iva in inner_splits:
                    est = build_estimator(model, params)
                    est.fit(X_tr[itr], y_tr[itr])
                    p_in[iva] = est.predict_proba(X_tr[iva])[:, 1]
                assert not np.isnan(p_in).any()
                les_in = aggregate_lesion(df_tr, p_in)
                loss_les = float(log_loss(les_in["label"].values, les_in["prob"].values, labels=[0, 1]))
                if loss_les < best_loss:
                    best_loss = loss_les
                    best_params = params
                    best_p_inner_img = p_in

            # 2. Calibrate all thresholds on inner OOF lesion predictions
            les_inner = aggregate_lesion(df_tr, best_p_inner_img)
            cal = calibrate_all_thresholds(
                les_inner["prob"].to_numpy(), les_inner["label"].to_numpy()
            )

            # 3. Refit on full outer training images
            t_fit0 = time.perf_counter()
            est_full = build_estimator(model, best_params)
            est_full.fit(X_tr, y_tr)
            t_fit = time.perf_counter() - t_fit0
            train_times[model].append(t_fit)

            # 4. Predict outer test fold (image -> lesion arithmetic mean)
            p_te_img = est_full.predict_proba(X_te)[:, 1]
            img_probs[te_idx] = p_te_img
            img_tau_spec80[te_idx] = cal["spec80"]["tau"]

            les_te = aggregate_lesion(df_te, p_te_img)
            les_te["model"] = model
            les_te["tau_spec80"] = cal["spec80"]["tau"]
            les_te["tau_sens80"] = cal["sens80"]["tau"]
            les_te["tau_acc75"] = cal["acc75"]["tau"]
            les_te["tau_05"] = 0.50
            les_te["tau_youden"] = cal["youden"]["tau"]

            les_te["pred_spec80"] = (les_te["prob"] >= cal["spec80"]["tau"]).astype(int)
            les_te["pred_sens80"] = (les_te["prob"] >= cal["sens80"]["tau"]).astype(int)
            les_te["pred_acc75"] = (les_te["prob"] >= cal["acc75"]["tau"]).astype(int)
            les_te["pred_05"] = (les_te["prob"] >= 0.50).astype(int)
            les_te["pred_youden"] = (les_te["prob"] >= cal["youden"]["tau"]).astype(int)
            les_oof_parts.append(les_te)

            fold_records[model].append({
                "outer_fold": of,
                "n_train_images": int(len(tr_idx)),
                "n_test_images": int(len(te_idx)),
                "n_train_lesions": int(len(les_inner)),
                "n_test_lesions": int(len(les_te)),
                "best_params": best_params,
                "inner_lesion_log_loss": round(best_loss, 6),
                "tau_spec80": round(cal["spec80"]["tau"], 6),
                "inner_spec_at_spec80": round(cal["spec80"]["inner_spec"], 4),
                "inner_sens_at_spec80": round(cal["spec80"]["inner_sens"], 4),
                "tau_sens80": round(cal["sens80"]["tau"], 6),
                "inner_spec_at_sens80": round(cal["sens80"]["inner_spec"], 4),
                "tau_acc75": round(cal["acc75"]["tau"], 6),
                "inner_acc_at_acc75": round(cal["acc75"]["inner_acc"], 4),
                "tau_youden": round(cal["youden"]["tau"], 6),
                "fit_seconds": round(t_fit, 4),
            })
            print(
                f"  {of}: best={best_params} logloss={best_loss:.4f} "
                f"tau80={cal['spec80']['tau']:.4f} (inSpec={cal['spec80']['inner_spec']:.3f}, "
                f"inSens={cal['spec80']['inner_sens']:.3f}) fit={t_fit:.2f}s"
            )

        assert not np.isnan(img_probs).any()
        assert img_probs.min() >= 0.0 and img_probs.max() <= 1.0

        les_all_m = pd.concat(les_oof_parts, ignore_index=True)
        # Reorder to match final_locked_lesions.csv
        les_all_m = les_ref[["lesion_key"]].merge(les_all_m, on="lesion_key", how="left")
        assert len(les_all_m) == n_les and les_all_m["prob"].notna().all()

        y_l = les_all_m["label"].to_numpy()
        p_l = les_all_m["prob"].to_numpy()
        d_l = les_all_m["pred_spec80"].to_numpy()
        sens_l = float(np.mean(d_l[y_l == 1] == 1))
        spec_l = float(np.mean(d_l[y_l == 0] == 0))
        taus = np.array([r["tau_spec80"] for r in fold_records[model]])
        print(
            f"  LESION OOF (n={n_les}): prob=[{p_l.min():.4f}, {p_l.max():.4f}] "
            f"| sens={sens_l:.3f} spec={spec_l:.3f} "
            f"| tau={taus.mean():.4f} +/- {taus.std(ddof=1):.4f} "
            f"| wall={time.perf_counter() - t_model:.1f}s"
        )

        for i in range(n_img):
            oof_img_rows.append({
                "model": model,
                "img_id": df.loc[i, "img_id"],
                "patient_id": df.loc[i, "patient_id"],
                "lesion_key": df.loc[i, "lesion_key"],
                "age_group": df.loc[i, "age_group"],
                "in_age_analysis": bool(df.loc[i, "in_age_analysis"]),
                "label": int(y_all[i]),
                "outer_fold": df.loc[i, "outer_fold"],
                "prob": float(img_probs[i]),
                "tau_spec80": float(img_tau_spec80[i]),
                "pred_spec80": int(img_probs[i] >= img_tau_spec80[i]),
            })
        oof_les_rows.append(les_all_m)

    oof_img = pd.DataFrame(oof_img_rows)
    oof_les = pd.concat(oof_les_rows, ignore_index=True)
    oof_img.to_csv(PRED_DIR / "pad_oof_image_probs.csv", index=False, encoding="utf-8")
    oof_les.to_csv(PRED_DIR / "pad_oof_lesion_probs.csv", index=False, encoding="utf-8")

    summary = {}
    thresh_rows = []
    for m in MODELS:
        taus = [r["tau_spec80"] for r in fold_records[m]]
        in_sp = [r["inner_spec_at_spec80"] for r in fold_records[m]]
        summary[m] = {
            "description": DESCRIPTIONS[m],
            "feature_dim": int(np.load(FEAT_DIR / FEATURE_FILES[m], mmap_mode="r").shape[1]),
            "folds": fold_records[m],
            "tau_spec80_mean": round(float(np.mean(taus)), 6),
            "tau_spec80_sd": round(float(np.std(taus, ddof=1)), 6),
            "tau_spec80_cv": round(float(np.std(taus, ddof=1) / np.mean(taus)), 4),
            "inner_spec_mean": round(float(np.mean(in_sp)), 4),
            "mean_fit_seconds": round(float(np.mean(train_times[m])), 4),
            "sd_fit_seconds": round(float(np.std(train_times[m], ddof=1)), 4),
        }
        thresh_rows.append({
            "Model": m,
            "tau_mean": summary[m]["tau_spec80_mean"],
            "tau_sd": summary[m]["tau_spec80_sd"],
            "tau_cv": summary[m]["tau_spec80_cv"],
            "inner_spec_mean": summary[m]["inner_spec_mean"],
            "mean_fit_s": summary[m]["mean_fit_seconds"],
        })

    with open(PRED_DIR / "pad_fold_params.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    pd.DataFrame(thresh_rows).to_csv(
        TAB_DIR / "PAD_Table_Fold_Thresholds.csv", index=False, encoding="utf-8"
    )

    print(f"\nwritten: {PRED_DIR}")
    print(f"written: {TAB_DIR / 'PAD_Table_Fold_Thresholds.csv'}")
    print(f"total wall time: {time.perf_counter() - t_all:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
