"""02_pad_run_cv.py

Nested 5x4 patient-level cross-validation for PAD-UFES-20 across all 6 models
(M1, M2, M3a, M3b, M4a, M4b) using the locked splits in final_locked_analysis.csv.

Key rules:
- Patient-level grouping: five outer folds and four inner folds per outer training set.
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
from pathlib import Path

import numpy as np
import pandas as pd
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pad_folds import outer_splits
from models import aggregate_lesion, build_estimator, param_grid, select_model
from thresholds import dual_metrics, policy_cuts

PAD_CACHE = ROOT / "cache" / "padufes"
FEAT_DIR = PAD_CACHE / "features"
PRED_DIR = ROOT / "outputs" / "pad" / "predictions"
TAB_DIR = ROOT / "outputs" / "pad" / "tables"
PRED_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
SPEC_TARGET = 0.80
TOL = 1e-12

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


def cutoff_record(scores, labels, tau, *, primary):
    stats = dual_metrics(labels, scores >= tau)
    out = {"tau": tau, **{"inner_" + k: v for k, v in stats.items()}}
    if primary:
        out["floor_met"] = stats["spec"] >= SPEC_TARGET - TOL
        out["ties"] = int(np.sum(scores[labels == 0] == tau))
    return out


def calibrate_all_thresholds(p_les: np.ndarray, y_les: np.ndarray) -> dict:
    """Use the shared cutoffs for the five recorded PAD decision columns."""
    cuts = policy_cuts(p_les, y_les, "pad")
    rules = {"spec80": "spec=0.80", "sens80": "sens=0.80", "acc75": "acc=0.75",
             "05": "tau=0.50", "youden": "youden_max"}
    return {name: cutoff_record(p_les, y_les, cuts[key], primary=name == "spec80")
            for name, key in rules.items()}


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
    partitions = list(outer_splits(df, PAD_CACHE))
    print(f"images: {n_img}, lesions: {n_les}, patients: {df['patient_id'].nunique()}")
    print(f"outer folds: {len(partitions)}, inner folds per training set: {len(partitions[0][-1])}")

    y_all = df["label"].to_numpy()

    oof_img_rows = []
    oof_les_rows = []
    inner_les_rows = []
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

        for of, tr_idx, te_idx, inner_splits in partitions:
            df_tr = df.iloc[tr_idx].reset_index(drop=True)
            df_te = df.iloc[te_idx].reset_index(drop=True)
            X_tr, y_tr = feats[tr_idx], y_all[tr_idx]
            X_te = feats[te_idx]

            for j, (_, valid) in enumerate(inner_splits):
                df_tr.loc[valid, "inner_fold"] = f"fold{j}"

            # 1. Inner CV hyperparameter selection by lesion-level log-loss
            best_loss, best_params, best_p_inner_img = select_model(
                model, X_tr, y_tr, inner_splits, pad_rows=df_tr,
            )

            # 2. Calibrate all thresholds on inner OOF lesion predictions
            les_inner = aggregate_lesion(df_tr, best_p_inner_img)
            # Cache selected inner scores locally. Step 05 and the audit can
            # now reuse the exact training-fold calibration sample.
            inner_les_rows.append(les_inner[["lesion_key", "label", "prob"]].assign(
                model=model, held_out_fold=of,
                inner_fold=les_inner.lesion_key.map(df_tr.groupby("lesion_key").inner_fold.first())))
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
            for name, details in cal.items():
                les_te["tau_" + name] = details["tau"]
            for name in cal:
                les_te["pred_" + name] = (les_te.prob >= les_te["tau_" + name]).astype(int)
            les_oof_parts.append(les_te)

            fold_records[model].append({
                "outer_fold": of,
                "n_train_images": int(len(tr_idx)),
                "n_test_images": int(len(te_idx)),
                "n_train_lesions": int(len(les_inner)),
                "n_test_lesions": int(len(les_te)),
                "best_params": best_params,
                "inner_lesion_log_loss": round(best_loss, 6),
                "tau_spec80": float(cal["spec80"]["tau"]),
                "inner_spec_at_spec80": round(cal["spec80"]["inner_spec"], 4),
                "inner_sens_at_spec80": round(cal["spec80"]["inner_sens"], 4),
                "tau_sens80": float(cal["sens80"]["tau"]),
                "inner_spec_at_sens80": round(cal["sens80"]["inner_spec"], 4),
                "tau_acc75": float(cal["acc75"]["tau"]),
                "inner_acc_at_acc75": round(cal["acc75"]["inner_acc"], 4),
                "tau_youden": float(cal["youden"]["tau"]),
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

    pd.concat(inner_les_rows, ignore_index=True).to_csv(
        PRED_DIR / "pad_inner_lesion_probs.csv", index=False, encoding="utf-8")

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
