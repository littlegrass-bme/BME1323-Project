"""03_run_cv.py

Nested cross-validation with leak-free threshold calibration.

Design (fixed by AI_EXECUTION_PLAN.md sections 4.1-4.2)
-------------------------------------------------------
Outer : StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        stratification key = skin_tone + "_" + malignant  (6 joint strata)
Inner : StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
        run only on the 4/5 outer-training data

Per outer fold k:
  1. inner CV picks the hyper-parameter minimising neg_log_loss
  2. inner OOF probabilities p_inner are produced with that hyper-parameter
  3. tau_k = 80th percentile of p_inner over inner BENIGN cases only
     (this realises "overall specificity = 80%" on unseen data)
  4. the model is refitted on the whole 4/5 training fold
  5. p_test is predicted for the held-out 1/5 fold and thresholded with the
     frozen tau_k, never touching test labels

No class_weight='balanced', no oversampling: probabilities stay on the
natural 26.1% prevalence scale so that Brier score and calibration are honest.

Outputs
-------
outputs/predictions/oof_probabilities.csv   long format, 656 x 6 models
outputs/predictions/inner_oof_probs.csv     inner OOF probs per outer fold
outputs/predictions/fold_params.json        per-fold hyper-params, tau_k, timings
outputs/tables/TableS2_Fold_Thresholds.csv  tau_k stability across folds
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
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
PRED = ROOT / "outputs" / "predictions"
TABLES = ROOT / "outputs" / "tables"
for d in (PRED, TABLES):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
# Serial execution on purpose: the workspace path contains non-ASCII characters
# and joblib's memmapping resource tracker crashes on such TEMP paths
# (UnicodeEncodeError in multiprocessing.resource_tracker). With n=656 the
# multiprocessing overhead is larger than the gain, so n_jobs=1 everywhere.
N_JOBS = 1
N_OUTER = 5
N_INNER = 4
SPEC_TARGET = 0.80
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
    """Pipeline: StandardScaler -> classifier (scaler fitted inside each fold)."""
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


def specificity_threshold(p_benign: np.ndarray, target: float = SPEC_TARGET) -> float:
    """Score threshold giving `target` specificity on benign cases.

    Predict positive when p >= tau. With tau at the (1-target) quantile of the
    benign score distribution, a fraction `target` of benign cases fall below it.
    """
    return float(np.quantile(p_benign, target, method="linear"))


def main() -> int:
    t_all = time.perf_counter()
    print("=" * 78)
    print("STEP 03  NESTED 5x4 CROSS-VALIDATION")
    print("=" * 78)

    meta = pd.read_csv(CACHE / "feature_ids.csv")
    meta["malignant"] = meta["malignant"].astype(str).str.lower().isin(["true", "1", "yes"])
    meta["skin_tone"] = meta["skin_tone"].astype(int)
    y = meta["malignant"].to_numpy().astype(int)
    strat = (meta["skin_tone"].astype(str) + "_" + meta["malignant"].astype(str)).to_numpy()
    n = len(meta)

    print(f"images           : {n}")
    print(f"malignant        : {y.sum()} ({100*y.mean():.1f}%)")
    print(f"strata           : {dict(pd.Series(strat).value_counts())}")
    print(f"outer folds      : {N_OUTER} (StratifiedKFold, shuffle, seed={SEED})")
    print(f"inner folds      : {N_INNER}")
    print(f"threshold rule   : tau_k = Q80(p_inner[benign])  -> specificity {SPEC_TARGET:.0%}")
    print(f"class_weight     : none (probabilities on natural prevalence scale)")

    oof_rows = []
    inner_rows = []
    fold_records = {m: [] for m in MODELS}
    train_times = {m: [] for m in MODELS}

    for model in MODELS:
        feats = np.load(CACHE / FEATURE_FILES[model])
        if not np.isfinite(feats).all():
            raise RuntimeError(f"{model}: non-finite features on disk")
        probs = np.full(n, np.nan)
        folds_assigned = np.zeros(n, dtype=int)
        grid = param_grid(model)

        print("\n" + "-" * 78)
        print(f"{model}: {DESCRIPTIONS[model]}")
        print(f"  feature dim {feats.shape[1]}, candidate configs {len(grid)}")
        t_model = time.perf_counter()

        outer = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=SEED)
        for k, (tr_idx, te_idx) in enumerate(outer.split(feats, strat), start=1):
            t_fold = time.perf_counter()
            X_tr, y_tr = feats[tr_idx], y[tr_idx]
            X_te = feats[te_idx]
            strat_tr = strat[tr_idx]

            inner = StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=SEED)

            # --- 1. inner hyper-parameter search by log loss ----------------
            losses, configs = [], []
            for params in grid:
                est = build_estimator(model, params)
                scores = cross_val_score(
                    est, X_tr, y_tr, cv=inner, scoring="neg_log_loss", n_jobs=N_JOBS
                )
                losses.append(-float(np.mean(scores)))
                configs.append(params)
            best_i = int(np.argmin(losses))
            best = configs[best_i]
            best_loss = losses[best_i]

            # --- 2. inner OOF probabilities with the selected config --------
            est = build_estimator(model, best)
            p_inner = cross_val_predict(
                est, X_tr, y_tr, cv=inner, method="predict_proba", n_jobs=N_JOBS
            )[:, 1]

            # --- 3. leak-free threshold from inner benign scores ------------
            tau = specificity_threshold(p_inner[y_tr == 0])
            inner_spec = float(np.mean(p_inner[y_tr == 0] < tau))
            inner_sens = float(np.mean(p_inner[y_tr == 1] >= tau))

            # --- 4. refit on the full outer-training fold -------------------
            t_fit0 = time.perf_counter()
            est.fit(X_tr, y_tr)
            t_fit = time.perf_counter() - t_fit0
            train_times[model].append(t_fit)

            # --- 5. predict the untouched outer test fold ------------------
            p_te = est.predict_proba(X_te)[:, 1]
            probs[te_idx] = p_te
            folds_assigned[te_idx] = k

            for local_i, global_i in enumerate(tr_idx):
                inner_rows.append(
                    {
                        "model": model,
                        "outer_fold": k,
                        "row_index": int(global_i),
                        "DDI_ID": int(meta.loc[global_i, "DDI_ID"]),
                        "skin_tone": int(meta.loc[global_i, "skin_tone"]),
                        "malignant": int(y[global_i]),
                        "p_inner": float(p_inner[local_i]),
                    }
                )

            fold_records[model].append(
                {
                    "outer_fold": k,
                    "n_train": int(len(tr_idx)),
                    "n_test": int(len(te_idx)),
                    "best_params": best,
                    "inner_log_loss": round(best_loss, 6),
                    "tau_k": round(tau, 6),
                    "inner_specificity_at_tau": round(inner_spec, 4),
                    "inner_sensitivity_at_tau": round(inner_sens, 4),
                    "fit_seconds": round(t_fit, 4),
                }
            )
            print(
                f"  fold {k}: best={best} logloss={best_loss:.4f} "
                f"tau_k={tau:.4f} inSpec={inner_spec:.3f} inSens={inner_sens:.3f} "
                f"fit={t_fit:.2f}s"
            )

        # --- OOF sanity -----------------------------------------------------
        if np.isnan(probs).any():
            raise RuntimeError(f"{model}: OOF probabilities contain NaN")
        if probs.min() < 0 or probs.max() > 1:
            raise RuntimeError(f"{model}: OOF probabilities outside [0, 1]")

        # realised specificity at the fold-specific thresholds
        taus = np.array([r["tau_k"] for r in fold_records[model]])
        tau_per_img = np.array([taus[f - 1] for f in folds_assigned])
        pred = (probs >= tau_per_img).astype(int)
        spec_all = float(np.mean(pred[y == 0] == 0))
        sens_all = float(np.mean(pred[y == 1] == 1))
        print(
            f"  OOF check: min={probs.min():.4f} max={probs.max():.4f} NaN=0 "
            f"| realised sens={sens_all:.3f} spec={spec_all:.3f} "
            f"| tau {taus.mean():.4f} +/- {taus.std(ddof=1):.4f} "
            f"| {time.perf_counter() - t_model:.1f}s"
        )

        for i in range(n):
            oof_rows.append(
                {
                    "model": model,
                    "row_index": i,
                    "DDI_ID": int(meta.loc[i, "DDI_ID"]),
                    "DDI_file": meta.loc[i, "DDI_file"],
                    "skin_tone": int(meta.loc[i, "skin_tone"]),
                    "malignant": int(y[i]),
                    "outer_fold": int(folds_assigned[i]),
                    "prob": float(probs[i]),
                    "tau_fold": float(tau_per_img[i]),
                    "pred_tau80": int(pred[i]),
                }
            )

    # ---------------------------------------------------------------- write
    oof = pd.DataFrame(oof_rows)
    oof.to_csv(PRED / "oof_probabilities.csv", index=False, encoding="utf-8")
    pd.DataFrame(inner_rows).to_csv(
        PRED / "inner_oof_probs.csv", index=False, encoding="utf-8"
    )

    summary = {}
    for m in MODELS:
        taus = [r["tau_k"] for r in fold_records[m]]
        summary[m] = {
            "description": DESCRIPTIONS[m],
            "feature_dim": int(np.load(CACHE / FEATURE_FILES[m], mmap_mode="r").shape[1]),
            "folds": fold_records[m],
            "tau_mean": round(float(np.mean(taus)), 6),
            "tau_sd": round(float(np.std(taus, ddof=1)), 6),
            "tau_min": round(float(np.min(taus)), 6),
            "tau_max": round(float(np.max(taus)), 6),
            "tau_cv": round(float(np.std(taus, ddof=1) / np.mean(taus)), 4),
            "mean_fit_seconds": round(float(np.mean(train_times[m])), 4),
            "sd_fit_seconds": round(float(np.std(train_times[m], ddof=1)), 4),
        }
    with open(PRED / "fold_params.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Table S2: threshold stability
    rows = []
    for m in MODELS:
        s = summary[m]
        rows.append(
            {
                "Model": m,
                "Description": DESCRIPTIONS[m],
                "Feature dim": s["feature_dim"],
                "tau_1": s["folds"][0]["tau_k"],
                "tau_2": s["folds"][1]["tau_k"],
                "tau_3": s["folds"][2]["tau_k"],
                "tau_4": s["folds"][3]["tau_k"],
                "tau_5": s["folds"][4]["tau_k"],
                "tau mean": s["tau_mean"],
                "tau SD": s["tau_sd"],
                "tau range": f"{s['tau_min']:.4f}-{s['tau_max']:.4f}",
                "tau CV": s["tau_cv"],
                "Mean fit time (s)": s["mean_fit_seconds"],
            }
        )
    t2 = pd.DataFrame(rows)
    t2.to_csv(TABLES / "TableS2_Fold_Thresholds.csv", index=False, encoding="utf-8")

    print("\n" + "=" * 78)
    print("THRESHOLD STABILITY ACROSS OUTER FOLDS")
    print("=" * 78)
    print(f"{'Model':<6}{'tau mean':>10}{'tau SD':>9}{'tau min':>9}{'tau max':>9}{'CV':>8}{'fit(s)':>9}")
    for m in MODELS:
        s = summary[m]
        print(
            f"{m:<6}{s['tau_mean']:>10.4f}{s['tau_sd']:>9.4f}{s['tau_min']:>9.4f}"
            f"{s['tau_max']:>9.4f}{s['tau_cv']:>8.3f}{s['mean_fit_seconds']:>9.2f}"
        )

    print("\n-- OOF realised operating points (tau = fold-specific Q80 benign) --")
    print(f"{'Model':<6}{'Sens':>8}{'Spec':>8}{'AUC':>8}{'Brier':>8}")
    from sklearn.metrics import brier_score_loss, roc_auc_score

    for m in MODELS:
        sub = oof[oof["model"] == m]
        yy, pp, dd = sub["malignant"].to_numpy(), sub["prob"].to_numpy(), sub["pred_tau80"].to_numpy()
        print(
            f"{m:<6}{np.mean(dd[yy==1]):>8.3f}{np.mean(dd[yy==0]==0):>8.3f}"
            f"{roc_auc_score(yy,pp):>8.3f}{brier_score_loss(yy,pp):>8.3f}"
        )

    print(f"\nwritten: {PRED/'oof_probabilities.csv'}  ({len(oof)} rows)")
    print(f"written: {PRED/'inner_oof_probs.csv'}   ({len(inner_rows)} rows)")
    print(f"written: {PRED/'fold_params.json'}")
    print(f"written: {TABLES/'TableS2_Fold_Thresholds.csv'}")
    print(f"total wall time: {time.perf_counter()-t_all:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
