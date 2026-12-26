"""Fit four DDI preprocessing arms. See step 44 for paired inference.

P0 uses the original inputs, P1 removes artifacts, P2 adds normalization
and P3 adds training-only augmentation to P1. Predictions and their source
folds are kept in the private run cache.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedKFold
from image_features import FrozenBackbone, channel_stats, contrast_features, rgb_to_hsv_float

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference import compute_metrics as mets
from models import build_estimator, select_model
from thresholds import specificity_floor_cut  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ["BME_DATA_ROOT"]) / "ddi_data"
IMG = DATA / "Files_files"
CACHE = ROOT / "cache"
PRED = ROOT / "outputs" / "ddi" / "predictions"
TABLES = ROOT / "outputs" / "ddi" / "tables"

SEED = 42
N_OUTER = 5
N_INNER = 4
SPEC_TARGET = 0.80
MODELS = ["M2", "M4a"]
ARMS = ["P0", "P1", "P2", "P3"]

from ddi_preprocess import P1_PARAMS, P2_PARAMS, apply_p1 as p1_with_info, apply_p2  # noqa: E402


def load_rgb(ddi_id: int, files: dict) -> np.ndarray:
    with Image.open(IMG / files[ddi_id]) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def features_m2(rgb_u8):
    rgb = rgb_u8.astype(np.float32) / 255.0
    stack = np.concatenate([rgb, rgb_to_hsv_float(rgb)], axis=-1)
    return np.concatenate([channel_stats(stack), contrast_features(stack)])


def augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Training-fold augmentation: flips, small rotations, mild brightness."""
    out = img
    if rng.random() < 0.5:
        out = out[:, ::-1]
    if rng.random() < 0.5:
        out = out[::-1, :]
    if rng.random() < 0.5:
        h, w = out.shape[:2]
        ang = rng.uniform(-10, 10)
        Mx = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        out = cv2.warpAffine(out, Mx, (w, h), borderMode=cv2.BORDER_REFLECT)
    if rng.random() < 0.5:
        f = rng.uniform(0.92, 1.08)
        out = np.clip(out.astype(np.float32) * f, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(out)


def extract_variants(meta, fold_ids, device):
    """Stream one image at a time. P1 and P3 share unaugmented inputs."""
    ids = meta["DDI_ID"].to_numpy()
    n = len(ids)
    files = dict(zip(ids, meta["DDI_file"]))
    net = FrozenBackbone("resnet50", device)
    transform = net.preprocess()
    vectors, augmented = {}, {}
    for model, dim in [("M2", 36), ("M4a", net.dim)]:
        shape = (len(ids), dim)
        vectors[model] = {arm: np.empty(shape, np.float32) for arm in ("P1", "P2")}
        vectors[model]["P3"] = vectors[model]["P1"]
        augmented[model] = {k: np.full(shape, np.nan, np.float32) for k in range(1, N_OUTER + 1)}

    rngs = {k: np.random.default_rng(SEED + k) for k in range(1, N_OUTER + 1)}
    def embed(rgb):
        tensor = transform(Image.fromarray(rgb)).unsqueeze(0)
        return features_m2(rgb), net.forward_batch(tensor)[0]

    for i, ddi in enumerate(ids):
        p1, _ = p1_with_info(load_rgb(ddi, files))
        for arm, rgb in (("P1", p1), ("P2", apply_p2(p1))):
            vectors["M2"][arm][i], vectors["M4a"][arm][i] = embed(rgb)
        for k, rng in rngs.items():
            if k != fold_ids[i]:
                augmented["M2"][k][i], augmented["M4a"][k][i] = embed(augment(p1, rng))
        if (i + 1) % 100 == 0:
            print(f"Preprocessed {i+1}/{n}")
    return vectors, augmented


def main() -> int:
    t0 = time.perf_counter()
    print("=" * 78)
    print("STEP 42  PREPROCESS EXPERIMENT (P0/P1/P2/P3, paired, same folds)")
    print("=" * 78)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    md = pd.read_csv(DATA / "ddi_metadata.csv")
    md["malignant"] = md["malignant"].astype(str).str.lower().isin(["true", "1", "yes"])
    md["skin_tone"] = md["skin_tone"].astype(int)
    # Preserve the original DDI case order when replaying the stratified folds.
    oof_ref = pd.read_csv(PRED / "oof_probabilities.csv", float_precision="round_trip")
    ref = (oof_ref[oof_ref["model"] == "M2"]
           .sort_values("row_index").reset_index(drop=True))
    man = pd.read_csv(PRED / "inclusion_manifest.csv")
    inc = man[man["included"]][["DDI_ID"]].astype(int)
    meta = inc.merge(md[["DDI_ID", "DDI_file", "skin_tone", "malignant"]], on="DDI_ID")
    meta = meta.set_index("DDI_ID").loc[ref["DDI_ID"].astype(int)].reset_index()
    assert (meta["DDI_ID"].astype(int).to_numpy()
            == ref["DDI_ID"].astype(int).to_numpy()).all(), \
        "experiment cohort order does not match the main analysis"
    y = meta["malignant"].to_numpy().astype(int)
    tone = meta["skin_tone"].to_numpy().astype(int)
    assert (y == ref["malignant"].astype(int).to_numpy()).all()
    assert (tone == ref["skin_tone"].astype(int).to_numpy()).all()
    strat = np.array([f"{t}_{yy}" for t, yy in zip(tone, y)])
    n = len(meta)
    print(f"cohort: {n} images, {y.sum()} malignant, strata "
          f"{dict(pd.Series(strat).value_counts())}")
    print("canonical row order taken from the main analysis OOF file")

    outer = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=SEED)
    folds = list(outer.split(np.zeros(n), strat))
    # prove the fold assignment equals the main analysis before anything else
    fold_from_split = np.zeros(n, dtype=int)
    for k, (_, te) in enumerate(folds, start=1):
        fold_from_split[te] = k
    ref_fold = ref["outer_fold"].to_numpy().astype(int)
    assert (fold_from_split == ref_fold).all(), \
        "fold assignment differs from the main analysis; P0 would not be the baseline"
    print(f"fold assignment identical to the main analysis "
          f"(sizes {np.bincount(fold_from_split)[1:].tolist()})")

    vectors, augmented = extract_variants(meta, ref_fold, device)
    main_inner = pd.read_csv(PRED / "inner_oof_probs.csv", float_precision="round_trip")
    main_params = json.loads((PRED / "fold_params.json").read_text(encoding="utf-8"))
    results = {}
    for model in MODELS:
        feats = vectors[model]
        print(f"\n{'='*78}\n{model}\n{'='*78}")
        for arm in ARMS:
            prob = np.full(n, np.nan)
            cuts = np.zeros(n)
            inner_oof = []
            for k, (tr, te) in enumerate(folds, start=1):
                if arm == "P0":
                    # Baseline scores and cuts came from the same folds in step 03.
                    original = oof_ref[oof_ref.model == model].set_index("DDI_ID", verify_integrity=True)
                    test = original.loc[meta.DDI_ID.iloc[te]]
                    assert test.outer_fold.eq(k).all()
                    prob[te], cuts[te] = test.prob.to_numpy(), test.tau_fold.to_numpy()
                    inner = main_inner[(main_inner.model == model) & (main_inner.outer_fold == k)]
                    params = main_params[model]["folds"][k - 1]
                    assert params["outer_fold"] == k
                    inner_oof.append(inner[["DDI_ID", "malignant", "outer_fold", "inner_fold", "p_inner"]]
                                     .rename(columns={"outer_fold": "held_out_fold", "p_inner": "prob"})
                                     .assign(best_C=params["best_params"]["C"], inner_log_loss=params["inner_log_loss"]))
                    continue
                X = feats[arm]
                Xtr, ytr = X[tr], y[tr]
                extra = augmented[model][k][tr] if arm == "P3" else None
                if extra is not None:
                    assert np.isfinite(extra).all() and np.isnan(augmented[model][k][te]).all()
                inner = StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=SEED)
                inner_splits = list(inner.split(Xtr, strat[tr]))
                inner_fold = np.zeros(len(tr), dtype=int)
                for fold_no, (_, iva) in enumerate(inner_splits, start=1):
                    inner_fold[iva] = fold_no
                best_loss, params, p_in = select_model(model, Xtr, ytr, inner_splits, extra=extra)
                best_C = params["C"]
                cut = specificity_floor_cut(p_in[y[tr] == 0], SPEC_TARGET)["tau"]
                inner_oof.append(pd.DataFrame({
                    "DDI_ID": meta["DDI_ID"].to_numpy()[tr],
                    "malignant": y[tr], "held_out_fold": k, "inner_fold": inner_fold,
                    "prob": p_in, "best_C": best_C, "inner_log_loss": best_loss,
                }))

                if extra is not None:
                    Xtr, ytr = np.vstack((Xtr, extra)), np.tile(ytr, 2)
                mdl = build_estimator(model, params).fit(Xtr, ytr)
                prob[te] = mdl.predict_proba(X[te])[:, 1]
                cuts[te] = cut
            pred = (prob >= cuts).astype(int)
            if arm == "P0":
                main = oof_ref[oof_ref.model == model].set_index("DDI_ID", verify_integrity=True).loc[meta.DDI_ID]
                np.testing.assert_array_equal(pred, main.pred_tau80)
            results[(model, arm)] = {"prob": prob, "pred": pred,
                                     "m": mets(y, prob, pred),
                                     "cut_mean": float(np.mean(cuts))}
            # Persist the out-of-fold probabilities so downstream inference
            # (src/44: Holm, incremental contrasts, paired gap bootstrap) can be
            # recomputed without retraining anything. These are intermediate, so
            # they sit in the git-ignored cache.
            pd.DataFrame({
                "DDI_ID": meta["DDI_ID"].astype(int),
                "skin_tone": tone, "malignant": y,
                "prob": prob, "pred": pred, "cut": cuts,
            }).to_csv(CACHE / f"_prep_probs_{model}_{arm}.csv", index=False)
            pd.concat(inner_oof, ignore_index=True).to_csv(
                CACHE / f"_prep_inner_oof_{model}_{arm}.csv", index=False
            )
            r = results[(model, arm)]["m"]
            print(f"  {arm}: AUC {r['auc']:.3f}  sens {r['sens']:.3f}  "
                  f"spec {r['spec']:.3f}  Brier {r['brier']:.3f}  F1 {r['f1']:.3f}")

    rows_cmp = []
    for model in MODELS:
        for arm in ARMS:
            res = results[(model, arm)]
            m = res["m"]
            g = {}
            for gname, gval in (("FST I-II", 12), ("FST III-IV", 34), ("FST V-VI", 56)):
                g[gname] = mets(y[tone == gval], res["prob"][tone == gval],
                                res["pred"][tone == gval])
            dsens = g["FST V-VI"]["sens"] - g["FST I-II"]["sens"]
            dspec = g["FST V-VI"]["spec"] - g["FST I-II"]["spec"]
            dauc = g["FST V-VI"]["auc"] - g["FST I-II"]["auc"]
            rows_cmp.append({
                "Model": model, "Arm": arm,
                "Overall ROC-AUC": float(m["auc"]),
                "Overall Sensitivity": float(m["sens"]),
                "Overall Specificity": float(m["spec"]),
                "Overall F1": float(m["f1"]),
                "Overall Brier": float(m["brier"]),
                "Overall Accuracy": float(m["acc"]),
                "Sens FST I-II": float(g["FST I-II"]["sens"]),
                "Sens FST III-IV": float(g["FST III-IV"]["sens"]),
                "Sens FST V-VI": float(g["FST V-VI"]["sens"]),
                "Delta Sens (V-VI - I-II)": float(dsens),
                "Delta Spec (V-VI - I-II)": float(dspec),
                "Delta AUC (V-VI - I-II)": float(dauc),
                "Brier FST I-II": float(g["FST I-II"]["brier"]),
                "Brier FST V-VI": float(g["FST V-VI"]["brier"]),
                "Mean cut": float(res["cut_mean"]),
            })
    with open(TABLES / "preprocess_experiment.json", "w", encoding="utf-8") as f:
        json.dump({
            "cohort": {"n": int(n), "n_malignant": int(y.sum())},
            "models": MODELS, "arms": ARMS,
            "P1_params": P1_PARAMS, "P2_params": P2_PARAMS,
            "augmentation": "hflip, vflip, rotate +/-10 deg, brightness x[0.92,1.08]; train folds only",
            "threshold_rule": "specificity floor 0.80 via shared src/thresholds.py",
            "comparison": rows_cmp,
        }, f, indent=2, ensure_ascii=False)

    print(f"\nwritten: {TABLES/'preprocess_experiment.json'}")
    print(f"total wall time: {time.perf_counter()-t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
