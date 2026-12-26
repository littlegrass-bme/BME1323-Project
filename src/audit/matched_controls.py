"""Cross-fit training, feature, demographic and matched control arms on the same partitions."""

from __future__ import annotations

import importlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from fairness import common as cm

train = importlib.import_module("fairness.02_fairness_aware_training")
augment = importlib.import_module("fairness.03_demographic_and_feature_fusion")
PRED = ROOT / "outputs/fairness/predictions"


def predict_extension(data, ds, model, method, splits, temperature_rows=None):
    """Tune an extra head using the same training and cutoff rules in every split."""
    ddi = ds == "ddi"
    key = "DDI_ID" if ddi else "lesion_key"
    X = data["feats"][model]
    y = data["y" if ddi else "y_img"]
    source = data["meta" if ddi else "df"]
    grp = data["group"] if ddi else source.age_group.to_numpy()
    eligible = np.ones(len(y), bool) if ddi else source.in_age_analysis.to_numpy()
    result = []
    for fold, tr, te, inner in splits:
        rows = None if ddi else source.iloc[tr].reset_index(drop=True)
        if method in ("scaled", "fusion"):
            m2 = data["feats"]["M2"]
            grid = (0.,) if method == "scaled" else augment.FUSION_ALPHA_GRID
            probs, scores, cfg = augment.block_cv(
                X[tr], y[tr], X[te], inner, extra=m2[tr], extra_test=m2[te], grid=grid, rows=rows)
        else:
            probs, cfg, scores = train.fit_intervention(
                method, X[tr], y[tr], grp[tr], eligible[tr], data["groups"], inner, X[te], rows)
        cutoff = cm.primary_cut(*scores)
        if temperature_rows is not None:
            # PAD aggregation preserves first occurrence of each lesion in the training rows.
            ids = source.iloc[tr][key].to_numpy() if ddi else rows[key].unique()
            temperature_rows.append(pd.DataFrame({
                key: ids, "label": scores[1], "prob": scores[0], "held_out_fold": fold,
            }))
        if ddi:
            part = source.iloc[te][["DDI_ID", "skin_tone", "malignant"]].assign(prob=probs)
        else:
            part = cm.aggregate_pad_lesions(source.iloc[te], probs)
        result.append(part.assign(outer_fold=fold, cutoff=cutoff, **cfg,
                                  pred_spec80=(part.prob >= cutoff).astype(int)))
    full = pd.concat(result, ignore_index=True)
    reference = source if ddi else data["les_ref"]
    assert full[key].is_unique and set(full[key]) == set(reference[key])
    return full.set_index(key, verify_integrity=True).loc[reference[key]].reset_index()


def main():
    PRED.mkdir(parents=True, exist_ok=True)
    for ds, data in (("ddi", cm.load_ddi_bundle()), ("pad", cm.load_pad_bundle())):
        ddi = ds == "ddi"
        anchors = ("M2", "M4a") if ddi else ("M4a", "M4b")
        suffix = "_oof.csv" if ddi else "_lesion_oof.csv"
        plans = {
            "fair_training": [(m, arm) for m in anchors
                              for arm in ("A1_Reweight", "A2_GroupDRO", "A3_GapPenalty")],
            "fusion": [(m, "fusion") for m in ("M4a", "M4b")],
            "controls": [(m, "scaled") for m in ("M4a", "M4b")] +
                        [(m, arm) for m in anchors for arm in ("pooled", "fixed")],
        }
        inner = []
        for family, pairs in plans.items():
            column = "key" if family == "fair_training" else "model"
            parts = []
            for m, method in pairs:
                name = "M2+" + m if method == "fusion" else m + "_" + method
                print(ds, name, flush=True)
                calibrate = method == "A2_GroupDRO" and m == anchors[-1]
                part = predict_extension(data, ds, m, method, data["outer_splits"],
                                         inner if calibrate else None)
                part[column] = name
                parts.append(part)
            ext = ".csv" if family == "controls" else suffix
            pd.concat(parts, ignore_index=True).to_csv(PRED / (ds + "_" + family + ext), index=False)
        pd.concat(inner, ignore_index=True).to_csv(
            PRED / f"{ds}_{anchors[-1].lower()}_dro_inner.csv", index=False)
        demo = (augment.ddi_demographic_predictions(data) if ddi else
                augment.pad_demographic_predictions(data, augment.make_pad_demo(data["df"])))
        demo.to_csv(PRED / (ds + "_demo" + suffix), index=False)


if __name__ == "__main__":
    main()
