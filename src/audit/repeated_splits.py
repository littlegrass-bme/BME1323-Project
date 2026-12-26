"""Repeat the 5 by 4 train/tune/threshold procedure on the same fixed feature vectors.

The primary split and nine fresh allocations reuse the same observations.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from fairness import common as cm
from matched_controls import predict_extension
from models import SEED, aggregate_lesion, build_estimator, select_model
from pad_folds import balance_folds, build_inner, partitions, patients_from_images

MODELS = ("M1", "M4a", "M4b")
SEEDS = [SEED] + [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(SEED).spawn(9)]


def split(data, ds, seed):
    if ds == "ddi":
        strata = data["strat"]
        outer = StratifiedKFold(5, shuffle=True, random_state=seed)
        for k, (train, test) in enumerate(outer.split(strata, strata), 1):
            inner = StratifiedKFold(4, shuffle=True, random_state=seed)
            yield k, train, test, list(inner.split(train, strata[train]))
    else:
        rows = data["df"]
        patients = patients_from_images(rows)
        patients["outer_fold"] = balance_folds(patients, 5, seed)
        outer = rows.patient_id.map(patients.set_index("patient_id").outer_fold)
        yield from partitions(rows.assign(outer_fold=outer), build_inner(patients, (seed + 1) % 2**32))


def predict(data, ds, model, splits):
    pad = ds == "pad"
    X = data["feats"][model]
    y = data["y_img"] if pad else data["y"]
    case_id = "lesion_key" if pad else "DDI_ID"
    parts = []
    for k, tr, te, inner in splits:
        rows = data["df"].iloc[tr] if pad else None
        _, params, scores = select_model(model, X[tr], y[tr], inner, pad_rows=rows)
        if pad:
            inn = aggregate_lesion(rows, scores)
            cut = cm.primary_cut(inn.prob.to_numpy(), inn.label.to_numpy())
        else:
            cut = cm.primary_cut(scores, y[tr])
        p = build_estimator(model, params).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        if pad:
            part = aggregate_lesion(data["df"].iloc[te], p)[[case_id, "prob"]]
        else:
            part = data["meta"].iloc[te][[case_id]].assign(prob=p)
        parts.append(part.assign(pred=(part.prob >= cut).astype(int), fold=k))
    return pd.concat(parts).set_index(case_id, verify_integrity=True)


EXTENSIONS = {"M4b_A2_GroupDRO": ("M4b", "A2_GroupDRO"), "M2+M4a": ("M4a", "fusion")}


def primary_extensions():
    pred = ROOT / "outputs/fairness/predictions"
    result = {}
    for name, file, col in (("M4b_A2_GroupDRO", "fair_training", "key"), ("M2+M4a", "fusion", "model")):
        tab = pd.read_csv(pred / f"pad_{file}_lesion_oof.csv", float_precision="round_trip")
        result[name] = tab[tab[col] == name].set_index("lesion_key", verify_integrity=True)
    return result


def evaluate(ds):
    ddi = ds == "ddi"
    data = cm.load_ddi_bundle() if ddi else cm.load_pad_bundle()
    case = "DDI_ID" if ddi else "lesion_key"
    path = "ddi/predictions/oof_probabilities.csv" if ddi else "pad/predictions/pad_oof_lesion_probs.csv"
    main = pd.read_csv(ROOT / "outputs" / path, keep_default_na=False, float_precision="round_trip")
    reference = main[main.model == "M1"].set_index(case, verify_integrity=True)
    y = reference["malignant" if ddi else "label"].to_numpy()
    group = reference["skin_tone" if ddi else "age_group"].to_numpy()
    target = 1 if ddi else 0
    extensions = {} if ddi else primary_extensions()
    results = []
    for i, seed in enumerate(SEEDS):
        splits = list(split(data, ds, seed)) if i else data["outer_splits"]
        current = {}
        for model in (*MODELS, *extensions):
            if model in extensions:
                base, method = EXTENSIONS[model]
                if i:
                    a = predict_extension(data, ds, base, method, splits).set_index(case, verify_integrity=True)
                else:
                    a = extensions[model]
            else:
                base = "M1"
                if i:
                    a = predict(data, ds, model, splits)
                else:
                    a = main[main.model == model].set_index(case, verify_integrity=True)
            assert set(a.index) == set(reference.index)
            a = a.loc[reference.index]
            pred_col = "pred" if i and model in MODELS else ("pred_tau80" if ddi else "pred_spec80")
            prob, d = a.prob.to_numpy(), a[pred_col].to_numpy()
            rates = [float(np.mean(d[(y == target) & (group == g)] == target)) for g in data["groups"]]
            auc = float(roc_auc_score(y, prob))
            gap = rates[-1] - rates[0]
            current[model] = dict(auc=auc, gap=gap, minimum=min(rates), spread=np.ptp(rates))
            r = current[base]
            results.append(dict(cohort=ds, split=i+1, allocation_seed=seed, model=model, reference=base,
                                lower=rates[0], middle=rates[1], upper=rates[2], **current[model],
                                delta_auc=auc-r["auc"], signed_change=gap-r["gap"],
                                absolute_reduction=abs(r["gap"])-abs(gap),
                                range_reduction=r["spread"]-current[model]["spread"],
                                worst_gain=min(rates)-r["minimum"]))
        print(ds, "split", i+1, "of", len(SEEDS), "complete", flush=True)
    return results


if __name__ == "__main__":
    pd.DataFrame(evaluate("ddi") + evaluate("pad")).to_csv(
        ROOT / "outputs/audit/repeated_splits.csv", index=False
    )
