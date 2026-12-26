"""Two post hoc analyses fitted inside each training partition.

Temperature scaling uses the selected Group DRO inner predictions. The proxy
adjustment applies an additive shift to logits, using predicted group labels
and benign training cases. The internal FairCal file tag denotes this adaptation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from fairness import common as cm

TAB_DIR = ROOT / "outputs" / "fairness" / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)


PRED = TAB_DIR.parent / "predictions"


def _read(file):
    return pd.read_csv(file, keep_default_na=False, float_precision="round_trip")


def _fit_temperature_1d(logits_in: np.ndarray, y_in: np.ndarray) -> float:
    def _obj(log_t: float) -> float:
        t = float(np.exp(log_t))
        z = logits_in / t
        return float(np.mean(np.logaddexp(0.0, z) - y_in * z))

    res = minimize_scalar(_obj, bounds=(-5.0, 5.0), method="bounded")
    if not res.success or not np.isfinite(res.fun):
        raise ValueError("Temperature fit failed")
    return float(np.exp(res.x))


def _clip_logit(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    if not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Calibration expects finite probabilities in [0, 1]")
    eps = np.finfo(float).eps
    return logit(np.clip(p, eps, 1.0 - eps))


def _temperature_predictions(dataset, model, ids, y, fold, unit, filename):
    # Reuse the chosen inner OOF scores, keeping the same training labels and case keys.
    outer = _read(PRED / filename)
    selected = outer[outer.key == model + "_A2_GroupDRO"].set_index(unit, verify_integrity=True)
    selected = selected.loc[ids]
    raw = selected.prob.to_numpy()
    inner = _read(PRED / f"{dataset}_{model.lower()}_dro_inner.csv")
    if len(inner) != 4 * len(y) or set(inner.held_out_fold) != set(fold):
        raise ValueError("Incomplete inner OOF coverage")
    cal, raw_d, cal_d = np.empty(len(y)), np.empty(len(y), int), np.empty(len(y), int)
    temps, cuts = [], []
    applied_cut = np.empty_like(cal)
    rank_changes = 0
    for held in sorted(set(fold)):
        te = fold == held
        a = inner[inner.held_out_fold == held].set_index(unit, verify_integrity=True)
        if set(a.index) != set(ids[~te]):
            raise ValueError(f"Unexpected inner cases for {held}")
        a = a.loc[ids[~te]]
        np.testing.assert_array_equal(a.label, y[~te])
        pin, yin = a.prob.to_numpy(), a.label.to_numpy()
        z = _clip_logit(pin)
        t = _fit_temperature_1d(z, yin)
        temps.append(t)
        raw_cut, cal_cut = cm.primary_cut(pin, yin), cm.primary_cut(expit(z / t), yin)
        cuts.append([raw_cut, cal_cut])
        cal[te] = expit(_clip_logit(raw[te]) / t)
        applied_cut[te] = cal_cut
        # Average ranks detect a new tie even when the sorted row order stays unchanged.
        rank_changes += int(np.count_nonzero(rankdata(raw[te]) != rankdata(cal[te])))
        raw_d[te], cal_d[te] = raw[te] >= raw_cut, cal[te] >= cal_cut
    np.testing.assert_array_equal(raw_d, selected.pred_spec80)
    checks = {"n": len(raw), "raw_vs_saved": 0, "calibrated_vs_raw": int((raw_d != cal_d).sum()),
              "rank_changes": rank_changes, "inner_cuts": cuts}
    pd.DataFrame({unit: ids, "outer_fold": fold, "label": y, "prob": cal,
                  "cutoff": applied_cut, "pred_spec80": cal_d}).to_csv(PRED / f"{dataset}_temperature_oof.csv", index=False)
    return {"decision_checks": checks, "fold_T": temps,
            "ece_raw": cm.ece_and_bias(y, raw)[0], "ece_cal": cm.ece_and_bias(y, cal)[0]}


def _faircal_offsets(logits_in: np.ndarray, y_in: np.ndarray, est_grp_in: np.ndarray, groups: list, q: float = 0.80) -> tuple[dict, int]:
    ben = y_in == 0
    tau_global = float(np.quantile(logits_in[ben], q))
    deltas = {}
    for g in groups:
        msk = ben & (est_grp_in == g)
        if msk.sum() < 5:
            raise ValueError(f"Insufficient benign inner units for proxy group {g}")
        deltas[g] = float(np.quantile(logits_in[msk], q)) - tau_global
    return deltas, min(int(np.sum(ben & (est_grp_in == g))) for g in groups)


def proxy_fold(data, ddi, tr, te, splits):
    """Tune a three-class proxy by validation accuracy at the evaluation unit."""
    features, groups = data["feats"]["M4a"], np.array(data["groups"])
    src = data["meta"] if ddi else data["df"]
    key = "DDI_ID" if ddi else "lesion_key"
    label = "skin_tone" if ddi else "age_group"
    truth = src[label].to_numpy()
    eligible = np.isin(truth, groups)
    if not ddi:
        np.testing.assert_array_equal(eligible, src.in_age_analysis)

    def predict(train, test, c):
        fit = train[eligible[train]]
        sc = StandardScaler()
        clf = LogisticRegression(C=c, max_iter=2000, random_state=cm.SEED)
        clf.fit(sc.fit_transform(features[fit]), truth[fit])
        order = [list(clf.classes_).index(g) for g in groups]
        return clf.predict_proba(sc.transform(features[test]))[:, order]

    def collapse(rows, p):
        ids = src.iloc[rows][key].to_numpy()
        probs = pd.DataFrame(p, index=ids)
        if not ddi:
            probs = probs.groupby(level=0, sort=False).mean()
        return pd.Series(groups[probs.to_numpy().argmax(axis=1)], index=probs.index)

    train = src.iloc[tr].drop_duplicates(key).set_index(key)
    valid = train[label].isin(groups)
    best = -1.
    for c in (.01, .1, 1., 10.):
        pin = np.full((len(tr), len(groups)), np.nan)
        for itr, iva in splits:
            pin[iva] = predict(tr[itr], tr[iva], c)
        assert np.isfinite(pin).all()
        estimated = collapse(tr, pin).loc[train.index]
        acc = accuracy_score(train.loc[valid, label], estimated.loc[valid])
        if acc > best:
            best, best_c, inner = acc, c, estimated
    return inner, collapse(te, predict(tr, te, best_c)), best_c


def proxy_adjustment(ds, data, ref, unit, label, base):
    ddi = ds == "ddi"
    folder = ROOT / "outputs" / ds / "predictions"
    if ddi:
        inner = _read(folder / "inner_oof_probs.csv").rename(
            columns={"p_inner": "prob", "outer_fold": "held_out_fold"})
    else:
        inner = _read(folder / "pad_inner_lesion_probs.csv")
    g = "skin_tone" if ddi else "age_group"
    inner = inner.set_index(["model", "held_out_fold", unit], verify_integrity=True).sort_index()
    ref = ref.set_index(unit, verify_integrity=True)
    base = base.set_index(["model", unit], verify_integrity=True).sort_index()
    parts, estimates, minimum, choices = [], [], [], []
    for fold, tr, te, splits in data["outer_splits"]:
        train, test, c = proxy_fold(data, ddi, tr, te, splits)
        choices.append(c)
        estimates.append(test)
        held = ref.outer_fold == fold
        if set(train.index) != set(ref.index[~held]) or set(test.index) != set(ref.index[held]):
            raise ValueError(f"Proxy training/test keys differ in {ds}, outer fold {fold}")
        for m in ("M4a", "M4b"):
            a = inner.loc[(m, fold)]
            assert set(a.index) == set(train.index)
            np.testing.assert_array_equal(a[label], ref.loc[a.index, label])
            z = _clip_logit(a.prob.to_numpy())
            y = a[label].to_numpy(int)
            proxy = train.loc[a.index]
            offsets, count = _faircal_offsets(z, y, proxy.to_numpy(), data["groups"])
            if m == "M4a":
                minimum.append(count)
            cut = cm.primary_cut(expit(z - proxy.map(offsets).to_numpy()), y)
            raw = base.loc[m].loc[test.index, "prob"].to_numpy()
            adj = expit(_clip_logit(raw) - test.map(offsets).to_numpy())
            result = ref.loc[test.index].assign(model=m + "_FairCal", prob=adj, cutoff=cut,
                                               pred_spec80=(adj >= cut).astype(int))
            result["estimated_" + g] = test
            parts.append(result)
    suffix = "_oof.csv" if ddi else "_lesion_oof.csv"
    table = pd.concat(parts).rename_axis(unit).reset_index()
    table.to_csv(PRED / (ds + "_faircal" + suffix), index=False)
    estimated = pd.concat(estimates, verify_integrity=True).loc[ref.index]
    valid = ref[g].isin(data["groups"])
    truth, proxy = ref.loc[valid, g], estimated.loc[valid]
    return {"min_benign_proxy_counts": minimum, "C": choices,
            "accuracy": float(accuracy_score(truth, proxy)),
            "macro_f1": float(f1_score(truth, proxy, average="macro"))}


def main():
    out = {}
    for ds, model, unit, label, filename, suffix in (
        ("ddi", "M4a", "DDI_ID", "malignant", "oof_probabilities.csv", "_oof.csv"),
        ("pad", "M4b", "lesion_key", "label", "pad_oof_lesion_probs.csv", "_lesion_oof.csv"),
    ):
        data = cm.load_ddi_bundle() if ds == "ddi" else cm.load_pad_bundle()
        raw = _read(ROOT / "outputs" / ds / "predictions" / filename)
        columns = ([unit, "skin_tone", label, "outer_fold"] if ds == "ddi" else
                   [unit, "patient_id", label, "age_group", "in_age_analysis", "outer_fold"])
        ref = raw.loc[raw.model == model, columns].reset_index(drop=True)
        temp = _temperature_predictions(
            ds, model, ref[unit].to_numpy(), ref[label].to_numpy(int), ref.outer_fold.to_numpy(),
            unit, ds + "_fair_training" + suffix)
        out[ds] = {"temperature": temp, "proxy": proxy_adjustment(ds, data, ref, unit, label, raw)}
        print(ds, temp["fold_T"], out[ds]["proxy"], flush=True)
    (TAB_DIR / "calibration_checks.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
