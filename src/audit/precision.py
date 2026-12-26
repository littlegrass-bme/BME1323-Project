"""High-precision conditional OOF inference for the manuscript.

The first row of a weighted statistic is always its full-sample estimate.
Columns are paired across models and operating rules. PAD multiplicities
belong to patients and are shared across their lesions.
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import roc_auc_score

from check_core import MODELS, RESULTS, ROOT, SEED, decisions, read, weights
from inference import family, interval

from reproduce import sha256
from discrete import primary_check
from diagnostics import planning, error_counts
from fairness.common import ece_and_bias

B = 50_000
OUT = RESULTS / "audit"
FAIR = RESULTS / "fairness"
MARGINS = (0.01, 0.02, 0.03)
POLICY = "spec=0.80"


def auc_parts(w, y, prob, include):
    """Weighted concordant pairs (ties get half credit) and eligible pair counts."""
    pos = np.flatnonzero(include & (y == 1))
    neg = np.flatnonzero(include & (y == 0))
    neg = neg[np.argsort(prob[neg])]
    lo = np.searchsorted(prob[neg], prob[pos], side="left")
    hi = np.searchsorted(prob[neg], prob[pos], side="right")
    denom = np.empty(len(w))
    num = np.empty(len(w))
    for left in range(0, len(w), 1024):
        ix = slice(left, left + 1024)
        counts = w[ix]
        cum = np.empty((len(counts), len(neg) + 1), dtype=np.float64)
        cum[:, 0] = 0.
        np.cumsum(counts[:, neg], axis=1, dtype=float, out=cum[:, 1:])
        wp = counts[:, pos]
        denom[ix] = wp.sum(axis=1) * cum[:, -1]
        num[ix] = np.einsum("ij,ij->i", wp, (cum[:, lo] + cum[:, hi]) * .5)
    return num, denom


def aucs(w, y, prob, folds):
    num, den = auc_parts(w, y, prob, np.ones(len(y), bool))
    pooled = num / den
    within, pairs = np.zeros(len(w)), np.zeros(len(w))
    for f in np.unique(folds):
        use = folds == f
        p, n = auc_parts(w, y, prob, use)
        within += p
        pairs += n
        np.testing.assert_allclose(p[0] / n[0], roc_auc_score(y[use], prob[use]), rtol=0, atol=2e-14)
    np.testing.assert_allclose(pooled[0], roc_auc_score(y, prob), rtol=0, atol=2e-14)
    return pooled, within / pairs, {"same_fold": int(pairs[0]), "all": int(den[0])}


def rate(w, mask, correct):
    """One numerator per decision column, each with its own eligible denominator."""
    counts = w[:, mask].astype(float)
    n = counts.sum(axis=1, keepdims=True)
    num = counts @ np.asarray(correct[mask], float)
    return np.divide(num, n, out=np.full_like(num, np.nan), where=n > 0)


def group_bounds(rates, radius):
    low, high = np.maximum(0., rates - radius), np.minimum(1., rates + radius)
    return ((low.min(), high.min()), (max(0., low.max() - high.min()), high.max() - low.min()))


def projected(point, lo, hi, valid):
    """Non-smooth effect. Project a simultaneous band without a naive tail test."""
    assert lo <= point + 1e-12 and point <= hi + 1e-12
    return {"point": float(point), "projected95": [float(lo), float(hi)], "valid": valid}


def add_comparisons(x, y, names, delta, key):
    """Group changes use a simultaneous band across three groups for each pair."""
    d = x - y
    n = len(x)-1
    half = float(np.quantile(np.max(np.abs(d[1:] - d[0]), axis=1), .95))
    dest = delta[key]
    dest["changes"] = {}
    for i, group in enumerate(names):
        a = interval(d[:, i])
        a["simultaneous95"] = [max(-1., a["point"] - half), min(1., a["point"] + half)]
        dest["changes"][str(group)] = a
    # A common band on all six rates allows changes in the identities of the extrema.
    both = np.column_stack((x, y))
    radius = np.quantile(np.max(np.abs(both[1:] - both[0]), axis=1), .95)
    (w0, w1), (r0, r1) = group_bounds(x[0], radius)
    (v0, v1), (q0, q1) = group_bounds(y[0], radius)
    dest["worst_gain"] = projected(x[0].min() - y[0].min(), w0-v1, w1-v0, n)
    dest["range_reduction"] = projected(np.ptp(y[0]) - np.ptp(x[0]), q0-r1, q1-r0, n)
    # Project a two-gap joint band through abs(). Zero belongs to the image of
    # any signed interval spanning zero. Positive reduction means a smaller gap.
    gaps = np.column_stack([z[:, -1] - z[:, 0] for z in (x, y)])
    radius = np.quantile(np.max(np.abs(gaps[1:] - gaps[0]), axis=1), .95)
    low = np.maximum(0., np.abs(gaps[0]) - radius)
    high = np.minimum(1., np.abs(gaps[0]) + radius)
    dest["absolute_reduction"] = projected(abs(gaps[0, 1]) - abs(gaps[0, 0]),
                                           low[1]-high[0], high[1]-low[0], n)


def compare(ds, block, pairs, models, names):
    result = {new: {"reference": base} for new, base in pairs}
    endpoints = {"auc": "auc_change", "within_fold_auc": "within_auc_change", "gap": "signed_change"}
    if block in ("temperature", "proxy"):
        endpoints["brier"] = "brier_change"
    for metric, tag in endpoints.items():
        raw = {new: models[new][metric] - models[base][metric] for new, base in pairs}
        tests = family(raw, f"{ds}.{block}.{tag}")
        for key, rec in tests.items():
            if tag in ("auc_change", "within_auc_change"):
                rec["ni"] = {f"{margin:.2f}": bool(rec["ci95"][0] > -margin) for margin in MARGINS}
            result[key][tag] = rec
    for new, base in pairs:
        add_comparisons(models[new]["rates"], models[base]["rates"], names, result, new)
    return result


def collect(ds):
    ddi = ds == "ddi"
    pred = RESULTS / ds / "predictions"
    key = "DDI_ID" if ddi else "lesion_key"
    ycol, gcol = ("malignant", "skin_tone") if ddi else ("label", "age_group")
    names = [12, 34, 56] if ddi else ["<50", "50-64", ">=65"]
    base = read(pred / ("oof_probabilities.csv" if ddi else "pad_oof_lesion_probs.csv"))
    ref = base[base.model == "M1"].reset_index(drop=True)
    assert ref[key].is_unique
    diag = read(pred / "inclusion_manifest.csv" if ddi else ROOT / "cache/padufes/final_locked_lesions.csv")
    ref["diagnosis"] = diag.set_index(key, verify_integrity=True).loc[ref[key], "disease" if ddi else "diagnostic"].to_numpy()
    all_models = {}

    def add(frame, col, name, flag="pred_spec80"):
        m = frame[frame[col] == name].set_index(key, verify_integrity=True)
        assert set(m.index) == set(ref[key])
        m = m.loc[ref[key]]
        for c in (ycol, gcol, "outer_fold", "patient_id"):
            if c in m:
                np.testing.assert_array_equal(m[c], ref[c])
        assert m[flag].isin([0, 1]).all() and m.prob.between(0, 1).all()
        all_models[name] = (m.prob.to_numpy(), m[flag].astype(int).to_numpy())

    for model in MODELS:
        add(base, "model", model, "pred_tau80" if ddi else "pred_spec80")
    suffix = "_oof.csv" if ddi else "_lesion_oof.csv"
    for filename, column in (("fair_training", "key"), ("fusion", "model"), ("demo", "arm")):
        frame = read(FAIR / "predictions" / (ds + "_" + filename + suffix))
        for model in frame[column].unique():
            assert model not in all_models
            add(frame, column, model)
        np.testing.assert_array_equal(frame.pred_spec80, frame.prob >= frame.cutoff)
    blocks = {
        "baseline": [(m, "M1") for m in MODELS[1:]],
        "training": [(m, m.split("_")[0]) for m in all_models if "_A" in m and m.startswith("M") and "_D" not in m],
        "fusion": [(m, m.split("+")[1]) for m in all_models if m.startswith("M2+")],
        "demographic": [(m, "M4a" if ddi else m.split("_")[0]) for m in all_models
                        if any(t in m for t in ("D2_", "D3_", "D4_"))],
    }
    assert [len(v) for v in blocks.values()] == [5, 6, 2, 3 if ddi else 4]
    controls = read(FAIR / "predictions" / f"{ds}_controls.csv")
    anchors = ("M2", "M4a") if ddi else ("M4a", "M4b")
    for model in controls.model.unique():
        add(controls, "model", model)
    assert len(controls) == 6 * len(ref)
    np.testing.assert_array_equal(controls.pred_spec80, controls.prob >= controls.cutoff)
    blocks["fusion_scaled"] = [(new, ref_m+"_scaled") for new, ref_m in blocks["fusion"]]
    blocks["demographic_scaled"] = [(new, ref_m+"_scaled") for new, ref_m in blocks["demographic"]]
    for mode in ("pooled", "fixed"):
        blocks["dro_vs_" + mode] = [(m+"_A2_GroupDRO", m+"_"+mode) for m in anchors]
    proxy = read(FAIR / "predictions" / (ds + "_faircal" + suffix))
    blocks["proxy"] = []
    for m in ("M4a", "M4b"):
        new = m + "_FairCal"
        add(proxy, "model", new)
        blocks["proxy"].append((new, m))
    np.testing.assert_array_equal(proxy.pred_spec80, proxy.prob >= proxy.cutoff)
    temp = read(FAIR / "predictions" / f"{ds}_temperature_oof.csv")
    np.testing.assert_array_equal(temp.pred_spec80, temp.prob >= temp.cutoff)
    if ddi:
        temp = temp.rename(columns={"label": "malignant"})
    add(temp.assign(model="Temperature"), "model", "Temperature")
    blocks["temperature"] = [("Temperature", ("M4a" if ddi else "M4b")+"_A2_GroupDRO")]
    policies = decisions(ds, base, ref)
    return ref, ref[ycol].to_numpy(int), ref[gcol].to_numpy(), names, all_models, blocks, policies

def spectrum(ds, ref, y, groups, names, w, d):
    diag = ref.diagnosis.to_numpy()
    first, last = names[0], names[-1]
    if ds == "ddi":
        shared = sorted(set(diag[(y == 1) & (groups == first)]) & set(diag[(y == 1) & (groups == last)]))
        assert len(shared) == 8
        out = {"shared_diagnoses": shared}
        masks = {"shared": (y == 1) & np.isin(diag, shared)}
        masks["shared_without_mf"] = masks["shared"] & (diag != "mycosis-fungoides")
        for tag, mask in masks.items():
            low, high = mask & (groups == first), mask & (groups == last)
            gap = rate(w, high, d) - rate(w, low, d)
            out[tag] = {"n_low": int(low.sum()), "n_high": int(high.sum()),
                        "gaps": family(dict(zip(MODELS, gap.T)), f"{ds}.{tag}")}
        return out

    ben = (y == 0) & np.isin(groups, names)
    assert set(diag[ben]) == {"NEV", "SEK"}
    weight = (diag[ben] == "NEV").mean()
    mix, sek, nev = {}, {}, {}
    out = {"nev_weight": float(weight), "counts": {}}
    for group in names:
        use = ben & (groups == group)
        n, s = use & (diag == "NEV"), use & (diag == "SEK")
        out["counts"][group] = {"NEV": int(n.sum()), "SEK": int(s.sum()),
                                "NEV_patients": int(ref.loc[n, "patient_id"].nunique())}
        nev[group], sek[group] = rate(w, n, 1 - d), rate(w, s, 1 - d)
        mix[group] = weight * nev[group] + (1 - weight) * sek[group]
    for tag, rates in (("standardized", mix), ("sek", sek), ("nev", nev)):
        gap = rates[last] - rates[first]
        out[tag] = {"gaps": family(dict(zip(MODELS, gap.T)), f"{ds}.{tag}"),
                    "rates": {group: {m: interval(rates[group][:, i]) for i, m in enumerate(MODELS)}
                              for group in names}}
    # Leave each patient with an older nevus out, keeping the original target mix fixed.
    old = ben & (groups == last)
    patients = ref.loc[old & (diag == "NEV"), "patient_id"].unique()
    omitted = []
    for person in patients:
        use = old & ref.patient_id.ne(person).to_numpy()
        a = (1 - d[use & (diag == "NEV")]).mean(0)
        b = (1 - d[use & (diag == "SEK")]).mean(0)
        omitted.append(weight * a + (1 - weight) * b - mix[first][0])
    out["leave_one_older_nevus_patient_out"] = {
        "patients": len(patients), "one_changed_nevus_weight": weight / np.sum(old & (diag == "NEV")),
        "gap_range": {m: [min(v), max(v)] for m, v in zip(MODELS, np.asarray(omitted).T)},
    }
    return out


def threshold_results(ds, w, y, groups, names, policies):
    """Compute case counts and four paired families from the same draws for each rule."""
    primary = "sens" if ds == "ddi" else "spec"
    pred = np.column_stack(tuple(policies.values()))
    masks = [groups == g for g in names] + [np.ones(len(y), dtype=bool)]
    estimates, raw = {}, {}
    for i, mask in enumerate(masks):
        pos, neg = mask & (y == 1), mask & (y == 0)
        use = w if i in (0, 2) else w[:1]
        a, b = use[:, pos].astype(float), use[:, neg].astype(float)
        tp, tn = a @ pred[pos], b @ (1 - pred[neg])
        n_pos, n_neg = a.sum(1, keepdims=True), b.sum(1, keepdims=True)
        if np.any(n_pos <= 0) or np.any(n_neg <= 0):
            raise ValueError(f"{ds}: resample with an empty group or class")
        se, sp = tp / n_pos, tn / n_neg
        if i in (0, 2):
            estimates[i] = dict(sens=se, spec=sp, acc=(tp + tn)/(n_pos+n_neg), bacc=(se+sp)/2)
        raw[i] = dict(p=int(n_pos[0, 0]), n=int(n_neg[0, 0]), tp=tp[0].astype(int), tn=tn[0].astype(int))
    primary_gaps, secondary, summary = {}, {}, {}
    for j, rule in enumerate(policies):
        section = slice(j*len(MODELS), (j+1)*len(MODELS))
        secondary[rule] = {}
        for k in estimates[0]:
            diff = estimates[2][k][:, section] - estimates[0][k][:, section]
            tag = "gap" if k == primary else k
            block = family(dict(zip(MODELS, diff.T)), f"{ds}.{rule}.{tag}")
            if k == primary:
                primary_gaps[rule] = block
            else:
                secondary[rule][k] = block
        overall = raw[3]
        summary[rule] = {}
        for offset, m in enumerate(MODELS):
            i = section.start + offset
            se = float(overall["tp"][i] / overall["p"])
            sp = float(overall["tn"][i] / overall["n"])
            tp = [int(raw[t]["tp"][i]) for t in range(3)]
            tn = [int(raw[t]["tn"][i]) for t in range(3)]
            summary[rule][m] = dict(sens=se, spec=sp, acc=float((overall["tp"][i]+overall["tn"][i])/len(y)),
                                     bacc=(se+sp)/2, youden=se+sp-1, group_tp=tp, group_tn=tn)
    return primary_gaps, secondary, summary


def grouped_svm(ref, w, y, folds, masks, models, aux):
    """Reuse the primary PAD patient draws for one calibration sensitivity check."""
    alt = read(OUT / "pad_svm_grouped_oof.csv").set_index("lesion_key", verify_integrity=True)
    assert set(alt.index) == set(ref.lesion_key)
    alt = alt.loc[ref.lesion_key]
    for col in ("patient_id", "outer_fold", "age_group", "label", "in_age_analysis"):
        np.testing.assert_array_equal(alt[col], ref[col])
    np.testing.assert_array_equal(alt.pred_spec80, alt.prob >= alt.tau_spec80)
    decisions = np.column_stack((models["M3b"][1], alt.pred_spec80.to_numpy(int)))
    auc2 = aucs(w, y, alt.prob.to_numpy(), folds)[0]
    paired = {
        "auc": np.column_stack((aux["M3b"]["auc"], auc2)),
        "sensitivity": rate(w, y == 1, decisions),
        "specificity": rate(w, y == 0, 1 - decisions),
        "specificity_gap_ge65_minus_lt50":
            rate(w, masks[-1], 1 - decisions) - rate(w, masks[0], 1 - decisions),
    }
    detail = {}
    for key, values in paired.items():
        change = interval(values[:, 1] - values[:, 0])
        assert change["valid"] == len(w) - 1
        detail[key] = {"historical": float(values[0, 0]), "grouped": float(values[0, 1]),
                       "grouped_minus_historical": change["point"], "paired_bootstrap_ci95": change["ci95"]}
    alternative = {m: aux[m]["gap"] for m in MODELS}
    alternative["M3b"] = paired["specificity_gap_ge65_minus_lt50"][:, 1]
    return detail, family(alternative, "pad:spec=0.80:alternative_grouped_calibration")


def simulate(ds, reps=B):
    ref, y, grp, names, models, blocks, policies = collect(ds)
    folds = ref.outer_fold.to_numpy()
    w = weights(ds, ref, reps)
    assert (w[0] == 1).all()
    eligible = (y == (1 if ds == "ddi" else 0)) & np.isin(grp, names)
    d = np.column_stack([v[1] for v in models.values()])
    np.testing.assert_array_equal(policies[POLICY], d[:, :6])
    correct = d if ds == "ddi" else 1 - d
    masks = [eligible & (grp == g) for g in names]
    rates = np.stack([rate(w, mask, correct) for mask in masks], axis=2)
    assert np.isfinite(rates).all()
    gaps, secondary, summary = threshold_results(ds, w, y, grp, names, policies)
    out = {"n": len(ref), "groups": [str(g) for g in names], "eligible": [int(m.sum()) for m in masks],
           "policies": gaps, "secondary": secondary, "rules": summary,
           "spectrum": spectrum(ds, ref, y, grp, names, w, d[:, :6]), "models": {}, "comparisons": {}}
    out["discrete_check"] = primary_check(ds, ref, correct, rates, names)
    out.update(error_counts(ds, ref, y, grp, names, models))
    out["planning"] = planning(ds, ref, y, grp, names, models)
    out["group_calibration"] = {}
    aux = {}
    need_brier = {m for block in ("temperature", "proxy") for pair in blocks[block] for m in pair}
    total_weight = w.sum(1)
    for i, (name, (score, pred)) in enumerate(models.items()):
        r = rates[:, i]
        minimum, maximum = r.min(1), r.max(1)
        is_low = r[1:] == minimum[1:, None]
        frequencies = (is_low / is_low.sum(axis=1, keepdims=True)).mean(0)
        pooled, within, counts = aucs(w, y, score, folds)
        out["pairs"] = counts
        aux[name] = {"rates": r, "gap": r[:, -1] - r[:, 0], "auc": pooled, "within_fold_auc": within}
        item = {k: interval(v) for k, v in aux[name].items() if k != "rates"}
        if name in need_brier:
            aux[name]["brier"] = w @ ((y - score) ** 2) / total_weight
        radius = np.quantile(np.max(np.abs(r[1:] - r[0]), axis=1), .95)
        bounds_min, bounds_range = group_bounds(r[0], radius)
        item["minimum"] = projected(minimum[0], *bounds_min, reps)
        item["range"] = projected(maximum[0] - minimum[0], *bounds_range, reps)
        item["groups"] = {str(g): dict(interval(r[:, j]), n=int(mask.sum()), correct=int(correct[mask, i].sum()),
                                      worst_frequency=float(frequencies[j]))
                          for j, (g, mask) in enumerate(zip(names, masks))}
        for label, metric in ((1, "sensitivity"), (0, "specificity")):
            x = (y == label)
            item[metric] = float(np.mean(pred[x] == label))
        item["brier"] = float(np.mean((y - score)**2))
        out["models"][name] = item
        group_summary = {}
        for g in names:
            subset = grp == g
            ece, bias = ece_and_bias(y[subset], score[subset])
            group_summary[str(g)] = dict(n=int(subset.sum()), ece10=ece, mean_bias=bias,
                                         brier=float(np.mean((y[subset] - score[subset])**2)))
        out["group_calibration"][name] = group_summary
    for block, pairs in blocks.items():
        out["comparisons"][block] = compare(ds, block, pairs, aux, names)
    if ds == "pad":
        out["svm_calibration"], out["svm_family"] = grouped_svm(ref, w, y, folds, masks, models, aux)
        del w
        w = weights(ds, ref, reps, stratified=False)
        # The same six classifiers, with whole patients sampled without strata.
        negative = 1 - policies[POLICY]
        contrast = rate(w, masks[-1], negative) - rate(w, masks[0], negative)
        assert np.isfinite(contrast).all(), "Empty age-specific benign denominator in patient draws"
        out["unstratified_patients"] = family(
            dict(zip(MODELS, contrast.T)), f"pad.unstratified_patients.{POLICY}.gap"
        )
    return out


def evidence_hashes(root):
    evidence = [root / "cache/padufes" / name for name in ("inner_assignments.csv", "final_locked_lesions.csv")]
    evidence.extend(root / "outputs" / rel for rel in (
        "ddi/predictions/inclusion_manifest.csv", "ddi/predictions/oof_probabilities.csv",
        "ddi/predictions/inner_oof_probs.csv", "pad/predictions/pad_inner_lesion_probs.csv",
        "pad/predictions/pad_oof_lesion_probs.csv", "audit/ddi_cutoffs.csv", "audit/pad_cutoffs.csv",
        "audit/pad_svm_grouped_oof.csv", "fairness/tables/calibration_checks.json",
        "fairness/predictions/ddi_m4a_dro_inner.csv", "fairness/predictions/pad_m4b_dro_inner.csv",
    ))
    for ds in ("ddi", "pad"):
        for name in ("controls", "temperature_oof"):
            evidence.append(root / "outputs/fairness/predictions" / f"{ds}_{name}.csv")
        for name in ("fair_training", "demo", "fusion", "faircal"):
            evidence.append(root / "outputs/fairness/predictions" / (f"{ds}_{name}" + ("_oof.csv" if ds == "ddi" else "_lesion_oof.csv")))
    return {p.relative_to(root).as_posix(): sha256(p) for p in evidence}


def main():
    raw = {"seed": SEED, "replicates": B, "conditioning": "Fixed outer predictions and selected thresholds"}
    for ds in ("ddi", "pad"):
        print("Computing", ds, B, "paired draws", flush=True)
        raw[ds] = simulate(ds)
        for m in ("M4a", "M4b"):
            print(ds, m, raw[ds]["policies"][POLICY][m], flush=True)
    raw["input_sha256"] = evidence_hashes(ROOT)
    (OUT / "precision.json").write_text(json.dumps(raw, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
