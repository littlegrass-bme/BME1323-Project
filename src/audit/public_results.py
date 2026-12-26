"""Assemble aggregate results for the figures. No images or case-level rows."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from check_core import MODELS, get, read
from precision import evidence_hashes
from repeated_splits import EXTENSIONS, MODELS as REPEATED, SEEDS

ROOT = Path(__file__).resolve().parents[2]
MAIN = "spec=0.80"


def main_counts(raw, ds):
    """Compute group-specific counts and discordant pairs directly from keyed OOF rows."""
    ddi = ds == "ddi"
    key, flag, label, group = (("DDI_ID", "pred_tau80", "malignant", "skin_tone") if ddi else
                               ("lesion_key", "pred_spec80", "label", "age_group"))
    groups = (12, 34, 56) if ddi else ("<50", "50-64", ">=65")
    base = raw.loc[raw.model == "M1"].set_index(key, verify_integrity=True)
    out = {}
    for g in groups:
        block = base[base[group] == g]
        eligible = block[block[label] == int(ddi)]
        correct = eligible[flag].eq(int(ddi))
        summary = dict(units=len(block), malignant=int(block[label].sum()), eligible=len(eligible),
                       models={})
        if not ddi:
            summary["patients"] = block.patient_id.nunique()
            summary["patients_in_endpoint"] = eligible.patient_id.nunique()
        for m in MODELS:
            pred = raw.loc[raw.model == m].set_index(key, verify_integrity=True).loc[eligible.index]
            c = pred[flag].eq(int(ddi))
            summary["models"][m] = dict(correct=int(c.sum()), missed_or_false_positive=int((~c).sum()),
                                        correct_both=int((c & correct).sum()), wrong_both=int((~c & ~correct).sum()),
                                        gained_vs_M1=int((c & ~correct).sum()), lost_vs_M1=int((~c & correct).sum()))
        out[str(g)] = summary
    return out


def pooled_display_bins(p, y, ix, minimum=5):
    """Coalesce adjacent bins for display only. Never export singleton scores."""
    cuts, left, count = [], 0, 0
    for i in range(10):
        count += int((ix == i).sum())
        if count >= minimum:
            cuts.append((left, i))
            left, count = i + 1, 0
    if not cuts:
        raise ValueError("Too few observations for a calibration plot")
    cuts[-1] = (cuts[-1][0], 9)
    result = []
    for lo, hi in cuts:
        mask = (ix >= lo) & (ix <= hi)
        n = int(mask.sum())
        assert n >= minimum
        result.append(dict(first_bin=lo, last_bin=hi, n=n, mean=round(float(p[mask].mean()), 4),
                           frequency=round(float(y[mask].mean()), 4)))
    assert sum(x["n"] for x in result) == len(p)
    return result


def calibration_curve(frame, label, display=False):
    """Brier and ECE use the full private data, before any pooling for display."""
    p, y = frame.prob.to_numpy(), frame[label].to_numpy(int)
    assert np.all((p >= 0) & (p <= 1)) and np.isin(y, (0, 1)).all()
    result = {"n": len(y), "brier": float(np.mean((p - y)**2)), "mean_bias": float(np.mean(p - y))}
    for k in (5, 10, 15):
        ix = np.searchsorted(np.linspace(0., 1., k + 1)[1:-1], p, side="right")
        curve = []
        for j in np.unique(ix):
            mask = ix == j
            curve.append(dict(bin=int(j), n=int(mask.sum()), mean=float(p[mask].mean()),
                              frequency=float(y[mask].mean())))
        assert sum(x["n"] for x in curve) == len(p)
        result[f"ece{k}"] = sum(x["n"] * abs(x["mean"] - x["frequency"]) for x in curve) / len(p)
        if display and k == 10:
            result["bins"] = pooled_display_bins(p, y, ix)
    return result


def calibration(fair, ds, raw):
    ddi = ds == "ddi"
    key = "DDI_ID" if ddi else "lesion_key"
    label = "malignant" if ddi else "label"
    suffix = "_oof.csv" if ddi else "_lesion_oof.csv"
    model = "M4a" if ddi else "M4b"
    trained = read(fair / "predictions" / f"{ds}_fair_training{suffix}")
    dro = trained[trained.key == model + "_A2_GroupDRO"].set_index(key, verify_integrity=True)
    temp = read(fair / "predictions" / f"{ds}_temperature_oof.csv").set_index(key, verify_integrity=True)
    assert set(dro.index) == set(temp.index)
    dro = dro.loc[temp.index]
    np.testing.assert_array_equal(dro[label], temp.label)
    cal = {m: calibration_curve(raw.loc[raw.model == m], label) for m in ("M1", "M4a", "M4b")}
    cal["raw"] = calibration_curve(dro, label, display=True)
    cal["temperature"] = calibration_curve(temp, "label", display=True)
    cal["flips"] = int((temp.pred_spec80 != dro.pred_spec80).sum())
    post = get(fair / "tables/calibration_checks.json")[ds]
    record = post["temperature"]
    cal["rank_changes"] = record["decision_checks"]["rank_changes"]
    assert cal["flips"] == record["decision_checks"]["calibrated_vs_raw"]
    np.testing.assert_allclose([cal["raw"]["ece10"], cal["temperature"]["ece10"]],
                               [record["ece_raw"], record["ece_cal"]], atol=2e-12, rtol=0)
    cal["temperatures"] = record["fold_T"]
    proxy = post["proxy"]
    cal["proxy_accuracy"] = {k: proxy[k] for k in ("accuracy", "macro_f1")}
    cal["min_benign_proxy_counts"] = proxy["min_benign_proxy_counts"]
    assert len(cal["min_benign_proxy_counts"]) == 5
    scores = read(fair / "predictions" / f"{ds}_faircal{suffix}")
    cal["proxy"] = {m: calibration_curve(scores[scores.model == m + "_FairCal"], label)
                    for m in ("M4a", "M4b")}
    return cal


def assemble(run):
    outputs = run / "outputs"
    fair = outputs / "fairness"
    audit = outputs / "audit"
    ddi_tables = outputs / "ddi/tables"
    acc = get(audit / "precision.json")
    assert acc["replicates"] == 50_000 and acc["seed"] == 42
    assert acc["input_sha256"] == evidence_hashes(run), "Changed input after paired inference"
    meta = {key: acc[key] for key in ("seed", "replicates", "conditioning")}
    prep = get(ddi_tables / "preprocess_inference.json")
    assert prep["seed"] == 42 and prep["n_bootstrap"] == 2000
    meta.update(preprocessing_draws=prep["n_bootstrap"], allocation_count=len(SEEDS),
                alternative_svm_draws=acc["replicates"])
    summary = {"protocol": meta, "planning": {}}
    splits = read(audit / "repeated_splits.csv")
    expected = {(d, m, i, seed) for d in ("ddi", "pad")
                for m in (REPEATED if d == "ddi" else (*REPEATED, *EXTENSIONS))
                for i, seed in enumerate(SEEDS, 1)}
    observed = set(splits[["cohort", "model", "split", "allocation_seed"]].itertuples(index=False, name=None))
    assert len(splits) == len(expected) and observed == expected, "Missing, unexpected or duplicate split"
    for ds, fn in (("ddi", "oof_probabilities.csv"), ("pad", "pad_oof_lesion_probs.csv")):
        raw = read(outputs / ds / "predictions" / fn)
        rec = acc[ds]
        rec["counts"] = main_counts(raw, ds)
        summary["planning"].update(rec.pop("planning"))
        rec["calibration"] = calibration(fair, ds, raw)
        rec["allocations"] = splits[splits.cohort == ds].drop(columns="cohort").to_dict("records")
        for i, grp in enumerate(rec["groups"]):
            counts = rec["counts"][grp]
            for m in MODELS:
                correct = counts["models"][m]["correct"]
                assert counts["eligible"] == rec["eligible"][i]
                field = "group_tp" if ds == "ddi" else "group_tn"
                assert correct == rec["rules"][MAIN][m][field][i] == rec["models"][m]["groups"][grp]["correct"]
        for r in rec["allocations"]:
            assert r["reference"] == (EXTENSIONS[r["model"]][0] if r["model"] in EXTENSIONS else "M1")
            if r["split"] == 1:
                primary = rec["models"][r["model"]]
                measurements = ["gap", "auc", "minimum", "spread"]
                np.testing.assert_allclose([r[k] for k in measurements],
                                           [primary[k]["point"] for k in ("gap", "auc", "minimum", "range")],
                                           rtol=0, atol=1e-12)
        cal = rec["calibration"]
        raw_head = ("M4a" if ds == "ddi" else "M4b") + "_A2_GroupDRO"
        for name, curve in (("Temperature", cal["temperature"]), (raw_head, cal["raw"]),
                            *((m + "_FairCal", c) for m, c in cal["proxy"].items())):
            np.testing.assert_allclose(curve["brier"], rec["models"][name]["brier"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(cal["temperature"]["brier"] - cal["raw"]["brier"],
                                   rec["comparisons"]["temperature"]["Temperature"]["brier_change"]["point"],
                                   rtol=0, atol=1e-12)
        summary[ds] = rec
    screening = get(ddi_tables / "duplicate_adjudication.json")
    summary["ddi"]["screen"] = {k: screening[k] for k in ("screen", "reference_draws", "distinct_unordered_reference_pairs")}
    summary["pad"]["cohort"] = get(outputs / "pad/tables/cohort_reconciliation.json")
    dedup = get(outputs / "pad/tables/padufes_dedup.json")
    summary["pad"]["duplicate_counts"] = {k: v for k, v in dedup["counts"].items() if isinstance(v, int)}
    inspection = get(outputs / "pad/tables/padufes_images.json")
    summary["pad"]["inspection"] = {k: inspection[k] for k in (
        "n_files", "n_decode_failures", "modes", "candidate_pairs", "near_dup_confirmed_pairs")}
    age = get(outputs / "pad/tables/padufes_acceptance.json")
    summary["pad"]["age_conflicts"] = {k: age[k] for k in (
        "patients_with_multiple_recorded_ages", "patients_spanning_bands")}
    summary["checks"] = get(audit / "core_checks.json")
    summary["pad"]["age_inputs"] = get(audit / "pad_age_sensitivity.json")["variants"]
    cohort = summary["pad"]["cohort"]["overall"]
    for variant in summary["pad"]["age_inputs"].values():
        for arm, pair in variant["comparisons"].items():
            full = summary["pad"]["models"][arm]
            old = pair["maximum_age"]
            correct = (cohort["malignant_lesions"] * full["sensitivity"] +
                       cohort["benign_lesions"] * full["specificity"])
            accuracy = correct / cohort["lesions"]
            np.testing.assert_allclose(
                [old["accuracy"], old["auc"], old["specificity_gap_ge65_minus_lt50"], old["worst_group_specificity"]],
                [accuracy, full["auc"]["point"], full["gap"]["point"], full["minimum"]["point"]], rtol=0, atol=1e-12)
    grouped = get(audit / "pad_grouped_calibration.json")
    summary["pad"]["svm_flips"] = grouped["paired_comparisons"]["full"]["threshold_flips"]
    summary["pad"]["svm_partitions"] = grouped["protocol"]["checked_calibration_partitions"]
    summary["ddi"]["preprocessing"] = {
        "metrics": get(ddi_tables / "preprocess_experiment.json")["comparison"],
        "policies": read(ddi_tables / "preprocess_operating_points.csv").to_dict("records"),
        "contrasts": prep["contrasts"],
    }
    return summary


if __name__ == "__main__":
    destination = ROOT / "outputs/summary"
    destination.mkdir(exist_ok=True)
    summary = assemble(ROOT)
    (destination / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Published aggregate evidence for both datasets and six baseline models.")
