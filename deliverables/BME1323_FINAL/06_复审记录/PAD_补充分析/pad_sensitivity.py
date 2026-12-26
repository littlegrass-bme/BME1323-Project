"""Two post hoc PAD checks using a completed, verified private replay.

Reuses the submitted code and the same patient-level bootstrap draws. Writes
aggregate estimates only. Keep the private run directory outside public files.
Run with --run-dir PATH --out NEW_DIRECTORY. No raw images or network needed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import warnings

sys.dont_write_bytecode = True
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score

B = 50_000
LABELS = ("lt50", "50to64", "ge65")
MODELS = ("M1", "M4a", "M4b", "M2+M4a", "M4b_A2_GroupDRO")
BASES = ("", "M1", "M1", "M4a", "M4b")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_run(run):
    """Require the sources, lesion keys, and predictions of a completed replay."""
    meta = json.loads((run / "run.json").read_bytes())
    assert meta["seed"] == 42 and len(meta["scripts"]) == 33 and len(meta["seconds"]) == 20
    for folder, field in ((run, "scripts"), (run, "output_sha256"),
                          (run / "cache/padufes", "cohort_sha256")):
        for name, expected in meta[field].items():
            path = (folder / name).resolve()
            if folder not in path.parents or digest(path) != expected:
                raise ValueError(f"File changed since replay: {name}")
    sys.path[:0] = [str(run / "src/audit"), str(run / "src")]
    from fairness import common
    from audit import precision
    assert common.ROOT == run and precision.ROOT == run and common.SEED == 42
    augment = importlib.import_module("fairness.03_demographic_and_feature_fusion")
    summary = run / "outputs/summary/results.json"
    original = json.loads(summary.read_bytes())
    assert original["protocol"]["replicates"] == B and original["protocol"]["seed"] == 42
    return common, precision, augment, original["pad"], digest(summary)


def describe(row, field, values):
    assert values.shape == (B + 1,) and np.isfinite(values).all()
    lo, hi = np.percentile(values[1:], [2.5, 97.5])
    row.update({field: float(values[0]), field + "_lo95": float(lo), field + "_hi95": float(hi)})


def same_interval(row, field, expected):
    actual = [row[field + suffix] for suffix in ("", "_lo95", "_hi95")]
    np.testing.assert_allclose(actual, [expected["point"], *expected["ci95"]], atol=2e-12, rtol=0)
    assert expected["valid"] == B


def paired_weighting(ref, weights, masks, models, original, core):
    """Each eligible patient's votes sum to one regardless of lesion count."""
    correct = 1 - np.column_stack([models[name][1] for name in MODELS])
    lesion, patient, denominators = [], [], []
    for mask, label in zip(masks, LABELS):
        ids = ref.loc[mask, "patient_id"]
        counts = ids.value_counts()
        n = ids.map(counts).to_numpy(float)
        # Multiplicity is per patient. Only eligible benign lesions enter n.
        w = weights[:, mask] / n
        by_person = (w @ correct[mask]) / w.sum(axis=1, keepdims=True)
        independent = pd.DataFrame(correct[mask]).groupby(ids.to_numpy()).mean().mean()
        np.testing.assert_allclose(independent, by_person[0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(w.sum(axis=1), len(counts), rtol=0, atol=1e-10)
        patient.append(by_person)
        lesion.append(core.rate(weights, mask, correct))
        denominators.append(dict(group=label, lesions=int(mask.sum()), patients=len(counts),
                                 multiple_benign=int((counts > 1).sum())))
    assert [v["patients"] for v in denominators] == [154, 95, 100]
    g_lesion, g_patient = (a[-1] - a[0] for a in (lesion, patient))
    rows, changes = [], []
    for k, (name, base) in enumerate(zip(MODELS, BASES)):
        row = {"model": name}
        for label, l, p in zip(LABELS, lesion, patient):
            row["lesion_" + label] = float(l[0, k])
            row["patient_" + label] = float(p[0, k])
        describe(row, "gap_lesion", g_lesion[:, k])
        describe(row, "gap_patient", g_patient[:, k])
        describe(row, "patient_minus_lesion", g_patient[:, k] - g_lesion[:, k])
        same_interval(row, "gap_lesion", original["models"][name]["gap"])
        rows.append(row)
        if base:
            anchor = MODELS.index(base)
            dt = g_lesion[:, k] - g_lesion[:, anchor]
            dp = g_patient[:, k] - g_patient[:, anchor]
            change = {"candidate": name, "reference": base}
            describe(change, "signed_change_lesion", dt)
            describe(change, "signed_change_patient", dp)
            describe(change, "patient_minus_lesion", dp - dt)
            family = {"M2+M4a": "fusion", "M4b_A2_GroupDRO": "training"}.get(name, "baseline")
            same_interval(change, "signed_change_lesion",
                          original["comparisons"][family][name]["signed_change"])
            changes.append(change)
    return denominators, rows, changes


def refit(cm, aug, bundle, ref, encoder, extra, label):
    """Refit both partial input blocks and the published full block from scratch."""
    images, y = bundle["df"], bundle["y_img"]
    x = bundle["feats"][encoder]
    folds, fit_log = [], []
    for fold, train, test, splits in bundle["outer_splits"]:
        rows = images.iloc[train].reset_index(drop=True)
        assert not set(rows.patient_id) & set(images.iloc[test].patient_id)
        assert len(splits) == 4
        assert all(not set(rows.iloc[a].patient_id) & set(rows.iloc[b].patient_id)
                   for a, b in splits)
        p, inner, cfg = aug.block_cv(x[train], y[train], x[test], splits,
                                     extra=extra[train], extra_test=extra[test],
                                     grid=aug.ALPHA_GRID, rows=rows)
        cutoff = cm.primary_cut(*inner)
        held = cm.aggregate_pad_lesions(images.iloc[test], p)
        folds.append(held.assign(pred=(held.prob >= cutoff).astype(int), outer_fold=fold))
        fit_log.append(dict(encoder=encoder, age_input=label, fold=str(fold),
                            C=float(cfg["C"]), multiplier=float(cfg["multiplier"]),
                            cutoff=float(cutoff)))
    out = pd.concat(folds).set_index("lesion_key", verify_integrity=True)
    assert len(folds) == 5 and set(out.index) == set(ref.lesion_key)
    out = out.loc[ref.lesion_key]
    for column in ("outer_fold", "label", "patient_id", "age_group", "in_age_analysis"):
        np.testing.assert_array_equal(out[column].to_numpy(), ref[column].to_numpy())
    return (out.prob.to_numpy(), out.pred.to_numpy(int)), fit_log


def age_analysis(bundle, ref, models, cm, core, aug, original, w, masks):
    demo = aug.make_pad_demo(bundle["df"])
    n = len(demo)
    assert demo.shape == (1546, 4) and np.isfinite(demo).all()
    assert (demo[:, 1:].sum(axis=1) == bundle["df"].in_age_analysis.to_numpy(int)).all()
    assert n == len(bundle["y_img"])
    # Hold the block denominator at sqrt(4) in every non-image arm.
    inputs = {"continuous": demo * [1, 0, 0, 0], "bands": demo * [0, 1, 1, 1], "both": demo}
    rows, contrasts, fits = [], [], []
    y = ref.label.to_numpy(int)
    for encoder in ("M4a", "M4b"):
        scaled = encoder + "_scaled"
        full = encoder + "_D2_ImagePlusAge"
        arms = {"image_scaled": models[scaled]}
        for name, extra in inputs.items():
            print("Nested age fit", encoder, name, flush=True)
            arms[name], tuned = refit(cm, aug, bundle, ref, encoder, extra, name)
            fits.extend(tuned)
        for old, new in zip(models[full], arms["both"]):
            np.testing.assert_allclose(old, new, rtol=0, atol=2e-12)
        values = {}
        for name, (prob, pred) in arms.items():
            assert ((pred == 0) | (pred == 1)).all()
            num, den = core.auc_parts(w, y, prob, np.ones(len(y), bool))
            auc = num / den
            np.testing.assert_allclose(roc_auc_score(y, prob), auc[0], atol=1e-12, rtol=0)
            rates = [core.rate(w, m, (1 - pred)[:, None])[:, 0] for m in masks]
            gap = rates[2] - rates[0]
            values[name] = {"auc": auc, "gap": gap}
            row = {"encoder": encoder, "age_input": name}
            for label, m, group_rate in zip(LABELS, masks, rates):
                row["tn_" + label] = int((pred[m] == 0).sum())
                row["spec_" + label] = float(group_rate[0])
            describe(row, "auc", auc)
            describe(row, "gap", gap)
            if name in ("image_scaled", "both"):
                check = original["models"][full if name == "both" else scaled]
                for field in ("auc", "gap"):
                    same_interval(row, field, check[field])
            rows.append(row)
        pairs = [(name, "image_scaled") for name in inputs] + [("both", k) for k in ("continuous", "bands")]
        for candidate, base in pairs:
            row = dict(encoder=encoder, candidate=candidate, reference=base)
            for field, key in (("auc_change", "auc"), ("signed_change", "gap")):
                describe(row, field, values[candidate][key] - values[base][key])
                if candidate == "both" and base == "image_scaled":
                    same_interval(row, field, original["comparisons"]["demographic_scaled"][full][field])
            contrasts.append(row)
    return rows, contrasts, fits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Completed private run with source and cache")
    parser.add_argument("--out", type=Path, required=True, help="New output folder outside the private run")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Use Python without -O so that consistency checks run.")
    run, out = args.run_dir.resolve(), args.out.resolve()
    if out == run or run in out.parents or out.exists():
        raise ValueError("Choose a new output directory outside the original run.")
    warnings.simplefilter("error", ConvergenceWarning)
    cm, core, aug, original, result_sha = load_run(run)
    ref, y, group, names, models, _, _ = core.collect("pad")
    assert names == ["<50", "50-64", ">=65"] and len(ref) == 1236 and ref.patient_id.nunique() == 966
    assert np.all(np.isin(group, names) == ref.in_age_analysis.to_numpy(bool))
    assert ref.groupby("patient_id").age_group.nunique().max() == 1
    masks = [(y == 0) & (group == name) for name in names]
    assert [int(m.sum()) for m in masks] == [180, 109, 115]
    # Construct strata and multiplicities on the full cohort, including mixed patients.
    w = core.weights("pad", ref, B)
    denom, patient, paired = paired_weighting(ref, w, masks, models, original, core)
    print("Equal patient weighting checked:", denom, flush=True)
    bundle = cm.load_pad_bundle()
    age, comparisons, fits = age_analysis(bundle, ref, models, cm, core, aug, original, w, masks)
    meta = dict(analysis="Exploratory, paired, pointwise percentile intervals. No new tests.",
                summary_sha256=result_sha, seed=42, draws=B, total_lesions=len(ref),
                weight_denominators=denom, age_block_width=4,
                input_replay="Both full age models reproduced, including out-of-fold labels.",
                selected_age_fits=fits)
    out.mkdir(parents=True)
    for name, table in [("patient_weighting", patient), ("patient_changes", paired),
                        ("age_encoding", age), ("age_changes", comparisons)]:
        with (out / (name + ".csv")).open("x", encoding="utf8", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    with (out / "details.json").open("x", encoding="utf8", newline="\n") as fp:
        json.dump(meta, fp, indent=2, allow_nan=False)
        fp.write("\n")
    print("PASS: 5 weighting summaries, 4 paired weight contrasts, 8 age arms, 10 paired age contrasts.")


if __name__ == "__main__":
    main()
