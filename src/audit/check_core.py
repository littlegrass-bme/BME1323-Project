"""Verify cohort keys and fitting boundaries before estimating case-level effects."""
from __future__ import annotations

import os
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import importlib
import sys

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "outputs"
sys.path.insert(0, str(ROOT / "src"))
from thresholds import achievable_points, specificity_floor_cut, ACCURACY, policy_names, policy_cuts, dual_metrics

SEED = 42
MODELS = ("M1", "M2", "M3a", "M3b", "M4a", "M4b")
OUT = RESULTS / "audit"
PAD = ROOT / "cache/padufes"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read(path):
    return pd.read_csv(path, keep_default_na=False, float_precision="round_trip")


def get(path):
    return json.loads(path.read_text(encoding="utf-8"))


def close(x, y, tol=2e-12):
    np.testing.assert_allclose(x, y, rtol=0, atol=tol, equal_nan=False)


def verify_keys(raw, reference, key, cols):
    a, b = [t.set_index(key, verify_integrity=True).sort_index()[cols] for t in (raw, reference)]
    pd.testing.assert_frame_equal(a, b, check_dtype=False, check_exact=True)


def cohort_counts(rows):
    grouped = rows.groupby("lesion_key")
    assert grouped.label.nunique().max() == grouped.patient_id.nunique().max() == 1
    assert grouped.biopsed.nunique().max() == 1
    return dict(images=len(rows), lesions=grouped.ngroups, patients=rows.patient_id.nunique(),
                biopsied_malignant_lesions=int(rows.loc[rows.label == 1].groupby("lesion_key").biopsed.max().sum()),
                malignant_images=int(rows.label.sum()), malignant_lesions=int(grouped.label.first().sum()),
                benign_images=int((rows.label == 0).sum()), benign_lesions=int((grouped.label.first() == 0).sum()),
                biopsied_benign_images=int(rows.loc[rows.label == 0, "biopsed"].sum()),
                biopsied_benign_lesions=int(rows.loc[rows.label == 0].groupby("lesion_key").biopsed.max().sum()))


def reconcile():
    raw = read(PAD / "metadata.csv")
    full, locked = (read(PAD / f) for f in ("analysis_set_with_exclusions.csv", "final_locked_analysis.csv"))
    verify_keys(full, raw, "img_id", ["patient_id", "lesion_id", "diagnostic", "age", "biopsed"])
    assert raw.img_id.nunique() == len(raw) == 2298
    key = raw.patient_id + "|" + raw.lesion_id.astype(str)
    reused = raw.groupby("lesion_id").patient_id.nunique()
    assert (raw.lesion_id.nunique(), key.nunique(), (reused > 1).sum()) == (1641, 1891, 250)
    dropped, ack = full.exclude_reason != "kept", full.diagnostic == "ACK"
    assert (ack.sum(), dropped.sum(), (ack & dropped).sum(), (~ack & dropped).sum()) == (730, 29, 7, 22)
    verify_keys(locked, full[~dropped & ~ack], "img_id", ["patient_id", "lesion_key", "diagnostic", "age", "biopsed"])
    assert locked.lesion_key.eq(locked.patient_id + "|" + locked.lesion_id.astype(str)).all()
    assert locked.label.eq(locked.diagnostic.isin(["BCC", "SCC", "MEL"])).all()
    assert locked.sha256.is_unique and locked.decode_ok.all()
    ages = locked.groupby("patient_id").age
    band = lambda a: np.select([a < 50, a < 65], ["<50", "50-64"], default=">=65")
    conflict = band(ages.transform("min")) != band(ages.transform("max"))
    assert np.array_equal(~conflict, locked.in_age_analysis)
    assert np.array_equal(locked.patient_age, ages.transform("max"))
    assert np.array_equal(locked.age_group, np.where(conflict, "excluded", band(locked.patient_age)))
    d = dict(raw_images=len(raw), raw_patients=raw.patient_id.nunique(),
             distinct_lesion_ids=raw.lesion_id.nunique(), multi_patient_ids=int((reused > 1).sum()),
             distinct_patient_lesion_pairs=key.nunique(), ack_images=int(ack.sum()),
             duplicate_exclusions={"all": int(dropped.sum()), "ack": int((dropped & ack).sum()),
                                   "post_ack": int((dropped & ~ack).sum())},
             overall=cohort_counts(locked), age_cohort=cohort_counts(locked[~conflict]),
             excluded_for_age_conflict=cohort_counts(locked[conflict]),
             by_age={g: cohort_counts(df) for g, df in locked[~conflict].groupby("age_group")})
    for part, counts in (("overall", (1546, 1236, 966)), ("age_cohort", (1532, 1224, 961))):
        assert tuple(d[part][k] for k in ("images", "lesions", "patients")) == counts
    write_json(RESULTS / "pad/tables/cohort_reconciliation.json", d)
    return locked


def ddi_splits():
    pred = RESULTS / "ddi/predictions"
    man = read(pred / "inclusion_manifest.csv")
    assert len(man) == man.DDI_ID.nunique() == 656
    verify_keys(man, read(Path(os.environ["BME_DATA_ROOT"]) / "ddi_data" / "ddi_metadata.csv"), "DDI_ID", ["DDI_file", "skin_tone", "malignant"])
    features = read(ROOT / "cache/feature_ids.csv")
    verify_keys(features, man, "DDI_ID", ["DDI_file", "skin_tone", "malignant"])
    inc = man[man.included].reset_index(drop=True)
    inc["row_index"] = inc.index
    inc["malignant"] = inc.malignant.astype(int)
    assert len(inc) == 651 and inc.malignant.sum() == 166
    strata = inc.skin_tone.astype(str) + "_" + inc.malignant.astype(str)
    assert strata.nunique() == 6
    oof, inner = read(pred / "oof_probabilities.csv"), read(pred / "inner_oof_probs.csv")
    assert len(oof) == len(inc)*6 and len(inner) == 4*len(oof)
    groups = []
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(inc, strata), 1):
        inc.loc[te, "outer_fold"] = k
        for i, (_, va) in enumerate(StratifiedKFold(4, shuffle=True, random_state=SEED).split(tr, strata.iloc[tr]), 1):
            groups.append(inc.iloc[tr[va]].assign(outer_fold=k, inner_fold=i))
    cols = ["row_index", "malignant", "skin_tone", "outer_fold"]
    expected = pd.concat(groups)
    for m in MODELS:
        g, a = oof[oof.model == m], inner[inner.model == m]
        verify_keys(g, inc, "DDI_ID", cols + ["DDI_file"])
        verify_keys(a, expected, ["DDI_ID", "outer_fold"], cols[:3] + ["inner_fold"])
        assert g.pred_tau80.eq(g.prob >= g.tau_fold).all()
        for k, rows in g.groupby("outer_fold"):
            fold = a[a.outer_fold == k]
            assert set(fold.DDI_ID).isdisjoint(rows.DDI_ID)
            cut = specificity_floor_cut(fold.loc[fold.malignant == 0, "p_inner"].values, 0.80)
            assert rows.tau_fold.nunique() == 1
            close(rows.tau_fold, cut["tau"])
    return oof, dict(images=len(inc), positive=int(inc.malignant.sum()), inner_predictions=len(inner),
                     outer_predictions=len(oof), outer_test_images_in_calibration=0,
                     patient_overlap="Unavailable. No DDI patient linkage in the local release.")


def pad_splits(locked):
    lesions = read(PAD / "final_locked_lesions.csv")
    assert locked.outer_fold.nunique() == 5
    assert locked.groupby("patient_id")[["outer_fold", "age_group"]].nunique().max().max() == 1
    np.testing.assert_array_equal(locked.img_id, read(PAD / "features/feature_index.csv").img_id)
    cols = ["patient_id", "label", "age_group", "in_age_analysis", "outer_fold"]
    patient = locked.groupby("lesion_key")
    verify_keys(lesions, patient.first().assign(n_images=patient.size()).reset_index(),
                "lesion_key", cols + ["diagnostic", "n_images"])
    manifest = read(PAD / "inner_assignments.csv")
    assert len(manifest) == 4 * locked.patient_id.nunique()
    expected = {}
    for of in locked.outer_fold.unique():
        train = lesions[lesions.outer_fold != of]
        m = manifest[manifest.held_out_fold == of].set_index("patient_id", verify_integrity=True)
        assert set(m.index) == set(train.patient_id)
        assert set(m.index).isdisjoint(locked.loc[locked.outer_fold == of, "patient_id"])
        records = train.assign(inner_fold=train.patient_id.map(m.inner_fold))
        assert records.inner_fold.nunique() == 4
        assert records.groupby("inner_fold").label.nunique().eq(2).all()
        expected[of] = records
    folder = RESULTS / "pad/predictions"
    inner = read(folder / "pad_inner_lesion_probs.csv")
    assert len(inner) == 6 * 4 * len(lesions)
    images, oof = read(folder / "pad_oof_image_probs.csv"), read(folder / "pad_oof_lesion_probs.csv")
    assert len(oof) == 6 * len(lesions) and len(images) == 6 * len(locked)
    for m in MODELS:
        im = images[images.model == m]
        sub = oof[oof.model == m]
        verify_keys(im, locked, "img_id", cols + ["lesion_key"])
        verify_keys(sub, lesions, "lesion_key", cols + ["n_images"])
        close(im.groupby("lesion_key").prob.mean(), sub.set_index("lesion_key").prob.sort_index())
        assert sub.pred_spec80.eq(sub.prob >= sub.tau_spec80).all()
        for fold, rows in sub.groupby("outer_fold"):
            a = inner[(inner.model == m) & (inner.held_out_fold == fold)]
            verify_keys(a, expected[fold], "lesion_key", ["label", "inner_fold"])
            cut = specificity_floor_cut(a.loc[a.label == 0, "prob"].values, 0.80)
            close(rows.tau_spec80, cut["tau"])
    return oof, dict(lesions=len(lesions), patients=lesions.patient_id.nunique(), images=len(locked),
                     inner_predictions=len(inner), outer_predictions=len(oof),
                     inner_patient_overlap=0, outer_patient_overlap=0, mismatched_lesion_means=0)


def weights(ds, ref, reps, *, stratified=True):
    """Draw units in first-appearance order within sorted strata, then expand counts."""
    if ds == "ddi":
        strata = (ref.skin_tone.astype(str) + "_" + ref.malignant.astype(bool).astype(str)).values
        owner = np.arange(len(ref))
    else:
        owner, ids = pd.factorize(ref.patient_id, sort=False)
        p = ref.groupby("patient_id", sort=False)
        assert p.size().index.equals(ids)
        strata = (p.age_group.first() + "|" + p.label.max().astype(str) + "|" +
                  (1 - p.label.min()).astype(str)).values
    bins = [np.flatnonzero(strata == g) for g in np.unique(strata)] if stratified else [np.arange(len(strata))]
    rng = np.random.default_rng(SEED)
    counts = np.ones((reps + 1, len(strata)), dtype=np.uint16)
    for i in range(1, reps + 1):
        draw = np.concatenate([rng.choice(b, len(b), replace=True) for b in bins])
        counts[i] = np.bincount(draw, minlength=len(strata))
    return counts[:, owner]


def check_helpers():
    for p, y in [([.6, .8, .6, .1, .7], [0, 1, 1, 0, 1]), ([1., 1.], [0, 1]), ([0, .5], [1, 0])]:
        pts = achievable_points(p, y)
        assert len(pts) == len(set(p)) + 1
        assert pts[0].tp == pts[0].fp == pts[-1].fn == pts[-1].tn == 0
        for r in pts:
            q, a = np.array(p) >= r.cut, np.array(y, bool)
            assert (r.tp, r.fn, r.fp, r.tn) == ((q & a).sum(), (~q & a).sum(), (q & ~a).sum(), (~q & ~a).sum())
    with np.testing.assert_raises_regex(ValueError, "No observed benign cutoff"):
        specificity_floor_cut(np.ones(6), .8)
    step = specificity_floor_cut([.1, .2, .3, .3, .9], .7)
    assert step["tau"] == .9 and step["realised_specificity"] == .8 and not step["target_attainable"]
    fusion = importlib.import_module("fairness.03_demographic_and_feature_fusion")
    # The same scores can have two protocol targets. Prevalence must not select one.
    scores = np.linspace(.98, .02, 20)
    labels = (np.arange(20) < 12).astype(int)
    for cohort, target in (("DDI", .70), ("PAD", .75)):
        cuts = policy_cuts(scores, labels, cohort.lower())
        close(np.mean((scores >= cuts[f"acc={target:.2f}"]) == labels), target)
        close(cuts["spec=0.80"], fusion.cm.primary_cut(scores, labels))
    # D4: the same subject must transform identically alone and in a batch.
    make = fusion.build_interaction_features
    x = np.random.default_rng(SEED).normal(size=(75, 50))
    z = np.eye(3)[np.arange(len(x)) % 3]
    _, *fit = make(x[:64], z[:64], None, None, None, 1., True, slice(0, 3))
    a = make(x[64:], z[64:], *fit, 1., False, slice(0, 3))[0]
    b = make(x[64:65], z[64:65], *fit, 1., False, slice(0, 3))[0]
    close(a[0], b[0])
    return dict(sweep_cases=3, accuracy_rules={ds.upper(): t for ds, t in ACCURACY.items()}, d4_single_vs_batch_max_abs=float(abs(a[0]-b[0]).max()))


def cutoff_table(ds, base):
    """Reconstruct all six policies and retain only one cutoff per outer fit and rule."""
    ddi = ds == "ddi"
    path = "ddi/predictions/inner_oof_probs.csv" if ddi else "pad/predictions/pad_inner_lesion_probs.csv"
    inner = read(RESULTS / path)
    outer, label, score = ("outer_fold", "malignant", "p_inner") if ddi else ("held_out_fold", "label", "prob")
    source = ["tau_fold"] if ddi else ["tau_spec80", "tau_sens80", "tau_acc75", "tau_05", "tau_youden"]
    rows = []
    for (model, fold), z in inner.groupby(["model", outer], sort=False):
        p, y = z[score].to_numpy(float), z[label].to_numpy(int)
        rules = policy_cuts(p, y, ds, scan=ddi)
        test = base[(base.model == model) & (base.outer_fold == fold)]
        for key, field in zip(policy_names(ds), source):
            close(test[field], rules[key])
            pred = "pred_tau80" if ddi else field.replace("tau_", "pred_")
            np.testing.assert_array_equal(test.prob >= rules[key], test[pred])
        for rule, cut in rules.items():
            rows.append(dict(dataset=ds, model=model, fold=fold, rule=rule, cut=cut,
                             **dual_metrics(y, p >= cut)))
    assert len(rows) == 30 * (19 if ddi else 6)
    return pd.DataFrame(rows)


def decisions(ds, frame, ref):
    """Align all six decision matrices by case and model, independent of file order."""
    unit = "DDI_ID" if ds == "ddi" else "lesion_key"
    cuts = read(OUT / f"{ds}_cutoffs.csv")
    keys = ["model", "fold"]
    by_rule = cuts.pivot(index=keys, columns="rule", values="cut")
    needed = pd.MultiIndex.from_arrays([frame.model, frame.outer_fold])
    matches = by_rule.loc[needed]
    if matches.isna().any().any() or len(by_rule) != 30:
        raise ValueError(f"{ds}: incomplete rule grid")
    panels = {}
    for name in policy_names(ds):
        given = frame.prob.to_numpy() >= matches[name].to_numpy()
        panel = frame.assign(decision=given).pivot(index=unit, columns="model", values="decision")
        if len(panel) != len(ref) or panel.isna().any().any():
            raise ValueError(f"{ds}: unmatched decision rows")
        panels[name] = panel.loc[ref[unit], list(MODELS)].to_numpy(int)
    return panels


def main():
    report = dict(seed=SEED, helpers=check_helpers())
    locked = reconcile()
    for ds, (frame, data) in [("ddi", ddi_splits()), ("pad", pad_splits(locked))]:
        cuts = cutoff_table(ds, frame)
        cuts.to_csv(OUT / f"{ds}_cutoffs.csv", index=False)
        report[ds] = dict(**data, distinct_model_fits=30, inner_cutoffs=len(cuts))
        print(ds, "cohort, predictions and reconstructed inner cutoffs verified.")
    write_json(OUT / "core_checks.json", report)


if __name__ == "__main__":
    main()
