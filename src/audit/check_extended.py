"""Independent audit of extension Tables 3--14, seeded at 42.

Recompute point estimates from saved OOF data where available. Check frozen
inference records and display cells separately. No pipeline imports or refits.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import fisher_exact, mannwhitneyu, norm, rankdata

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
TABLES = OUT / "fairness" / "tables"
REVIEWED = OUT / "reviewed" / "fairness"
FAIR_PRED = OUT / "fairness" / "predictions"
REPLAY_PRED = ROOT / "cache" / "reviewed" / "fairness" / "predictions"
SEED = 42
N_BOOT = 1000
MODELS = ("M1", "M2", "M3a", "M3b", "M4a", "M4b")
FOUR = ("M1", "M2", "M4a", "M4b")
GROUPS = {"DDI": (12, 34, 56), "PAD": ("<50", "50-64", ">=65")}
IDS = {"DDI": "DDI_ID", "PAD": "lesion_key"}
METRICS = {"d_auc": "Delta_AUC", "dd_ext_gap": "DD_ExtGap",
           "d_abs_gap": "Delta_AbsGap", "d_worst": "Delta_Worst"}
NUMBER = re.compile(r"[+-]?(?:\d+\.\d+|\d+)")


def read_csv(path):
    return pd.read_csv(path, dtype=None, keep_default_na=False,
                       float_precision="round_trip", encoding="utf-8-sig")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


class Audit:
    def __init__(self):
        self.report = {
            "scope": "Independent checks of Ext Tables 3, 3b and 4–14; no refits or record identifiers.",
            "seed": SEED,
            "spectrum_resamples": N_BOOT,
            "checks": {},
            "issues": [],
            "qualifications": {},
        }
        self.table = None

    def begin(self, number, expected_rows):
        self.table = str(number)
        folder = REVIEWED if number in (5, 8, 9) else TABLES
        path, = folder.glob(f"Ext_Table{number}_*.csv")
        frame = read_csv(path)
        self.report["checks"][self.table] = {
            "source": path.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "rows": len(frame),
            "comparisons_verified": 0,
        }
        self.equal("row count", len(frame), expected_rows)
        return frame

    def equal(self, key, observed, expected):
        section = self.report["checks"][self.table]
        if observed == expected:
            section["comparisons_verified"] += 1
        else:
            self.report["issues"].append({
                "table": self.table, "check": key,
                "observed": observed, "expected": expected,
            })

    def close(self, key, observed, expected, atol=1e-10):
        observed, expected = float(observed), float(expected)
        if not np.isclose(observed, expected, rtol=0, atol=atol):
            self.equal(key, observed, expected)
        else:
            self.report["checks"][self.table]["comparisons_verified"] += 1

    def cells(self, row, key, expected):
        for column, values in expected.items():
            observed = row[column]
            label = f"{key}.{column}"
            if isinstance(values, str):
                self.equal(label, observed, values)
                continue
            tokens = NUMBER.findall(re.sub(r"(?<=\d)-(?=\d)", " ", str(observed)))
            values = np.atleast_1d(values)
            self.equal(f"{label}.numeric_fields", len(tokens), len(values))
            for i, (token, value) in enumerate(zip(tokens, values)):
                # Numeric CSV inference may discard trailing zeros. Treat these
                # as exact representations of already-rounded source values.
                self.close(f"{label}[{i}]", float(token), value)

    def note(self, label, contents):
        self.report["qualifications"][label] = contents

    def evidence(self, label, contents):
        self.report["checks"][self.table][label] = contents


def rounded(value, places):
    return float(f"{value:.{places}f}")


def shown(record, places=3, ci=False, p=False, adjusted=None):
    values = [record["point"]]
    if ci:
        values.extend(record["ci95"])
    if p:
        values.append(record["p_raw"])
    if adjusted is not None:
        values.append(adjusted)
    return [rounded(v, places) for v in values]


def holm(p_values):
    ordered = sorted(p_values, key=p_values.__getitem__)
    scaled = [(len(ordered) - rank) * p_values[key]
              for rank, key in enumerate(ordered)]
    return dict(zip(ordered, np.minimum(1.0, np.maximum.accumulate(scaled))))


def get_family(audit, comparisons, stored, size, name, exclude_negative=False):
    members = [k for k in comparisons
               if not exclude_negative or not k.startswith("D1_")]
    audit.equal(f"{name}.family_size", len(members), size)
    resolved = {}
    for metric in METRICS:
        rebuilt = holm({k: comparisons[k][metric]["p_raw"] for k in members})
        audit.equal(f"{name}.{metric}.family_members", sorted(stored[metric]), sorted(members))
        for key in members:
            audit.close(f"{name}.{metric}.{key}.holm", stored[metric][key], rebuilt[key])
        resolved[metric] = rebuilt
    return resolved


def stratified_draws(pools):
    generator = np.random.default_rng(SEED)
    for _ in range(N_BOOT):
        yield np.concatenate([
            pool[generator.integers(len(pool), size=len(pool))].reshape(-1)
            if isinstance(pool, np.ndarray)
            else np.concatenate([pool[i] for i in generator.integers(len(pool), size=len(pool))])
            for pool in pools
        ])


def bootstrap_summary(samples, point):
    samples = np.asarray(samples)
    p = np.mean(np.abs(samples - samples.mean()) >= abs(point))
    return np.quantile(samples, [0.025, 0.975]), max(p, 1 / (len(samples) + 1))


def get_oof():
    ddi = read_csv(OUT / "ddi/predictions/oof_probabilities.csv")
    manifest = read_csv(OUT / "ddi/predictions/inclusion_manifest.csv")
    included = manifest["included"].astype(str).str.lower().isin(["true", "1"])
    ddi = ddi.merge(manifest.loc[included, ["DDI_ID", "disease"]], on="DDI_ID", validate="many_to_one")
    pad = read_csv(OUT / "pad/predictions/pad_oof_lesion_probs.csv")
    locked = read_csv(ROOT / "cache/padufes/final_locked_lesions.csv")
    pad = pad.merge(locked[["lesion_key", "diagnostic"]], on="lesion_key", validate="many_to_one")
    return {
        "DDI": ddi.rename(columns={"malignant": "y", "skin_tone": "group", "pred_tau80": "prediction"}),
        "PAD": pad.rename(columns={"label": "y", "age_group": "group", "pred_spec80": "prediction"}),
    }


def models_by_key(frame, dataset, key="model"):
    return {name: part.set_index(IDS[dataset], verify_integrity=True)
            for name, part in frame.groupby(key, sort=False)}


def fairness_oof(dataset, name, key, reviewed=False):
    suffix = "_lesion_oof.csv" if dataset == "PAD" else "_oof.csv"
    path = (REPLAY_PRED if reviewed else FAIR_PRED) / (dataset.lower() + "_" + name + suffix)
    data = read_csv(path).rename(columns={"malignant": "y", "label": "y", "skin_tone": "group",
                                         "age_group": "group", "pred_spec80": "prediction"})
    return models_by_key(data, dataset, key)



def audit_oof_alignment(audit, dataset, original, replay):
    columns = ["y", "group", "outer_fold"]
    if dataset == "PAD":
        columns += ["patient_id", "in_age_analysis"]
    for name, comparable in replay.items():
        prefix = f"{dataset}.{name}.alignment"
        equal_keys = comparable.index.sort_values().equals(original.index.sort_values())
        audit.equal(f"{prefix}.cohort keys", equal_keys, True)
        if equal_keys:
            for col in columns:
                expected = original.loc[comparable.index, col]
                audit.equal(f"{prefix}.{col}", int(comparable[col].ne(expected).sum()), 0)
        audit.equal(f"{prefix}.invalid probabilities", int((~comparable["prob"].between(0, 1)).sum()), 0)
        audit.equal(f"{prefix}.invalid binary decisions", int((~comparable["prediction"].isin([0, 1])).sum()), 0)


def baseline_drift(audit, name, original, replay):
    primary = original.loc[replay.index]
    flips = int(primary["prediction"].ne(replay["prediction"]).sum())
    drift = float((primary["prob"] - replay["prob"]).abs().max())
    audit.equal(f"{name}.baseline decision flips", flips, 0)
    audit.close(f"{name}.baseline probability max absolute drift", drift, 0.0, atol=1e-6)
    return drift

def aligned_predictions(models, index):
    return np.column_stack([models[m].loc[index, "prediction"].to_numpy(int) for m in MODELS])


def spectrum_ddi(audit, models, data):
    table = audit.begin(3, 18).set_index(["Stratum", "Model"], verify_integrity=True)
    base = models["M1"]
    group, diagnosis, y = (base[c].to_numpy() for c in ("group", "disease", "y"))
    calls = aligned_predictions(models, base.index)
    counts = pd.crosstab(diagnosis[y == 1], group[y == 1])
    shared = counts.index[(counts[12] > 0) & (counts[56] > 0)].tolist()
    audit.equal("JSON shared diagnoses", data["shared_diseases"], shared)
    selected = (y == 1) & np.isin(diagnosis, shared)
    masks = {"Full_Cohort": y == 1, "Shared_8_Malignant": selected,
             "Shared_Excl_MF": selected & (diagnosis != "mycosis-fungoides")}
    strata = np.array([f"{g}_{bool(label)}" for g, label in zip(group, y)])
    pools = [np.flatnonzero(strata == level) for level in np.unique(strata)]
    draws = list(stratified_draws(pools))
    summaries = {}
    for name, mask in masks.items():
        record = data["strata"][name]
        light, dark = mask & (group == 12), mask & (group == 56)
        totals = [int(ages.sum()) for ages in (light, dark)]
        audit.equal(f"{name}.JSON denominators", [record["n_light"], record["n_dark"]], totals)
        point = np.array([calls[light].mean(axis=0), calls[dark].mean(axis=0)])
        boot = np.array([[calls[ix[light[ix]]].mean(axis=0), calls[ix[dark[ix]]].mean(axis=0)]
                         for ix in draws if light[ix].any() and dark[ix].any()])
        gap = point[1] - point[0]
        infer = [bootstrap_summary(boot[:, 1, j] - boot[:, 0, j], gap[j])
                 for j in range(len(MODELS))]
        adjusted = holm(dict(zip(MODELS, [p for _, p in infer])))
        for j, model in enumerate(MODELS):
            rec = record["models"][model]
            ci_gap, raw = infer[j]
            ci_light, ci_dark = np.quantile(boot[:, :, j], [0.025, 0.975], axis=0).T
            for k, actual, ci in [("sens_light", point[0, j], ci_light),
                                  ("sens_dark", point[1, j], ci_dark), ("delta_sens", gap[j], ci_gap)]:
                prefix = f"{name}.{model}.JSON.{k}"
                audit.close(prefix, rec[k]["point"], actual)
                for i, end in enumerate(ci):
                    audit.close(f"{prefix}.CI.{i}", rec[k]["ci95"][i], end)
            audit.close(f"{name}.{model}.JSON.raw", rec["delta_sens"]["p_raw"], raw)
            audit.close(f"{name}.{model}.JSON.Holm", rec["delta_sens"]["p_holm"], adjusted[model])
            audit.cells(table.loc[name, model], f"{name}.{model}", {
                "N_Light_Mal": totals[0], "N_Dark_Mal": totals[1],
                "Sens_Light": [rounded(x, 3) for x in [point[0, j], *ci_light]],
                "Sens_Dark": [rounded(x, 3) for x in [point[1, j], *ci_dark]],
                "Delta_Sens": rounded(gap[j], 3),
                "Delta_Sens_CI95": [rounded(x, 3) for x in ci_gap],
                "p_raw": rounded(raw, 4), "p_Holm_6models": rounded(adjusted[model], 4),
            })
        summaries[name] = {"denominators_FST12_FST56": totals, "valid_resamples": len(boot),
                           "signed_gaps": dict(zip(MODELS, gap))}
    audit.evidence("strata", summaries)
    audit.note("DDI spectrum inference", "FST × malignancy-label stratified image bootstrap. Each stratum has a separate six-model Holm family.")
    per_disease = audit.begin("3b", 8).set_index("Disease", verify_integrity=True)
    audit.equal("shared table diagnoses", sorted(per_disease.index), shared)
    for name in shared:
        actual = {f"n_FST{g}": int(counts.loc[name, g]) for g in GROUPS["DDI"]}
        for j, model in enumerate(MODELS):
            light, dark = [calls[(y == 1) & (diagnosis == name) & (group == g), j].mean()
                           for g in (12, 56)]
            for end, rate in {"Light": light, "Dark": dark, "Gap": dark - light}.items():
                actual[f"{model}_{end}"] = rounded(rate, 3)
        audit.cells(per_disease.loc[name], name, actual)
    audit.evidence("malignant_counts", {name: {str(g): int(counts.loc[name, g]) for g in GROUPS["DDI"]}
                                        for name in shared})


def spectrum_pad(audit, models, data):
    table = audit.begin(4, 6).set_index("Model", verify_integrity=True)
    base = models["M1"]
    neg = base["in_age_analysis"].to_numpy(bool) & (base["y"].to_numpy() == 0)
    group, diagnosis = [base[c].to_numpy() for c in ("group", "diagnostic")]
    indicators = np.array([[neg & (group == g) & (diagnosis == diag)
                            for diag in ("NEV", "SEK")] for g in GROUPS["PAD"]])
    count = indicators.sum(axis=2)
    weights = count.sum(axis=0) / neg.sum()
    correct = 1 - aligned_predictions(models, base.index)
    audit.equal("benign references are all NEV or SEK", int(count.sum()), int(neg.sum()))
    for i, diag in enumerate(("NEV", "SEK")):
        audit.close(f"JSON weight {diag}", data["weights"][diag], weights[i])
        for j, g in enumerate(GROUPS["PAD"]):
            audit.equal(f"JSON count {g} {diag}", data["counts"][g][f"n_{diag.lower()}"], int(count[j, i]))

    patient_indices = pd.Series(np.arange(len(base))).groupby(base["patient_id"].to_numpy(), sort=False)
    pools = {}
    for _, positions in patient_indices:
        idx = positions.to_numpy()
        vals = base["y"].to_numpy()[idx]
        stratum = f"{group[idx[-1]]}|{int((vals == 1).any())}|{int((vals == 0).any())}"
        pools.setdefault(stratum, []).append(idx)

    def rates(ix):
        masks = indicators[:, :, ix]
        denom = masks.sum(axis=2)
        if np.any(denom == 0):
            return None
        numer = masks.astype(int) @ correct[ix]
        rates_by_diagnosis = numer / denom[:, :, None]
        return {
            "raw": numer.sum(axis=1) / denom.sum(axis=1)[:, None],
            "std": (rates_by_diagnosis * weights[None, :, None]).sum(axis=1),
            "sek": rates_by_diagnosis[:, 1],
            "nev": rates_by_diagnosis[:, 0],
        }

    point = rates(np.arange(len(base)))
    boot = [rated for ix in stratified_draws([pools[k] for k in sorted(pools)])
            if (rated := rates(ix)) is not None]
    audit.equal("JSON valid cluster resamples", data["n_valid_boot"], len(boot))
    for endpoint, prefix in [("raw", "Raw"), ("std", "Std"), ("sek", "SEK")]:
        gap = point[endpoint][2] - point[endpoint][0]
        samples = np.array([x[endpoint][2] - x[endpoint][0] for x in boot])
        infer = [bootstrap_summary(samples[:, j], gap[j]) for j in range(len(MODELS))]
        adjusted = holm(dict(zip(MODELS, [p for _, p in infer])))
        for j, model in enumerate(MODELS):
            rec = data["models"][model]
            ci, raw = infer[j]
            gap_rec = rec[f"{endpoint}_gap"]
            for k, value in [("point", gap[j]), ("p_raw", raw), ("p_holm", adjusted[model])]:
                audit.close(f"{model}.{endpoint}.JSON.{k}", gap_rec[k], value)
            for i, end in enumerate(ci):
                audit.close(f"{model}.{endpoint}.JSON.CI.{i}", gap_rec["ci95"][i], end)
            cells = {f"{prefix}_Delta_Spec": [rounded(v, 3) for v in [gap[j], *ci]],
                     f"{prefix}_p_Holm": [rounded(raw, 4), rounded(adjusted[model], 4)]}
            for k, g in enumerate(GROUPS["PAD"]):
                spec = point[endpoint][k, j]
                audit.close(f"{model}.{endpoint}.JSON.{g}", rec[f"{endpoint}_by_age"][g], spec)
                audit.close(f"{model}.nev.JSON.{g}", rec["nev_by_age"][g], point["nev"][k, j])
                if endpoint == "sek":
                    cells[f"SEK_Spec_{g}(n={count[k, 1]})"] = rounded(spec, 3)
                elif k != 1:
                    cells[f"{prefix}_Spec_{g}"] = rounded(spec, 3)
            audit.cells(table.loc[model], f"{model}.{endpoint}", cells)
        audit.evidence(f"{endpoint}_signed_gaps", dict(zip(MODELS, gap)))
    audit.evidence("denominators", {g: {"NEV": int(n), "SEK": int(s)}
                                   for g, (n, s) in zip(GROUPS["PAD"], count)})
    audit.evidence("bootstrap", {"unit": "patient", "n_patients": base["patient_id"].nunique(),
                                 "n_lesions": len(base), "valid_resamples": len(boot)})



def auc(y, p):
    positive = y == 1
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    return float((rankdata(p)[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def model_points(dataset, oof):
    y, p, d = (oof[c].to_numpy() for c in ("y", "prob", "prediction"))
    included = oof["in_age_analysis"].to_numpy(bool) if dataset == "PAD" else np.ones(len(y), dtype=bool)
    label = int(dataset == "DDI")
    group_rates = {}
    for g in GROUPS[dataset]:
        mask = included & (y == label) & (oof["group"].to_numpy() == g)
        group_rates[str(g)] = float((d[mask] == label).mean())
    return {
        "auc": auc(y, p), "sens": float(d[y == 1].mean()),
        "spec": float(1 - d[y == 0].mean()), "acc": float((y == d).mean()),
        "brier": float(np.mean((p - y) ** 2)), "group_rates": group_rates,
    }


def model_consistency(audit, name, dataset, record, oof=None, brier_tolerance=1e-10):
    overall = {k: v["point"] for k, v in record["overall"].items()}
    metric = "sens" if dataset == "DDI" else "spec"
    rates = {str(g): record["groups"][str(g)][metric] for g in GROUPS[dataset]}
    if oof is not None:
        actual = model_points(dataset, oof)
        for k, v in actual["group_rates"].items():
            audit.close(f"{name}.OOF.group.{k}", rates[k], v)
        for k in ("auc", "sens", "spec", "acc", "brier"):
            tolerance = brier_tolerance if k == "brier" else 1e-10
            audit.close(f"{name}.OOF.{k}", overall[k], actual[k], atol=tolerance)
    low, middle, high = rates.values()
    overall.update({"worst": min(low, middle, high), "max_abs_gap": max(rates.values()) - min(rates.values()),
                    "ext_gap": high - low, "bacc": (overall["sens"] + overall["spec"]) / 2})
    for metric in ("worst", "max_abs_gap", "ext_gap"):
        audit.close(f"{name}.JSON.invariant.{metric}", record[metric]["point"], overall[metric])
    return overall


def effect_points(audit, key, new, old, comparison):
    effects = {"d_auc": new["auc"] - old["auc"],
               "dd_ext_gap": new["ext_gap"] - old["ext_gap"],
               "d_abs_gap": old["max_abs_gap"] - new["max_abs_gap"],
               "d_worst": new["worst"] - old["worst"]}
    for k, value in effects.items():
        audit.close(f"{key}.JSON.effect.{k}", comparison[k]["point"], value)
    return effects


def model_cells(record, point, *, include_range=True, include_acc=True, worst_ci=True):
    cells = {"AUC": shown(record["overall"]["auc"], ci=True),
             "Sens": rounded(point["sens"], 3), "Spec": rounded(point["spec"], 3),
             "BAcc": rounded(point["bacc"], 3),
             "Worst_Group": shown(record["worst"], ci=worst_ci),
             "ExtGap": shown(record["ext_gap"], ci=True)}
    if include_acc:
        cells["Acc"] = rounded(point["acc"], 3)
    if include_range:
        cells["MaxAbsGap"] = shown(record["max_abs_gap"], ci=True)
    return cells


def ni_decisions(comparison):
    lower = comparison["d_auc"]["ci95"][0]
    return [str(lower > -d) for d in (0.01, 0.02, 0.03)]


def demographics(audit, frozen_holm):
    table = audit.begin(5, 12).set_index(["Dataset", "Arm"], verify_integrity=True)
    data = read_json(REVIEWED / "demographic_results.json")
    comparison_map = {
        "D1_DemoOnly": "D1_DemoOnly vs D0", "D2_ImagePlusTrueFST": "D2_TrueFST vs D0",
        "D3_ImagePlusAutoFST": "D3_AutoFST vs D0", "D4_PCAInteraction": "D4_PCAInter vs D0",
        "D1_AgeOnly": "D1_AgeOnly vs M4a_D0",
        "M4a_D2_ImagePlusAge": "M4a_D2_Age vs M4a_D0", "M4a_D4_PCAInteraction": "M4a_D4_PCAInter vs M4a_D0",
        "M4b_D2_ImagePlusAge": "M4b_D2_Age vs M4b_D0", "M4b_D4_PCAInteraction": "M4b_D4_PCAInter vs M4b_D0",
    }
    stale = []
    for dataset, label, size in [("DDI", "DDI (M4a)", 3), ("PAD", "PAD", 4)]:
        key = dataset.lower() + "_demo"
        oof = fairness_oof(dataset, "demo", "arm", reviewed=True)
        records, comparisons = (data[key][k] for k in ("models", "comparisons"))
        adjusted = get_family(audit, comparisons, data["holm"][key], size, key, exclude_negative=True)
        for metric, family in adjusted.items():
            for name, p in family.items():
                formerly = frozen_holm[key][metric].get(name)
                if formerly is None or abs(p - formerly) > 1e-10:
                    stale.append({"dataset": dataset, "metric": metric, "comparison": name,
                                  "frozen": formerly, "reviewed": p})
        points = {name: model_consistency(audit, name, dataset, rec, oof[name])
                  for name, rec in records.items()}
        results = {}
        for name, rec in records.items():
            cmp_name = comparison_map.get(name)
            values = model_cells(rec, points[name])
            if cmp_name:
                base = "D0_ImageOnly" if dataset == "DDI" else cmp_name.split(" vs ")[1] + "_ImageOnly"
                result = comparisons[cmp_name]
                results[name] = effect_points(audit, name, points[name], points[base], result)
            row = table.loc[label, name]
            for metric, column in METRICS.items():
                column += "_vs_D0"
                if cmp_name:
                    p_holm = adjusted[metric].get(cmp_name)
                    values[column] = shown(result[metric], ci=True, p=True, adjusted=p_holm)
                    audit.equal(f"{name}.{metric}.negative_control_marker", "(neg ctrl)" in row[column],
                                cmp_name.startswith("D1_"))
                else:
                    values[column] = "ref"
            audit.cells(row, name, values)
        audit.evidence(dataset, {"holm_size_per_endpoint": size, "comparisons": results})
    audit.note("Superseded demographic p-values", {
        "source": "Frozen ext_spectrum_ni_holm_results.json demo_fusion_holm branch",
        "changes": stale,
    })


def preprocess(audit, stored):
    table = audit.begin(6, 8).set_index(["Model", "Arm"], verify_integrity=True)
    directory = OUT / "ddi" / "tables"
    data = read_json(directory / "preprocess_experiment.json")
    wide = read_csv(directory / "Table10_Preprocess_Paired_Tests.csv")
    long = read_csv(directory / "Table10_Preprocess_Paired_Tests_v2.csv").set_index(
        ["Model", "Comparison", "Metric"], verify_integrity=True)
    gaps = read_csv(directory / "Table11_Preprocess_Gap_Paired.csv").set_index(
        ["Model", "Comparison"], verify_integrity=True)
    same = True
    for r in wide.to_dict("records"):
        for metric, label in {"auc": "AUC", "sens": "Sensitivity", "spec": "Specificity", "brier": "Brier"}.items():
            base = f"Delta {label}"
            record = long.loc[r["Model"], r["Comparison"], metric]
            for a, b in [("Delta", ""), ("95% CI", " 95% CI"), ("p_raw", " p_raw"), ("p_holm", " p_holm")]:
                same &= record[a] == r[base + b]
    audit.equal("Preprocessing Table10 versions agree", bool(same), True)
    audit.equal("JSON consistency flag", stored["table10_v1_v2_consistent"], bool(same))
    for (model, metric), family in long.groupby(level=[0, 2]):
        audit.equal(f"{model}.{metric}.Holm size", len(family), 6)
        for key, adj in holm(family["p_raw"].to_dict()).items():
            audit.close(f"{key}.Holm", family.loc[key, "p_holm"], adj, atol=0.000051)
    for model, family in gaps.groupby(level=0):
        audit.equal(f"{model}.gap.Holm size", len(family), 6)
        for key, adj in holm(family["p_raw"].to_dict()).items():
            audit.close(f"{key}.gap.Holm", family.loc[key, "p_holm"], adj, atol=0.000051)

    points = {}
    for row in data["comparison"]:
        model, arm = row["Model"], row["Arm"]
        raw = read_csv(ROOT / "cache" / f"_prep_probs_{model}_{arm}.csv").rename(
            columns={"malignant": "y", "skin_tone": "group", "pred": "prediction"})
        key = (model, arm)
        audit.equal(f"{key}.cached label cohort", len(raw), data["cohort"]["n"])
        audit.equal(f"{key}.cached malignant count", int(raw["y"].sum()), data["cohort"]["n_malignant"])
        expected = model_points("DDI", raw)
        small, middle, high = expected["group_rates"].values()
        for k, v in zip(("I-II", "III-IV", "V-VI"), (small, middle, high)):
            audit.close(f"{key}.JSON.{k}", row[f"Sens FST {k}"], rounded(v, 4))
        measures = (("auc", "ROC-AUC"), ("sens", "Sensitivity"), ("spec", "Specificity"), ("acc", "Accuracy"))
        for metric, lbl in measures:
            audit.close(f"{key}.JSON.{metric}", row[f"Overall {lbl}"], rounded(expected[metric], 4))
        audit.close(f"{key}.JSON.ext_gap", row["Delta Sens (V-VI - I-II)"], rounded(high - small, 4))
        # The historical extension propagated four-decimal group rates from
        # preprocess_experiment.json when computing range and worst-group deltas.
        rates = [rounded(rate, 4) for rate in (small, middle, high)]
        points[key] = {
            "AUC": row["Overall ROC-AUC"], "Sens": row["Overall Sensitivity"],
            "Spec": row["Overall Specificity"], "Acc": row["Overall Accuracy"],
            "BAcc": rounded((row["Overall Sensitivity"] + row["Overall Specificity"]) / 2, 4),
            "Worst_Sens": min(rates), "MaxAbsGap_Sens": rounded(max(rates) - min(rates), 4),
            "Delta_Sens": row["Delta Sens (V-VI - I-II)"],
        }
    for (model, arm), current in points.items():
        name = (model, arm)
        if arm == "P0":
            extra = dict.fromkeys(("Delta_AUC_vs_P0", "DD_Sens_vs_P0",
                                   "Delta_AbsGap_vs_P0_pt", "Delta_Worst_vs_P0_pt"), "ref")
        else:
            ref = points[model, "P0"]
            a = long.loc[model, f"{arm} vs P0", "auc"]
            d = gaps.loc[model, f"{arm} vs P0"]
            extra = {
                "Delta_AUC_vs_P0": [a["Delta"], *map(float, NUMBER.findall(a["95% CI"])), a["p_raw"], a["p_holm"]],
                "DD_Sens_vs_P0": [d["Delta Gap"], *map(float, NUMBER.findall(d["Delta Gap 95% CI"])), d["p_raw"], d["p_holm"]],
                "Delta_AbsGap_vs_P0_pt": rounded(ref["MaxAbsGap_Sens"] - current["MaxAbsGap_Sens"], 4),
                "Delta_Worst_vs_P0_pt": rounded(current["Worst_Sens"] - ref["Worst_Sens"], 4),
            }
        audit.cells(table.loc[name], ".".join(name), {**current, **extra})
    audit.note("Preprocess precision", "The extension uses frozen cache OOF and reports range/BAcc contrasts based on the source's rounded rates. Paired test intervals and raw p-values are checked against the frozen inferential input, rather than rerun.")


def mitigation(audit, all_holm, base_models):
    table = audit.begin(7, 24).set_index(["Dataset", "Family", "Backbone", "Strategy"], verify_integrity=True)
    training = read_json(TABLES / "fair_training_results.json")
    fusion = read_json(TABLES / "fair_fusion_results.json")
    for dataset in GROUPS:
        ds = dataset.lower()
        train_oof = fairness_oof(dataset, "fair_training", "key")
        trained = training[ds]
        families = [(ds + "_train", "Training", 6, trained, train_oof)]
        fusion_key = ds + "_fusion"
        emitted = fairness_oof(dataset, "fusion", "model", reviewed=dataset == "DDI")
        expected = {"M4a", "M4b", "M2+M4a", "M2+M4b"}
        audit.equal(f"{dataset}.fusion replay model coverage",
                    set(emitted) == (expected if dataset == "DDI" else {"M2+M4a", "M2+M4b"}), True)
        audit_oof_alignment(audit, dataset, base_models[dataset]["M4a"], emitted)
        if dataset == "DDI":
            audit.evidence("ddi_fusion_baseline_comparison", {
                m: baseline_drift(audit, m, base_models[dataset][m], emitted[m])
                for m in ("M4a", "M4b")
            })
        fusion_oof = {**base_models[dataset], **emitted}
        families.append((fusion_key, "Fusion", 2, fusion[fusion_key], fusion_oof))
        for source, family, size, records, oof in families:
            comparisons = records["comparisons"]
            adjusted = get_family(audit, comparisons, all_holm[source], size, source)
            points = {name: model_consistency(audit, name, dataset, rec, oof.get(name))
                      for name, rec in records["models"].items()}
            results = {}
            for name, rec in records["models"].items():
                if family == "Training":
                    backbone, strategy = name.split("_", 1)
                    base = backbone + "_A0_ERM"
                else:
                    backbone = name.split("+")[-1]
                    strategy = "FeatureFusion" if "+" in name else "DeepBaseline"
                    base = backbone
                row = table.loc[dataset, f"{family} (m={size})", backbone, strategy]
                values = model_cells(rec, points[name])
                values["Primary_Metric"] = "Sens" if dataset == "DDI" else "Spec"
                cmp_name = f"{name} vs {base}"
                if name != base:
                    result = comparisons[cmp_name]
                    effects = effect_points(audit, name, points[name], points[base], result)
                    decisions = ni_decisions(result)
                    audit.equal(f"{name}.JSON NI at 0.02", result["auc_non_inferior"], decisions[1] == "True")
                    results[name] = {"effects": effects, "auc_ci_low": result["d_auc"]["ci95"][0], "ni": decisions}
                else:
                    decisions = ["ref"] * 3
                for metric, column in METRICS.items():
                    values[column] = (shown(result[metric], ci=True, p=True, adjusted=adjusted[metric][cmp_name])
                                      if name != base else "ref")
                values.update(dict(zip(("NI_0.01", "NI_0.02", "NI_0.03"), decisions)))
                audit.cells(row, name, values)
            audit.evidence(source, {"holm_size_per_endpoint": size, "comparison_points": results,
                                    "OOF_rows_by_arm": {k: len(oof[k]) for k in points}})
    audit.note("Mitigation comparisons", "NI requires the exact lower AUC CI bound > −delta. DDI fusion has two newly replayed candidate arms and two paired baselines, matched to frozen OOF cohort keys, labels, groups and folds.")



def fraction(n, total):
    return f"{n}/{total} ({n/total:.1%})"


def continuous_profile(audit, key, record, row, values, is_error, names, suffix=""):
    first, second = names
    a, b = values[is_error], values[~is_error]
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    p = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    for name, v in ((first, a), (second, b)):
        median, mean = np.median(v), v.mean()
        audit.close(f"{key}.{name}_median", record[f"{name}_median"], median)
        audit.close(f"{key}.{name}_mean", record[f"{name}_mean"], mean)
    audit.close(f"{key}.p_mwu", record["p_mwu"], p)
    audit.equal(f"{key}.CSV.p", row["p_value"], ("<0.0001" if p < 0.0001 else f"{p:.4f}") + suffix)
    for col, v in ((first.upper() + "_Group", a), (second.upper() + "_Group", b)):
        audit.cells(row, key, {col: [rounded(np.median(v), 3), rounded(v.mean(), 3)]})
    return [len(a), len(b)]


def ddi_errors(audit, models, data):
    table = audit.begin(8, 28).set_index(["Section", "Model", "Metric"], verify_integrity=True)
    base = models["M1"]
    cohort = base[(base["y"] == 1) & (base["group"] == 56)]
    picks = {m: models[m].loc[cohort.index] for m in FOUR}
    fn = pd.DataFrame({m: v["prediction"].eq(0) for m, v in picks.items()})
    mf = cohort["disease"].eq("mycosis-fungoides")
    total, n_mf = len(cohort), int(mf.sum())
    for k, n in [("n_dark_mal", total), ("n_mf", n_mf), ("n_non_mf", total - n_mf)]:
        audit.equal(f"JSON.{k}", data[k], n)
    overlap = {
        "fn_all4": int(fn.all(axis=1).sum()),
        "fn_deep_both_M4a_M4b": int((fn.M4a & fn.M4b).sum()),
        "caught_by_deep_missed_by_M1_M2": int((fn.M1 & fn.M2 & ~(fn.M4a & fn.M4b)).sum()),
        "missed_by_deep_caught_by_M1_or_M2": int((~(fn.M1 & fn.M2) & fn.M4a & fn.M4b).sum()),
    }
    audit.equal("JSON FN overlap", data["overlap"], overlap)
    expected_counts = {m: int(fn[m].sum()) for m in FOUR}
    audit.equal("JSON FN by model", data["fn_counts"], expected_counts)
    for r in data["disease_breakdown"]:
        dx = r["disease"]
        index = cohort.index[cohort["disease"].eq(dx)]
        audit.equal(f"{dx}.JSON denominator", r["n_dark_mal"], len(index))
        for m in FOUR:
            audit.equal(f"{dx}.{m}.JSON FN", r[f"{m}_FN"], int(fn.loc[index, m].sum()))
    audit.equal("JSON diseases", sorted(r["disease"] for r in data["disease_breakdown"]),
                sorted(cohort["disease"].unique()))
    for m in FOUR:
        n = expected_counts[m]
        fn_mf, fn_other = int((mf & fn[m]).sum()), int((~mf & fn[m]).sum())
        p = fisher_exact([[fn_mf, n_mf - fn_mf], [fn_other, total - n_mf - fn_other]]).pvalue
        row = table.loc["Model_FN_Summary", m, f"FN_Count (n={total})"]
        audit.cells(row, m, {
            "FN_Group": f"{fraction(n, total)}; MF={fraction(fn_mf, n_mf)}, Non-MF={fraction(fn_other, total - n_mf)}",
            "TP_Group": fraction(total - n, total),
            "p_value": f"{p:.4f} (Fisher MF vs Non-MF)",
        })

    profile = read_csv(OUT / "ddi/tables/preprocess_image_profile.csv").set_index("DDI_ID", verify_integrity=True)
    labels = {
        "prob": "Predicted probability", "grey_mean": "Image brightness (grey_mean)",
        "grey_std": "Image contrast (grey_std)", "centre_contrast": "Center contrast",
        "border_contrast": "Border contrast", "centre_border_contrast_ratio": "Center/border contrast ratio",
        "lesion_area_frac": "Lesion area fraction", "dark_border_frac": "Dark border fraction",
    }
    denominators = {}
    for m, by_feature in data["feature_stats"].items():
        denominators[m] = {}
        for key, label in labels.items():
            row = table.loc["Feature_Profile_FN_vs_TP", m, label]
            source = picks[m]["prob"] if key == "prob" else profile.loc[cohort.index, key]
            denominators[m][key] = continuous_profile(
                audit, f"{m}.{key}", by_feature[key], row, source.to_numpy(float), fn[m], ("fn", "tp"))
    audit.evidence("denominators", {"FST56_malignant": total, "MF": n_mf, "non_MF": total - n_mf,
                                   "available_FN_TP_by_feature": denominators})
    audit.evidence("FN_counts_and_overlap", {**expected_counts, **overlap})
    audit.note("Superseded zero-looking p-values",
               "Tables 8 and 9 use <0.0001 for small p-values; their historical CSVs printed 0.0000.")


def older_sek(models):
    base = models["M1"]
    return base[base["in_age_analysis"] & base["group"].eq(">=65")
                & base["y"].eq(0) & base["diagnostic"].eq("SEK")]


def transitions(old, new):
    before, after = old["prediction"].eq(1), new["prediction"].eq(1)
    return {
        "fp_base": int(before.sum()), "fp_cand": int(after.sum()),
        "rescued_from_base_fp": int((before & ~after).sum()),
        "tn_flipped_to_fp": int((~before & after).sum()),
        "net_fp_change": int(after.sum() - before.sum()),
        "median_prob_shift": float((new["prob"] - old["prob"]).median()),
    }


def pad_errors(audit, models, data):
    table = audit.begin(9, 27).set_index(["Section", "Model", "Metric"], verify_integrity=True)
    cohort = older_sek(models)
    total, patients = len(cohort), cohort["patient_id"].nunique()
    audit.equal("JSON total lesions", data["n_older_sek"], total)
    audit.equal("JSON distinct patients", data["n_patients"], patients)
    dro = "M4b_A2_GroupDRO"
    arms = {m: models[m].loc[cohort.index] for m in (*FOUR, dro)}
    counts = {k: int(oof["prediction"].sum()) for k, oof in arms.items()}
    audit.equal("JSON FP counts", data["fp_counts"], counts)
    for m, n in counts.items():
        row = table.loc["Model_FP_Summary", m, f"Older_SEK_FP (n={total})"]
        audit.cells(row, m, {"FP_Group": fraction(n, total), "TN_Group": fraction(total - n, total)})
    recovered = {f"{m}_FP_caught_by_M2": transitions(arms[m], arms["M2"])["rescued_from_base_fp"]
                 for m in ("M4a", "M4b")}
    erm = models["M4b_A0_ERM"].loc[cohort.index]
    audit.equal("older SEK M4b baseline and M4b_A0_ERM calls agree",
                int(arms["M4b"]["prediction"].ne(erm["prediction"]).sum()), 0)
    audit.close("older SEK M4b baseline and ERM probabilities agree",
                (arms["M4b"]["prob"] - erm["prob"]).abs().max(), 0)
    trans = transitions(arms["M4b"], arms[dro])
    recovered.update({"M4b_FP_rescued_by_GroupDRO": trans["rescued_from_base_fp"],
                      "M4b_TN_flipped_FP_by_GroupDRO": trans["tn_flipped_to_fp"]})
    for k, n in recovered.items():
        audit.equal(f"JSON.{k}", data["rescues"][k], n)
    audit.close("JSON GroupDRO shift", data["rescues"]["median_prob_shift_GroupDRO_minus_ERM"],
                trans["median_prob_shift"])
    audit.evidence("older_SEK", {"lesions": total, "patients": patients, "FP_counts": counts,
                                 "transitions": recovered, "dro_vs_m4b": trans})

    raw = read_csv(ROOT / "cache/padufes/final_locked_analysis.csv")
    idx = read_csv(ROOT / "cache/padufes/features/feature_index.csv")
    audit.equal("metadata aligns to feature-array image order", bool(raw["img_id"].equals(idx["img_id"])), True)
    features = np.load(ROOT / "cache/padufes/features/m2_features.npy", mmap_mode="r")
    image_columns = {"V_mean": 20, "V_sd": 21, "V_center_outer_diff": 29,
                     "V_rel_contrast": 35, "R_rel_contrast": 30}
    for key, col in image_columns.items():
        raw[key] = features[:, col]
    raw = raw[raw["lesion_key"].isin(cohort.index)].copy()
    raw["is_biopsed"] = raw["biopsed"].astype(str).str.upper().eq("TRUE").astype(int)
    raw["is_head_neck"] = raw["region"].isin({"FACE", "NECK", "EAR", "NOSE", "LIP", "SCALP"}).astype(int)
    for flag in ("grew", "bleed"):
        raw[f"flag_{flag}"] = raw[flag].astype(str).str.upper().map({"TRUE": 1.0, "FALSE": 0.0})
    bin_labels = {"is_biopsed": "Biopsed lesion (%)", "is_head_neck": "Head/neck anatomical site (%)",
                  "flag_bleed": "Reported bleeding (%)", "flag_grew": "Reported growth (%)"}
    cn_labels = {"prob": "Predicted probability", "patient_age": "Patient age (years)",
                 "V_mean": "Brightness (V_mean)", "V_sd": "Brightness std (V_sd)",
                 "V_center_outer_diff": "Center-outer V diff", "V_rel_contrast": "Center-outer V rel contrast",
                 "R_rel_contrast": "Center-outer R rel contrast"}
    grouped = raw.groupby("lesion_key", sort=False)
    summary = grouped.agg({**dict.fromkeys(image_columns, "mean"), **dict.fromkeys(bin_labels, "max"),
                           "patient_age": "first", "region": "first"}).loc[cohort.index]
    # Counts can tie at the fifth rank; validate the frozen selection against
    # its count and cutoff without imposing a tie order.
    by_region = summary["region"].value_counts()
    audit.equal("JSON top region counts", sorted(data["region_top5_all_older_sek"].values(), reverse=True),
                sorted(by_region.tolist(), reverse=True)[:5])
    for region, n in data["region_top5_all_older_sek"].items():
        audit.equal(f"JSON region count {region}", n, int(by_region.loc[region]))
    denominators = {}
    for m, by_feature in data["comp_stats"].items():
        fp = arms[m]["prediction"].eq(1)
        denominators[m] = {}
        for key, label in cn_labels.items():
            row = table.loc["Metadata_Feature_FP_vs_TN", m, label]
            feat = arms[m]["prob"] if key == "prob" else summary[key]
            denominators[m][key] = continuous_profile(
                audit, f"{m}.{key}", by_feature[key], row, feat.to_numpy(float), fp,
                ("fp", "tn"), suffix=" (MWU)")
        for key, label in bin_labels.items():
            row = table.loc["Metadata_Feature_FP_vs_TN", m, label]
            a, b = summary.loc[fp, key].dropna(), summary.loc[~fp, key].dropna()
            na, nb, sa, sb = len(a), len(b), int(a.sum()), int(b.sum())
            p = fisher_exact([[sa, na - sa], [sb, nb - sb]]).pvalue
            rec = by_feature[key]
            denominators[m][key] = [na, nb]
            for suffix, n, rate in [("fp", na, sa / na), ("tn", nb, sb / nb)]:
                audit.equal(f"{m}.{key}.{suffix}.denominator", rec[f"n_{suffix}_observed"], n)
                audit.close(f"{m}.{key}.{suffix}.rate", rec[f"{suffix}_rate"], rate)
            audit.close(f"{m}.{key}.JSON.p", rec["p_fisher"], p)
            audit.cells(row, f"{m}.{key}", {"FP_Group": fraction(sa, na), "TN_Group": fraction(sb, nb),
                                           "p_value": f"{p:.4f} (Fisher)"})
    audit.evidence("available_FP_TN_by_feature", denominators)
    historical, = TABLES.glob("Ext_Table9_*.csv")
    old = read_csv(historical).set_index(["Section", "Model", "Metric"])
    corrected = {}
    for name in ("M4a", "M4b"):
        loc = ("Metadata_Feature_FP_vs_TN", name, "Reported growth (%)")
        corrected[name] = {"frozen": old.loc[loc].to_dict(), "reviewed": table.loc[loc].to_dict()}
    audit.note("Superseded PAD growth denominators", corrected)
    audit.note("Exploratory error profiles", "Tests are lesion-level and unadjusted. TAB9/12 count lesions; a patient may contribute repeated lesions. Missing symptom values are excluded at lesion level.")


def power_check(audit, models, records):
    table = audit.begin(10, 5).set_index("Scenario", verify_integrity=True)

    def approximate_power(p0, d, n0, n1, alpha):
        p1 = np.clip(p0 - d, 1e-6, 1 - 1e-6)
        sample_rate = (n0 * p0 + n1 * p1) / (n0 + n1)
        rejection = norm.isf(alpha / 2) * np.sqrt(sample_rate * (1 - sample_rate) * (1 / n0 + 1 / n1))
        sd = np.sqrt(p0 * (1 - p0) / n0 + p1 * (1 - p1) / n1)
        return norm.cdf((-rejection + p0 - p1) / sd) + norm.sf((rejection + p0 - p1) / sd)

    for key, rec in records.items():
        p0, n0, n1 = (rec[k] for k in ("p0", "n0", "n1"))
        dataset = "DDI" if key.startswith("DDI") else "PAD"
        model = "M4b" if "M4b" in key else "M4a"
        oof = models[dataset][model]
        if dataset == "DDI":
            x = oof[oof["y"].eq(1)]
            reference = x.loc[x["group"].eq(12), "prediction"].mean()
            totals = [int(x["group"].eq(g).sum()) for g in (12, 56)]
            comparator = x.loc[x["group"].eq(56), "prediction"].mean()
        else:
            x = oof[oof["y"].eq(0) & oof["in_age_analysis"]]
            reference = 1 - x.loc[x["group"].eq("<50"), "prediction"].mean()
            comparator = 1 - x.loc[x["group"].eq(">=65"), "prediction"].mean()
            subset = [x.loc[x["group"].eq(g)] for g in ("<50", ">=65")]
            totals = [g["patient_id"].nunique() if "Patients" in key else len(g) for g in subset]
        audit.equal(f"{key}.exact denominators", [n0, n1], totals)
        audit.close(f"{key}.reference rounded from OOF", p0, rounded(reference, 3))
        a = lambda d: approximate_power(p0, d, n0, n1, 0.05)
        b = lambda d: approximate_power(p0, d, n0, n1, 0.05 / 6)
        mde = [brentq(lambda d: f(d) - 0.8, 0.001, min(p0 - 0.005, 0.85)) for f in (a, b)]
        for field, expected in zip(("mde_80pct_alpha05", "mde_80pct_holm6"), mde):
            audit.close(f"{key}.JSON.{field}", rec[field], expected)
        for field, f in [("power_alpha05", a), ("power_holm6", b)]:
            for pp, value in rec[field].items():
                audit.close(f"{key}.JSON.{field}.{pp}", value, f(int(pp[:-2]) / 100))
        audit.cells(table.loc[rec["description"]], key, {
            "n_ref_vs_comp": f"{n0} vs {n1}", "Ref_Rate_p0": p0,
            "MDE_80pct_alpha05": rounded(mde[0] * 100, 1), "MDE_80pct_Holm6": rounded(mde[1] * 100, 1),
            "Power_at_15pp_alpha05": rounded(a(0.15) * 100, 1),
            "Power_at_15pp_Holm6": rounded(b(0.15) * 100, 1),
            "Power_at_20pp_alpha05": rounded(a(0.20) * 100, 1),
            "Power_at_25pp_alpha05": rounded(a(0.25) * 100, 1),
        })
        audit.evidence(key, {"p0_OOF": reference, "p1_OOF": comparator, "denominators_ref_comp": totals, "mde": mde})
    audit.note("Power assumptions", "Two independent proportions, normal approximation, decreasing alternative. Holm-6 column uses 0.05/6 (most stringent cutoff). PAD patient-count scenario substitutes unique patient counts while retaining the lesion-level p0; it is neither patient-cluster power nor patient-level specificity.")



def calibration_values(oof):
    if oof.empty or not oof["prob"].between(0, 1).all():
        raise ValueError("ECE requires nonempty OOF and probabilities in [0,1]")
    residual = oof["prob"].to_numpy() - oof["y"].to_numpy()
    bin_index = np.searchsorted(np.linspace(0, 1, 11)[1:-1], oof["prob"], side="right")
    return float(np.abs(np.bincount(bin_index, weights=residual)).sum() / len(residual)), float(residual.mean())


def calibration(audit, models, records):
    table = audit.begin(11, 16).set_index(["Dataset", "Model"], verify_integrity=True)
    for dataset, by_name in records.items():
        ds = dataset.upper()
        subgroup_labels = ("FST I-II", "FST III-IV", "FST V-VI") if ds == "DDI" else GROUPS[ds]
        source = models[ds]
        estimates = {}
        for name, rec in by_name.items():
            oof = source[name]
            eligible = oof if ds == "DDI" else oof[oof["in_age_analysis"]]
            subsets = {"Overall": oof, **{lbl: eligible[eligible["group"].eq(g)]
                                         for g, lbl in zip(GROUPS[ds], subgroup_labels)}}
            ece_values, bias_values, denominators = [], [], {}
            for label, subset in subsets.items():
                ece, bias = calibration_values(subset)
                audit.close(f"{ds}.{name}.{label}.json_ece", rec[label]["ece"], ece)
                audit.close(f"{ds}.{name}.{label}.json_bias", rec[label]["bias"], bias)
                ece_values.append(rounded(ece, 4))
                bias_values.append(rounded(bias, 4))
                denominators[label] = len(subset)
            if ds == "PAD":
                sek = source[name].loc[older_sek(source).index]
                audit.close(f"{ds}.{name}.json_mean_sek_p", rec["sek_ge65_mean_p"], sek["prob"].mean())
                denominators["older_SEK"] = len(sek)
            cells = dict(zip(("ECE_Overall", "ECE_Grp1(I-II / <50)", "ECE_Grp2(III-IV / 50-64)",
                              "ECE_Grp3(V-VI / >=65)"), ece_values))
            cells.update(dict(zip(("Bias_Overall", "Bias_Grp1", "Bias_Grp2", "Bias_Grp3"), bias_values)))
            audit.cells(table.loc[ds, name], f"{ds}.{name}", cells)
            estimates[name] = {"n": denominators, "ece": dict(zip(subsets, ece_values)),
                               "bias": dict(zip(subsets, bias_values))}
        audit.evidence(ds, estimates)
    audit.note("Calibration resolution", "10 equal-width probability bins, left-inclusive; p=1 goes in the last bin. Bias is mean probability minus event rate. PAD subgroup ECE uses age-eligible lesions, and overall ECE uses all lesions.")


def rescue(audit, models, record, fusion):
    table = audit.begin(12, 2).set_index("Comparison", verify_integrity=True)
    sample = older_sek(models)
    n = len(sample)
    audit.equal("JSON older benign SEK denominator", record["n_older_sek"], n)
    evidence = {}
    for arm, comparison in record["models"].items():
        base = comparison["baseline"]
        audit.equal(f"{arm}.base name", base, arm.split("+")[-1])
        frozen_point = fusion["models"][arm]
        actual = model_consistency(audit, arm, "PAD", frozen_point, models[arm])
        old, new = (models[key].loc[sample.index] for key in (base, arm))
        stats = transitions(old, new)
        stats.update(fp_rate_base=stats["fp_base"] / n, fp_rate_cand=stats["fp_cand"] / n)
        for key, value in stats.items():
            audit.close(f"{arm}.JSON.{key}", comparison[key], value)
        audit.equal(f"{arm}.net count invariant",
                    stats["net_fp_change"], stats["tn_flipped_to_fp"] - stats["rescued_from_base_fp"])
        audit.cells(table.loc[f"{arm} vs {base}"], arm, {
            "Base_SEK_FP": fraction(stats["fp_base"], n), "Cand_SEK_FP": fraction(stats["fp_cand"], n),
            "Rescued_FPs": stats["rescued_from_base_fp"], "TN_Flipped_to_FP": stats["tn_flipped_to_fp"],
            "Net_FP_Reduction": -stats["net_fp_change"], "Median_Prob_Shift": rounded(stats["median_prob_shift"], 4),
        })
        evidence[arm] = {"all_lesions_auc": actual["auc"], **stats}
    audit.evidence("older_benign_SEK", {"n_lesions": n, "n_patients": sample["patient_id"].nunique(),
                                       "transitions": evidence})


def temperature(audit, models, originals, records, replay):
    table = audit.begin(13, 4).set_index(["Dataset", "Method"], verify_integrity=True)
    score_tolerance = 1e-7
    for ds, backbone in [("DDI", "M4a"), ("PAD", "M4b")]:
        key = f"{ds.lower()}_{backbone.lower()}_groupdro"
        rec = records[key]
        oof = models[ds][f"{backbone}_A2_GroupDRO"]
        if ds == "DDI":
            fold = originals[ds]["M1"].loc[oof.index, "outer_fold"].to_numpy(int) - 1
        else:
            fold = oof["outer_fold"].str.removeprefix("fold").to_numpy(int)
        temps = np.array(rec["fold_T"])
        audit.equal(f"{ds}.temperature_folds", len(temps), len(np.unique(fold)))
        audit.close(f"{ds}.JSON.mean_temperature", rec["mean_T"], temps.mean())
        transformed = oof.copy()
        transformed["prob"] = expit(logit(oof["prob"].clip(1e-6, 1 - 1e-6)) / temps[fold])
        tests = replay["temperature_decisions"][key]
        for name, target in [("n", len(oof)), ("raw_vs_frozen", 0), ("calibrated_vs_raw", 0)]:
            audit.equal(f"{ds}.decision_check.{name}", tests[name], target)
        cuts = np.asarray(tests["inner_cuts"])
        raw_calls = (oof["prob"].to_numpy() >= cuts[fold, 0]).astype(int)
        transformed["prediction"] = (transformed["prob"].to_numpy() >= cuts[fold, 1]).astype(int)
        audit.equal(f"{ds}.raw_threshold_flips", int(oof["prediction"].ne(raw_calls).sum()), 0)
        audit.equal(f"{ds}.calibrated_threshold_flips", int(transformed["prediction"].ne(raw_calls).sum()), 0)
        evaluate = rec["eval"]
        points = {}
        drift = {}
        for label, data, source, suffix, mean_t in [
            ("Raw GroupDRO", oof, "GroupDRO_Raw", "raw", 1.0),
            ("+ 1D TempScale", transformed, "GroupDRO_TempScale", "cal", temps.mean()),
        ]:
            m = evaluate["models"][source]
            point = model_consistency(audit, source, ds, m, data, brier_tolerance=score_tolerance)
            ece, bias = calibration_values(data)
            audit.close(f"{ds}.{source}.JSON.ECE", rec[f"ece_{suffix}"], ece, atol=score_tolerance)
            audit.close(f"{ds}.{source}.JSON.bias", rec[f"bias_{suffix}"], bias, atol=score_tolerance)
            drift[suffix] = {"ece": ece - rec[f"ece_{suffix}"], "bias": bias - rec[f"bias_{suffix}"],
                             "brier": model_points(ds, data)["brier"] - point["brier"]}
            compare = evaluate["comparisons"]["TempScale vs Raw"]["d_brier"]
            if suffix == "cal":
                audit.close(f"{ds}.JSON.brier_delta", compare["point"], point["brier"] - points["raw"]["brier"])
            audit.cells(table.loc[f"{ds} ({backbone} GroupDRO)", label], f"{ds}.{source}", {
                "Mean_T": rounded(mean_t, 3), "AUC": shown(m["overall"]["auc"], ci=True),
                "Brier": rounded(point["brier"], 4), "ECE_10bin": rounded(ece, 4), "Cal_Bias": rounded(bias, 4),
                "Worst_Group": rounded(point["worst"], 3), "ExtGap": shown(m["ext_gap"], ci=True),
                "Delta_Brier_vs_Raw": shown(compare, places=4) + [rounded(compare["p_raw"], 3)]
                if suffix == "cal" else "ref",
            })
            points[suffix] = {**point, "ece": ece, "bias": bias}
        for metric in ("sens", "spec", "worst", "max_abs_gap", "ext_gap"):
            audit.close(f"{ds}.temperature_invariant.{metric}", points["raw"][metric], points["cal"][metric])
        audit.evidence(ds, {"n": len(oof), "fold_temperatures": temps.tolist(),
                            "points": points, "independent_minus_frozen": drift})
    audit.equal("replay reports zero decision changes", replay["temperature_prediction_flips"], 0)
    audit.note("Temperature numeric precision", {
        "absolute_tolerance_for_Brier_ECE_and_bias": score_tolerance,
        "reason": "Reconstruction from saved OOF uses float64 arithmetic; probability transformations "
                  "and aggregate statistics may carry float32 rounding from the fit/aggregation path. "
                  "All CSV display cells are additionally matched at their stated precision.",
    })
    audit.note("Temperature classification", "We applied the recorded raw and scaled thresholds to the stored "
               "OOF probabilities and their fold-specific temperature transforms. The separate fitting replay "
               "also compares raw, scaled and historical decisions by image or lesion key.")


def faircal(audit, models, records, replay):
    table = audit.begin(14, 8).set_index(["Dataset", "Backbone", "Strategy"], verify_integrity=True)
    for dataset in GROUPS:
        sec = records[dataset.lower()]
        auto = "auto_fst" if dataset == "DDI" else "auto_age"
        estimated_col = "estimated_skin_tone" if dataset == "DDI" else "estimated_age_group"
        emitted = fairness_oof(dataset, "faircal", "model", reviewed=True)
        audit.equal(f"{dataset}.FairCal replay model coverage", sorted(emitted),
                    ["M4a", "M4a_FairCal", "M4b", "M4b_FairCal"])
        audit_oof_alignment(audit, dataset, models[dataset]["M4a"], emitted)
        eligible = emitted["M4a"]
        if dataset == "PAD":
            eligible = eligible[eligible["in_age_analysis"]]
        y_true, y_est = eligible["group"], eligible[estimated_col]
        accuracy = (y_true == y_est).mean()
        f1 = np.mean([2 * ((y_true == g) & (y_est == g)).sum() / ((y_true == g).sum() + (y_est == g).sum())
                      for g in GROUPS[dataset]])
        for metric, value in (("accuracy", accuracy), ("macro_f1", f1)):
            audit.close(f"{dataset}.{auto}.{metric}.OOF", value, sec[auto][metric])
            audit.close(f"{dataset}.{auto}.{metric}.prior replay", replay[auto][metric], value)
        proxy_group = emitted["M4a"][estimated_col]
        for name, oof in emitted.items():
            strategy = "FairCal" if name.endswith("_FairCal") else "Baseline"
            audit.equal(f"{dataset}.{name}.strategy label", int(oof["strategy"].ne(strategy).sum()), 0)
            audit.equal(f"{dataset}.{name}.consistent proxy group",
                        int(oof[estimated_col].ne(proxy_group.loc[oof.index]).sum()), 0)
        model_data = sec["eval"]["models"]
        comparisons = sec["eval"]["comparisons"]
        adjusted = get_family(audit, comparisons, sec["holm"], 2, f"{dataset}.FairCal")
        results = {}
        for backbone in ("M4a", "M4b"):
            base = None
            for name, tag in [(backbone, "Baseline"), (f"{backbone}_FairCal", "FairCal")]:
                rec = model_data[name]
                oof = emitted[name]
                pt = model_consistency(audit, name, dataset, rec, oof)
                ece = sec["ece"][name]
                audit.close(f"{dataset}.{name}.OOF.ECE", ece, calibration_values(oof)[0])
                if tag == "Baseline":
                    baseline_drift(audit, f"{dataset}.{name}", models[dataset][name], oof)
                cells = model_cells(rec, pt, include_range=False, include_acc=False, worst_ci=False)
                cells["ECE"] = rounded(ece, 4)
                if tag == "Baseline":
                    base = pt
                    cells.update(dict.fromkeys([*METRICS.values(), "NI_01_02_03"], "ref"))
                else:
                    label = f"{name} vs {backbone}"
                    result = comparisons[label]
                    effects = effect_points(audit, label, pt, base, result)
                    ni = ni_decisions(result)
                    results[backbone] = {"effects": effects, "auc_ci_low": result["d_auc"]["ci95"][0],
                                         "ni": ni, "baseline_auc": base["auc"], "adjusted_auc": pt["auc"]}
                    cells["NI_01_02_03"] = " / ".join(ni)
                    for metric, col in METRICS.items():
                        cells[col] = shown(result[metric], ci=metric == "d_auc",
                                           p=metric != "d_auc", adjusted=adjusted[metric][label])
                audit.cells(table.loc[dataset, backbone, tag], f"{dataset}.{backbone}.{tag}", cells)
        audit.evidence(dataset, {"holm_size_per_endpoint": 2, "auto_group_OOF": {**sec[auto], "eligible_n": len(eligible)},
                                 "OOF_rows_by_arm": {k: len(v) for k, v in emitted.items()}, "comparisons": results})
    audit.equal("reviewed table replay includes 13 and 14", replay["tables_equal_at_reported_precision"], [13, 14])
    audit.note("FairCal inference coverage", "Fold-held-out baseline and calibrated probabilities and hard decisions validate point estimates and ECE directly. Actual and estimated group fields validate proxy-group accuracy and macro F1. Paired inferential quantities are checked using frozen bootstrap results and the separately recorded table replay.")


def main():
    audit = Audit()
    base = {ds: models_by_key(data, ds) for ds, data in get_oof().items()}
    inference = read_json(TABLES / "ext_spectrum_ni_holm_results.json")
    error = read_json(REVIEWED / "ext_error_analysis.json")
    addons = read_json(TABLES / "ext_lightweight_addons.json")
    posthoc = read_json(TABLES / "ext_posthoc_calibration.json")
    replay = read_json(REVIEWED / "posthoc_replay.json")
    fusion = read_json(TABLES / "fair_fusion_results.json")["pad_fusion"]
    combined = {ds: {**models, **fairness_oof(ds, "fair_training", "key")} for ds, models in base.items()}
    combined["PAD"].update(fairness_oof("PAD", "fusion", "model"))
    tasks = [
        (3, spectrum_ddi, (base["DDI"], inference["ddi_spectrum"])),
        (4, spectrum_pad, (base["PAD"], inference["pad_spectrum"])),
        (5, demographics, (inference["demo_fusion_holm"],)),
        (6, preprocess, (inference["preprocess_check"],)),
        (7, mitigation, (inference["mitigation_holm"], base)),
        (8, ddi_errors, (base["DDI"], error["ddi_dark_fn"])),
        (9, pad_errors, (combined["PAD"], error["pad_older_sek_fp"])),
        (10, power_check, (base, addons["power_mde"])),
        (11, calibration, (combined, addons["calibration"])),
        (12, rescue, (combined["PAD"], addons["pad_fusion_sek"], fusion)),
        (13, temperature, (combined, base, posthoc["temp_scaling"], replay)),
        (14, faircal, (base, posthoc["faircal"], replay)),
    ]
    for number, run, args in tasks:
        try:
            run(audit, *args)
        except (IndexError, KeyError, OSError, ValueError, TypeError) as exc:
            audit.report["issues"].append({"table": audit.table, "check": f"table {number} execution",
                                           "error": f"{type(exc).__name__}: {exc}"})
    issue_counts = Counter(i["table"] for i in audit.report["issues"])
    for label, result in audit.report["checks"].items():
        result["status"] = "FAIL" if issue_counts[label] else "PASS"
    target = OUT / "audit" / "extended_checks.json"
    target.write_text(
        json.dumps(audit.report, indent=2, ensure_ascii=False, allow_nan=False,
                   default=lambda x: x.item() if isinstance(x, np.generic) else str(x)) + "\n",
        encoding="utf-8",
    )
    total = sum(x["comparisons_verified"] for x in audit.report["checks"].values())
    print(f"{len(audit.report['checks'])} tables, {total} verified comparisons, {sum(issue_counts.values())} issues")
    for table, count in issue_counts.items():
        print(f"  Table {table}: {count} issues")
    return int(bool(issue_counts))


if __name__ == "__main__":
    sys.exit(main())

