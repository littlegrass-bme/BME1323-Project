"""Export tidy, identifier-free tables from the public result object (standard library)."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def interval(value, prefix=""):
    kind = "projected95" if "projected95" in value else "ci95"
    lo, hi = value[kind]
    return {prefix + k: v for k, v in (("estimate", value["point"]), ("lo95", lo), ("hi95", hi))}


def testing(value):
    return {k: value.get(k) for k in ("valid", "family", "m", "tail", "p_raw", "mcse_raw", "p_holm")}


def export(results, out):
    data = json.loads(results.read_bytes())
    output = {k: [] for k in ("models", "endpoint_counts", "thresholds", "paired", "refits",
                              "calibration", "empirical_check", "planning",
                              "threshold_secondary", "group_calibration", "preprocessing")}
    for ds, measure in (("ddi", "sensitivity"), ("pad", "specificity")):
        o = data[ds]
        tag = dict(dataset=ds, endpoint=measure)
        for model, estimates in o["models"].items():
            record = {**tag, "model": model, "n_overall": o["n"]}
            for k in ("sensitivity", "specificity", "brier"):
                record[k] = estimates[k]
            for k in ("auc", "within_fold_auc", "gap", "minimum", "range"):
                record.update(interval(estimates[k], k + "_"))
            output["models"].append(record)
            for group, g in estimates["groups"].items():
                counts = o["counts"][group]["models"].get(model, {})
                output["endpoint_counts"].append({
                    **tag, "model": model, "group": group, "denominator": g["n"], "correct": g["correct"],
                    "errors": g["n"] - g["correct"], **interval(g),
                    **{k: counts.get(k) for k in ("correct_both", "wrong_both", "gained_vs_M1", "lost_vs_M1")}})
        for rule, models in o["policies"].items():
            for model, gap in models.items():
                a = o["rules"][rule][model]
                n = o["eligible"]
                ok = a["group_tp" if ds == "ddi" else "group_tn"]
                if abs(ok[2]/n[2] - ok[0]/n[0] - gap["point"]) > 1e-12:
                    raise ValueError(f"Inconsistent results for {ds} {model} {rule}")
                by_group = {}
                values = []
                for j, group in enumerate(o["groups"]):
                    counts = o["counts"][group]
                    pos, neg = counts["malignant"], counts["units"] - counts["malignant"]
                    tp, tn = a["group_tp"][j], a["group_tn"][j]
                    se, sp = tp / pos, tn / neg
                    values.append(dict(sens=se, spec=sp, acc=(tp+tn)/(pos+neg), bacc=(se+sp)/2))
                    group_stats = dict(group=group, positive=pos, negative=neg, tp=tp, tn=tn)
                    by_group.update({f"{k}_{j+1}": v for k, v in group_stats.items()})
                output["thresholds"].append({
                    **tag, "rule": rule, "model": model,
                    **{k: a[k] for k in ("sens", "spec", "acc", "bacc", "youden")},
                    **{f"correct_{j}": c for j, c in enumerate(ok, 1)},
                    **by_group, **interval(gap, "gap_"), **testing(gap)})
                for metric, block in o["secondary"][rule].items():
                    z = block[model]
                    if abs(values[2][metric] - values[0][metric] - z["point"]) > 1e-12:
                        raise ValueError(f"Inconsistent {metric} for {ds}, {rule}, {model}")
                    output["threshold_secondary"].append({
                        "dataset": ds, "rule": rule, "metric": metric, "model": model,
                        **interval(z, "gap_"), **testing(z)})
        for m, groups in o["group_calibration"].items():
            for g, row in groups.items():
                output["group_calibration"].append({"dataset": ds, "model": m, "group": g, **row})
        for family, models in o["comparisons"].items():
            for candidate, comparison in models.items():
                for metric, z in comparison.items():
                    if metric in ("reference", "changes"):
                        continue
                    output["paired"].append({
                        **tag, "contrast": family, "candidate": candidate, "reference": comparison["reference"],
                        "metric": metric, **interval(z),
                        "interval": "projected" if "projected95" in z else "percentile",
                        **testing(z), **{"ni_" + k: z.get("ni", {}).get(k) for k in ("0.01", "0.02", "0.03")}})
        for row in o["allocations"]:
            output["refits"].append({**tag, **row})
        for name in ("M1", "M4a", "M4b", "raw", "temperature"):
            z = o["calibration"][name]
            key = o["comparisons"]["temperature"]["Temperature"]["reference"] if name == "raw" else name
            output["calibration"].append({"dataset": ds, "method": key,
                                          **{k: z[k] for k in ("n", "brier", "mean_bias", "ece5", "ece10", "ece15")}})
        for metric, models in o["discrete_check"].items():
            for model, z in models.items():
                output["empirical_check"].append({
                    **tag, "metric": metric, "model": model, **interval(z),
                    **{k: z[k] for k in ("center", "sample_center", "p_raw", "p_holm",
                                         "strict_raw", "strict_holm", "boundary_mass")}})
    for z in data["ddi"]["preprocessing"]["contrasts"]:
        output["preprocessing"].append({
            "dataset": "ddi", **{k: z[k] for k in ("model", "candidate", "reference", "metric")},
            **interval(z), **testing(z)})
    output["planning"].extend(data["planning"].values())
    checks = output["thresholds"] + output["threshold_secondary"]
    if len(checks) != 288 or len({row["family"] for row in checks}) != 48:
        raise ValueError("Incomplete set of cohort, rule and metric families")
    out.mkdir(exist_ok=True, parents=True)
    for key, rows in output.items():
        with (out / (key + ".csv")).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(key, len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.results, args.out)
