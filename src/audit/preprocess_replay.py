"""Replay DDI preprocessing from original images in an isolated cache."""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache"
PRED = ROOT / "outputs" / "ddi" / "predictions"
AUDIT = ROOT / "outputs" / "audit" / "preprocess_replay.json"
TABLE = ROOT / "outputs" / "ddi" / "tables" / "preprocess_operating_points.csv"
SEED = 42

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from thresholds import policy_cuts, dual_metrics

GROUPS = {12: "fst12", 34: "fst34", 56: "fst56"}
OUTCOMES = ["sens", "spec", "bacc"]
POINTS = ["spec80_floor", "accuracy70_nearest", "youden_max", "youden12_spec50_floor"]


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def aligned_cases(rows, ids):
    rows = rows.set_index("DDI_ID", verify_integrity=True)
    assert len(rows) == len(ids) and set(rows.index) == set(ids)
    return rows.loc[ids]


def select_cuts(inner):
    all_cuts = policy_cuts(inner.prob, inner.malignant, "ddi")
    keys = ("spec=0.80", "acc=0.70", "youden_max", "youden_aligned_J0.12")
    return {name: all_cuts[key] for name, key in zip(POINTS, keys)}


def summarize_arm(replay, training_oof, ref, ref_inner):
    rows, per_fold = [], {}
    predictions = {name: np.full(len(replay), -1, dtype=int) for name in POINTS}
    y = replay["malignant"].to_numpy()
    p = replay["prob"].to_numpy()
    tone = replay["skin_tone"].to_numpy()
    assert set(training_oof["held_out_fold"]) == set(ref["outer_fold"])
    for fold_no in sorted(ref["outer_fold"].unique()):
        test = ref["outer_fold"].eq(fold_no)
        training = aligned_cases(training_oof.loc[training_oof["held_out_fold"].eq(fold_no)], ref.index[~test])
        frozen_inner = aligned_cases(ref_inner.loc[ref_inner["outer_fold"].eq(fold_no)], training.index)
        for col in ("inner_fold", "malignant"):
            pd.testing.assert_series_equal(training[col], frozen_inner[col])
        pd.testing.assert_series_equal(training["malignant"], replay.loc[training.index, "malignant"])
        assert training["best_C"].nunique() == training["inner_log_loss"].nunique() == 1

        cuts = select_cuts(training)
        assert (replay.loc[test, "cut"] == cuts["spec80_floor"]).all()
        fold_y, fold_p = training["malignant"].to_numpy(), training["prob"].to_numpy()
        per_fold[int(fold_no)] = {
            "selected_C": float(training["best_C"].iloc[0]),
            "inner_mean_log_loss": float(training["inner_log_loss"].iloc[0]),
            "inner_rows": len(training),
            "outer_test_rows": int(test.sum()),
            "cuts_and_inner_metrics": {},
        }
        for name, cut in cuts.items():
            predictions[name][test] = p[test] >= cut
            per_fold[int(fold_no)]["cuts_and_inner_metrics"][name] = {
                "cut": cut, **dual_metrics(fold_y, fold_p >= cut),
            }

    np.testing.assert_array_equal(predictions["spec80_floor"], replay["pred"])
    for name, pred in predictions.items():
        assert np.isin(pred, [0, 1]).all()
        overall = dual_metrics(y, pred)
        by_tone = {}
        for code, group in GROUPS.items():
            group_mask = tone == code
            by_tone[group] = dual_metrics(y[group_mask], pred[group_mask])
        row = {"operating_point": name, "n_images": len(replay), "n_malignant": int(y.sum())}
        row.update({f"overall_{metric}": val for metric, val in overall.items()})
        for group, group_metrics in by_tone.items():
            row.update({f"{group}_{metric}": group_metrics[metric] for metric in OUTCOMES})
        for metric in OUTCOMES:
            group_vals = [m[metric] for m in by_tone.values()]
            row[f"delta_{metric}_fst56_minus_fst12"] = by_tone["fst56"][metric] - by_tone["fst12"][metric]
            row[f"range_{metric}_across_three_groups"] = max(group_vals) - min(group_vals)
        row["worst_group_sens"] = min(m["sens"] for m in by_tone.values())
        rows.append(row)
    return rows, per_fold


def main():
    """Verify nested matches and summarize all four rules for each model and arm."""
    experiment = importlib.import_module("42_preprocess_experiment")
    oof_path = PRED / "oof_probabilities.csv"
    inner_path = PRED / "inner_oof_probs.csv"
    frozen_oof, frozen_inner = read(oof_path), read(inner_path)
    reference = frozen_oof.loc[frozen_oof["model"].eq("M2")].sort_values("row_index").set_index("DDI_ID")
    assert len(reference) == 651 and reference.index.is_unique
    label_columns = ["skin_tone", "malignant"]
    rows, comparisons = [], {}
    for model in experiment.MODELS:
        main_oof = aligned_cases(frozen_oof.loc[frozen_oof["model"].eq(model)], reference.index)
        main_inner = frozen_inner.loc[frozen_inner["model"].eq(model)]
        pd.testing.assert_frame_equal(reference[label_columns + ["outer_fold"]], main_oof[label_columns + ["outer_fold"]])
        comparisons[model] = {}
        for arm in experiment.ARMS:
            file = f"_prep_probs_{model}_{arm}.csv"
            replay_path = CACHE / file
            after = aligned_cases(read(replay_path), reference.index)
            pd.testing.assert_frame_equal(after[label_columns], reference[label_columns])
            assert np.isfinite(after["prob"]).all() and after["prob"].between(0, 1).all()
            np.testing.assert_array_equal(after["pred"], after["prob"] >= after["cut"])
            arm_rows, fold_details = summarize_arm(
                after, read(CACHE / f"_prep_inner_oof_{model}_{arm}.csv"), reference, main_inner
            )
            rows.extend({"model": model, "arm": arm, **row} for row in arm_rows)
            comparisons[model][arm] = fold_details

    out = pd.DataFrame(rows)
    assert len(out) == 32 and not out.isna().any().any()
    out.to_csv(TABLE, index=False, encoding="utf-8")
    AUDIT.write_text(json.dumps({"seed": SEED, "arms": comparisons}, indent=2, allow_nan=False)
                     + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
