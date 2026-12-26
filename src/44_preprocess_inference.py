"""Paired comparisons of DDI preprocessing arms at the primary operating rule.

Each family contains the six arm pairs for one model and metric. Draw images
within FST and outcome strata, preserving paired predictions across all arms.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from inference import compute_metrics, family, make_ddi_boot_indices

ROOT = Path(__file__).resolve().parents[1]
DDI = ROOT / "outputs" / "ddi"
SEED, NB = 42, 2000
CONTRASTS = (("P1", "P0"), ("P2", "P0"), ("P3", "P0"), ("P2", "P1"), ("P3", "P1"), ("P2", "P3"))
METRICS = ("auc", "sens", "spec", "brier", "gap")


def estimates(y, tone, score, decision, indices):
    """Row zero holds the observation, followed by the same image draws for every arm."""
    rows = np.empty((len(indices), len(METRICS)))
    for i, ix in enumerate(indices):
        values = compute_metrics(y[ix], score[ix], decision[ix])
        positive = ix[y[ix] == 1]
        high = decision[positive[tone[positive] == 56]]
        low = decision[positive[tone[positive] == 12]]
        values["gap"] = high.mean() - low.mean()
        rows[i] = [values[k] for k in METRICS]
    return dict(zip(METRICS, rows.T))


def main():
    ref = pd.read_csv(DDI / "predictions/oof_probabilities.csv").query("model == 'M2'").sort_values("row_index")
    y = ref.malignant.to_numpy(int)
    tone = ref.skin_tone.to_numpy(int)
    strata = np.array([f"{t}_{label}" for t, label in zip(tone, y)])
    indices = [np.arange(len(ref)), *make_ddi_boot_indices(strata, NB, SEED)]
    rows = []
    for model in ("M2", "M4a"):
        arms = {}
        for arm in ("P0", "P1", "P2", "P3"):
            p = ROOT / "cache" / f"_prep_probs_{model}_{arm}.csv"
            d = pd.read_csv(p, float_precision="round_trip")
            for col in ("DDI_ID", "malignant", "skin_tone"):
                np.testing.assert_array_equal(d[col], ref[col])
            arms[arm] = estimates(y, tone, d.prob.to_numpy(), d.pred.to_numpy(), indices)
        for metric in METRICS:
            diffs = {(a, b): arms[a][metric] - arms[b][metric] for a, b in CONTRASTS}
            tests = family(diffs, f"ddi.preprocessing.{model}.{metric}")
            for (a, b), test in tests.items():
                rows.append(dict(model=model, candidate=a, reference=b, metric=metric, **test))
    result = {"n_bootstrap": NB, "seed": SEED, "contrasts": rows}
    (DDI / "tables/preprocess_inference.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"DDI preprocessing: {len(rows)} contrasts, {NB} paired draws")


if __name__ == "__main__":
    main()
