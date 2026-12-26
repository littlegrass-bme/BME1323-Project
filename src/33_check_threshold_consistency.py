"""Compare all reviewed DDI specificity cuts with refits and frozen decisions."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "cache/reviewed/ddi/predictions"
REFERENCE = ROOT / "outputs/ddi/predictions/oof_probabilities.csv"


def main():
    params = json.loads((PRED / "fold_params.json").read_text(encoding="utf-8"))
    rows = pd.read_csv(PRED / "threshold_assignments.csv", float_precision="round_trip")
    rows = rows[(rows.alignment == "specificity") & (rows.target == .80)]
    index = ["model", "outer_fold", "DDI_ID"]
    a = rows.set_index(index, verify_integrity=True).sort_index()
    b = pd.read_csv(REFERENCE, float_precision="round_trip").set_index(index, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(a.index, b.index)
    np.testing.assert_array_equal(a.pred, b.pred_tau80)
    np.testing.assert_array_equal(a.pred, (a.prob >= a.cut).astype(int))
    cuts = a.groupby(level=[0, 1]).cut
    if len(cuts) != 30 or not cuts.nunique().eq(1).all():
        raise ValueError("Expected one observed cut for each of 30 model-fold pairs")
    paired = cuts.first()
    expected = np.asarray([params[m]["folds"][k-1]["tau_k"] for m, k in paired.index])
    # The old, persisted OOF scores and freshly fitted probabilities may differ
    # in the last few bits. Never round to the decimal display precision.
    np.testing.assert_allclose(paired, expected, atol=1e-10, rtol=0)
    print(f"{len(a)} matching DDI calls, {len(paired)} cut pairs, max drift {np.abs(paired - expected).max():.3g}")


if __name__ == "__main__":
    main()
