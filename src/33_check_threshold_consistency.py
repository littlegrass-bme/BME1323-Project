"""Check whether the primary analysis and the threshold scan pick the same cut
for the 80% specificity operating point, and how each handles tied scores."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "outputs" / "ddi" / "predictions"
TABLES = ROOT / "outputs" / "ddi" / "tables"

MODELS = ["M1", "M2", "M3a", "M3b", "M4a", "M4b"]

fp = json.loads((PRED / "fold_params.json").read_text(encoding="utf-8"))
scan = pd.read_csv(TABLES / "Table6_Threshold_Alignment_Scan.csv")
scan = scan[scan["Alignment"] != "fixed"].copy()
scan["Target"] = scan["Target"].astype(float)
scan_spec = scan[(scan["Alignment"] == "specificity")
                 & np.isclose(scan["Target"], 0.80)]

print("=" * 78)
print("A. PRIMARY ANALYSIS (step 03) cuts at 80% specificity")
print("=" * 78)
prim = {}
for m in MODELS:
    cuts = [f["tau_k"] for f in fp[m]["folds"]]
    spec = [f["inner_specificity_at_tau"] for f in fp[m]["folds"]]
    prim[m] = cuts
    print(f"  {m:<5} cuts {['%.6f' % c for c in cuts]}")
    print(f"        inner spec {['%.4f' % s for s in spec]}")

print()
print("=" * 78)
print("B. THRESHOLD SCAN (step 14) cuts at specificity = 0.80")
print("=" * 78)
asg = pd.read_csv(PRED / "threshold_assignments.csv")
asg = asg[(asg["alignment"] == "specificity") & np.isclose(asg["target"].astype(float), 0.80)]
for m in MODELS:
    sub = asg[asg["model"] == m]
    cuts = [round(sub[sub["outer_fold"] == k]["cut"].iloc[0], 6) for k in range(1, 6)]
    print(f"  {m:<5} cuts {['%.6f' % c for c in cuts]}")

print()
print("=" * 78)
print("C. DIFFERENCE")
print("=" * 78)
diff_count = 0
for m in MODELS:
    sub = asg[asg["model"] == m]
    sc = [round(sub[sub["outer_fold"] == k]["cut"].iloc[0], 6) for k in range(1, 6)]
    d = [round(a - b, 9) for a, b in zip(prim[m], sc)]
    nz = [x for x in d if abs(x) > 1e-9]
    if nz:
        diff_count += 1
    print(f"  {m:<5} max |diff| {max(abs(x) for x in d):.3e}  folds differing {len(nz)}/5")

print()
print(f"models whose 0.80-specificity cuts differ between the two paths: {diff_count}/6")

print()
print("=" * 78)
print("D. OOF PREDICTION AGREEMENT AT specificity=0.80")
print("=" * 78)
oof = pd.read_csv(PRED / "oof_probabilities.csv")
for m in MODELS:
    o = oof[oof["model"] == m].sort_values("row_index")
    a = o["pred_tau80"].to_numpy()
    b = asg[asg["model"] == m].sort_values("row_index")["pred"].to_numpy()
    agree = float((a == b).mean())
    print(f"  {m:<5} prediction agreement {agree*100:.3f}%  "
          f"disagreeing images {int((a != b).sum())}")
