"""13_build_inclusion_manifest.py

Stage 1 of round 3: build the derived inclusion manifest.

The raw metadata is never modified. De-duplication is expressed only as a
derived manifest, so the analysis sample is fully reconstructible and auditable
while `ddi_data/ddi_metadata.csv` stays byte-identical.

Deterministic rule (fixed before looking at any downstream result)
------------------------------------------------------------------
1. For a duplicate group that is confirmed to be one photograph, keep the
   higher-resolution encoding and drop the lower-resolution one. Rationale: the
   higher-resolution copy carries strictly more information and the two are the
   same image.
2. If the members of a duplicate group carry CONFLICTING skin-tone labels, the
   group is excluded from the main analysis entirely. Skin tone is the fairness
   axis of this study, so silently inheriting one of two contradictory labels
   would smuggle a labelling decision into the fairness estimate. Both members
   are dropped and the exclusion is recorded.
3. Everything else is included unchanged.

Outputs
-------
outputs/ddi/predictions/inclusion_manifest.csv   one row per image, with decision
outputs/ddi/tables/TableS7_Inclusion_Manifest_Summary.csv   group x outcome counts
outputs/ddi/tables/inclusion_manifest.json       machine-readable record
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "ddi_data"
PRED = ROOT / "outputs" / "ddi" / "predictions"
OUT_T = ROOT / "outputs" / "ddi" / "tables"
PRED.mkdir(parents=True, exist_ok=True)

GROUP_LABELS = {12: "FST I-II", 34: "FST III-IV", 56: "FST V-VI"}


def main() -> int:
    print("=" * 78)
    print("STEP 13  INCLUSION MANIFEST (derived de-duplication)")
    print("=" * 78)

    md = pd.read_csv(DATA / "ddi_metadata.csv")
    md["malignant"] = md["malignant"].astype(str).str.lower().isin(["true", "1", "yes"])
    md["skin_tone"] = md["skin_tone"].astype(int)

    with open(OUT_T / "duplicate_adjudication.json", encoding="utf-8") as f:
        adj = json.load(f)
    pairs = adj["pairs"]
    same = [p for p in pairs if p["verdict"] == "SAME_PHOTO"]
    if len(same) != len(pairs):
        raise SystemExit("not every candidate pair was adjudicated SAME_PHOTO; "
                         "resolve manually before building the manifest")

    decision = {int(i): ("include", "") for i in md["DDI_ID"]}
    dropped: list[dict] = []

    for p in same:
        a, b = int(p["ID_a"]), int(p["ID_b"])
        keep, drop = int(p["id_larger"]), int(p["id_smaller"])
        if p["tone_conflict"]:
            # rule 2: exclude the whole group, do not pick a skin-tone label
            for i in (a, b):
                decision[i] = ("exclude_tone_conflict", f"duplicate group {a}/{b}")
                dropped.append({
                    "DDI_ID": i,
                    "reason": "exclude_tone_conflict",
                    "duplicate_partner": b if i == a else a,
                    "resolution_MP": p["MP_larger"] if i == p["id_larger"] else p["MP_smaller"],
                    "tone": int(md.loc[md["DDI_ID"] == i, "skin_tone"].iloc[0]),
                })
        else:
            decision[drop] = ("exclude_lower_resolution",
                              f"same photo as {keep}")
            dropped.append({
                "DDI_ID": drop,
                "reason": "exclude_lower_resolution",
                "duplicate_partner": keep,
                "resolution_MP": p["MP_smaller"],
                "tone": int(md.loc[md["DDI_ID"] == drop, "skin_tone"].iloc[0]),
            })

    man = md[["DDI_ID", "DDI_file", "skin_tone", "malignant", "disease"]].copy()
    man["decision"] = [decision[int(i)][0] for i in man["DDI_ID"]]
    man["decision_reason"] = [decision[int(i)][1] for i in man["DDI_ID"]]
    man["included"] = man["decision"] == "include"
    man.to_csv(PRED / "inclusion_manifest.csv", index=False, encoding="utf-8")

    inc = man[man["included"]]
    print(f"\nraw images          : {len(man)}")
    print(f"excluded            : {len(man) - len(inc)}")
    for r in dropped:
        print(f"  ID {r['DDI_ID']:>3}  {r['reason']:<26} partner {r['duplicate_partner']:>3}"
              f"  {r['resolution_MP']:.3f} MP  tone {r['tone']}")
    print(f"analysis sample     : {len(inc)}")

    print("\n-- group x outcome in the analysis sample --")
    rows = []
    for tone in (12, 34, 56):
        s = inc[inc["skin_tone"] == tone]
        n_mal = int(s["malignant"].sum())
        rows.append({
            "Skin tone group": GROUP_LABELS[tone],
            "N": len(s),
            "Malignant": n_mal,
            "Benign": len(s) - n_mal,
            "Malignant %": round(100.0 * n_mal / len(s), 1),
            "Raw N": int((md["skin_tone"] == tone).sum()),
            "Raw malignant": int(md.loc[md["skin_tone"] == tone, "malignant"].sum()),
        })
        print(f"  {GROUP_LABELS[tone]:<11} N={len(s):>3}  mal={n_mal:>3}  "
              f"ben={len(s)-n_mal:>3}  ({100.0*n_mal/len(s):4.1f}%)")
    tot_mal = int(inc["malignant"].sum())
    rows.append({
        "Skin tone group": "Overall", "N": len(inc), "Malignant": tot_mal,
        "Benign": len(inc) - tot_mal,
        "Malignant %": round(100.0 * tot_mal / len(inc), 1),
        "Raw N": len(md), "Raw malignant": int(md["malignant"].sum()),
    })
    print(f"  {'Overall':<11} N={len(inc):>3}  mal={tot_mal:>3}  ben={len(inc)-tot_mal:>3}"
          f"  ({100.0*tot_mal/len(inc):4.1f}%)")

    pd.DataFrame(rows).to_csv(OUT_T / "TableS7_Inclusion_Manifest_Summary.csv",
                              index=False, encoding="utf-8")

    # feasibility check for nested 5-fold x 4-fold on the reduced sample
    strata = (inc["skin_tone"].astype(str) + "_" + inc["malignant"].astype(str))
    counts = strata.value_counts().to_dict()
    print("\n-- strata sizes in the analysis sample --")
    for k in sorted(counts):
        print(f"  {k:<8} {counts[k]}")
    # 5 outer folds need >= 5 per stratum; 4 inner folds need >= 4 per stratum,
    # and each outer training fold keeps ~4/5 of every stratum
    min_outer = min(counts.values())
    ok = min_outer >= 5
    print(f"\n  smallest stratum {min_outer}; 5-fold outer feasible: {ok}")

    with open(OUT_T / "inclusion_manifest.json", "w", encoding="utf-8") as f:
        json.dump({
            "rule": {
                "duplicate_keep": "higher native resolution",
                "tone_conflict": "exclude whole duplicate group, no label chosen",
                "raw_metadata_modified": False,
            },
            "n_raw": int(len(man)),
            "n_included": int(len(inc)),
            "n_excluded": int(len(man) - len(inc)),
            "excluded": dropped,
            "strata_included": {k: int(v) for k, v in sorted(counts.items())},
            "nested_cv_feasible": bool(ok),
        }, f, indent=2, ensure_ascii=False)

    print(f"\nwritten: {PRED/'inclusion_manifest.csv'}")
    print(f"written: {OUT_T/'TableS7_Inclusion_Manifest_Summary.csv'}")
    print(f"written: {OUT_T/'inclusion_manifest.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
