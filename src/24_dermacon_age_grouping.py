"""24_dermacon_age_grouping.py

Candidate schemes for collapsing the six released age bands into three groups,
plus the patient-level split design.

DermaCon-IN releases age only as a band: 0-10, 10-20, 20-40, 40-60, 60-80,
80-100. A cut point can therefore only fall on a band edge (10, 20, 40, 60, 80).
Partitioning six ordered bands into three contiguous groups leaves exactly
C(5,2) = 10 possibilities, and all ten are enumerated here rather than a
hand-picked few, so that the choice is auditable and cannot be presented as if
only one option existed.

Each scheme is scored on:

  coverage     does every group contain at least one malignant case, so that a
               group sensitivity is even defined?
  precision    width of the 95% Wilson interval for a sensitivity of 0.80 given
               the number of malignant cases in that group
  balance      images and patients per group
  plausibility whether the cut points match dermatological convention

The split design is written as reusable code and dry-run on the T2 set. No model
is trained here.

Outputs
-------
outputs/tables/DermaCon_Table3_Age_Schemes.csv       per-scheme, per-group counts
outputs/tables/DermaCon_Table4_Split_Design.csv      split feasibility dry run
outputs/tables/dermacon_age_grouping.json            machine-readable summary
"""

from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = ROOT / "cache" / "dermacon" / "analysis"
OUT_DIR = ROOT / "outputs" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

AGE_ORDER = ["0 - 10", "10 - 20", "20 - 40", "40 - 60", "60 - 80", "80 - 100"]
AGE_EDGE_LABEL = {1: "0-10", 2: "10-20", 3: "20-40", 4: "40-60", 5: "60-80", 6: "80-100"}
# Upper edge of band k, i.e. the value of a cut placed after band k.
BAND_UPPER = {1: 10, 2: 20, 3: 40, 4: 60, 5: 80}

# Human-readable names for the ten possible cut-point pairs.
CUT_NAMES = {
    (1, 2): "<10 | 10-20 | 20+",
    (1, 3): "<10 | 10-40 | 40+",
    (1, 4): "<10 | 10-60 | 60+",
    (1, 5): "<10 | 10-80 | 80+",
    (2, 3): "<20 | 20-40 | 40+",
    (2, 4): "<20 | 20-60 | 60+",
    (2, 5): "<20 | 20-80 | 80+",
    (3, 4): "<40 | 40-60 | 60+",
    (3, 5): "<40 | 40-80 | 80+",
    (4, 5): "<60 | 60-80 | 80+",
}

# What each scheme means clinically, so the trade-off is explicit.
CLINICAL_NOTES = {
    (1, 2): "childhood | adolescence | adulthood; the two youngest bands are too "
            "small and contain no malignant case to stand alone",
    (1, 3): "childhood | rest of the younger population | 40+; a useful paediatric "
            "cut but the middle group mixes children and adults",
    (1, 4): "childhood | 10-59 | 60+; isolates very young children only",
    (1, 5): "childhood | 10-79 | 80+; the oldest band alone is 26 images",
    (2, 3): "paediatric (<20) | young adult (20-39) | 40+; standard paediatric cut, "
            "but the <20 group has no malignant case",
    (2, 4): "paediatric (<20) | adult (20-59) | older adult (60+); the most common "
            "convention in dermatology and oncology literally applied",
    (2, 5): "paediatric (<20) | 20-79 | 80+; isolates the very old",
    (3, 4): "younger (<40) | mid adult (40-59) | older adult (60+); merges the two "
            "youngest bands into the reference group, which is the only way to give "
            "every group a malignant case at round cut points",
    (3, 5): "younger (<40) | 40-79 | 80+; isolates the very old",
    (4, 5): "<60 | 60-80 | 80+; the elderly split, useless as a fairness grouping "
            "because it discards the younger population",
}


def wilson(k: int, n: int, z: float = 1.959963985) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def ci_width_at_80(n_positive: int) -> float:
    """95% Wilson interval width for an observed sensitivity of 0.80 with n cases."""
    if n_positive == 0:
        return float("nan")
    lo, hi = wilson(int(round(0.8 * n_positive)), n_positive)
    return round(100 * (hi - lo), 1)


def build_scheme(cuts: tuple[int, int]) -> dict[str, str]:
    """Map each age band to a group label given two cut edges (indices into AGE_ORDER)."""
    lo_edge, hi_edge = BAND_UPPER[cuts[0]], BAND_UPPER[cuts[1]]
    mapping = {}
    for i, band in enumerate(AGE_ORDER, start=1):
        if i <= cuts[0]:
            g = f"<{lo_edge}"
        elif i <= cuts[1]:
            g = f"{lo_edge}-{hi_edge}"
        else:
            g = f">={hi_edge}"
        mapping[band] = g
    return mapping


# Schemes that are defensible as a fairness grouping: they keep the younger
# population in the analysis rather than isolating a sliver of it.
CLINICALLY_ACCEPTABLE = {(2, 4), (3, 4), (2, 3), (3, 5), (2, 5)}


def main() -> int:
    t2 = pd.read_csv(ANALYSIS_DIR / "dermacon_T2_analysis.csv")
    pat = pd.read_csv(ANALYSIS_DIR / "patient_level_T2.csv")

    print("=" * 78)
    print("STEP 24  AGE GROUPING CANDIDATES AND SPLIT DESIGN")
    print("=" * 78)
    print(f"T2 set: {len(t2)} images, {len(pat)} patients, "
          f"{int(t2['label'].sum())} malignant images, "
          f"{int(pat['patient_label'].sum())} malignant patients\n")

    rows = []
    schemes: dict[str, dict] = {}
    for cuts in combinations(range(1, 6), 2):
        name = f"cut{cuts[0]}{cuts[1]}_" + CUT_NAMES[cuts].replace(" | ", "_").replace("+", "plus")
        mp = build_scheme(cuts)
        grp_img = t2["Age"].map(mp)
        grp_pat = pat["Age"].map(mp)
        entry = {
            "name": name,
            "cut_edges": [BAND_UPPER[cuts[0]], BAND_UPPER[cuts[1]]],
            "groups_label": CUT_NAMES[cuts],
            "clinical_note": CLINICAL_NOTES[cuts],
            "clinically_acceptable": cuts in CLINICALLY_ACCEPTABLE,
            "groups": {},
        }
        feasible = True
        for g in sorted(grp_img.dropna().unique()):
            m = grp_img == g
            pm = grp_pat == g
            n_img, k_img = int(m.sum()), int(t2.loc[m, "label"].sum())
            n_pat = int(pm.sum())
            k_pat = int(pat.loc[pm, "patient_label"].sum())
            if k_img == 0:
                feasible = False
            lo_i, hi_i = wilson(k_img, n_img)
            rows.append(
                {
                    "scheme": name,
                    "groups_label": CUT_NAMES[cuts],
                    "age_group": g,
                    "images": n_img,
                    "malignant_images": k_img,
                    "benign_images": n_img - k_img,
                    "patients": n_pat,
                    "malignant_patients": k_pat,
                    "benign_patients": n_pat - k_pat,
                    "image_share_pct": round(100 * n_img / len(t2), 1),
                    "malignant_share_pct": round(100 * k_img / int(t2["label"].sum()), 1),
                    "sens95_width_at_0p80_images": ci_width_at_80(k_img),
                    "sens95_width_at_0p80_patients": ci_width_at_80(k_pat),
                    "wilson_malignant_pct_low": round(100 * lo_i, 1),
                    "wilson_malignant_pct_high": round(100 * hi_i, 1),
                    "group_has_malignant": k_img > 0,
                }
            )
            entry["groups"][g] = {
                "images": n_img,
                "malignant_images": k_img,
                "patients": n_pat,
                "malignant_patients": k_pat,
                "sens95_width_at_0p80_images": ci_width_at_80(k_img),
            }
        entry["every_group_has_malignant"] = feasible
        max_w = max(
            (v["sens95_width_at_0p80_images"] for v in entry["groups"].values()
             if not np.isnan(v["sens95_width_at_0p80_images"])),
            default=float("nan"),
        )
        entry["worst_group_sens95_width"] = max_w
        schemes[name] = entry

    tbl = pd.DataFrame(rows)
    tbl.to_csv(OUT_DIR / "DermaCon_Table3_Age_Schemes.csv", index=False, encoding="utf-8-sig")

    view = tbl[["groups_label", "age_group", "images", "malignant_images", "patients",
                "malignant_patients", "sens95_width_at_0p80_images"]]
    print(view.to_string(index=False))

    print("\n--- scheme-level verdict ---")
    verdict = []
    for name, e in schemes.items():
        verdict.append(
            {
                "groups": e["groups_label"],
                "clinically_acceptable": e["clinically_acceptable"],
                "every_group_has_malignant": e["every_group_has_malignant"],
                "worst_group_sens95_width": e["worst_group_sens95_width"],
            }
        )
    vdf = pd.DataFrame(verdict).sort_values(
        ["clinically_acceptable", "every_group_has_malignant", "worst_group_sens95_width"],
        ascending=[False, False, True],
    )
    print(vdf.to_string(index=False))

    feasible = [
        (nm, e) for nm, e in schemes.items()
        if e["clinically_acceptable"] and e["every_group_has_malignant"]
    ]
    if feasible:
        best_name, best = min(feasible, key=lambda kv: kv[1]["worst_group_sens95_width"])
    else:
        best_name, best = None, None
    print(f"\nbest clinically acceptable scheme with full coverage: "
          f"{best['groups_label'] if best else 'NONE'}")

    # --- split design --------------------------------------------------------
    print("\n" + "=" * 78)
    print("SPLIT DESIGN DRY RUN")
    print("=" * 78)

    def patient_split(pat_df: pd.DataFrame, strat_cols: list[str], test_frac: float,
                      seed: int) -> dict[str, str]:
        """Assign whole patients to train/test, stratified on patient-level keys."""
        rng = np.random.RandomState(seed)
        assign: dict[str, str] = {}
        for _, g in pat_df.groupby(strat_cols, dropna=False):
            ids = sorted(g["Subject_ID"])
            rng.shuffle(ids)
            n_test = int(round(test_frac * len(ids)))
            if len(ids) >= 2:
                n_test = max(1, min(len(ids) - 1, n_test))
            for i, sid in enumerate(ids):
                assign[sid] = "test" if i < n_test else "train"
        return assign

    # Scheme chosen for the dry run: the best clinically acceptable partition at
    # round cut points in which every group holds at least one malignant case.
    chosen_cuts = (3, 4) if best is None else tuple(
        k for k in BAND_UPPER if BAND_UPPER[k] in best["cut_edges"]
    )
    chosen = build_scheme(chosen_cuts)
    group_labels = sorted(set(chosen.values()), key=lambda s: (s.startswith("<"), s))
    pg = pat.copy()
    pg["age_group"] = pg["Age"].map(chosen)
    assign = patient_split(pg, ["age_group", "patient_label"], 0.20, seed=42)
    pg["assigned"] = pg["Subject_ID"].map(assign)
    img = t2.copy()
    img["age_group"] = img["Age"].map(chosen)
    img["assigned"] = img["Subject_ID"].map(assign)

    straddle = img.groupby("Subject_ID")["assigned"].nunique()
    split_rows = []
    for part in ["train", "test"]:
        sp, si = pg[pg["assigned"] == part], img[img["assigned"] == part]
        split_rows.append(
            {
                "part": part,
                "patients": int(len(sp)),
                "images": int(len(si)),
                "malignant_patients": int(sp["patient_label"].sum()),
                "malignant_images": int(si["label"].sum()),
                "benign_patients": int((sp["patient_label"] == 0).sum()),
                "patients_straddling_split": int((straddle > 1).sum()),
            }
        )
        for g in ["<40", "40-60", ">=60"]:
            sg = sp[sp["age_group"] == g]
            sg_i = si[si["age_group"] == g]
            split_rows.append(
                {
                    "part": f"{part} | {g}",
                    "patients": int(len(sg)),
                    "images": int(len(sg_i)),
                    "malignant_patients": int(sg["patient_label"].sum()),
                    "malignant_images": int(sg_i["label"].sum()),
                    "benign_patients": int((sg["patient_label"] == 0).sum()),
                    "patients_straddling_split": int((straddle > 1).sum()),
                }
            )
    sp_df = pd.DataFrame(split_rows)
    sp_df["scheme"] = "cut3_4 (<40 | 40-60 | >=60)"
    sp_df = sp_df[["scheme", "part", "patients", "images", "malignant_patients",
                   "malignant_images", "benign_patients", "patients_straddling_split"]]
    sp_df.to_csv(OUT_DIR / "DermaCon_Table4_Split_Design.csv", index=False, encoding="utf-8-sig")
    print(sp_df.to_string(index=False))

    off = (
        t2.groupby("official_split")
        .agg(images=("Image_name", "count"), patients=("Subject_ID", "nunique"),
             malignant_images=("label", "sum"))
        .reset_index()
    )
    off["malignant_patients"] = off["official_split"].map(
        t2[t2["label"] == 1].groupby("official_split")["Subject_ID"].nunique()
    )
    print("\nOfficial 80:20 subject-wise split, restricted to the T2 set:")
    print(off.to_string(index=False))

    # Also report the all-image (T2-only) per-group split for the chosen scheme.
    summary = {
        "n_images": int(len(t2)),
        "n_patients": int(len(pat)),
        "age_band_images": t2["Age"].value_counts().reindex(AGE_ORDER).to_dict(),
        "all_cut_schemes": schemes,
        "recommended_cut": "cut3_4 (<40 | 40-60 | >=60)",
        "recommended_reason": (
            "Only three-group partition at round cut points (40, 60) in which every "
            "group holds at least one malignant case. <20 | 20-59 | >=60 is clinically "
            "the most conventional, but its <20 group contains zero malignant images, "
            "so the group sensitivity is undefined rather than merely imprecise."
        ),
        "rejected_scheme_reason": (
            "Schemes that move cut points to equalise malignant counts per group are "
            "outcome-driven regrouping and are excluded by the protocol."
        ),
        "official_split_t2": off.to_dict(orient="records"),
        "multi_image_patients_t2": int((pat["n_images"] > 1).sum()),
        "max_images_per_patient_t2": int(pat["n_images"].max()),
    }
    (OUT_DIR / "dermacon_age_grouping.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nwrote {OUT_DIR / 'DermaCon_Table3_Age_Schemes.csv'}")
    print(f"wrote {OUT_DIR / 'DermaCon_Table4_Split_Design.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
