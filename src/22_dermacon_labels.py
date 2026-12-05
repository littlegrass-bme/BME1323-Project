"""22_dermacon_labels.py

Build an explicit, auditable benign/malignant label mapping for DermaCon-IN.

Rationale
---------
DermaCon-IN ships no malignancy field. The existing local column ``malignancy``
was hand-mapped and mixes two different ideas: benign *tumours* and
"everything that is not a neoplasm". For an age-fairness replication of the DDI
task, the comparator class has to be defined deliberately and be defensible.

This module therefore assigns every one of the 245 ``Disease_label`` values to a
tier, and writes the full table so each decision can be reviewed:

  malignant          invasive/in-situ carcinoma, melanoma, cutaneous lymphoma,
                     metastatic carcinoma. Consistent with DDI (which labels
                     basal-cell-carcinoma, squamous-cell-carcinoma,
                     squamous-cell-carcinoma-in-situ, melanoma*, mycosis-fungoides,
                     metastatic-carcinoma and squamous-cell-carcinoma-
                     keratoacanthoma as malignant).
  premalignant       lesions with obligate or high risk of progression that are
                     not yet invasive carcinoma.
  indeterminate      diagnosis cannot be resolved to benign or malignant.
  benign_neoplasm    definite benign tumours / hamartomas.
  benign_tumourlike  benign tumour-like lesions and cysts, i.e. what DDI also
                     counts as benign (epidermal-cyst, keloid, acrochordon,
                     dermatofibroma, angioma, pyogenic-granuloma).
  non_neoplastic     inflammatory, infectious, pigmentary, appendage, hair and
                     other dermatoses. Not part of a tumour-vs-tumour task.

Two binary variants are then derived:

  T2 "tumour, DDI-comparable"  malignant vs benign_neoplasm + benign_tumourlike
  T1 "strict neoplasm"         malignant vs benign_neoplasm only

Outputs
-------
outputs/tables/DermaCon_Table2_Label_Mapping.csv   245 rows, full audit trail
outputs/tables/dermacon_label_mapping.json         counts + variant definitions
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "DermaCon_data" / "labels" / "dermacon_labels.csv"
OUT_DIR = ROOT / "outputs" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --- tier assignment --------------------------------------------------------
# Malignant: diagnosis is a skin cancer. DDI precedent is noted per label.
MALIGNANT = {
    "Basal Cell Carcinoma": "invasive BCC; DDI malignant",
    "Squamous Cell Carcinoma": "invasive SCC; DDI malignant",
    "Melanoma": "melanoma; DDI malignant",
    "Mycosis fungoides": "cutaneous T-cell lymphoma; DDI malignant "
                         "(source file files it under Infectious Disorders, a taxonomy error)",
    "Bowen's Metastasis": "SCC in situ with metastasis; in-situ SCC is malignant in DDI",
    "Keratoacanthoma": "borderline SCC variant; DDI labels "
                       "squamous-cell-carcinoma-keratoacanthoma malignant",
}

# Premalignant: no label in this release is an obligate precursor. Actinic
# keratosis and leukoplakia are absent; "Actinic Dermatitis" and "Chronic
# actinic dermatitis" are photodermatitis and must NOT be read as actinic
# keratosis. Epidermodysplasia verruciformis is an inherited high-risk state
# rather than a precursor lesion, so it is kept out of the malignant class.
PREMALIGNANT = {
    "Epidermodysplasia Verruciformis": "inherited HPV susceptibility with high SCC risk; "
                                      "not a precursor lesion, therefore not malignant",
}

# Diagnosis cannot be assigned to either class: two spelling variants of the
# same pseudolymphoma entity, which needs histology/immunophenotyping.
INDETERMINATE = {
    "Pseudolymphoma": "reactive vs clonal lymphoid infiltrate cannot be resolved",
    "Pseudo lymphoma": "spelling variant of Pseudolymphoma",
}

# Definite benign tumours / hamartomas.
BENIGN_NEOPLASM = {
    "Nevocytic nevus": "benign melanocytic naevus",
    "Seborrheic Keratosis": "benign epidermal tumour",
    "Acrochordon": "benign fibroepithelial polyp (skin tag)",
    "Dermatofibroma": "benign fibrous histiocytoma",
    "Hemangioma": "benign vascular tumour",
    "Cherry Angioma": "benign vascular lesion",
    "Granuloma pyogenic": "lobular capillary haemangioma",
    "Lipoma": "benign adipocytic tumour",
    "Neurofibroma": "benign nerve sheath tumour",
    "Trichoepithelioma": "benign follicular tumour",
    "Dermatosis Papulosa Nigra": "benign follicular tumour, SK variant",
    "Epidermal nevus": "benign epidermal hamartoma",
    "Nevus sebaceous": "benign follicular/epidermal hamartoma",
    "Becker nevus": "benign epidermal hamartoma",
    "Syringoma": "benign eccrine tumour",
    "Steatocystoma Multiplex": "benign sebaceous duct hamartoma",
}

# Benign tumour-like lesions and cysts. DDI counts the same families
# (epidermal-cyst, keloid, acrochordon, dermatofibroma, angioma,
# pyogenic-granuloma) in its benign class, so they belong to the
# DDI-comparable comparator.
BENIGN_TUMOURLIKE = {
    "Sebaceous Cyst": "benign cyst; DDI counts epidermal-cyst as benign",
    "Milia": "benign keratin cyst",
    "Cyst": "benign cyst, subtype not specified",
    "Myxoid Cyst": "benign digital mucous cyst",
    "Mucus Cyst": "benign mucous cyst",
    "Keloid": "benign fibrotic scar; DDI counts keloid as benign",
    "Keloid Milium": "benign fibrotic papule",
    "Hypertrophic Scar / Keloid": "benign fibrotic scar",
    "Xanthoma": "benign lipid deposition",
    "Xanthelasma Palpebrarum": "benign lipid deposition",
    "Cutaneous amyloidosis": "benign localised deposition; filed under Neoplasms in source",
    "Port wine stain": "benign vascular malformation",
    "Inflammatory Linear Verrucous Epidermal Nevus": "benign epidermal hamartoma",
}

TIER_NOTES = {
    "malignant": "invasive or in-situ skin cancer / cutaneous lymphoma",
    "premalignant": "high progression risk, not yet invasive cancer",
    "indeterminate": "benign vs malignant cannot be resolved from the label",
    "benign_neoplasm": "definite benign tumour or hamartoma",
    "benign_tumourlike": "benign tumour-like lesion or cyst (DDI-comparable benign class)",
    "non_neoplastic": "inflammatory / infectious / pigmentary / appendage / hair / other dermatosis",
}

# Viral lesions DDI counts as benign. Kept as a separate tier on the DermaCon side
# because they are infections, not tumours; the T3 variant adds them back so the
# comparator approximates DDI's benign class.
VIRAL_BENIGN = {"Verruca Vulgaris", "Wart", "Molluscum Contagiosum"}


def assign_tier(label: str) -> tuple[str, str]:
    if label in MALIGNANT:
        return "malignant", MALIGNANT[label]
    if label in PREMALIGNANT:
        return "premalignant", PREMALIGNANT[label]
    if label in INDETERMINATE:
        return "indeterminate", INDETERMINATE[label]
    if label in BENIGN_NEOPLASM:
        return "benign_neoplasm", BENIGN_NEOPLASM[label]
    if label in BENIGN_TUMOURLIKE:
        return "benign_tumourlike", BENIGN_TUMOURLIKE[label]
    return "non_neoplastic", "no neoplastic or malignant component in the label"


def main() -> int:
    md = pd.read_csv(LABELS, dtype=str)
    md["Confidence"] = md["Confidence"].astype(int)
    counts = md["Disease_label"].value_counts()

    rows = []
    for label, n in counts.items():
        tier, note = assign_tier(label)
        sub = md[md["Disease_label"] == label]
        rows.append(
            {
                "Disease_label": label,
                "n_images": int(n),
                "n_patients": int(sub["Subject_ID"].nunique()),
                "Main_class": sub["Main_class"].mode().iat[0],
                "tier": tier,
                "tier_note": TIER_NOTES[tier],
                "mapping_rationale": note,
                "main_class_consistent": bool(
                    (tier in {"malignant", "benign_neoplasm"} and
                     (sub["Main_class"] == "Neoplasms and tumors").mean() > 0.5)
                    or tier not in {"malignant", "benign_neoplasm"}
                ),
            }
        )
    mapping = pd.DataFrame(rows).sort_values(["tier", "n_images"], ascending=[True, False])
    mapping.to_csv(OUT_DIR / "DermaCon_Table2_Label_Mapping.csv", index=False, encoding="utf-8-sig")

    tier_of = dict(zip(mapping["Disease_label"], mapping["tier"]))
    md["tier"] = md["Disease_label"].map(tier_of)

    # Binary variants.
    md["T2"] = md["tier"].map(
        {"malignant": 1, "benign_neoplasm": 0, "benign_tumourlike": 0}
    )
    md["T1"] = md["tier"].map({"malignant": 1, "benign_neoplasm": 0})
    # T3 adds the viral wart family, which DDI counts as benign. Written as two
    # explicit steps so the intent survives review.
    md["T3"] = md["T2"]
    viral_mask = md["T3"].isna() & md["Disease_label"].isin(VIRAL_BENIGN)
    md.loc[viral_mask, "T3"] = 0

    summary: dict = {"n_labels": int(len(mapping)), "tiers": {}}
    for tier, g in mapping.groupby("tier"):
        summary["tiers"][tier] = {
            "n_labels": int(len(g)),
            "n_images": int(g["n_images"].sum()),
            "n_patients": int(md.loc[md["tier"] == tier, "Subject_ID"].nunique()),
            "labels": g["Disease_label"].tolist(),
        }
    summary["variants"] = {
        "T2_tumour_only": {
            "definition": "malignant=1 vs benign_neoplasm + benign_tumourlike =0; "
                          "premalignant, indeterminate and non_neoplastic excluded",
            "n_images": int(md["T2"].notna().sum()),
            "n_positive": int((md["T2"] == 1).sum()),
            "n_negative": int((md["T2"] == 0).sum()),
            "n_patients": int(md.loc[md["T2"].notna(), "Subject_ID"].nunique()),
            "n_patients_positive": int(
                md.loc[md["T2"] == 1, "Subject_ID"].nunique()
            ),
            "ddi_alignment": "close but not exact: DDI's benign class is 83.3% "
                             "tumour-like, 12.2% viral and 4.5% inflammatory",
        },
        "T3_tumour_plus_viral": {
            "definition": "malignant=1 vs benign_neoplasm + benign_tumourlike + "
                          "viral lesions (wart, molluscum, verruca vulgaris) =0",
            "n_images": int(md["T3"].notna().sum()),
            "n_positive": int((md["T3"] == 1).sum()),
            "n_negative": int((md["T3"] == 0).sum()),
            "n_patients": int(md.loc[md["T3"].notna(), "Subject_ID"].nunique()),
            "n_patients_positive": int(md.loc[md["T3"] == 1, "Subject_ID"].nunique()),
            "ddi_alignment": "closest available approximation to DDI, which counts "
                             "verruca vulgaris, wart and molluscum contagiosum as benign",
        },
        "T1_strict_neoplasm": {
            "definition": "malignant=1 vs benign_neoplasm =0; everything else excluded",
            "n_images": int(md["T1"].notna().sum()),
            "n_positive": int((md["T1"] == 1).sum()),
            "n_negative": int((md["T1"] == 0).sum()),
            "n_patients": int(md.loc[md["T1"].notna(), "Subject_ID"].nunique()),
            "ddi_alignment": "narrower than DDI: benign tumours only",
        },
    }
    summary["ddi_benign_composition"] = {
        "tumour_like": {"n": 404, "pct": 83.3},
        "viral": {"n": 59, "pct": 12.2,
                  "labels": ["verruca-vulgaris", "molluscum-contagiosum",
                             "condyloma-accuminatum", "wart"]},
        "inflammatory_or_infectious": {"n": 22, "pct": 4.5},
        "note": "DDI's benign class is not a pure benign-tumour class, so no "
                "DermaCon variant can match it exactly. T3 includes the viral "
                "families; the 22 inflammatory images have no like-for-like "
                "counterpart and are left out of every variant.",
    }
    summary["excluded_by_design"] = {
        "premalignant_labels": PREMALIGNANT,
        "indeterminate_labels": INDETERMINATE,
        "absent_precursor_labels": [
            "Actinic keratosis",
            "Leukoplakia",
            "Bowen's disease (only 'Bowen's Metastasis' is present)",
            "Squamous cell carcinoma in situ (not a separate label)",
        ],
        "false_friend_note": "'Actinic Dermatitis' and 'Chronic actinic dermatitis' are "
                             "photodermatitis, not actinic keratosis; they stay non_neoplastic.",
    }
    summary["source_mapping_issues"] = [
        {
            "disease": "Mycosis fungoides",
            "n_images": int((md["Disease_label"] == "Mycosis fungoides").sum()),
            "issue": "filed under Main_class 'Infectious Disorders' and a fungal+bacterial "
                     "Sub_class although it is a cutaneous T-cell lymphoma",
            "handling": "overridden to malignant; flagged here rather than silently fixed",
        },
        {
            "disease": "Cutaneous amyloidosis",
            "n_images": int((md["Disease_label"] == "Cutaneous amyloidosis").sum()),
            "issue": "filed under Main_class 'Neoplasms and tumors' although it is a "
                     "deposition disorder",
            "handling": "kept as benign comparator (benign_tumourlike), which matches the "
                        "source taxonomy and does not change the malignant class",
        },
    ]

    with (OUT_DIR / "dermacon_label_mapping.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print("=" * 78)
    print("STEP 22  DERMACON-IN LABEL MAPPING")
    print("=" * 78)
    for tier, s in summary["tiers"].items():
        print(f"{tier:18s} labels={s['n_labels']:3d} images={s['n_images']:5d} patients={s['n_patients']:4d}")
    print()
    for name, v in summary["variants"].items():
        print(f"{name}: {v['n_images']} images, {v['n_positive']} positive, "
              f"{v['n_negative']} negative, {v['n_patients']} patients")
    print(f"\nwrote {OUT_DIR / 'DermaCon_Table2_Label_Mapping.csv'}")
    print(f"wrote {OUT_DIR / 'dermacon_label_mapping.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
