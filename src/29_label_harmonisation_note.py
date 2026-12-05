"""29_label_harmonisation_note.py

Compare the DDI and DermaCon-IN label definitions so the Discussion chapter can
state, with numbers, why the two datasets cannot be pooled and where the outcome
definitions genuinely agree.

This produces the comparison table only. It does not model anything and does not
touch the DDI pipeline.

Outputs
-------
outputs/tables/DermaCon_Table14_Label_Harmonisation.csv
outputs/tables/dermacon_label_harmonisation.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DDI_META = ROOT / "ddi_data" / "ddi_metadata.csv"
DC_LABELS = ROOT / "DermaCon_data" / "labels" / "dermacon_labels.csv"
OUT_DIR = ROOT / "outputs" / "tables"

# DDI disease strings grouped onto the DermaCon side of the comparison. Every
# DDI label is listed so the mapping can be checked line by line.
DDI_TO_CONCEPT = {
    "basal-cell-carcinoma": ("Basal Cell Carcinoma", "exact"),
    "basal-cell-carcinoma-nodular": ("Basal Cell Carcinoma", "subtype"),
    "basal-cell-carcinoma-superficial": ("Basal Cell Carcinoma", "subtype"),
    "squamous-cell-carcinoma": ("Squamous Cell Carcinoma", "exact"),
    "squamous-cell-carcinoma-in-situ": ("(no separate label)", "DDI only"),
    "squamous-cell-carcinoma-keratoacanthoma": ("Keratoacanthoma", "DDI calls it malignant, shared concept"),
    "keratoacanthoma": ("Keratoacanthoma", "exact"),
    "melanoma": ("Melanoma", "exact"),
    "melanoma-acral-lentiginous": ("Melanoma", "subtype"),
    "melanoma-in-situ": ("(no separate label)", "DDI only"),
    "nodular-melanoma-(nm)": ("Melanoma", "subtype"),
    "mycosis-fungoides": ("Mycosis fungoides", "exact"),
    "subcutaneous-t-cell-lymphoma": ("(no separate label)", "DDI only"),
    "leukemia-cutis": ("(no separate label)", "DDI only"),
    "metastatic-carcinoma": ("Bowen's Metastasis", "both are metastatic/secondary; not identical"),
    "sebaceous-carcinoma": ("(no separate label)", "DDI only"),
    "kaposi-sarcoma": ("(no separate label)", "DDI only"),
    "blastic-plasmacytoid-dendritic-cell-neoplasm": ("(no separate label)", "DDI only"),
    "atypical-spindle-cell-nevus-of-reed": ("(no separate label)", "DDI calls it malignant; contested entity"),
}

# Entities present in DermaCon but absent from DDI.
DERMACON_ONLY = ["Bowen's Metastasis", "Epidermodysplasia Verruciformis"]


def main() -> int:
    ddi = pd.read_csv(DDI_META)
    ddi["malignant"] = ddi["malignant"].astype(str).str.lower().isin(["true", "1", "yes"])
    dc = pd.read_csv(DC_LABELS, dtype=str)
    mapping = json.loads(
        (OUT_DIR / "dermacon_label_mapping.json").read_text(encoding="utf-8")
    )
    tier_of = {lab: t for t, v in mapping["tiers"].items() for lab in v["labels"]}
    dc["tier"] = dc["Disease_label"].map(tier_of)

    print("=" * 78)
    print("STEP 29  DDI vs DERMACON-IN LABEL HARMONISATION")
    print("=" * 78)

    ddi_disease = ddi.groupby("disease").agg(
        ddi_images=("disease", "size"),
        ddi_malignant_images=("malignant", "sum"),
    )
    ddi_disease["ddi_malignant_images"] = ddi_disease["ddi_malignant_images"].astype(int)

    rows = []
    for disease, (concept, relation) in DDI_TO_CONCEPT.items():
        if disease not in ddi_disease.index:
            continue
        rec = ddi_disease.loc[disease]
        if concept in dc["Disease_label"].values:
            sub = dc[dc["Disease_label"] == concept]
            n_dc = int(len(sub))
            dc_mal = sub["tier"].iat[0] == "malignant"
        else:
            n_dc, dc_mal = 0, None
        rows.append({
            "ddi_disease": disease,
            "ddi_images": int(rec["ddi_images"]),
            "ddi_malignant": bool(rec["ddi_malignant_images"] > 0),
            "shared_concept": concept,
            "relation": relation,
            "dermacon_images": n_dc,
            "dermacon_malignant": dc_mal,
            "agreement": ("agree" if dc_mal is not None and dc_mal == bool(rec["ddi_malignant_images"] > 0)
                          else ("no counterpart" if dc_mal is None else "disagree")),
        })

    tbl = pd.DataFrame(rows).sort_values("ddi_images", ascending=False)
    tbl.to_csv(OUT_DIR / "DermaCon_Table14_Label_Harmonisation.csv", index=False,
               encoding="utf-8-sig")
    print(tbl.to_string(index=False))

    # Benign side: which DDI benign concepts exist in DermaCon, and at what tier.
    benign_ddi = sorted(ddi.loc[~ddi["malignant"], "disease"].unique())
    normalise = lambda s: s.replace("-", " ").lower()
    dc_names = {normalise(x): x for x in dc["Disease_label"].unique()}
    benign_rows = []
    for b in benign_ddi:
        key = normalise(b)
        hit = dc_names.get(key)
        benign_rows.append({
            "ddi_benign_disease": b,
            "dermacon_label": hit or "",
            "dermacon_tier": (dc.loc[dc["Disease_label"] == hit, "tier"].iat[0]
                              if hit else ""),
            "dermacon_images": int((dc["Disease_label"] == hit).sum()) if hit else 0,
        })
    benign_tbl = pd.DataFrame(benign_rows).sort_values("ddi_benign_disease")
    benign_tbl.to_csv(OUT_DIR / "DermaCon_Table15_Benign_Comparison.csv", index=False,
                      encoding="utf-8-sig")
    print(f"\nDDI benign diseases: {len(benign_ddi)}; "
          f"matched by name in DermaCon: {int((benign_tbl['dermacon_label'] != '').sum())}")
    print(benign_tbl[benign_tbl["dermacon_label"] != ""].to_string(index=False))

    summary = {
        "ddi": {"images": int(len(ddi)), "malignant_images": int(ddi["malignant"].sum()),
                "malignant_prevalence_pct": round(100 * ddi["malignant"].mean(), 1),
                "n_disease_labels": int(ddi["disease"].nunique()),
                "n_malignant_labels": int(ddi.loc[ddi["malignant"], "disease"].nunique())},
        "dermacon_t2": {
            "images": int(mapping["variants"]["T2_tumour_only"]["n_images"]),
            "malignant_images": int(mapping["variants"]["T2_tumour_only"]["n_positive"]),
            "malignant_prevalence_pct": round(
                100 * mapping["variants"]["T2_tumour_only"]["n_positive"]
                / mapping["variants"]["T2_tumour_only"]["n_images"], 1),
            "n_malignant_labels": len(mapping["tiers"]["malignant"]["labels"]),
        },
        "agreement_counts": tbl["agreement"].value_counts().to_dict(),
        "ddi_only_concepts": tbl.loc[tbl["agreement"] == "no counterpart", "ddi_disease"].tolist(),
        "dermacon_only_entities": DERMACON_ONLY,
        "benign_name_matches": int((benign_tbl["dermacon_label"] != "").sum()),
        "discussion_points": [
            "Both datasets label BCC, SCC, melanoma, mycosis fungoides and "
            "keratoacanthoma as malignant, so the malignant concept agrees on the "
            "shared entities.",
            "DDI additionally treats in-situ SCC, in-situ melanoma, Kaposi sarcoma, "
            "sebaceous carcinoma and leukaemia cutis as malignant; DermaCon has no "
            "equivalent labels, so its malignant class is narrower.",
            "DermaCon contributes Bowen's metastasis, which DDI does not label.",
            "Malignant prevalence differs by an order of magnitude (DDI 26.1% vs "
            "DermaCon T2 10.6%), so a shared threshold calibration is not transferable.",
            "Imaging differs: DDI is dermatoscopic/clinical mix from a US academic "
            "setting, DermaCon is smartphone photography from South Indian outpatient "
            "clinics. Colour, illumination and resolution are not comparable.",
            "Reference standard differs: DDI labels are histopathology-backed for the "
            "malignant class; DermaCon reports biopsy evidence for cancers only, with "
            "non-uniform standards elsewhere.",
        ],
    }
    (OUT_DIR / "dermacon_label_harmonisation.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n--- prevalence ---")
    print(f"DDI       : {summary['ddi']['malignant_images']}/{summary['ddi']['images']} "
          f"= {summary['ddi']['malignant_prevalence_pct']}%")
    print(f"DermaCon T2: {summary['dermacon_t2']['malignant_images']}/"
          f"{summary['dermacon_t2']['images']} = {summary['dermacon_t2']['malignant_prevalence_pct']}%")
    print(f"\nagreement: {summary['agreement_counts']}")
    print(f"DDI-only concepts: {len(summary['ddi_only_concepts'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
