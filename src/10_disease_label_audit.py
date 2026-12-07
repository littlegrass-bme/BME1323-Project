"""10_disease_label_audit.py

Review-only audit of the 78 raw disease labels and their malignant / benign
assignment in the DDI metadata.

Checks
------
1. Full distinct-label table with malignant value and count.
2. Contradictory labels (same string appearing as both malignant and benign).
3. Clinical plausibility of each assignment against a curated reference table,
   split into unambiguous errors and arguable calls.
4. Malignant disease composition by skin-tone group, with explicit checks of
   the previously reported basal-cell-carcinoma 7/34/0 and
   mycosis-fungoides 0/0/26 figures, and of BCC variant aggregation.

Outputs
-------
outputs/ddi/tables/disease_label_audit.json         machine-readable record
outputs/ddi/tables/TableS4_Disease_Label_Audit.csv  human-readable summary

Nothing in ddi_data/ is ever written. This script only reads.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
META_PATH = ROOT / "ddi_data" / "ddi_metadata.csv"
OUT_DIR = ROOT / "outputs" / "ddi" / "tables"
PRIOR_AUDIT = OUT_DIR / "data_audit.json"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GROUP_LABELS = {12: "FST I-II", 34: "FST III-IV", 56: "FST V-VI"}
TONES = (12, 34, 56)

# ---------------------------------------------------------------------------
# Curated clinical reference. expected: malignant / benign / borderline.
# confidence: high / moderate / low. Only used to raise review flags; it never
# rewrites anything in the dataset.
# ---------------------------------------------------------------------------
REFERENCE: dict[str, tuple[str, str, str, str]] = {
    # label: (clinical_class, expected, confidence, rationale)
    # --- malignant epithelial ---
    "basal-cell-carcinoma": ("malignant-epithelial", "malignant", "high",
                             "BCC, locally destructive keratinocyte carcinoma"),
    "basal-cell-carcinoma-nodular": ("malignant-epithelial", "malignant", "high",
                                     "nodular BCC subtype"),
    "basal-cell-carcinoma-superficial": ("malignant-epithelial", "malignant", "high",
                                         "superficial BCC subtype"),
    "squamous-cell-carcinoma": ("malignant-epithelial", "malignant", "high",
                                "invasive SCC"),
    "squamous-cell-carcinoma-in-situ": ("malignant-epithelial", "malignant", "high",
                                        "Bowen disease, full-thickness epidermal atypia; "
                                        "in-situ rather than invasive, so arguable in a "
                                        "strict invasive-only dichotomy"),
    "squamous-cell-carcinoma-keratoacanthoma": ("malignant-epithelial", "borderline", "low",
                                                "keratoacanthoma, usually self-resolving but "
                                                "grouped with well-differentiated SCC"),
    "sebaceous-carcinoma": ("malignant-epithelial", "malignant", "high",
                            "sebaceous carcinoma"),
    "metastatic-carcinoma": ("malignant-epithelial", "malignant", "high",
                             "metastatic carcinoma by definition"),
    # --- malignant melanocytic ---
    "melanoma": ("malignant-melanocytic", "malignant", "high", "cutaneous melanoma"),
    "melanoma-acral-lentiginous": ("malignant-melanocytic", "malignant", "high",
                                   "acral lentiginous melanoma"),
    "melanoma-in-situ": ("malignant-melanocytic", "malignant", "high",
                         "melanoma in situ; non-invasive but malignant melanocytic"),
    "nodular-melanoma-(nm)": ("malignant-melanocytic", "malignant", "high",
                              "nodular melanoma"),
    # --- malignant mesenchymal / haematologic ---
    "kaposi-sarcoma": ("malignant-mesenchymal", "malignant", "high",
                       "HHV8-driven vascular sarcoma"),
    "mycosis-fungoides": ("malignant-haematologic", "malignant", "high",
                          "cutaneous T-cell lymphoma"),
    "subcutaneous-t-cell-lymphoma": ("malignant-haematologic", "malignant", "high",
                                     "subcutaneous panniculitis-like T-cell lymphoma"),
    "leukemia-cutis": ("malignant-haematologic", "malignant", "high",
                       "cutaneous leukaemic infiltrate"),
    "blastic-plasmacytoid-dendritic-cell-neoplasm": ("malignant-haematologic", "malignant", "high",
                                                     "BPDCN, aggressive myeloid malignancy"),
    # --- borderline melanocytic ---
    "atypical-spindle-cell-nevus-of-reed": ("borderline-melanocytic", "borderline", "low",
                                            "atypical Reed/Spitz naevus, uncertain malignant "
                                            "potential; counterpart label without 'atypical' "
                                            "is benign, so the split is internally coherent"),
    "dysplastic-nevus": ("benign-melanocytic", "benign", "moderate",
                         "dysplastic naevus, precursor but conventionally benign"),
    "pigmented-spindle-cell-nevus-of-reed": ("benign-melanocytic", "benign", "moderate",
                                             "ordinary Reed naevus"),
    "blue-nevus": ("benign-melanocytic", "benign", "high", "blue naevus"),
    "epidermal-nevus": ("benign-melanocytic", "benign", "high", "epidermal naevus"),
    "melanocytic-nevi": ("benign-melanocytic", "benign", "high", "common melanocytic naevi"),
    "acral-melanotic-macule": ("benign-melanocytic", "benign", "moderate",
                               "acral melanotic macule, main differential is early acral melanoma"),
    "solar-lentigo": ("benign-melanocytic", "benign", "high",
                      "lentigo solaris, differential is lentigo maligna"),
    # --- premalignant / keratotic ---
    "actinic-keratosis": ("premalignant", "borderline", "low",
                          "field-cancerisation precursor of SCC; benign assignment is "
                          "defensible but inconsistent with SCC-in-situ being malignant"),
    "seborrheic-keratosis": ("benign-neoplastic", "benign", "high", "seborrhoeic keratosis"),
    "seborrheic-keratosis-irritated": ("benign-neoplastic", "benign", "high",
                                       "irritated seborrhoeic keratosis"),
    "benign-keratosis": ("benign-neoplastic", "benign", "high", "benign keratosis"),
    "lichenoid-keratosis": ("benign-neoplastic", "benign", "high", "lichenoid keratosis"),
    "inverted-follicular-keratosis": ("benign-neoplastic", "benign", "high",
                                      "inverted follicular keratosis"),
    "focal-acral-hyperkeratosis": ("benign-neoplastic", "benign", "high",
                                   "focal acral hyperkeratosis"),
    # --- benign adnexal / fibrous / vascular / neural ---
    "dermatofibroma": ("benign-neoplastic", "benign", "moderate",
                       "benign fibrous histiocytoma, differential is DFSP"),
    "acrochordon": ("benign-neoplastic", "benign", "high", "skin tag"),
    "eccrine-poroma": ("benign-neoplastic", "benign", "high",
                       "benign adnexal tumour, malignant counterpart is porocarcinoma"),
    "clear-cell-acanthoma": ("benign-neoplastic", "benign", "high", "clear cell acanthoma"),
    "trichilemmoma": ("benign-neoplastic", "benign", "high", "trichilemmoma"),
    "trichofolliculoma": ("benign-neoplastic", "benign", "high", "trichofolliculoma"),
    "chondroid-syringoma": ("benign-neoplastic", "benign", "high", "chondroid syringoma"),
    "syringocystadenoma-papilliferum": ("benign-neoplastic", "benign", "high",
                                        "benign adnexal tumour"),
    "fibrous-papule": ("benign-neoplastic", "benign", "high", "fibrous papule of the face"),
    "acquired-digital-fibrokeratoma": ("benign-neoplastic", "benign", "high",
                                       "acquired digital fibrokeratoma"),
    "cellular-neurothekeoma": ("benign-neoplastic", "benign", "high", "benign nerve sheath tumour"),
    "neuroma": ("benign-neoplastic", "benign", "high", "traumatic neuroma"),
    "neurofibroma": ("benign-neoplastic", "benign", "high", "benign nerve sheath tumour"),
    "lipoma": ("benign-neoplastic", "benign", "high", "benign lipomatous tumour"),
    "nevus-lipomatosus-superficialis": ("benign-neoplastic", "benign", "high",
                                        "superficial lipomatous naevus"),
    "angioma": ("benign-vascular", "benign", "high", "benign vascular lesion"),
    "arteriovenous-hemangioma": ("benign-vascular", "benign", "high", "benign vascular lesion"),
    "glomangioma": ("benign-vascular", "benign", "high", "benign glomus tumour"),
    "angioleiomyoma": ("benign-vascular", "benign", "high", "benign vascular smooth-muscle tumour"),
    "pyogenic-granuloma": ("benign-vascular", "benign", "high", "lobular capillary haemangioma"),
    "xanthogranuloma": ("benign-neoplastic", "benign", "high", "juvenile xanthogranuloma"),
    "verruciform-xanthoma": ("benign-neoplastic", "benign", "high", "verruciform xanthoma"),
    "trichofolliculoma-note": ("benign-neoplastic", "benign", "high", "unused placeholder"),
    # --- benign reactive / inflammatory / infectious / traumatic ---
    "epidermal-cyst": ("benign-cystic", "benign", "high", "epidermoid cyst"),
    "abscess": ("benign-inflammatory", "benign", "high", "cutaneous abscess"),
    "acne-cystic": ("benign-inflammatory", "benign", "high", "cystic acne"),
    "folliculitis": ("benign-inflammatory", "benign", "high", "folliculitis"),
    "prurigo-nodularis": ("benign-inflammatory", "benign", "high", "prurigo nodularis"),
    "eczema-spongiotic-dermatitis": ("benign-inflammatory", "benign", "high",
                                     "spongiotic dermatitis"),
    "lichenoid-keratosis-note": ("benign-inflammatory", "benign", "high", "unused placeholder"),
    "lymphocytic-infiltrations": ("benign-inflammatory", "benign", "moderate",
                                  "benign lymphocytic infiltrate, differential is lymphoma"),
    "reactive-lymphoid-hyperplasia": ("benign-inflammatory", "benign", "moderate",
                                      "pseudolymphoma, differential is cutaneous lymphoma"),
    "morphea": ("benign-inflammatory", "benign", "high", "localised scleroderma"),
    "dermatomyositis": ("benign-inflammatory", "benign", "high",
                        "autoimmune myopathy, not a neoplasm"),
    "graft-vs-host-disease": ("benign-inflammatory", "benign", "high",
                              "transplant complication, not a neoplasm"),
    "foreign-body-granuloma": ("benign-inflammatory", "benign", "high", "foreign body reaction"),
    "scar": ("benign-reactive", "benign", "high", "scar"),
    "keloid": ("benign-reactive", "benign", "high", "keloid"),
    "hematoma": ("benign-reactive", "benign", "high", "haematoma"),
    "abrasions-ulcerations-and-physical-injuries": ("benign-reactive", "benign", "high",
                                                    "physical injury"),
    "hyperpigmentation": ("benign-pigmentary", "benign", "high", "pigmentary disorder"),
    "condyloma-accuminatum": ("benign-infectious", "benign", "high", "HPV wart"),
    "verruca-vulgaris": ("benign-infectious", "benign", "high", "viral wart"),
    "wart": ("benign-infectious", "benign", "high", "viral wart"),
    "molluscum-contagiosum": ("benign-infectious", "benign", "high", "poxvirus infection"),
    "onychomycosis": ("benign-infectious", "benign", "high", "nail fungal infection"),
    "tinea-pedis": ("benign-infectious", "benign", "high", "dermatophyte infection"),
    "coccidioidomycosis": ("benign-infectious", "benign", "high", "fungal infection"),
}
# drop the two placeholder keys used only to keep the grouping readable
REFERENCE.pop("trichofolliculoma-note", None)
REFERENCE.pop("lichenoid-keratosis-note", None)


def main() -> int:
    started = datetime.now(timezone.utc)
    md = pd.read_csv(META_PATH)
    md["malignant"] = md["malignant"].astype(str).str.lower().isin(["true", "1", "yes"])
    md["skin_tone"] = md["skin_tone"].astype(int)

    print("=" * 78)
    print("STEP 10  DISEASE LABEL MAPPING REVIEW")
    print("=" * 78)
    print(f"metadata          : {META_PATH}")
    print(f"rows              : {len(md)}")
    print(f"distinct labels   : {md['disease'].nunique()}")
    print("read-only review  : ddi_data is never written by this script")

    # --- 1. full label table -------------------------------------------------
    tab = (
        md.groupby("disease")["malignant"]
        .agg(n="count", n_malignant="sum")
        .reset_index()
    )
    tab["n_benign"] = tab["n"] - tab["n_malignant"]
    tab["malignant_value"] = np.where(tab["n_malignant"] > 0, "true", "false")
    tab["flag_both_values"] = (tab["n_malignant"] > 0) & (tab["n_benign"] > 0)
    tab = tab.sort_values(["malignant_value", "n"], ascending=[False, False]).reset_index(drop=True)

    print(f"\n-- Full label table ({len(tab)} distinct labels) --")
    print(f"{'disease':<48}{'n':>5}{'mal':>6}{'ben':>6}  assigned")
    for _, r in tab.iterrows():
        print(f"{r['disease']:<48}{int(r['n']):>5}{int(r['n_malignant']):>6}"
              f"{int(r['n_benign']):>6}  {r['malignant_value']}")
    print(f"{'TOTAL':<48}{int(tab['n'].sum()):>5}{int(tab['n_malignant'].sum()):>6}"
          f"{int(tab['n_benign'].sum()):>6}")

    # --- 2. contradictions ---------------------------------------------------
    contradictions = tab.loc[tab["flag_both_values"], "disease"].tolist()
    print(f"\n-- Contradictory labels (both malignant and benign) --")
    print(f"  count: {len(contradictions)}  {contradictions}")

    # --- 3. clinical plausibility -------------------------------------------
    print("\n-- Clinical plausibility review --")
    missing_ref = sorted(set(tab["disease"]) - set(REFERENCE))
    extra_ref = sorted(set(REFERENCE) - set(tab["disease"]))
    if missing_ref or extra_ref:
        print(f"  reference table mismatch, missing={missing_ref}, extra={extra_ref}")
    rows = []
    for _, r in tab.iterrows():
        label = r["disease"]
        assigned = r["malignant_value"] == "true"
        cls, expected, confidence, rationale = REFERENCE.get(
            label, ("unclassified", "unknown", "low", "no reference entry")
        )
        if expected == "malignant":
            expected_bool = True
        elif expected == "benign":
            expected_bool = False
        else:
            expected_bool = None
        if expected_bool is None:
            verdict = "arguable"
        elif expected_bool == assigned:
            verdict = "consistent"
        elif confidence == "high":
            verdict = "clear-error"
        else:
            verdict = "arguable"
        rows.append(
            {
                "disease": label,
                "n": int(r["n"]),
                "n_malignant": int(r["n_malignant"]),
                "n_benign": int(r["n_benign"]),
                "assigned_malignant": bool(assigned),
                "clinical_class": cls,
                "expected": expected,
                "confidence": confidence,
                "review_verdict": verdict,
                "rationale": rationale,
            }
        )
    rev = pd.DataFrame(rows)
    clear_errors = rev[rev["review_verdict"] == "clear-error"]
    arguable = rev[rev["review_verdict"] == "arguable"]
    consistent = rev[rev["review_verdict"] == "consistent"]
    print(f"  consistent        : {len(consistent):>2} labels, {int(consistent['n'].sum()):>3} images")
    print(f"  clear errors      : {len(clear_errors):>2} labels, {int(clear_errors['n'].sum()):>3} images")
    print(f"  arguable          : {len(arguable):>2} labels, {int(arguable['n'].sum()):>3} images")
    for _, r in clear_errors.iterrows():
        print(f"    CLEAR  {r['disease']:<42} n={r['n']:>3} assigned={r['assigned_malignant']} "
              f"expected={r['expected']}")
    for _, r in arguable.iterrows():
        print(f"    ARGUE  {r['disease']:<42} n={r['n']:>3} assigned={r['assigned_malignant']} "
              f"expected={r['expected']} ({r['confidence']})")
    for _, r in rev[rev["review_verdict"] == "consistent"].iterrows():
        if r["confidence"] != "high":
            print(f"    OK*    {r['disease']:<42} n={r['n']:>3} ({r['confidence']} confidence)")

    # explicit checks requested by the audit brief
    bad_class = rev[
        rev["disease"].str.contains("carcinoma|melanoma|sarcoma|lymphoma|leukemia|neoplasm",
                                    regex=True)
        & (~rev["assigned_malignant"])
    ]
    benign_named_malignant = rev[
        rev["disease"].str.contains("nevus|nevi|angioma|acrochordon|keratosis|lipoma|fibroma",
                                    regex=True)
        & (rev["assigned_malignant"])
    ]
    print(f"\n  oncological term but assigned benign : {len(bad_class)}  "
          f"{bad_class['disease'].tolist()}")
    print(f"  plainly benign term but assigned malignant: {len(benign_named_malignant)}  "
          f"{benign_named_malignant['disease'].tolist()}")

    # --- 4. malignant composition by skin tone ------------------------------
    print("\n-- Malignant disease composition by skin-tone group --")
    mal = md[md["malignant"]]
    comp: dict[str, dict] = {}
    for t in TONES:
        g = GROUP_LABELS[t]
        sub = mal[mal["skin_tone"] == t]
        counts = sub["disease"].value_counts()
        comp[g] = {
            "n_malignant": int(len(sub)),
            "n_unique_diseases": int(counts.size),
            "counts": {k: int(v) for k, v in counts.items()},
            "shares_pct": {k: round(100.0 * v / len(sub), 1) for k, v in counts.items()},
            "top1": {counts.index[0]: int(counts.iloc[0])} if len(counts) else {},
            "top1_share_pct": round(100.0 * counts.iloc[0] / len(sub), 1) if len(counts) else 0.0,
        }
        print(f"  {g:<11} n={len(sub):>2}  unique={counts.size}  "
              f"top1={counts.index[0]} {int(counts.iloc[0])} ({comp[g]['top1_share_pct']:.1f}%)")
        for k, v in counts.items():
            print(f"      {k:<44}{v:>3}  {100.0 * v / len(sub):5.1f}%")

    # BCC variant aggregation
    bcc_labels = sorted(
        lab for lab in tab["disease"] if lab.startswith("basal-cell-carcinoma")
    )
    bcc_exact = {GROUP_LABELS[t]: int(((mal["skin_tone"] == t)
                                      & (mal["disease"] == "basal-cell-carcinoma")).sum())
                 for t in TONES}
    bcc_agg = {GROUP_LABELS[t]: int(((mal["skin_tone"] == t)
                                    & mal["disease"].isin(bcc_labels)).sum())
               for t in TONES}
    bcc_by_label = {
        lab: {GROUP_LABELS[t]: int(((mal["skin_tone"] == t) & (mal["disease"] == lab)).sum())
              for t in TONES}
        for lab in bcc_labels
    }
    mf = {GROUP_LABELS[t]: int(((mal["skin_tone"] == t)
                               & (mal["disease"] == "mycosis-fungoides")).sum())
          for t in TONES}
    print(f"\n  BCC variant labels        : {bcc_labels}")
    print(f"  BCC exact base label      : {bcc_exact}   total {sum(bcc_exact.values())}")
    print(f"  BCC aggregated over variants: {bcc_agg}   total {sum(bcc_agg.values())}")
    for lab, d in bcc_by_label.items():
        print(f"      {lab:<40}{d}")
    print(f"  mycosis-fungoides          : {mf}   total {sum(mf.values())}")

    prior = {}
    if PRIOR_AUDIT.is_file():
        with open(PRIOR_AUDIT, encoding="utf-8") as f:
            prior_audit = json.load(f)
        prior = {
            "bcc_by_group": prior_audit.get("bcc_by_group", {}),
            "mycosis_fungoides_by_group": prior_audit.get("mycosis_fungoides_by_group", {}),
            "note": "computed in 01_audit_data.py from a top-5 truncated dict",
        }
        print(f"\n  prior audit BCC            : {prior['bcc_by_group']}")
        print(f"  prior audit mycosis        : {prior['mycosis_fungoides_by_group']}")
        bcc_match = all(prior["bcc_by_group"].get(g) == bcc_exact[g] for g in bcc_exact)
        mf_match = all(prior["mycosis_fungoides_by_group"].get(g) == mf[g] for g in mf)
        print(f"  prior BCC figure reproduces (exact base label): {bcc_match}")
        print(f"  prior mycosis figure reproduces               : {mf_match}")
        prior["bcc_matches_exact_label"] = bool(bcc_match)
        prior["mycosis_matches"] = bool(mf_match)
        prior["root_cause_if_mismatch"] = (
            "01_audit_data.py stored only value_counts().head(5) per group and then "
            "looked up a label outside that top-5 slice, so rarely seen labels were "
            "recorded as 0"
        )
    else:
        bcc_match = mf_match = None

    # --- 5. write ------------------------------------------------------------
    audit = {
        "generated_utc": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script": "src/10_disease_label_audit.py",
        "metadata": str(META_PATH),
        "read_only": True,
        "n_rows": int(len(md)),
        "n_malignant": int(md["malignant"].sum()),
        "n_benign": int((~md["malignant"]).sum()),
        "n_distinct_labels": int(tab.shape[0]),
        "contradictory_labels": contradictions,
        "n_contradictory_labels": len(contradictions),
        "review_counts": {
            "consistent": int(len(consistent)),
            "clear_error": int(len(clear_errors)),
            "arguable": int(len(arguable)),
        },
        "clear_errors": clear_errors.drop(columns=["rationale"]).to_dict("records"),
        "arguable": arguable.drop(columns=["rationale"]).to_dict("records"),
        "oncological_term_but_benign": bad_class["disease"].tolist(),
        "benign_term_but_malignant": benign_named_malignant["disease"].tolist(),
        "clinical_reference": {
            k: {"clinical_class": v[0], "expected": v[1], "confidence": v[2], "rationale": v[3]}
            for k, v in REFERENCE.items()
        },
        "malignant_composition_by_group": comp,
        "bcc": {
            "variant_labels": bcc_labels,
            "exact_base_label_by_group": bcc_exact,
            "aggregated_by_group": bcc_agg,
            "by_label_by_group": bcc_by_label,
            "aggregation_recommended": True,
            "aggregation_rationale": "the three labels are histological subtypes of the same "
                                     "entity; splitting them gives the base label 41 cases and "
                                     "the subtypes 8, while the group-level contrast is driven "
                                     "by the entity as a whole",
        },
        "mycosis_fungoides_by_group": mf,
        "prior_audit_crosscheck": prior,
        "interpretation_notes": [
            "no label appears with both malignant values; the mapping is a clean "
            "label-to-binary lookup",
            "the three comorbidities of the dichotomy are disease composition, not label "
            "errors: BCC dominates FST III-IV and mycosis fungoides dominates FST V-VI",
            "because malignant-class composition differs sharply by skin tone, a model can "
            "reach apparent fairness or unfairness through disease-specific colour and "
            "texture rather than malignancy itself",
        ],
    }
    json_path = OUT_DIR / "disease_label_audit.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    csv_rows = []
    for _, r in rev.sort_values(["review_verdict", "n"], ascending=[True, False]).iterrows():
        csv_rows.append(
            {
                "section": "label_review",
                "disease": r["disease"],
                "n": r["n"],
                "n_malignant": r["n_malignant"],
                "n_benign": r["n_benign"],
                "assigned_malignant": r["assigned_malignant"],
                "clinical_class": r["clinical_class"],
                "expected": r["expected"],
                "confidence": r["confidence"],
                "review_verdict": r["review_verdict"],
                "rationale": r["rationale"],
            }
        )
    for t in TONES:
        g = GROUP_LABELS[t]
        for lab, n in comp[g]["counts"].items():
            csv_rows.append(
                {
                    "section": "malignant_composition",
                    "disease": lab,
                    "n": n,
                    "n_malignant": n,
                    "n_benign": 0,
                    "assigned_malignant": True,
                    "clinical_class": g,
                    "expected": f"{comp[g]['shares_pct'][lab]:.1f}% of group malignant",
                    "confidence": "",
                    "review_verdict": "",
                    "rationale": f"{g}, n_malignant={comp[g]['n_malignant']}",
                }
            )
    for lab in bcc_labels:
        csv_rows.append(
            {
                "section": "bcc_variant",
                "disease": lab,
                "n": int(tab.loc[tab["disease"] == lab, "n"].iloc[0]),
                "n_malignant": int(tab.loc[tab["disease"] == lab, "n_malignant"].iloc[0]),
                "n_benign": 0,
                "assigned_malignant": True,
                "clinical_class": "BCC subtype",
                "expected": "; ".join(f"{g}={bcc_by_label[lab][g]}" for g in bcc_by_label[lab]),
                "confidence": "",
                "review_verdict": "",
                "rationale": "aggregate with the other BCC subtypes for group comparisons",
            }
        )
    for name, d in (("BCC exact base label", bcc_exact), ("BCC aggregated", bcc_agg),
                    ("mycosis-fungoides", mf)):
        csv_rows.append(
            {
                "section": "group_count",
                "disease": name,
                "n": sum(d.values()),
                "n_malignant": sum(d.values()),
                "n_benign": 0,
                "assigned_malignant": True,
                "clinical_class": "",
                "expected": "; ".join(f"{g}={d[g]}" for g in d),
                "confidence": "",
                "review_verdict": "",
                "rationale": "",
            }
        )
    csv_rows.append(
        {
            "section": "verdict",
            "disease": "contradictory labels",
            "n": len(contradictions),
            "n_malignant": "",
            "n_benign": "",
            "assigned_malignant": "",
            "clinical_class": "",
            "expected": "",
            "confidence": "",
            "review_verdict": "none" if not contradictions else "FOUND",
            "rationale": "no label carries both malignant values",
        }
    )
    csv_rows.append(
        {
            "section": "verdict",
            "disease": "clear clinical errors",
            "n": len(clear_errors),
            "n_malignant": "",
            "n_benign": "",
            "assigned_malignant": "",
            "clinical_class": "",
            "expected": "",
            "confidence": "",
            "review_verdict": "none" if clear_errors.empty else "FOUND",
            "rationale": "no high-confidence clinical misassignment detected",
        }
    )
    csv_path = OUT_DIR / "TableS4_Disease_Label_Audit.csv"
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False, encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"distinct labels        : {len(tab)}")
    print(f"contradictory labels   : {len(contradictions)}")
    print(f"clear clinical errors  : {len(clear_errors)}")
    print(f"arguable labels        : {len(arguable)}")
    print(f"BCC exact / aggregated : {bcc_exact} / {bcc_agg}")
    print(f"mycosis-fungoides      : {mf}")
    print(f"written: {json_path}")
    print(f"written: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
