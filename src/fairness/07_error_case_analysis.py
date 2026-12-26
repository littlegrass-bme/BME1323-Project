"""Descriptive error profiles on eligible DDI images and PAD lesions.

Error-defined subgroups are examined after the main analysis. Summaries are
descriptive, without tests of characteristics selected after observing errors.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "fairness"))
import common as cm  # noqa: E402

TAB_DIR = ROOT / "outputs" / "fairness" / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)


def describe(a, b):
    return float(np.median(a)), float(np.median(b)), float(np.mean(a)), float(np.mean(b))


def run_ddi_dark_fn() -> tuple[dict, pd.DataFrame]:
    oof = pd.read_csv(ROOT / "outputs" / "ddi" / "predictions" / "oof_probabilities.csv")
    man = pd.read_csv(ROOT / "outputs" / "ddi" / "predictions" / "inclusion_manifest.csv")
    man["included"] = man["included"].astype(str).str.lower().isin(["true", "1"])
    man = man[man["included"]][["DDI_ID", "disease"]]
    prof = pd.read_csv(ROOT / "outputs" / "ddi" / "tables" / "preprocess_image_profile.csv")

    base = oof[oof["model"] == "M1"][["DDI_ID", "skin_tone", "malignant"]].merge(man, on="DDI_ID", how="left", validate="one_to_one")
    base = base.merge(prof.drop(columns=["skin_tone", "malignant"]), on="DDI_ID", how="left", validate="one_to_one")

    for m in ("M1", "M2", "M4a", "M4b"):
        sub = oof[oof["model"] == m][["DDI_ID", "prob", "pred_tau80"]].rename(
            columns={"prob": f"{m}_prob", "pred_tau80": f"{m}_pred"}
        )
        base = base.merge(sub, on="DDI_ID", how="left", validate="one_to_one")

    dark_mal = base[(base["skin_tone"] == 56) & (base["malignant"] == 1)].copy().reset_index(drop=True)
    assert len(dark_mal) == 48

    dark_mal["is_MF"] = dark_mal["disease"] == "mycosis-fungoides"
    for m in ("M1", "M2", "M4a", "M4b"):
        dark_mal[f"{m}_fn"] = (dark_mal[f"{m}_pred"] == 0).astype(int)

    # Overlap counts
    fn_all4 = int(((dark_mal["M1_fn"] == 1) & (dark_mal["M2_fn"] == 1) & (dark_mal["M4a_fn"] == 1) & (dark_mal["M4b_fn"] == 1)).sum())
    fn_deep_both = int(((dark_mal["M4a_fn"] == 1) & (dark_mal["M4b_fn"] == 1)).sum())
    caught_deep_only = int(((dark_mal["M1_fn"] == 1) & (dark_mal["M2_fn"] == 1) & ((dark_mal["M4a_fn"] == 0) | (dark_mal["M4b_fn"] == 0))).sum())
    missed_deep_only = int((((dark_mal["M1_fn"] == 0) | (dark_mal["M2_fn"] == 0)) & (dark_mal["M4a_fn"] == 1) & (dark_mal["M4b_fn"] == 1)).sum())

    rows = []
    total = len(dark_mal)
    mf = int(dark_mal["is_MF"].sum())
    # 1. Model-level FN summary (Overall, MF, Non-MF)
    for m in ("M1", "M2", "M4a", "M4b"):
        fn = dark_mal[dark_mal[f"{m}_fn"] == 1]
        tp = dark_mal[dark_mal[f"{m}_fn"] == 0]
        mf_fn = int(fn["is_MF"].sum())
        nonmf_fn = int((~fn["is_MF"]).sum())
        mf_rate = mf_fn / int(dark_mal["is_MF"].sum())
        nonmf_rate = nonmf_fn / int((~dark_mal["is_MF"]).sum())
        rows.append({
            "Section": "Model_FN_Summary",
            "Model": m,
            "Metric": f"FN_Count (n={total})",
            "FN_Group": f"{len(fn)}/{total} ({len(fn)/total:.1%}); MF={mf_fn}/{mf} ({mf_rate:.1%}), Non-MF={nonmf_fn}/{total-mf} ({nonmf_rate:.1%})",
            "TP_Group": f"{len(tp)}/{total} ({len(tp)/total:.1%})",
        })

    # 2. Feature profile of M4a and M4b FNs vs TPs
    feat_cols = [
        ("prob", "Predicted probability"),
        ("grey_mean", "Image brightness (grey_mean)"),
        ("grey_std", "Image contrast (grey_std)"),
        ("centre_contrast", "Center contrast"),
        ("border_contrast", "Border contrast"),
        ("centre_border_contrast_ratio", "Center/border contrast ratio"),
        ("lesion_area_frac", "Estimated foreground area fraction"),
        ("dark_border_frac", "Dark border fraction"),
    ]
    feature_stats = {}
    for m in ("M4a", "M4b", "M2"):
        feature_stats[m] = {}
        fn_mask = dark_mal[f"{m}_fn"] == 1
        for col, label in feat_cols:
            c_name = f"{m}_prob" if col == "prob" else col
            med_fn, med_tp, mean_fn, mean_tp = describe(
                dark_mal.loc[fn_mask, c_name].to_numpy(float),
                dark_mal.loc[~fn_mask, c_name].to_numpy(float),
            )
            feature_stats[m][col] = {
                "fn_median": med_fn, "tp_median": med_tp,
                "fn_mean": mean_fn, "tp_mean": mean_tp,
            }
            rows.append({
                "Section": "Feature_Profile_FN_vs_TP",
                "Model": m,
                "Metric": label,
                "FN_Group": f"med={med_fn:.3f} (mean={mean_fn:.3f})",
                "TP_Group": f"med={med_tp:.3f} (mean={mean_tp:.3f})",
            })

    # 3. Disease breakdown for M4a/M4b FNs
    dis_breakdown = []
    for dname, df_d in dark_mal.groupby("disease"):
        dis_breakdown.append({
            "disease": dname,
            "n_dark_mal": int(len(df_d)),
            "M1_FN": int(df_d["M1_fn"].sum()),
            "M2_FN": int(df_d["M2_fn"].sum()),
            "M4a_FN": int(df_d["M4a_fn"].sum()),
            "M4b_FN": int(df_d["M4b_fn"].sum()),
        })
    dis_breakdown.sort(key=lambda r: (-r["n_dark_mal"], -r["M4a_FN"]))

    summary = {
        "n_dark_mal": total,
        "n_mf": int(dark_mal["is_MF"].sum()),
        "n_non_mf": int((~dark_mal["is_MF"]).sum()),
        "overlap": {
            "fn_all4": fn_all4,
            "fn_deep_both_M4a_M4b": fn_deep_both,
            "caught_by_deep_missed_by_M1_M2": caught_deep_only,
            "missed_by_deep_caught_by_M1_or_M2": missed_deep_only,
        },
        "fn_counts": {m: int(dark_mal[f"{m}_fn"].sum()) for m in ("M1", "M2", "M4a", "M4b")},
        "disease_breakdown": dis_breakdown,
        "feature_stats": feature_stats,
    }
    return summary, pd.DataFrame(rows)


def run_pad_older_sek_fp() -> tuple[dict, pd.DataFrame]:
    pad_oof = pd.read_csv(ROOT / "outputs" / "pad" / "predictions" / "pad_oof_lesion_probs.csv", keep_default_na=False)
    fair_oof = pd.read_csv(ROOT / "outputs" / "fairness" / "predictions" / "pad_fair_training_lesion_oof.csv", keep_default_na=False)
    raw = pd.read_csv(ROOT / "cache" / "padufes" / "final_locked_analysis.csv", keep_default_na=False)
    idx_df = pd.read_csv(ROOT / "cache" / "padufes" / "features" / "feature_index.csv", keep_default_na=False)
    assert np.array_equal(raw["img_id"].values, idx_df["img_id"].values)
    m2_feat = np.load(ROOT / "cache" / "padufes" / "features" / "m2_features.npy")

    # Add key M2 image features before lesion-level aggregation
    raw["V_mean"] = m2_feat[:, 20]
    raw["V_sd"] = m2_feat[:, 21]
    raw["R_rel_contrast"] = m2_feat[:, 30]
    raw["V_center_outer_diff"] = m2_feat[:, 29]
    raw["V_rel_contrast"] = m2_feat[:, 35]
    raw["is_biopsed"] = (raw["biopsed"].astype(str).str.upper() == "TRUE").astype(int)
    raw["is_head_neck"] = raw["region"].isin(["FACE", "NECK", "EAR", "NOSE", "LIP", "SCALP"]).astype(int)
    for col in ("grew", "bleed"):
        # UNK is missing. Collapse images before excluding missing lesions.
        raw[f"flag_{col}"] = raw[col].astype(str).str.upper().map({"TRUE": 1., "FALSE": 0.})

    les_meta = raw.groupby("lesion_key", sort=False).agg(
        patient_age=("patient_age", "first"),
        diagnostic=("diagnostic", "first"),
        region=("region", "first"),
        is_biopsed=("is_biopsed", "max"),
        is_head_neck=("is_head_neck", "max"),
        flag_grew=("flag_grew", "max"),
        flag_bleed=("flag_bleed", "max"),
        V_mean=("V_mean", "mean"),
        V_sd=("V_sd", "mean"),
        R_rel_contrast=("R_rel_contrast", "mean"),
        V_center_outer_diff=("V_center_outer_diff", "mean"),
        V_rel_contrast=("V_rel_contrast", "mean"),
    ).reset_index()

    base = pad_oof[pad_oof["model"] == "M1"][["lesion_key", "patient_id", "label", "age_group", "in_age_analysis"]].copy()
    base["label"] = base["label"].astype(int)
    base["in_age_analysis"] = base["in_age_analysis"].astype(str) == "True"
    base = base.merge(les_meta, on="lesion_key", how="left", validate="one_to_one")

    for m in ("M1", "M2", "M4a", "M4b"):
        sub = pad_oof[pad_oof["model"] == m][["lesion_key", "prob", "pred_spec80"]].rename(
            columns={"prob": f"{m}_prob", "pred_spec80": f"{m}_pred"}
        )
        base = base.merge(sub, on="lesion_key", how="left", validate="one_to_one")

    for k in ("M4b_A2_GroupDRO",):
        sub = fair_oof[fair_oof["key"] == k][["lesion_key", "prob", "pred_spec80"]].rename(
            columns={"prob": f"{k}_prob", "pred_spec80": f"{k}_pred"}
        )
        base = base.merge(sub, on="lesion_key", how="left", validate="one_to_one")

    sek_old = base[(base["in_age_analysis"]) & (base["age_group"] == ">=65") & (base["label"] == 0) & (base["diagnostic"] == "SEK")].copy().reset_index(drop=True)
    total = len(sek_old)
    assert total == 109

    for m in ("M1", "M2", "M4a", "M4b", "M4b_A2_GroupDRO"):
        sek_old[f"{m}_fp"] = (sek_old[f"{m}_pred"] == 1).astype(int)

    rows = []
    fp_counts = {}
    for m in ("M1", "M2", "M4a", "M4b", "M4b_A2_GroupDRO"):
        n_fp = int(sek_old[f"{m}_fp"].sum())
        fp_counts[m] = n_fp
        rows.append({
            "Section": "Model_FP_Summary",
            "Model": m,
            "Metric": f"Older_SEK_FP (n={total})",
            "FP_Group": f"{n_fp}/{total} ({n_fp/total:.1%})",
            "TN_Group": f"{total-n_fp}/{total} ({(total-n_fp)/total:.1%})",
        })

    # Rescue transitions
    m4a_fp_m2_tn = int(((sek_old["M4a_fp"] == 1) & (sek_old["M2_fp"] == 0)).sum())
    m4b_fp_m2_tn = int(((sek_old["M4b_fp"] == 1) & (sek_old["M2_fp"] == 0)).sum())
    m4b_fp_dro_tn = int(((sek_old["M4b_fp"] == 1) & (sek_old["M4b_A2_GroupDRO_fp"] == 0)).sum())
    m4b_tn_dro_fp = int(((sek_old["M4b_fp"] == 0) & (sek_old["M4b_A2_GroupDRO_fp"] == 1)).sum())
    prob_shift_dro = float(np.median(sek_old["M4b_A2_GroupDRO_prob"] - sek_old["M4b_prob"]))

    # Feature & metadata comparison for M4a and M4b FPs vs TNs
    comp_vars = [
        ("prob", "Predicted probability", "cont"),
        ("patient_age", "Patient age (years)", "cont"),
        ("is_biopsed", "Biopsed lesion (%)", "bin"),
        ("is_head_neck", "Head/neck anatomical site (%)", "bin"),
        ("flag_bleed", "Reported bleeding (%)", "bin"),
        ("flag_grew", "Reported growth (%)", "bin"),
        ("V_mean", "Brightness (V_mean)", "cont"),
        ("V_sd", "Brightness std (V_sd)", "cont"),
        ("V_center_outer_diff", "Center-outer V diff", "cont"),
        ("V_rel_contrast", "Center-outer V rel contrast", "cont"),
        ("R_rel_contrast", "Center-outer R rel contrast", "cont"),
    ]
    comp_stats = {}
    for m in ("M4a", "M4b"):
        comp_stats[m] = {}
        fp_msk = sek_old[f"{m}_fp"] == 1
        for col, label, kind in comp_vars:
            c_name = f"{m}_prob" if col == "prob" else col
            a = sek_old.loc[fp_msk, c_name].to_numpy(float)
            b = sek_old.loc[~fp_msk, c_name].to_numpy(float)
            if kind == "bin":
                a, b = a[np.isfinite(a)], b[np.isfinite(b)]
                n_a, tot_a = int(a.sum()), len(a)
                n_b, tot_b = int(b.sum()), len(b)
                comp_stats[m][col] = {"fp_rate": n_a / tot_a, "tn_rate": n_b / tot_b,
                                      "n_fp_observed": tot_a, "n_tn_observed": tot_b}
                rows.append({
                    "Section": "Metadata_Feature_FP_vs_TN",
                    "Model": m,
                    "Metric": label,
                    "FP_Group": f"{n_a}/{tot_a} ({n_a/tot_a:.1%})",
                    "TN_Group": f"{n_b}/{tot_b} ({n_b/tot_b:.1%})",
                })
            else:
                med_fp, med_tn, mean_fp, mean_tn = describe(a, b)
                comp_stats[m][col] = {"fp_median": med_fp, "tn_median": med_tn, "fp_mean": mean_fp, "tn_mean": mean_tn}
                rows.append({
                    "Section": "Metadata_Feature_FP_vs_TN",
                    "Model": m,
                    "Metric": label,
                    "FP_Group": f"med={med_fp:.3f} (mean={mean_fp:.3f})",
                    "TN_Group": f"med={med_tn:.3f} (mean={mean_tn:.3f})",
                })

    summary = {
        "n_older_sek": len(sek_old), "n_patients": int(sek_old.patient_id.nunique()),
        "scope": "Descriptive lesion counts. Symptom denominators exclude unknown values.",
        "fp_counts": fp_counts,
        "rescues": {
            "M4a_FP_caught_by_M2": m4a_fp_m2_tn,
            "M4b_FP_caught_by_M2": m4b_fp_m2_tn,
            "M4b_FP_rescued_by_GroupDRO": m4b_fp_dro_tn,
            "M4b_TN_flipped_FP_by_GroupDRO": m4b_tn_dro_fp,
            "median_prob_shift_GroupDRO_minus_ERM": prob_shift_dro,
        },
        "comp_stats": comp_stats,
        "region_top5_all_older_sek": sek_old["region"].value_counts().head(5).to_dict(),
    }
    return summary, pd.DataFrame(rows)


def main() -> int:
    print("=" * 78)
    print("FAIRNESS STEP 07  ERROR CASE ANALYSIS (DDI DARK FN & PAD OLDER SEK FP)")
    print("=" * 78)
    ddi_sum, ddi_df = run_ddi_dark_fn()
    pad_sum, pad_df = run_pad_older_sek_fp()

    cm.save_csv(ddi_df, TAB_DIR, "Ext_Table8_DDI_FST_V_VI_FN_Analysis")
    cm.save_csv(pad_df, TAB_DIR, "Ext_Table9_PAD_Older_SEK_FP_Analysis")
    (TAB_DIR / "ext_error_analysis.json").write_text(
        json.dumps({"ddi_dark_fn": ddi_sum, "pad_older_sek_fp": pad_sum}, indent=2),
        encoding="utf-8",
    )

    print("\n-- DDI FST V-VI malignant images --")
    print("FN counts:", ddi_sum["fn_counts"])
    print("Overlap:", ddi_sum["overlap"])
    print("\n-- PAD SEK lesions aged >=65 --")
    print("FP counts:", pad_sum["fp_counts"])
    print("Rescues:", pad_sum["rescues"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
