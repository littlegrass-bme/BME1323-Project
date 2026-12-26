"""Illustrative design sensitivity, paired SEK errors and subgroup calibration."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "fairness"))
import common as cm  # noqa: E402

PRED_DIR = ROOT / "outputs" / "fairness" / "predictions"
TAB_DIR = ROOT / "outputs" / "fairness" / "tables"
PRED_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)



# --------------------------------------------------------------------------- #
# 1. Power & Minimum Detectable Effect (MDE)
# --------------------------------------------------------------------------- #
def _two_prop_power(p0, delta, n0, n1, alpha):
    """Normal approximation for a downward change in the second group."""
    if not 0 < p0 < 1 or not 0 <= delta <= p0:
        raise ValueError("Invalid reference probability or downward change")
    p1 = p0 - delta
    pooled = (n0 * p0 + n1 * p1) / (n0 + n1)
    critical = norm.isf(alpha / 2) * np.sqrt(pooled * (1 - pooled) * (1/n0 + 1/n1))
    se = np.sqrt(p0 * (1 - p0) / n0 + p1 * (1 - p1) / n1)
    return float(norm.sf((critical + delta) / se) + norm.cdf((delta - critical) / se))


def _find_mde(p0, n0, n1, alpha):
    from scipy.optimize import brentq
    return brentq(lambda d: _two_prop_power(p0, d, n0, n1, alpha) - .80, 0, p0)


def run_power_mde():
    """Hypothetical ICCs preserve the actual lesion counts per patient.

    For exchangeable within-patient correlation rho, Var(sum) contains
    rho * sum_i n_i(n_i-1) extra Bernoulli variance terms. This approximation
    describes a planning scenario, not the achieved power of a fitted classifier.
    """
    records = {}
    for ds in ("ddi", "pad"):
        ddi = ds == "ddi"
        name = "oof_probabilities.csv" if ddi else "pad_oof_lesion_probs.csv"
        base = pd.read_csv(ROOT / "outputs" / ds / "predictions" / name, keep_default_na=False)
        group, label, decision = (("skin_tone", "malignant", "pred_tau80") if ddi else
                                  ("age_group", "label", "pred_spec80"))
        g0, g1 = (12, 56) if ddi else ("<50", ">=65")
        for model in ("M4a", "M4b"):
            subset = base[(base.model == model) & (base[label] == int(ddi))]
            groups = [subset.loc[subset[group] == g] for g in (g0, g1)]
            p0 = float((groups[0][decision] == int(ddi)).mean())
            sizes = [np.ones(len(frame)) if ddi else frame.groupby("patient_id").size().to_numpy()
                     for frame in groups]
            for rho in ((0.,) if ddi else (0., .5, 1.)):
                n0, n1 = (float(s.sum()**2 / (s.sum() + rho * (s @ s - s.sum()))) for s in sizes)
                key = f"{ds}_{model}_rho{rho:.1f}"
                records[key] = dict(dataset=ds, model=model, assumed_icc=rho, reference_rate=p0,
                                    n_reference=len(groups[0]), n_comparison=len(groups[1]),
                                    effective_reference=n0, effective_comparison=n1,
                                    mde_alpha05=_find_mde(p0, n0, n1, .05),
                                    mde_alpha05_over6=_find_mde(p0, n0, n1, .05/6),
                                    power_15pp_alpha05=_two_prop_power(p0, .15, n0, n1, .05),
                                    power_15pp_alpha05_over6=_two_prop_power(p0, .15, n0, n1, .05/6))
    return records, pd.DataFrame(records.values())


# --------------------------------------------------------------------------- #
# 2. Check PAD feature fusion OOF & Older-SEK Rescue
# --------------------------------------------------------------------------- #
def run_pad_fusion_recovery() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Reuse the paired lesion predictions emitted by 03, without a second fit."""
    with open(TAB_DIR / "fair_fusion_results.json", encoding="utf-8") as f:
        ff_summary = json.load(f)["pad_fusion"]["models"]
    fusion_oof = pd.read_csv(PRED_DIR / "pad_fusion_lesion_oof.csv", keep_default_na=False)
    locked = pd.read_csv(ROOT / "cache" / "padufes" / "final_locked_lesions.csv", keep_default_na=False)
    max_diff = 0.0
    for deep_name in ("M4a", "M4b"):
        les_all = fusion_oof[fusion_oof["model"] == f"M2+{deep_name}"].reset_index(drop=True)
        cols = ["lesion_key", "patient_id", "label", "age_group", "in_age_analysis", "outer_fold"]
        if not les_all[cols].equals(locked[cols]) or not les_all["prob"].between(0, 1).all():
            raise ValueError("Fusion OOF and locked cohort differ. Rebuild with fairness step 03.")
        # Verify exact match with fair_fusion_results.json
        y_l = les_all["label"].to_numpy().astype(int)
        p_l = les_all["prob"].to_numpy()
        d_l = les_all["pred_spec80"].to_numpy().astype(int)
        auc_now = cm.fast_auc(y_l, p_l)
        spec_now = float((d_l[y_l == 0] == 0).mean())
        in_age = les_all["in_age_analysis"].to_numpy()
        ag = les_all["age_group"].to_numpy()
        ext_gap_now = float((d_l[in_age & (y_l == 0) & (ag == ">=65")] == 0).mean() - (d_l[in_age & (y_l == 0) & (ag == "<50")] == 0).mean())
        ref_m = ff_summary[f"M2+{deep_name}"]
        diff = max(
            abs(auc_now - ref_m["overall"]["auc"]["point"]),
            abs(spec_now - ref_m["overall"]["spec"]["point"]),
            abs(ext_gap_now - ref_m["ext_gap"]["point"]),
        )
        max_diff = max(max_diff, diff)
        assert diff < 1e-6, f"Mismatch for M2+{deep_name}: diff={diff}"

    # Older >=65 SEK (n=109) rescue analysis
    pad_oof = pd.read_csv(ROOT / "outputs" / "pad" / "predictions" / "pad_oof_lesion_probs.csv", keep_default_na=False)
    pad_les = pd.read_csv(ROOT / "cache" / "padufes" / "final_locked_lesions.csv", keep_default_na=False)
    base = pad_oof[pad_oof["model"] == "M4a"][["lesion_key", "label", "age_group", "in_age_analysis", "prob", "pred_spec80"]].rename(
        columns={"prob": "M4a_prob", "pred_spec80": "M4a_pred"}
    )
    base["label"] = base["label"].astype(int)
    base["in_age_analysis"] = base["in_age_analysis"].astype(str) == "True"
    base = base.merge(pad_les[["lesion_key", "diagnostic"]], on="lesion_key", how="left", validate="one_to_one")
    m4b = pad_oof[pad_oof["model"] == "M4b"][["lesion_key", "prob", "pred_spec80"]].rename(
        columns={"prob": "M4b_prob", "pred_spec80": "M4b_pred"}
    )
    base = base.merge(m4b, on="lesion_key", how="left", validate="one_to_one")
    for k in ("M2+M4a", "M2+M4b"):
        sub = fusion_oof[fusion_oof["model"] == k][["lesion_key", "prob", "pred_spec80"]].rename(
            columns={"prob": f"{k}_prob", "pred_spec80": f"{k}_pred"}
        )
        base = base.merge(sub, on="lesion_key", how="left", validate="one_to_one")

    sek_old = base[(base["in_age_analysis"]) & (base["age_group"] == ">=65") & (base["label"] == 0) & (base["diagnostic"] == "SEK")].copy()
    n = len(sek_old)
    assert n == 109

    rescue_rows = []
    rescue_summary = {"max_diff_vs_summary": max_diff, "n_older_sek": n, "models": {}}
    for cand, base_m in [("M2+M4a", "M4a"), ("M2+M4b", "M4b")]:
        fp_base = int((sek_old[f"{base_m}_pred"] == 1).sum())
        fp_cand = int((sek_old[f"{cand}_pred"] == 1).sum())
        rescued = int(((sek_old[f"{base_m}_pred"] == 1) & (sek_old[f"{cand}_pred"] == 0)).sum())
        flipped = int(((sek_old[f"{base_m}_pred"] == 0) & (sek_old[f"{cand}_pred"] == 1)).sum())
        med_shift = float(np.median(sek_old[f"{cand}_prob"] - sek_old[f"{base_m}_prob"]))
        rescue_summary["models"][cand] = {
            "baseline": base_m, "fp_base": fp_base, "fp_cand": fp_cand,
            "fp_rate_base": fp_base / n, "fp_rate_cand": fp_cand / n,
            "rescued_from_base_fp": rescued, "tn_flipped_to_fp": flipped,
            "net_fp_change": fp_cand - fp_base, "median_prob_shift": med_shift,
        }
        rescue_rows.append({
            "Comparison": f"{cand} vs {base_m}",
            "Base_SEK_FP": f"{fp_base}/{n} ({fp_base/n:.1%})",
            "Cand_SEK_FP": f"{fp_cand}/{n} ({fp_cand/n:.1%})",
            "Rescued_FPs": rescued,
            "TN_Flipped_to_FP": flipped,
            "Net_FP_Reduction": fp_base - fp_cand,
            "Median_Prob_Shift": f"{med_shift:+.4f}",
        })
    return rescue_summary, pd.DataFrame(rescue_rows), fusion_oof


# --------------------------------------------------------------------------- #
# 3. Subgroup Calibration (10-bin ECE & Calibration Bias)
# --------------------------------------------------------------------------- #
def run_subgroup_calibration(fusion_oof: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    rows = []
    out = {"ddi": {}, "pad": {}}

    # DDI
    ddi_oof = pd.read_csv(ROOT / "outputs" / "ddi" / "predictions" / "oof_probabilities.csv")
    ddi_fair = pd.read_csv(ROOT / "outputs" / "fairness" / "predictions" / "ddi_fair_training_oof.csv")
    ddi_models = {m: ddi_oof[ddi_oof["model"] == m][["DDI_ID", "skin_tone", "malignant", "prob"]]
                  for m in ("M1", "M2", "M3a", "M3b", "M4a", "M4b")}
    ddi_models["M4a_A2_GroupDRO"] = ddi_fair[ddi_fair["key"] == "M4a_A2_GroupDRO"][["DDI_ID", "skin_tone", "malignant", "prob"]]

    for m_name, dfm in ddi_models.items():
        y = dfm["malignant"].to_numpy().astype(int)
        p = dfm["prob"].to_numpy().astype(float)
        tone = dfm["skin_tone"].to_numpy().astype(int)
        ece_ov, bias_ov = cm.ece_and_bias(y, p)
        rec = {"Overall": {"ece": ece_ov, "bias": bias_ov}}
        for g, glbl in [(12, "FST I-II"), (34, "FST III-IV"), (56, "FST V-VI")]:
            msk = tone == g
            eg, bg = cm.ece_and_bias(y[msk], p[msk])
            rec[glbl] = {"ece": eg, "bias": bg}
        out["ddi"][m_name] = rec
        rows.append({
            "Dataset": "DDI", "Model": m_name,
            "ECE_Overall": f"{ece_ov:.4f}", "Bias_Overall": f"{bias_ov:+.4f}",
            "ECE_Grp1(I-II / <50)": f"{rec['FST I-II']['ece']:.4f}",
            "Bias_Grp1": f"{rec['FST I-II']['bias']:+.4f}",
            "ECE_Grp2(III-IV / 50-64)": f"{rec['FST III-IV']['ece']:.4f}",
            "Bias_Grp2": f"{rec['FST III-IV']['bias']:+.4f}",
            "ECE_Grp3(V-VI / >=65)": f"{rec['FST V-VI']['ece']:.4f}",
            "Bias_Grp3": f"{rec['FST V-VI']['bias']:+.4f}",
        })

    # PAD
    pad_oof = pd.read_csv(ROOT / "outputs" / "pad" / "predictions" / "pad_oof_lesion_probs.csv", keep_default_na=False)
    pad_fair = pd.read_csv(ROOT / "outputs" / "fairness" / "predictions" / "pad_fair_training_lesion_oof.csv", keep_default_na=False)
    pad_les = pd.read_csv(ROOT / "cache" / "padufes" / "final_locked_lesions.csv", keep_default_na=False)

    pad_models = {}
    for m in ("M1", "M2", "M3a", "M3b", "M4a", "M4b"):
        pad_models[m] = pad_oof[pad_oof["model"] == m][["lesion_key", "label", "age_group", "in_age_analysis", "prob"]].copy()
    pad_models["M4b_A2_GroupDRO"] = pad_fair[pad_fair["key"] == "M4b_A2_GroupDRO"][["lesion_key", "label", "age_group", "in_age_analysis", "prob"]].copy()
    for m in ("M2+M4a", "M2+M4b"):
        pad_models[m] = fusion_oof[fusion_oof["model"] == m][["lesion_key", "label", "age_group", "in_age_analysis", "prob"]].copy()

    for m_name, dfm in pad_models.items():
        dfm = dfm.merge(pad_les[["lesion_key", "diagnostic"]], on="lesion_key", how="left", validate="one_to_one")
        dfm["label"] = dfm["label"].astype(int)
        dfm["in_age_analysis"] = dfm["in_age_analysis"].astype(str) == "True"
        y = dfm["label"].to_numpy()
        p = dfm["prob"].to_numpy().astype(float)
        ag = dfm["age_group"].to_numpy()
        in_age = dfm["in_age_analysis"].to_numpy()
        ece_ov, bias_ov = cm.ece_and_bias(y, p)
        rec = {"Overall": {"ece": ece_ov, "bias": bias_ov}}
        for g in ("<50", "50-64", ">=65"):
            msk = in_age & (ag == g)
            eg, bg = cm.ece_and_bias(y[msk], p[msk])
            rec[g] = {"ece": eg, "bias": bg}
        sek_old_msk = in_age & (ag == ">=65") & (y == 0) & (dfm["diagnostic"].to_numpy() == "SEK")
        rec["sek_ge65_mean_p"] = float(p[sek_old_msk].mean())
        out["pad"][m_name] = rec
        rows.append({
            "Dataset": "PAD", "Model": m_name,
            "ECE_Overall": f"{ece_ov:.4f}", "Bias_Overall": f"{bias_ov:+.4f}",
            "ECE_Grp1(I-II / <50)": f"{rec['<50']['ece']:.4f}",
            "Bias_Grp1": f"{rec['<50']['bias']:+.4f}",
            "ECE_Grp2(III-IV / 50-64)": f"{rec['50-64']['ece']:.4f}",
            "Bias_Grp2": f"{rec['50-64']['bias']:+.4f}",
            "ECE_Grp3(V-VI / >=65)": f"{rec['>=65']['ece']:.4f}",
            "Bias_Grp3": f"{rec['>=65']['bias']:+.4f}",
        })

    return out, pd.DataFrame(rows)


def main() -> int:
    print("=" * 78)
    print("FAIRNESS STEP 10  LIGHTWEIGHT ADD-ONS (MDE/POWER, FUSION SEK, CALIBRATION)")
    print("=" * 78)
    pwr_res, df_t10 = run_power_mde()
    fus_res, df_t12, fusion_oof = run_pad_fusion_recovery()
    cal_res, df_t11 = run_subgroup_calibration(fusion_oof)

    cm.save_csv(df_t10, TAB_DIR, "Ext_Table10_Power_MDE")
    cm.save_csv(df_t11, TAB_DIR, "Ext_Table11_Subgroup_Calibration_ECE")
    cm.save_csv(df_t12, TAB_DIR, "Ext_Table12_PAD_Fusion_SEK_Rescue")
    (TAB_DIR / "ext_lightweight_addons.json").write_text(
        json.dumps({"power_mde": pwr_res, "pad_fusion_sek": fus_res, "calibration": cal_res}, indent=2),
        encoding="utf-8",
    )

    print("\n-- Ext_Table10 Power & MDE --")
    print(df_t10.to_string(index=False))
    print("\n-- Ext_Table12 PAD Feature Fusion Older-SEK Rescue --")
    print(df_t12.to_string(index=False))
    print("\n-- Ext_Table11 Subgroup Calibration (ECE & Bias) --")
    print(df_t11.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
