"""01_spectrum_and_baseline_dd.py

Priority 0 (zero retraining):
1. Direct paired patient-clustered bootstrap comparisons of age-gap changes
   (Delta-Delta Spec, Delta-|Gap_spec|, Delta-Worst_spec) across existing
   frozen PAD models (M2..M4b vs M1, plus M4a vs M4b and M4a vs M2).
2. Disease-spectrum confounding audit:
   - PAD benign subtypes (NEV vs SEK) and malignant subtypes (BCC/SCC/MEL)
     across age groups, plus direct standardization of age-group specificity
     to the overall benign subtype mix (NEV vs SEK).
   - DDI shared malignant diseases (8 diseases present in both FST I-II and
     FST V-VI) stratified sensitivity & Delta Sens vs full-cohort Delta Sens.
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
MODELS = ["M1", "M2", "M3a", "M3b", "M4a", "M4b"]


def run_pad_existing_ddspec() -> dict:
    pad_oof = pd.read_csv(ROOT / "outputs" / "pad" / "predictions" / "pad_oof_lesion_probs.csv", keep_default_na=False)
    pad_oof["label"] = pad_oof["label"].astype(int)
    pad_oof["in_age_analysis"] = pad_oof["in_age_analysis"].astype(str) == "True"

    ref = pad_oof[pad_oof["model"] == "M1"].reset_index(drop=True)
    y = ref["label"].to_numpy()
    grp = ref["age_group"].to_numpy()
    in_age = ref["in_age_analysis"].to_numpy()

    preds = {}
    for m in MODELS:
        sub = pad_oof[pad_oof["model"] == m].reset_index(drop=True)
        assert np.array_equal(sub["lesion_key"].values, ref["lesion_key"].values)
        preds[m] = (sub["prob"].to_numpy(), sub["pred_spec80"].to_numpy())

    boot_idx = cm.make_pad_boot_indices(ref, cm.N_BOOT, cm.SEED)
    cmps = [
        ("M2 vs M1", "M2", "M1"),
        ("M3a vs M1", "M3a", "M1"),
        ("M3b vs M1", "M3b", "M1"),
        ("M4a vs M1", "M4a", "M1"),
        ("M4b vs M1", "M4b", "M1"),
        ("M4a vs M4b", "M4a", "M4b"),
        ("M4a vs M2", "M4a", "M2"),
    ]
    res = cm.summarize_dataset_eval(
        y=y, group_arr=grp, in_fair_mask=in_age,
        groups=["<50", "50-64", ">=65"], hi_grp=">=65", lo_grp="<50",
        primary_metric="spec", boot_indices=boot_idx,
        preds=preds, comparisons=cmps,
    )

    # Holm correction over the 5 primary vs-M1 comparisons
    vs_m1 = ["M2 vs M1", "M3a vs M1", "M3b vs M1", "M4a vs M1", "M4b vs M1"]
    p_dd = {c: res["comparisons"][c]["dd_ext_gap"]["p_raw"] for c in vs_m1}
    p_abs = {c: res["comparisons"][c]["d_abs_gap"]["p_raw"] for c in vs_m1}
    p_wst = {c: res["comparisons"][c]["d_worst"]["p_raw"] for c in vs_m1}
    h_dd = cm.holm_bonferroni(p_dd, "F_pad_existing_ddspec", "5 models vs M1: Delta-Delta Spec")
    h_abs = cm.holm_bonferroni(p_abs, "F_pad_existing_dabs", "5 models vs M1: Delta |Gap_spec|")
    h_wst = cm.holm_bonferroni(p_wst, "F_pad_existing_dworst", "5 models vs M1: Delta Worst_spec")

    rows = []
    for c, _, _ in cmps:
        r = res["comparisons"][c]
        r["dd_ext_gap"]["p_holm_vs_m1"] = h_dd["p_holm"].get(c)
        r["d_abs_gap"]["p_holm_vs_m1"] = h_abs["p_holm"].get(c)
        r["d_worst"]["p_holm_vs_m1"] = h_wst["p_holm"].get(c)
        rows.append({
            "Comparison": c,
            "Delta_Delta_Spec": f"{r['dd_ext_gap']['point']:+.3f}",
            "DD_Spec_CI95": f"{r['dd_ext_gap']['ci95'][0]:+.3f} to {r['dd_ext_gap']['ci95'][1]:+.3f}",
            "DD_Spec_p_raw": f"{r['dd_ext_gap']['p_raw']:.4f}",
            "DD_Spec_p_Holm_vsM1": f"{h_dd['p_holm'][c]:.4f}" if c in h_dd["p_holm"] else "",
            "Delta_AbsGap_Spec": f"{r['d_abs_gap']['point']:+.3f}",
            "Delta_AbsGap_CI95": f"{r['d_abs_gap']['ci95'][0]:+.3f} to {r['d_abs_gap']['ci95'][1]:+.3f}",
            "Delta_AbsGap_p_raw": f"{r['d_abs_gap']['p_raw']:.4f}",
            "Delta_AbsGap_p_Holm_vsM1": f"{h_abs['p_holm'][c]:.4f}" if c in h_abs["p_holm"] else "",
            "Delta_Worst_Spec": f"{r['d_worst']['point']:+.3f}",
            "Delta_Worst_CI95": f"{r['d_worst']['ci95'][0]:+.3f} to {r['d_worst']['ci95'][1]:+.3f}",
            "Delta_Worst_p_raw": f"{r['d_worst']['p_raw']:.4f}",
            "Delta_Worst_p_Holm_vsM1": f"{h_wst['p_holm'][c]:.4f}" if c in h_wst["p_holm"] else "",
            "Delta_AUC": f"{r['d_auc']['point']:+.3f}",
            "Delta_AUC_CI95": f"{r['d_auc']['ci95'][0]:+.3f} to {r['d_auc']['ci95'][1]:+.3f}",
        })
    cm.save_csv_md(pd.DataFrame(rows), TAB_DIR, "Fair_Table1_PAD_Existing_DDSpec")
    return res


def run_spectrum_analysis() -> dict:
    rows_out = []

    # 1. PAD benign subtype (NEV vs SEK) stratification & direct standardization
    pad_oof = pd.read_csv(ROOT / "outputs" / "pad" / "predictions" / "pad_oof_lesion_probs.csv", keep_default_na=False)
    pad_les = pd.read_csv(ROOT / "cache" / "padufes" / "final_locked_lesions.csv", keep_default_na=False)
    pad_m = pad_oof.merge(pad_les[["lesion_key", "diagnostic"]], on="lesion_key", how="left")
    pad_m["label"] = pad_m["label"].astype(int)
    pad_m["in_age_analysis"] = pad_m["in_age_analysis"].astype(str) == "True"
    pad_age = pad_m[pad_m["in_age_analysis"]].copy()

    # Standard weights in benign age cohort (NEV vs SEK)
    ben_ref = pad_age[(pad_age["model"] == "M1") & (pad_age["label"] == 0)]
    w_nev = float((ben_ref["diagnostic"] == "NEV").mean())
    w_sek = float((ben_ref["diagnostic"] == "SEK").mean())

    pad_spec_summary = {"benign_std_weights": {"NEV": w_nev, "SEK": w_sek}, "models": {}}
    for m in ["M1", "M2", "M4a", "M4b"]:
        sub = pad_age[pad_age["model"] == m]
        ben = sub[sub["label"] == 0]
        raw_spec = {g: float((ben[ben["age_group"] == g]["pred_spec80"] == 0).mean()) for g in ["<50", "50-64", ">=65"]}
        std_spec = {}
        sub_detail = {}
        for g in ["<50", "50-64", ">=65"]:
            bg = ben[ben["age_group"] == g]
            nev_g = bg[bg["diagnostic"] == "NEV"]
            sek_g = bg[bg["diagnostic"] == "SEK"]
            sp_nev = float((nev_g["pred_spec80"] == 0).mean())
            sp_sek = float((sek_g["pred_spec80"] == 0).mean())
            std_spec[g] = w_nev * sp_nev + w_sek * sp_sek
            sub_detail[g] = {
                "n_nev": int(len(nev_g)), "spec_nev": sp_nev,
                "n_sek": int(len(sek_g)), "spec_sek": sp_sek,
                "raw_spec": raw_spec[g], "std_spec": std_spec[g],
            }
        raw_gap = raw_spec[">=65"] - raw_spec["<50"]
        std_gap = std_spec[">=65"] - std_spec["<50"]
        pad_spec_summary["models"][m] = {
            "by_age": sub_detail, "raw_dspec": raw_gap, "std_dspec": std_gap,
            "explained_pct": float(100.0 * (1.0 - std_gap / raw_gap)) if abs(raw_gap) > 1e-6 else float("nan"),
        }
        rows_out.append({
            "Dataset": "PAD-UFES-20",
            "Analysis": "Benign NEV/SEK standardization",
            "Model": m,
            "Young_or_Light_Raw": f"{raw_spec['<50']:.3f}",
            "Old_or_Dark_Raw": f"{raw_spec['>=65']:.3f}",
            "Gap_Raw": f"{raw_gap:+.3f}",
            "Young_or_Light_Adj": f"{std_spec['<50']:.3f}",
            "Old_or_Dark_Adj": f"{std_spec['>=65']:.3f}",
            "Gap_Adj": f"{std_gap:+.3f}",
            "Note": (f"NEV spec <50={sub_detail['<50']['spec_nev']:.3f}(n={sub_detail['<50']['n_nev']}), "
                     f">=65={sub_detail['>=65']['spec_nev']:.3f}(n={sub_detail['>=65']['n_nev']}); "
                     f"SEK spec <50={sub_detail['<50']['spec_sek']:.3f}(n={sub_detail['<50']['n_sek']}), "
                     f">=65={sub_detail['>=65']['spec_sek']:.3f}(n={sub_detail['>=65']['n_sek']})"),
        })

    # 2. DDI shared malignant diseases (present in both FST 12 and FST 56)
    ddi_oof = pd.read_csv(ROOT / "outputs" / "ddi" / "predictions" / "oof_probabilities.csv")
    man = pd.read_csv(ROOT / "outputs" / "ddi" / "predictions" / "inclusion_manifest.csv")
    man["included"] = man["included"].astype(str).str.lower().isin(["true", "1"])
    man = man[man["included"]][["DDI_ID", "disease"]]
    ddi_m = ddi_oof.merge(man, on="DDI_ID", how="left")
    mal_ref = ddi_m[(ddi_m["model"] == "M1") & (ddi_m["malignant"] == 1)]
    ct = pd.crosstab(mal_ref["disease"], mal_ref["skin_tone"])
    shared_diseases = sorted(ct[(ct[12] > 0) & (ct[56] > 0)].index.tolist())

    ddi_spec_summary = {"shared_malignant_diseases": shared_diseases, "models": {}}
    for m in ["M1", "M2", "M3a", "M3b", "M4a", "M4b"]:
        sub = ddi_m[(ddi_m["model"] == m) & (ddi_m["malignant"] == 1)]
        s_light_all = float(sub[sub["skin_tone"] == 12]["pred_tau80"].mean())
        s_dark_all = float(sub[sub["skin_tone"] == 56]["pred_tau80"].mean())
        sub_sh = sub[sub["disease"].isin(shared_diseases)]
        s_light_sh = float(sub_sh[sub_sh["skin_tone"] == 12]["pred_tau80"].mean())
        s_dark_sh = float(sub_sh[sub_sh["skin_tone"] == 56]["pred_tau80"].mean())

        # Also check Mycosis Fungoides vs Non-MF in shared diseases
        sub_nomf = sub_sh[sub_sh["disease"] != "mycosis-fungoides"]
        s_light_nomf = float(sub_nomf[sub_nomf["skin_tone"] == 12]["pred_tau80"].mean())
        s_dark_nomf = float(sub_nomf[sub_nomf["skin_tone"] == 56]["pred_tau80"].mean())

        ddi_spec_summary["models"][m] = {
            "all_light": s_light_all, "all_dark": s_dark_all, "all_dsens": s_dark_all - s_light_all,
            "shared_light": s_light_sh, "shared_dark": s_dark_sh, "shared_dsens": s_dark_sh - s_light_sh,
            "shared_nomf_light": s_light_nomf, "shared_nomf_dark": s_dark_nomf,
            "shared_nomf_dsens": s_dark_nomf - s_light_nomf,
        }
        rows_out.append({
            "Dataset": "DDI",
            "Analysis": "Shared 8 malignant diseases",
            "Model": m,
            "Young_or_Light_Raw": f"{s_light_all:.3f}",
            "Old_or_Dark_Raw": f"{s_dark_all:.3f}",
            "Gap_Raw": f"{s_dark_all - s_light_all:+.3f}",
            "Young_or_Light_Adj": f"{s_light_sh:.3f}",
            "Old_or_Dark_Adj": f"{s_dark_sh:.3f}",
            "Gap_Adj": f"{s_dark_sh - s_light_sh:+.3f}",
            "Note": (f"Shared n_light=33, n_dark=43; excl. MF (n_light=30, n_dark=17): "
                     f"light={s_light_nomf:.3f}, dark={s_dark_nomf:.3f}, gap={s_dark_nomf - s_light_nomf:+.3f}"),
        })

    cm.save_csv_md(pd.DataFrame(rows_out), TAB_DIR, "Fair_Table2_Disease_Spectrum_Analysis")
    return {"pad_spectrum": pad_spec_summary, "ddi_spectrum": ddi_spec_summary}


def main() -> int:
    print("=" * 78)
    print("FAIRNESS STEP 01  PAD EXISTING DD-SPEC & DISEASE SPECTRUM CONFOUNDING")
    print("=" * 78)
    dd_res = run_pad_existing_ddspec()
    sp_res = run_spectrum_analysis()
    out_json = {"pad_existing_ddspec": dd_res, "spectrum": sp_res}
    (TAB_DIR / "fair_spectrum_results.json").write_text(
        json.dumps(out_json, indent=2), encoding="utf-8"
    )
    print("\n-- Fair_Table1_PAD_Existing_DDSpec --")
    print(pd.read_csv(TAB_DIR / "Fair_Table1_PAD_Existing_DDSpec.csv").to_string(index=False))
    print("\n-- Fair_Table2_Disease_Spectrum_Analysis --")
    print(pd.read_csv(TAB_DIR / "Fair_Table2_Disease_Spectrum_Analysis.csv").to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
