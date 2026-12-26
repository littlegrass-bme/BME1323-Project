"""PAD estimates per lesion, with all inference resampling whole patients.

All eligible lesions contribute to pooled estimates. Age contrasts exclude
patients whose recorded ages cross a group boundary. Paired model comparisons
and group contrasts reuse the same stratified patient draws.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from inference import compute_metrics, ci95, boot_pvalue, holm_bonferroni, make_pad_boot_indices

PRED_DIR = ROOT / "outputs" / "pad" / "predictions"
TAB_DIR = ROOT / "outputs" / "pad" / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
N_BOOT = 1000
MODELS = ["M1", "M2", "M3a", "M3b", "M4a", "M4b"]
AGE_GROUPS = ["<50", "50-64", ">=65"]
PAIRS = [(">=65", "<50"), ("50-64", "<50"), (">=65", "50-64")]
METRIC_KEYS = ["sens", "spec", "acc", "f1", "auc", "brier"]
OP_POINTS = [
    ("spec=0.80", "pred_spec80"),
    ("sens=0.80", "pred_sens80"),
    ("acc=0.75", "pred_acc75"),
    ("tau=0.50", "pred_05"),
    ("youden_j", "pred_youden"),
]


def clustered_omnibus_wald(boot_d1: np.ndarray, boot_d2: np.ndarray,
                           obs_d1: float, obs_d2: float) -> dict:
    """Patient-clustered 3-group omnibus Wald test using bootstrap covariance."""
    valid = np.isfinite(boot_d1) & np.isfinite(boot_d2)
    T = np.column_stack([boot_d1[valid], boot_d2[valid]])
    if len(T) < 10:
        return {"wald_stat": float("nan"), "p": float("nan"), "p_chi2": float("nan"),
                "method": "patient-clustered bootstrap Wald (df=2)"}
    cov = np.cov(T, rowvar=False)
    inv_cov = np.linalg.pinv(cov)
    obs = np.array([obs_d1, obs_d2], dtype=float)
    w_obs = float(obs @ inv_cov @ obs)
    Tc = T - T.mean(axis=0)
    w_boot = np.einsum("bi,ij,bj->b", Tc, inv_cov, Tc)
    p_boot = max(float(np.mean(w_boot >= w_obs)), 1.0 / (len(T) + 1))
    p_chi2 = float(stats.chi2.sf(w_obs, df=2))
    return {
        "wald_stat": w_obs,
        "p": p_boot,
        "p_chi2_ref": p_chi2,
        "method": "patient-clustered bootstrap Wald (df=2)",
    }


def save_csv(df: pd.DataFrame, stem: str):
    df.to_csv(TAB_DIR / f"{stem}.csv", index=False, encoding="utf-8-sig")


def main() -> int:
    t0 = time.perf_counter()

    print("=" * 78)
    print("PAD STEP 03  STATISTICAL ANALYSIS & CLUSTERED BOOTSTRAP")
    print("=" * 78)

    oof_les = pd.read_csv(PRED_DIR / "pad_oof_lesion_probs.csv", keep_default_na=False, float_precision="round_trip")
    oof_les["label"] = oof_les["label"].astype(int)
    oof_les["in_age_analysis"] = oof_les["in_age_analysis"].astype(str) == "True"

    # Reference lesion order (M1 rows)
    ref_les = oof_les[oof_les["model"] == "M1"].reset_index(drop=True)
    n_les = len(ref_les)
    assert n_les == 1236 and ref_les.lesion_key.is_unique
    y = ref_les["label"].to_numpy()
    age_grp = ref_les["age_group"].to_numpy()
    in_age = ref_les["in_age_analysis"].to_numpy()

    pred_map = {}
    for m in MODELS:
        sub = oof_les[oof_les["model"] == m].reset_index(drop=True)
        for key in ("lesion_key", "patient_id", "label", "outer_fold", "age_group", "in_age_analysis"):
            np.testing.assert_array_equal(sub[key].to_numpy(), ref_les[key].to_numpy())
        pred_map[m] = sub

    # Patient-level clustered bootstrap indices
    print(f"Running {N_BOOT} patient-level clustered bootstrap replicates (seed={SEED})...")
    boot_indices = make_pad_boot_indices(ref_les, N_BOOT, SEED)

    scopes = ["Overall", "AgeCohort", "<50", "50-64", ">=65"]
    scope_masks = {
        "Overall": np.ones(n_les, dtype=bool),
        "AgeCohort": in_age,
        "<50": in_age & (age_grp == "<50"),
        "50-64": in_age & (age_grp == "50-64"),
        ">=65": in_age & (age_grp == ">=65"),
    }

    # Point estimates
    point_metrics = {m: {} for m in MODELS}
    for m in MODELS:
        p = pred_map[m]["prob"].to_numpy()
        d = pred_map[m]["pred_spec80"].to_numpy()
        for sc in scopes:
            msk = scope_masks[sc]
            point_metrics[m][sc] = compute_metrics(y[msk], p[msk], d[msk] )

    # Bootstrap replicates
    boot_store = {
        m: {sc: {k: [] for k in METRIC_KEYS} for sc in scopes}
        for m in MODELS
    }
    boot_gaps = {
        m: {f"{ga} vs {gb}": {k: [] for k in METRIC_KEYS} for ga, gb in PAIRS}
        for m in MODELS
    }
    boot_paired = {
        cmp_name: {k: [] for k in ("auc", "f1", "brier", "sens", "spec", "acc")}
        for cmp_name in ("M4a vs M1", "M4b vs M1")
    }
    boot_op = {
        op_name: {m: {"sens": [], "spec": [], "acc": [], "f1": [], "dsens": [], "dspec": []} for m in MODELS}
        for op_name, _ in OP_POINTS
    }

    n_valid_boot = 0
    for ix in boot_indices:
        yb = y[ix]
        agb = age_grp[ix]
        iab = in_age[ix]
        msks = {
            "Overall": np.ones(len(ix), dtype=bool),
            "AgeCohort": iab,
            "<50": iab & (agb == "<50"),
            "50-64": iab & (agb == "50-64"),
            ">=65": iab & (agb == ">=65"),
        }
        valid = True
        for sc in scopes:
            ys = yb[msks[sc]]
            if ys.sum() == 0 or ys.sum() == len(ys):
                valid = False
                break
        if not valid:
            continue
        n_valid_boot += 1

        res_b = {}
        for m in MODELS:
            pb = pred_map[m]["prob"].to_numpy()[ix]
            db = pred_map[m]["pred_spec80"].to_numpy()[ix]
            res_b[m] = {}
            for sc in scopes:
                mk = msks[sc]
                met = compute_metrics(yb[mk], pb[mk], db[mk] )
                res_b[m][sc] = met
                for k in METRIC_KEYS:
                    boot_store[m][sc][k].append(met[k])
            for ga, gb in PAIRS:
                pn = f"{ga} vs {gb}"
                for k in METRIC_KEYS:
                    boot_gaps[m][pn][k].append(res_b[m][ga][k] - res_b[m][gb][k])

            # Operating points
            for op_name, col in OP_POINTS:
                dop = pred_map[m][col].to_numpy()[ix]
                mo = compute_metrics(yb, pb, dop )
                ma = compute_metrics(yb[msks[">=65"]], pb[msks[">=65"]], dop[msks[">=65"]] )
                my = compute_metrics(yb[msks["<50"]], pb[msks["<50"]], dop[msks["<50"]] )
                for k in ("sens", "spec", "acc", "f1"):
                    boot_op[op_name][m][k].append(mo[k])
                boot_op[op_name][m]["dsens"].append(ma["sens"] - my["sens"])
                boot_op[op_name][m]["dspec"].append(ma["spec"] - my["spec"])

        for cmp_name, m_hi, m_lo in (("M4a vs M1", "M4a", "M1"), ("M4b vs M1", "M4b", "M1")):
            for k in ("auc", "f1", "brier", "sens", "spec", "acc"):
                boot_paired[cmp_name][k].append(res_b[m_hi]["Overall"][k] - res_b[m_lo]["Overall"][k])

    print(f"Valid bootstrap replicates: {n_valid_boot}/{N_BOOT}")

    # Convert lists to arrays
    for m in MODELS:
        for sc in scopes:
            for k in METRIC_KEYS:
                boot_store[m][sc][k] = np.asarray(boot_store[m][sc][k], dtype=float)
        for ga, gb in PAIRS:
            pn = f"{ga} vs {gb}"
            for k in METRIC_KEYS:
                boot_gaps[m][pn][k] = np.asarray(boot_gaps[m][pn][k], dtype=float)

    # ------------------------------------------------------------------ #
    # Group tests & Holm correction
    # ------------------------------------------------------------------ #
    group_tests = {m: {} for m in MODELS}
    fam_dsens_boot = {}
    fam_dspec_boot = {}
    fam_cluster_omni_sens = {}
    fam_cluster_omni_spec = {}

    for m in MODELS:
        pm = point_metrics[m]
        # Primary: patient-clustered 3-group omnibus Wald tests (df=2)
        c_omni_sens = clustered_omnibus_wald(
            boot_gaps[m]["50-64 vs <50"]["sens"],
            boot_gaps[m][">=65 vs <50"]["sens"],
            pm["50-64"]["sens"] - pm["<50"]["sens"],
            pm[">=65"]["sens"] - pm["<50"]["sens"],
        )
        c_omni_spec = clustered_omnibus_wald(
            boot_gaps[m]["50-64 vs <50"]["spec"],
            boot_gaps[m][">=65 vs <50"]["spec"],
            pm["50-64"]["spec"] - pm["<50"]["spec"],
            pm[">=65"]["spec"] - pm["<50"]["spec"],
        )
        fam_cluster_omni_sens[m] = c_omni_sens["p"]
        fam_cluster_omni_spec[m] = c_omni_spec["p"]

        pair_res = {}
        pair_dsens_p = {}
        pair_dspec_p = {}
        for ga, gb in PAIRS:
            pn = f"{ga} vs {gb}"
            dsens_obs = pm[ga]["sens"] - pm[gb]["sens"]
            dspec_obs = pm[ga]["spec"] - pm[gb]["spec"]
            dacc_obs = pm[ga]["acc"] - pm[gb]["acc"]
            df1_obs = pm[ga]["f1"] - pm[gb]["f1"]
            dauc_obs = pm[ga]["auc"] - pm[gb]["auc"]
            dbrier_obs = pm[ga]["brier"] - pm[gb]["brier"]

            dsens_p = boot_pvalue(boot_gaps[m][pn]["sens"], dsens_obs)
            dspec_p = boot_pvalue(boot_gaps[m][pn]["spec"], dspec_obs)
            dacc_p = boot_pvalue(boot_gaps[m][pn]["acc"], dacc_obs)
            df1_p = boot_pvalue(boot_gaps[m][pn]["f1"], df1_obs)
            dauc_p = boot_pvalue(boot_gaps[m][pn]["auc"], dauc_obs)
            dbrier_p = boot_pvalue(boot_gaps[m][pn]["brier"], dbrier_obs)

            pair_dsens_p[pn] = dsens_p
            pair_dspec_p[pn] = dspec_p
            pair_res[pn] = {
                "dsens": dsens_obs, "dsens_ci95": list(ci95(boot_gaps[m][pn]["sens"])),
                "dsens_boot_p": dsens_p,
                "dspec": dspec_obs, "dspec_ci95": list(ci95(boot_gaps[m][pn]["spec"])),
                "dspec_boot_p": dspec_p,
                "dacc": dacc_obs, "dacc_ci95": list(ci95(boot_gaps[m][pn]["acc"])),
                "dacc_boot_p": dacc_p,
                "df1": df1_obs, "df1_ci95": list(ci95(boot_gaps[m][pn]["f1"])),
                "df1_boot_p": df1_p,
                "dauc": dauc_obs, "dauc_ci95": list(ci95(boot_gaps[m][pn]["auc"])),
                "dauc_boot_p": dauc_p,
                "dbrier": dbrier_obs, "dbrier_ci95": list(ci95(boot_gaps[m][pn]["brier"])),
                "dbrier_boot_p": dbrier_p,
            }

        # Within-model 3-pair Holm adjustment
        holm_pairs_sens = holm_bonferroni(pair_dsens_p, f"{m}_3pairs_sens", f"{m} 3 pairwise age dSens")
        holm_pairs_spec = holm_bonferroni(pair_dspec_p, f"{m}_3pairs_spec", f"{m} 3 pairwise age dSpec")
        for pn in pair_res:
            pair_res[pn]["dsens_p_holm_within_model"] = holm_pairs_sens["p_holm"][pn]
            pair_res[pn]["dspec_p_holm_within_model"] = holm_pairs_spec["p_holm"][pn]

        fam_dsens_boot[m] = pair_res[">=65 vs <50"]["dsens_boot_p"]
        fam_dspec_boot[m] = pair_res[">=65 vs <50"]["dspec_boot_p"]

        group_tests[m] = {
            "cluster_omnibus_sens": c_omni_sens,
            "cluster_omnibus_spec": c_omni_spec,
            "pairs": pair_res,
        }

    holm_families = {
        "family_pad_dsens_oldest_vs_youngest": holm_bonferroni(
            fam_dsens_boot, "family_pad_dsens_oldest_vs_youngest",
            "Secondary: 6 models, patient-clustered bootstrap p of dSens (>=65 minus <50)"
        ),
        "family_pad_dspec_oldest_vs_youngest": holm_bonferroni(
            fam_dspec_boot, "family_pad_dspec_oldest_vs_youngest",
            "Primary: 6 models, patient-clustered bootstrap p of dSpec (>=65 minus <50)"
        ),
        "family_pad_cluster_omnibus_sens": holm_bonferroni(
            fam_cluster_omni_sens, "family_pad_cluster_omnibus_sens",
            "Secondary: 6 models, patient-clustered 3-age-group omnibus sensitivity Wald p"
        ),
        "family_pad_cluster_omnibus_spec": holm_bonferroni(
            fam_cluster_omni_spec, "family_pad_cluster_omnibus_spec",
            "Secondary: 6 models, patient-clustered 3-age-group omnibus specificity Wald p"
        ),
    }

    for m in MODELS:
        group_tests[m]["cluster_omnibus_sens"]["p_holm"] = holm_families["family_pad_cluster_omnibus_sens"]["p_holm"][m]
        group_tests[m]["cluster_omnibus_spec"]["p_holm"] = holm_families["family_pad_cluster_omnibus_spec"]["p_holm"][m]
        group_tests[m]["pairs"][">=65 vs <50"]["dsens_p_holm_6models"] = (
            holm_families["family_pad_dsens_oldest_vs_youngest"]["p_holm"][m]
        )
        group_tests[m]["pairs"][">=65 vs <50"]["dspec_p_holm_6models"] = (
            holm_families["family_pad_dspec_oldest_vs_youngest"]["p_holm"][m]
        )

    # ------------------------------------------------------------------ #
    # Table 1: PAD_Table_Main_Performance_Fairness
    # ------------------------------------------------------------------ #
    t1_rows = []
    metrics_json = {}
    for m in MODELS:
        metrics_json[m] = {}
        for sc in scopes:
            pm = point_metrics[m][sc]
            metrics_json[m][sc] = {"n": pm["n"], "n_mal": pm["n_mal"], "n_ben": pm["n_ben"]}
            row = {
                "Model": m, "Scope": sc,
                "Lesions": pm["n"], "Malignant": pm["n_mal"], "Benign": pm["n_ben"],
            }
            for k, label in [("sens", "Sensitivity"), ("spec", "Specificity"),
                             ("acc", "Accuracy"), ("f1", "F1"),
                             ("auc", "ROC_AUC"), ("brier", "Brier")]:
                lo, hi = ci95(boot_store[m][sc][k])
                metrics_json[m][sc][k] = {"point": pm[k], "ci95": [lo, hi]}
                row[label] = f"{pm[k]:.3f}"
                row[f"{label}_CI95"] = f"{lo:.3f}-{hi:.3f}"
            row["DeltaSens_vs_lt50"] = ""
            row["DeltaSens_CI95"] = ""
            row["DeltaSens_Boot_p_raw"] = ""
            row["DeltaSens_Holm_p_6models"] = ""
            row["DeltaSpec_vs_lt50"] = ""
            row["DeltaSpec_CI95"] = ""
            row["DeltaSpec_Boot_p_raw"] = ""
            row["DeltaSpec_Holm_p_6models"] = ""
            t1_rows.append(row)

        # Append >=65 - <50 gap row
        g_row = group_tests[m]["pairs"][">=65 vs <50"]
        t1_rows.append({
            "Model": m, "Scope": "Gap >=65 minus <50",
            "Lesions": "", "Malignant": "", "Benign": "",
            "Sensitivity": f"{g_row['dsens']:+.3f}",
            "Sensitivity_CI95": f"{g_row['dsens_ci95'][0]:+.3f} to {g_row['dsens_ci95'][1]:+.3f}",
            "Specificity": f"{g_row['dspec']:+.3f}",
            "Specificity_CI95": f"{g_row['dspec_ci95'][0]:+.3f} to {g_row['dspec_ci95'][1]:+.3f}",
            "Accuracy": f"{g_row['dacc']:+.3f}",
            "Accuracy_CI95": f"{g_row['dacc_ci95'][0]:+.3f} to {g_row['dacc_ci95'][1]:+.3f}",
            "F1": f"{g_row['df1']:+.3f}",
            "F1_CI95": f"{g_row['df1_ci95'][0]:+.3f} to {g_row['df1_ci95'][1]:+.3f}",
            "ROC_AUC": f"{g_row['dauc']:+.3f}",
            "ROC_AUC_CI95": f"{g_row['dauc_ci95'][0]:+.3f} to {g_row['dauc_ci95'][1]:+.3f}",
            "Brier": f"{g_row['dbrier']:+.3f}",
            "Brier_CI95": f"{g_row['dbrier_ci95'][0]:+.3f} to {g_row['dbrier_ci95'][1]:+.3f}",
            "DeltaSens_vs_lt50": f"{g_row['dsens']:+.3f}",
            "DeltaSens_CI95": f"{g_row['dsens_ci95'][0]:+.3f} to {g_row['dsens_ci95'][1]:+.3f}",
            "DeltaSens_Boot_p_raw": f"{g_row['dsens_boot_p']:.4f}",
            "DeltaSens_Holm_p_6models": f"{g_row['dsens_p_holm_6models']:.4f}",
            "DeltaSpec_vs_lt50": f"{g_row['dspec']:+.3f}",
            "DeltaSpec_CI95": f"{g_row['dspec_ci95'][0]:+.3f} to {g_row['dspec_ci95'][1]:+.3f}",
            "DeltaSpec_Boot_p_raw": f"{g_row['dspec_boot_p']:.4f}",
            "DeltaSpec_Holm_p_6models": f"{g_row['dspec_p_holm_6models']:.4f}",
        })
    save_csv(pd.DataFrame(t1_rows), "PAD_Table_Main_Performance_Fairness")

    # ------------------------------------------------------------------ #
    # Table 2: PAD_Table_AgeGroup_Tests
    # ------------------------------------------------------------------ #
    t2_rows = []
    for m in MODELS:
        gt = group_tests[m]
        for ga, gb in PAIRS:
            pn = f"{ga} vs {gb}"
            pr = gt["pairs"][pn]
            t2_rows.append({
                "Model": m,
                "Pair": pn,
                "Cluster_Omnibus_Sens_p": f"{gt['cluster_omnibus_sens']['p']:.4f}",
                "Cluster_Omnibus_Sens_Holm": f"{gt['cluster_omnibus_sens']['p_holm']:.4f}",
                "Cluster_Omnibus_Spec_p": f"{gt['cluster_omnibus_spec']['p']:.4f}",
                "Cluster_Omnibus_Spec_Holm": f"{gt['cluster_omnibus_spec']['p_holm']:.4f}",
                "Delta_Sens": f"{pr['dsens']:+.3f}",
                "Delta_Sens_CI95": f"{pr['dsens_ci95'][0]:+.3f} to {pr['dsens_ci95'][1]:+.3f}",
                "Delta_Sens_boot_p": f"{pr['dsens_boot_p']:.4f}",
                "Delta_Sens_Holm_within_model": f"{pr['dsens_p_holm_within_model']:.4f}",
                "Delta_Sens_Holm_6models": f"{pr.get('dsens_p_holm_6models', float('nan')):.4f}" if pn == ">=65 vs <50" else "",
                "Delta_Spec": f"{pr['dspec']:+.3f}",
                "Delta_Spec_CI95": f"{pr['dspec_ci95'][0]:+.3f} to {pr['dspec_ci95'][1]:+.3f}",
                "Delta_Spec_boot_p": f"{pr['dspec_boot_p']:.4f}",
                "Delta_Spec_Holm_within_model": f"{pr['dspec_p_holm_within_model']:.4f}",
                "Delta_Spec_Holm_6models": f"{pr.get('dspec_p_holm_6models', float('nan')):.4f}" if pn == ">=65 vs <50" else "",
                "Delta_AUC": f"{pr['dauc']:+.3f}",
                "Delta_AUC_CI95": f"{pr['dauc_ci95'][0]:+.3f} to {pr['dauc_ci95'][1]:+.3f}",
                "Delta_AUC_boot_p": f"{pr['dauc_boot_p']:.4f}",
                "Delta_F1": f"{pr['df1']:+.3f}",
                "Delta_F1_CI95": f"{pr['df1_ci95'][0]:+.3f} to {pr['df1_ci95'][1]:+.3f}",
                "Delta_Acc": f"{pr['dacc']:+.3f}",
                "Delta_Acc_CI95": f"{pr['dacc_ci95'][0]:+.3f} to {pr['dacc_ci95'][1]:+.3f}",
            })
    save_csv(pd.DataFrame(t2_rows), "PAD_Table_AgeGroup_Tests")

    # ------------------------------------------------------------------ #
    # Table 3: PAD_Table_Model_Paired_Tests (M4a vs M1, M4b vs M1)
    # ------------------------------------------------------------------ #
    paired_json = {}
    t3_rows = []
    for cmp_name, m_hi, m_lo in (("M4a vs M1", "M4a", "M1"), ("M4b vs M1", "M4b", "M1")):
        pm_hi = point_metrics[m_hi]["Overall"]
        pm_lo = point_metrics[m_lo]["Overall"]
        rec = {}
        for k in ("auc", "f1", "brier", "sens", "spec", "acc"):
            obs = pm_hi[k] - pm_lo[k]
            arr = np.asarray(boot_paired[cmp_name][k], dtype=float)
            rec[f"d{k}"] = {
                "point": float(obs),
                "ci95": list(ci95(arr)),
                "boot_p": float(boot_pvalue(arr, obs)),
            }
        paired_json[cmp_name] = rec
        t3_rows.append({
            "Comparison": cmp_name,
            "Delta_AUC": f"{rec['dauc']['point']:+.3f}",
            "Delta_AUC_CI95": f"{rec['dauc']['ci95'][0]:+.3f} to {rec['dauc']['ci95'][1]:+.3f}",
            "Cluster_Boot_AUC_p": f"{rec['dauc']['boot_p']:.4f}",
            "Delta_Sens": f"{rec['dsens']['point']:+.3f}",
            "Delta_Sens_CI95": f"{rec['dsens']['ci95'][0]:+.3f} to {rec['dsens']['ci95'][1]:+.3f}",
            "Cluster_Boot_Sens_p": f"{rec['dsens']['boot_p']:.4f}",
            "Delta_F1": f"{rec['df1']['point']:+.3f}",
            "Delta_F1_CI95": f"{rec['df1']['ci95'][0]:+.3f} to {rec['df1']['ci95'][1]:+.3f}",
            "Cluster_Boot_F1_p": f"{rec['df1']['boot_p']:.4f}",
            "Delta_Brier": f"{rec['dbrier']['point']:+.4f}",
            "Delta_Brier_CI95": f"{rec['dbrier']['ci95'][0]:+.4f} to {rec['dbrier']['ci95'][1]:+.4f}",
            "Cluster_Boot_Brier_p": f"{rec['dbrier']['boot_p']:.4f}",
            "Delta_Acc": f"{rec['dacc']['point']:+.3f}",
            "Delta_Acc_CI95": f"{rec['dacc']['ci95'][0]:+.3f} to {rec['dacc']['ci95'][1]:+.3f}",
        })
    save_csv(pd.DataFrame(t3_rows), "PAD_Table_Model_Paired_Tests")

    # ------------------------------------------------------------------ #
    # Table 4: PAD_Table_Key_Operating_Points
    # ------------------------------------------------------------------ #
    op_rows = []
    op_json = {}
    for op_name, col in OP_POINTS:
        op_json[op_name] = {}
        raw_p_map, spec_p = {}, {}
        tmp_records = {}
        for m in MODELS:
            p = pred_map[m]["prob"].to_numpy()
            d = pred_map[m][col].to_numpy()
            mo = compute_metrics(y, p, d )
            my = compute_metrics(y[scope_masks["<50"]], p[scope_masks["<50"]], d[scope_masks["<50"]] )
            mm = compute_metrics(y[scope_masks["50-64"]], p[scope_masks["50-64"]], d[scope_masks["50-64"]] )
            ma = compute_metrics(y[scope_masks[">=65"]], p[scope_masks[">=65"]], d[scope_masks[">=65"]] )
            dsens = ma["sens"] - my["sens"]
            dspec = ma["spec"] - my["spec"]
            dsens_arr = np.asarray(boot_op[op_name][m]["dsens"], dtype=float)
            dspec_arr = np.asarray(boot_op[op_name][m]["dspec"], dtype=float)
            p_raw = boot_pvalue(dsens_arr, dsens)
            raw_p_map[m] = p_raw
            spec_p[m] = boot_pvalue(dspec_arr, dspec)
            tmp_records[m] = (mo, my, mm, ma, dsens, ci95(dsens_arr), dspec, ci95(dspec_arr), p_raw)
        spec_adjusted = holm_bonferroni(
            spec_p, f"pad_op_spec_{op_name}", f"PAD {op_name} >=65 vs <50 dSpec")["p_holm"]
        holm_op = holm_bonferroni(raw_p_map, f"pad_op_{op_name}", f"PAD {op_name} >=65 vs <50 dSens")
        for m in MODELS:
            mo, my, mm, ma, dsens, ds_ci, dspec, dsp_ci, p_raw = tmp_records[m]
            p_holm = holm_op["p_holm"][m]
            op_json[op_name][m] = {
                "overall": mo, "lt50": my, "50_64": mm, "ge65": ma,
                "dsens": dsens, "dsens_ci95": list(ds_ci),
                "dsens_p_raw": p_raw, "dsens_p_holm": p_holm,
                "dspec": dspec, "dspec_ci95": list(dsp_ci),
                "dspec_p_raw": spec_p[m], "dspec_p_holm": spec_adjusted[m],
            }
            op_rows.append({
                "Operating_Point": op_name,
                "Model": m,
                "Overall_Sens": f"{mo['sens']:.3f}",
                "Overall_Spec": f"{mo['spec']:.3f}",
                "Overall_Acc": f"{mo['acc']:.3f}",
                "Overall_F1": f"{mo['f1']:.3f}",
                "Sens_lt50": f"{my['sens']:.3f}",
                "Sens_50_64": f"{mm['sens']:.3f}",
                "Sens_ge65": f"{ma['sens']:.3f}",
                "Delta_Sens_ge65_vs_lt50": f"{dsens:+.3f}",
                "Delta_Sens_CI95": f"{ds_ci[0]:+.3f} to {ds_ci[1]:+.3f}",
                "Delta_Sens_p_raw": f"{p_raw:.4f}",
                "Delta_Sens_p_Holm": f"{p_holm:.4f}",
                "Delta_Spec_ge65_vs_lt50": f"{dspec:+.3f}",
                "Delta_Spec_CI95": f"{dsp_ci[0]:+.3f} to {dsp_ci[1]:+.3f}",
                "Delta_Spec_p_raw": f"{spec_p[m]:.4f}",
                "Delta_Spec_p_Holm": f"{spec_adjusted[m]:.4f}",
            })
    save_csv(pd.DataFrame(op_rows), "PAD_Table_Key_Operating_Points")

    # ------------------------------------------------------------------ #
    age_les = ref_les.loc[in_age]
    # Save full JSON
    full_json = {
        "schema_version": "2.0.0",
        "provenance": {
            "dataset": "PAD-UFES-20 (locked analysis set)",
            "n_images": int(ref_les.n_images.sum()),
            "n_lesions_overall": len(ref_les),
            "n_patients_overall": ref_les.patient_id.nunique(),
            "n_lesions_age_cohort": len(age_les),
            "n_patients_age_cohort": age_les.patient_id.nunique(),
            "n_boot": N_BOOT,
            "n_valid_boot": n_valid_boot,
            "seed": SEED,
            "bootstrap": "patient-level clustered stratified bootstrap",
            "multiple_comparison": "Holm-Bonferroni step-down",
        },
        "metrics": metrics_json,
        "group_tests": group_tests,
        "holm": holm_families,
        "paired": paired_json,
        "operating_points": op_json,
    }
    (TAB_DIR / "pad_stats_results.json").write_text(
        json.dumps(full_json, indent=2), encoding="utf-8"
    )

    print(f"\nwritten all PAD tables and pad_stats_results.json to {TAB_DIR}")
    print(f"total wall time: {time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
