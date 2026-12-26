"""06_spectrum_ni_holm_unified.py

Unified statistical inference for:
1. DDI shared 8 malignant diseases & excl.-MF sensitivity analysis (6 models, paired bootstrap + Holm)
   plus per-disease breakdown across the 8 shared malignant diseases.
2. PAD benign NEV/SEK direct standardization & within-SEK age stratification (all 6 models,
   patient-clustered bootstrap + Holm).
3. Demographic fusion unified table (Acc, BAcc, Worst CI, Delta|Gap|, Holm family correction).
4. DDI preprocessing summary linked to the single paired inference table.
5. Fairness mitigation (Reweight, GroupDRO, GapPenalty) & Feature Fusion (M2+M4a, M2+M4b)
   non-inferiority sensitivity across delta in {0.01, 0.02, 0.03} + Holm-Bonferroni for
   signed DD, Delta|Gap|, and DeltaWorst.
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


def run_ddi_spectrum_inference() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    ddi_oof = pd.read_csv(ROOT / "outputs" / "ddi" / "predictions" / "oof_probabilities.csv")
    man = pd.read_csv(ROOT / "outputs" / "ddi" / "predictions" / "inclusion_manifest.csv")
    man["included"] = man["included"].astype(str).str.lower().isin(["true", "1"])
    man = man[man["included"]][["DDI_ID", "disease"]]
    ddi_m = ddi_oof.merge(man, on="DDI_ID", how="left")

    ref = ddi_m[ddi_m["model"] == "M1"].reset_index(drop=True)
    y = ref["malignant"].to_numpy().astype(int)
    tone = ref["skin_tone"].to_numpy().astype(int)
    dis = ref["disease"].to_numpy()
    strat = np.array([f"{t}_{bool(m)}" for t, m in zip(tone, y)])
    boot_idx = cm.make_ddi_boot_indices(strat, cm.N_BOOT, cm.SEED)

    mal_ref = ref[ref["malignant"] == 1]
    ct = pd.crosstab(mal_ref["disease"], mal_ref["skin_tone"])
    shared_diseases = sorted(ct[(ct[12] > 0) & (ct[56] > 0)].index.tolist())

    strata_defs = {
        "Full_Cohort": (y == 1),
        "Shared_8_Malignant": (y == 1) & np.isin(dis, shared_diseases),
        "Shared_Excl_MF": (y == 1) & np.isin(dis, shared_diseases) & (dis != "mycosis-fungoides"),
    }

    preds = {}
    for m in MODELS:
        sub = ddi_m[ddi_m["model"] == m].reset_index(drop=True)
        assert np.array_equal(sub["DDI_ID"].values, ref["DDI_ID"].values)
        preds[m] = sub["pred_tau80"].to_numpy().astype(int)

    out_summary = {"shared_diseases": shared_diseases, "strata": {}}
    rows = []

    for s_name, s_mask in strata_defs.items():
        n_light = int((s_mask & (tone == 12)).sum())
        n_dark = int((s_mask & (tone == 56)).sum())
        pt_map = {}
        boot_map = {m: {"light": [], "dark": [], "gap": []} for m in MODELS}

        for m in MODELS:
            d = preds[m]
            sl = float(d[s_mask & (tone == 12)].mean())
            sd = float(d[s_mask & (tone == 56)].mean())
            pt_map[m] = {"light": sl, "dark": sd, "gap": sd - sl}

        for ix in boot_idx:
            t_b = tone[ix]
            m_b = s_mask[ix]
            m_l = m_b & (t_b == 12)
            m_d = m_b & (t_b == 56)
            if m_l.sum() == 0 or m_d.sum() == 0:
                continue
            for m in MODELS:
                db = preds[m][ix]
                sl = float(db[m_l].mean())
                sd = float(db[m_d].mean())
                boot_map[m]["light"].append(sl)
                boot_map[m]["dark"].append(sd)
                boot_map[m]["gap"].append(sd - sl)

        p_raw = {m: float(cm.boot_pvalue(np.asarray(boot_map[m]["gap"]), pt_map[m]["gap"])) for m in MODELS}
        holm = cm.holm_bonferroni(p_raw, f"F_ddi_spec_{s_name}", f"DDI spectrum {s_name} (6 models)")

        s_rec = {"n_light": n_light, "n_dark": n_dark, "models": {}}
        for m in MODELS:
            ci_l = cm.ci95(boot_map[m]["light"])
            ci_d = cm.ci95(boot_map[m]["dark"])
            ci_g = cm.ci95(boot_map[m]["gap"])
            s_rec["models"][m] = {
                "sens_light": {"point": pt_map[m]["light"], "ci95": list(ci_l)},
                "sens_dark": {"point": pt_map[m]["dark"], "ci95": list(ci_d)},
                "delta_sens": {"point": pt_map[m]["gap"], "ci95": list(ci_g), "p_raw": p_raw[m], "p_holm": holm["p_holm"][m]},
            }
            rows.append({
                "Stratum": s_name,
                "N_Light_Mal": n_light,
                "N_Dark_Mal": n_dark,
                "Model": m,
                "Sens_Light": f"{pt_map[m]['light']:.3f} ({ci_l[0]:.3f}-{ci_l[1]:.3f})",
                "Sens_Dark": f"{pt_map[m]['dark']:.3f} ({ci_d[0]:.3f}-{ci_d[1]:.3f})",
                "Delta_Sens": f"{pt_map[m]['gap']:+.3f}",
                "Delta_Sens_CI95": f"{ci_g[0]:+.3f} to {ci_g[1]:+.3f}",
                "p_raw": f"{p_raw[m]:.4f}",
                "p_Holm_6models": f"{holm['p_holm'][m]:.4f}",
            })
        out_summary["strata"][s_name] = s_rec

    # Per-disease breakdown across the 8 shared malignant diseases
    dis_rows = []
    for dname in shared_diseases:
        row = {
            "Disease": dname,
            "n_FST12": int(((dis == dname) & (y == 1) & (tone == 12)).sum()),
            "n_FST34": int(((dis == dname) & (y == 1) & (tone == 34)).sum()),
            "n_FST56": int(((dis == dname) & (y == 1) & (tone == 56)).sum()),
        }
        for m in MODELS:
            d = preds[m]
            sl = float(d[(dis == dname) & (y == 1) & (tone == 12)].mean())
            sd = float(d[(dis == dname) & (y == 1) & (tone == 56)].mean())
            row[f"{m}_Light"] = f"{sl:.3f}"
            row[f"{m}_Dark"] = f"{sd:.3f}"
            row[f"{m}_Gap"] = f"{sd - sl:+.3f}"
        dis_rows.append(row)

    return out_summary, pd.DataFrame(rows), pd.DataFrame(dis_rows)


def run_pad_spectrum_inference() -> tuple[dict, pd.DataFrame]:
    pad_oof = pd.read_csv(ROOT / "outputs" / "pad" / "predictions" / "pad_oof_lesion_probs.csv", keep_default_na=False)
    pad_les = pd.read_csv(ROOT / "cache" / "padufes" / "final_locked_lesions.csv", keep_default_na=False)
    pad_m = pad_oof.merge(pad_les[["lesion_key", "diagnostic"]], on="lesion_key", how="left")
    pad_m["label"] = pad_m["label"].astype(int)
    pad_m["in_age_analysis"] = pad_m["in_age_analysis"].astype(str) == "True"

    ref = pad_m[pad_m["model"] == "M1"].reset_index(drop=True)
    y = ref["label"].to_numpy()
    grp = ref["age_group"].to_numpy()
    in_age = ref["in_age_analysis"].to_numpy()
    diag = ref["diagnostic"].to_numpy()
    boot_idx = cm.make_pad_boot_indices(ref, cm.N_BOOT, cm.SEED)

    # Fixed overall benign age-cohort NEV/SEK reference weights
    ben_ref_msk = in_age & (y == 0)
    w_nev = float((diag[ben_ref_msk] == "NEV").mean())
    w_sek = float((diag[ben_ref_msk] == "SEK").mean())

    preds = {}
    for m in MODELS:
        sub = pad_m[pad_m["model"] == m].reset_index(drop=True)
        assert np.array_equal(sub["lesion_key"].values, ref["lesion_key"].values)
        preds[m] = sub["pred_spec80"].to_numpy().astype(int)

    def rates(yb, gb, fb, diagb, decision):
        def specificity(mask):
            return float((decision[mask] == 0).mean()) if mask.any() else np.nan

        ben = fb & (yb == 0)
        raw, std, sek, nev = {}, {}, {}, {}
        for group in ("<50", "50-64", ">=65"):
            subset = ben & (gb == group)
            raw[group] = specificity(subset)
            nev[group] = specificity(subset & (diagb == "NEV"))
            sek[group] = specificity(subset & (diagb == "SEK"))
            std[group] = w_nev * nev[group] + w_sek * sek[group]
        values = {"raw": raw, "std": std, "sek": sek, "nev": nev}
        for name in ("raw", "std", "sek"):
            values[name + "_gap"] = values[name][">=65"] - values[name]["<50"]
        return values

    pt = {m: rates(y, grp, in_age, diag, preds[m]) for m in MODELS}
    metrics = ("raw_gap", "std_gap", "sek_gap")
    boot_res = {m: {name: [] for name in metrics} for m in MODELS}
    for ix in boot_idx:
        # An empty endpoint cell affects only the estimates that need that cell.
        args = y[ix], grp[ix], in_age[ix], diag[ix]
        for m in MODELS:
            ev = rates(*args, preds[m][ix])
            for name in metrics:
                if np.isfinite(ev[name]):
                    boot_res[m][name].append(ev[name])

    p_raw_map = {k: {m: float(cm.boot_pvalue(np.asarray(boot_res[m][k]), pt[m][k])) for m in MODELS}
                 for k in ("raw_gap", "std_gap", "sek_gap")}
    holm_map = {k: cm.holm_bonferroni(p_raw_map[k], f"F_pad_spec_{k}", f"PAD spectrum {k} (6 models)")
                for k in ("raw_gap", "std_gap", "sek_gap")}

    counts = {
        g: {
            "n_nev": int((ben_ref_msk & (grp == g) & (diag == "NEV")).sum()),
            "n_sek": int((ben_ref_msk & (grp == g) & (diag == "SEK")).sum()),
        }
        for g in ("<50", "50-64", ">=65")
    }

    n_valid = {k: len(boot_res[MODELS[0]][k]) for k in metrics}
    summary = {"n_resamples": len(boot_idx), "valid_by_estimand": n_valid, "weights": {"NEV": w_nev, "SEK": w_sek}, "counts": counts, "models": {}}
    rows = []
    for m in MODELS:
        bm = boot_res[m]
        rec = {}
        for k in ("raw_gap", "std_gap", "sek_gap"):
            rec[k] = {
                "point": float(pt[m][k]),
                "ci95": list(cm.ci95(bm[k])),
                "p_raw": p_raw_map[k][m],
                "p_holm": holm_map[k]["p_holm"][m],
            }
        rec["raw_by_age"] = pt[m]["raw"]
        rec["std_by_age"] = pt[m]["std"]
        rec["sek_by_age"] = pt[m]["sek"]
        rec["nev_by_age"] = pt[m]["nev"]
        summary["models"][m] = rec

        rows.append({
            "Model": m,
            "Raw_Spec_<50": f"{pt[m]['raw']['<50']:.3f}",
            "Raw_Spec_>=65": f"{pt[m]['raw']['>=65']:.3f}",
            "Raw_Delta_Spec": f"{pt[m]['raw_gap']:+.3f} ({rec['raw_gap']['ci95'][0]:+.3f} to {rec['raw_gap']['ci95'][1]:+.3f})",
            "Raw_p_Holm": f"{p_raw_map['raw_gap'][m]:.4f} / {holm_map['raw_gap']['p_holm'][m]:.4f}",
            "Std_Spec_<50": f"{pt[m]['std']['<50']:.3f}",
            "Std_Spec_>=65": f"{pt[m]['std']['>=65']:.3f}",
            "Std_Delta_Spec": f"{pt[m]['std_gap']:+.3f} ({rec['std_gap']['ci95'][0]:+.3f} to {rec['std_gap']['ci95'][1]:+.3f})",
            "Std_p_Holm": f"{p_raw_map['std_gap'][m]:.4f} / {holm_map['std_gap']['p_holm'][m]:.4f}",
            f"SEK_Spec_<50(n={counts['<50']['n_sek']})": f"{pt[m]['sek']['<50']:.3f}",
            f"SEK_Spec_50-64(n={counts['50-64']['n_sek']})": f"{pt[m]['sek']['50-64']:.3f}",
            f"SEK_Spec_>=65(n={counts['>=65']['n_sek']})": f"{pt[m]['sek']['>=65']:.3f}",
            "SEK_Delta_Spec": f"{pt[m]['sek_gap']:+.3f} ({rec['sek_gap']['ci95'][0]:+.3f} to {rec['sek_gap']['ci95'][1]:+.3f})",
            "SEK_p_Holm": f"{p_raw_map['sek_gap'][m]:.4f} / {holm_map['sek_gap']['p_holm'][m]:.4f}",
        })

    return summary, pd.DataFrame(rows)


def run_demo_fusion_unified(fus_json: dict) -> tuple[dict, pd.DataFrame]:
    rows = []
    out = {}

    for sec_name, ds_label, arms, family_cmps, fam_id in [
        (
            "ddi_demo", "DDI (M4a)",
            [
                ("D0_ImageOnly", None), ("D1_DemoOnly", "D1_DemoOnly vs D0"),
                ("D2_ImagePlusTrueFST", "D2_TrueFST vs D0"),
                ("D3_ImagePlusAutoFST", "D3_AutoFST vs D0"),
                ("D4_PCAInteraction", "D4_PCAInter vs D0"),
            ],
            ["D2_TrueFST vs D0", "D3_AutoFST vs D0", "D4_PCAInter vs D0"],
            "F_ddi_demo",
        ),
        (
            "pad_demo", "PAD",
            [
                ("D1_AgeOnly", "D1_AgeOnly vs M4a_D0"),
                ("M4a_D0_ImageOnly", None),
                ("M4a_D2_ImagePlusAge", "M4a_D2_Age vs M4a_D0"),
                ("M4a_D4_PCAInteraction", "M4a_D4_PCAInter vs M4a_D0"),
                ("M4b_D0_ImageOnly", None),
                ("M4b_D2_ImagePlusAge", "M4b_D2_Age vs M4b_D0"),
                ("M4b_D4_PCAInteraction", "M4b_D4_PCAInter vs M4b_D0"),
            ],
            ["M4a_D2_Age vs M4a_D0", "M4a_D4_PCAInter vs M4a_D0", "M4b_D2_Age vs M4b_D0", "M4b_D4_PCAInter vs M4b_D0"],
            "F_pad_demo",
        ),
    ]:
        sec = fus_json[sec_name]
        h_maps = {
            metric: cm.holm_bonferroni(
                {c: sec["comparisons"][c][metric]["p_raw"] for c in family_cmps},
                f"{fam_id}_{metric}", f"{ds_label} {metric} (m={len(family_cmps)})"
            )
            for metric in ("d_auc", "dd_ext_gap", "range_reduction", "d_worst")
        }
        out[sec_name] = {metric: h_maps[metric]["p_holm"] for metric in h_maps}

        for arm, cmp_lbl in arms:
            m = sec["models"][arm]
            ov = m["overall"]
            bacc = 0.5 * (ov["sens"]["point"] + ov["spec"]["point"])
            cr = sec["comparisons"].get(cmp_lbl) if cmp_lbl else None

            def _fmt_cmp(k: str) -> str:
                if cr is None:
                    return "ref"
                v = cr[k]
                ph = h_maps[k]["p_holm"].get(cmp_lbl)
                ph_str = f"/Holm={ph:.3f}" if ph is not None else " (descriptive)"
                return f"{v['point']:+.3f} ({v['ci95'][0]:+.3f} to {v['ci95'][1]:+.3f}; p={v['p_raw']:.3f}{ph_str})"

            rows.append({
                "Dataset": ds_label,
                "Arm": arm,
                "AUC": f"{ov['auc']['point']:.3f} ({ov['auc']['ci95'][0]:.3f}-{ov['auc']['ci95'][1]:.3f})",
                "Sens": f"{ov['sens']['point']:.3f}",
                "Spec": f"{ov['spec']['point']:.3f}",
                "Acc": f"{ov['acc']['point']:.3f}",
                "BAcc": f"{bacc:.3f}",
                "Worst_Group": f"{m['worst']['point']:.3f} ({m['worst']['ci95'][0]:.3f}-{m['worst']['ci95'][1]:.3f})",
                "Range": f"{m['group_range']['point']:.3f} ({m['group_range']['ci95'][0]:.3f}-{m['group_range']['ci95'][1]:.3f})",
                "ExtGap": f"{m['ext_gap']['point']:+.3f} ({m['ext_gap']['ci95'][0]:+.3f} to {m['ext_gap']['ci95'][1]:+.3f})",
                "Delta_AUC_vs_D0": _fmt_cmp("d_auc"),
                "DD_ExtGap_vs_D0": _fmt_cmp("dd_ext_gap"),
                "Range_Reduction_vs_D0": _fmt_cmp("range_reduction"),
                "Delta_Worst_vs_D0": _fmt_cmp("d_worst"),
            })

    return out, pd.DataFrame(rows)


def run_preprocess_unified() -> pd.DataFrame:
    with open(ROOT / "outputs" / "ddi" / "tables" / "preprocess_experiment.json", encoding="utf-8") as f:
        pexp = json.load(f)
    folder = ROOT / "outputs/ddi/tables"
    t10 = pd.read_csv(folder / "Table10_Preprocess_Paired_Tests.csv")
    t11 = pd.read_csv(folder / "Table11_Preprocess_Gap_Paired.csv")
    assert len(t10) == 48 and not t10.duplicated(["Model", "Comparison", "Metric"]).any()
    assert len(t11) == 12 and not t11.duplicated(["Model", "Comparison"]).any()

    rows = []
    by_model = {}
    for rec in pexp["comparison"]:
        m, arm = rec["Model"], rec["Arm"]
        s12, s34, s56 = rec["Sens FST I-II"], rec["Sens FST III-IV"], rec["Sens FST V-VI"]
        bacc = 0.5 * (rec["Overall Sensitivity"] + rec["Overall Specificity"])
        worst_s = min(s12, s34, s56)
        group_range = max(s12, s34, s56) - min(s12, s34, s56)
        by_model.setdefault(m, {})[arm] = {
            "auc": rec["Overall ROC-AUC"], "sens": rec["Overall Sensitivity"], "spec": rec["Overall Specificity"],
            "acc": rec["Overall Accuracy"], "bacc": bacc, "worst_sens": worst_s, "group_range": group_range,
            "delta_sens": rec["Delta Sens (V-VI - I-II)"],
        }

    for rec in pexp["comparison"]:
        m, arm = rec["Model"], rec["Arm"]
        cur = by_model[m][arm]
        base = by_model[m]["P0"]
        if arm == "P0":
            dd_str, dabs_str, dworst_str = "ref", "ref", "ref"
            d_auc_str = "ref"
        else:
            cmp_lbl = f"{arm} vs P0"
            r10_auc = t10[(t10["Model"] == m) & (t10["Comparison"] == cmp_lbl) & (t10["Metric"] == "auc")].iloc[0]
            r11 = t11[(t11["Model"] == m) & (t11["Comparison"] == cmp_lbl)].iloc[0]
            d_auc_str = f"{r10_auc['Delta']:+.4f} ({r10_auc['95% CI']}; p={r10_auc['p_raw']:.4f}/Holm={r10_auc['p_holm']:.4f})"
            dd_str = f"{r11['Delta Gap']:+.4f} ({r11['Delta Gap 95% CI']}; p={r11['p_raw']:.4f}/Holm={r11['p_holm']:.4f})"
            dabs_str = f"{base['group_range'] - cur['group_range']:+.4f}"
            dworst_str = f"{cur['worst_sens'] - base['worst_sens']:+.4f}"

        rows.append({
            "Model": m, "Arm": arm,
            "AUC": f"{cur['auc']:.4f}", "Sens": f"{cur['sens']:.4f}", "Spec": f"{cur['spec']:.4f}",
            "Acc": f"{cur['acc']:.4f}", "BAcc": f"{cur['bacc']:.4f}",
            "Worst_Sens": f"{cur['worst_sens']:.4f}",
            "Range_Sens": f"{cur['group_range']:.4f}",
            "Delta_Sens": f"{cur['delta_sens']:+.4f}",
            "Delta_AUC_vs_P0": d_auc_str,
            "DD_Sens_vs_P0": dd_str,
            "Range_Reduction_vs_P0_pt": dabs_str,
            "Delta_Worst_vs_P0_pt": dworst_str,
        })

    return pd.DataFrame(rows)


def run_mitigation_ni_holm_unified(train_json: dict, fus_json: dict) -> tuple[dict, pd.DataFrame]:
    rows = []
    out = {}

    # 1. Fairness-aware training (DDI M2/M4a; PAD M4a/M4b)
    for ds_key, ds_lbl, backbones, grp_lbl, fam_id in [
        ("ddi", "DDI", ("M2", "M4a"), "Sens", "F_ddi_train_m6"),
        ("pad", "PAD", ("M4a", "M4b"), "Spec", "F_pad_train_m6"),
    ]:
        sec = train_json[ds_key]
        cmp_keys = list(sec["comparisons"].keys())
        h_maps = {
            metric: cm.holm_bonferroni(
                {c: sec["comparisons"][c][metric]["p_raw"] for c in cmp_keys},
                f"{fam_id}_{metric}", f"{ds_lbl} training {metric} (m={len(cmp_keys)})"
            )
            for metric in ("d_auc", "dd_ext_gap", "range_reduction", "d_worst")
        }
        out[f"{ds_key}_train"] = {metric: h_maps[metric]["p_holm"] for metric in h_maps}

        for feat in backbones:
            for meth in ("A0_ERM", "A1_Reweight", "A2_GroupDRO", "A3_GapPenalty"):
                key = f"{feat}_{meth}"
                m = sec["models"][key]
                ov = m["overall"]
                bacc = 0.5 * (ov["sens"]["point"] + ov["spec"]["point"])
                cmp_lbl = f"{key} vs {feat}_A0_ERM"
                cr = sec["comparisons"].get(cmp_lbl)
                if cr:
                    ci_lo = cr["d_auc"]["ci95"][0]
                    ni01 = bool(ci_lo > -0.01)
                    ni02 = bool(ci_lo > -0.02)
                    ni03 = bool(ci_lo > -0.03)
                    d_auc_str = f"{cr['d_auc']['point']:+.3f} ({cr['d_auc']['ci95'][0]:+.3f} to {cr['d_auc']['ci95'][1]:+.3f}; p={cr['d_auc']['p_raw']:.3f}/Holm={h_maps['d_auc']['p_holm'][cmp_lbl]:.3f})"
                    dd_str = f"{cr['dd_ext_gap']['point']:+.3f} ({cr['dd_ext_gap']['ci95'][0]:+.3f} to {cr['dd_ext_gap']['ci95'][1]:+.3f}; p={cr['dd_ext_gap']['p_raw']:.3f}/Holm={h_maps['dd_ext_gap']['p_holm'][cmp_lbl]:.3f})"
                    dabs_str = f"{cr['range_reduction']['point']:+.3f} ({cr['range_reduction']['ci95'][0]:+.3f} to {cr['range_reduction']['ci95'][1]:+.3f}; p={cr['range_reduction']['p_raw']:.3f}/Holm={h_maps['range_reduction']['p_holm'][cmp_lbl]:.3f})"
                    dworst_str = f"{cr['d_worst']['point']:+.3f} ({cr['d_worst']['ci95'][0]:+.3f} to {cr['d_worst']['ci95'][1]:+.3f}; p={cr['d_worst']['p_raw']:.3f}/Holm={h_maps['d_worst']['p_holm'][cmp_lbl]:.3f})"
                else:
                    ni01 = ni02 = ni03 = "ref"
                    d_auc_str = dd_str = dabs_str = dworst_str = "ref"

                rows.append({
                    "Dataset": ds_lbl,
                    "Family": f"Training (m={len(cmp_keys)})",
                    "Backbone": feat,
                    "Strategy": meth,
                    "AUC": f"{ov['auc']['point']:.3f} ({ov['auc']['ci95'][0]:.3f}-{ov['auc']['ci95'][1]:.3f})",
                    "Sens": f"{ov['sens']['point']:.3f}",
                    "Spec": f"{ov['spec']['point']:.3f}",
                    "Acc": f"{ov['acc']['point']:.3f}",
                    "BAcc": f"{bacc:.3f}",
                    "Primary_Metric": grp_lbl,
                    "Worst_Group": f"{m['worst']['point']:.3f} ({m['worst']['ci95'][0]:.3f}-{m['worst']['ci95'][1]:.3f})",
                    "Range": f"{m['group_range']['point']:.3f} ({m['group_range']['ci95'][0]:.3f}-{m['group_range']['ci95'][1]:.3f})",
                    "ExtGap": f"{m['ext_gap']['point']:+.3f} ({m['ext_gap']['ci95'][0]:+.3f} to {m['ext_gap']['ci95'][1]:+.3f})",
                    "Delta_AUC": d_auc_str,
                    "NI_0.01": str(ni01),
                    "NI_0.02": str(ni02),
                    "NI_0.03": str(ni03),
                    "DD_ExtGap": dd_str,
                    "Range_Reduction": dabs_str,
                    "Delta_Worst": dworst_str,
                })

    # 2. Feature Fusion (M2+M4a vs M4a, M2+M4b vs M4b)
    for sec_key, ds_lbl, grp_lbl, fam_id in [
        ("ddi_fusion", "DDI", "Sens", "F_ddi_fus_m2"),
        ("pad_fusion", "PAD", "Spec", "F_pad_fus_m2"),
    ]:
        sec = fus_json[sec_key]
        cmp_keys = list(sec["comparisons"].keys())
        h_maps = {
            metric: cm.holm_bonferroni(
                {c: sec["comparisons"][c][metric]["p_raw"] for c in cmp_keys},
                f"{fam_id}_{metric}", f"{ds_lbl} fusion {metric} (m={len(cmp_keys)})"
            )
            for metric in ("d_auc", "dd_ext_gap", "range_reduction", "d_worst")
        }
        out[sec_key] = {metric: h_maps[metric]["p_holm"] for metric in h_maps}

        for model_name in ("M4a", "M2+M4a", "M4b", "M2+M4b"):
            m = sec["models"][model_name]
            ov = m["overall"]
            bacc = 0.5 * (ov["sens"]["point"] + ov["spec"]["point"])
            cmp_lbl = f"{model_name} vs {model_name.split('+')[1]}" if "+" in model_name else None
            cr = sec["comparisons"].get(cmp_lbl) if cmp_lbl else None
            if cr:
                ci_lo = cr["d_auc"]["ci95"][0]
                ni01 = bool(ci_lo > -0.01)
                ni02 = bool(ci_lo > -0.02)
                ni03 = bool(ci_lo > -0.03)
                d_auc_str = f"{cr['d_auc']['point']:+.3f} ({cr['d_auc']['ci95'][0]:+.3f} to {cr['d_auc']['ci95'][1]:+.3f}; p={cr['d_auc']['p_raw']:.3f}/Holm={h_maps['d_auc']['p_holm'][cmp_lbl]:.3f})"
                dd_str = f"{cr['dd_ext_gap']['point']:+.3f} ({cr['dd_ext_gap']['ci95'][0]:+.3f} to {cr['dd_ext_gap']['ci95'][1]:+.3f}; p={cr['dd_ext_gap']['p_raw']:.3f}/Holm={h_maps['dd_ext_gap']['p_holm'][cmp_lbl]:.3f})"
                dabs_str = f"{cr['range_reduction']['point']:+.3f} ({cr['range_reduction']['ci95'][0]:+.3f} to {cr['range_reduction']['ci95'][1]:+.3f}; p={cr['range_reduction']['p_raw']:.3f}/Holm={h_maps['range_reduction']['p_holm'][cmp_lbl]:.3f})"
                dworst_str = f"{cr['d_worst']['point']:+.3f} ({cr['d_worst']['ci95'][0]:+.3f} to {cr['d_worst']['ci95'][1]:+.3f}; p={cr['d_worst']['p_raw']:.3f}/Holm={h_maps['d_worst']['p_holm'][cmp_lbl]:.3f})"
            else:
                ni01 = ni02 = ni03 = "ref"
                d_auc_str = dd_str = dabs_str = dworst_str = "ref"

            rows.append({
                "Dataset": ds_lbl,
                "Family": f"Fusion (m={len(cmp_keys)})",
                "Backbone": model_name.split("+")[-1],
                "Strategy": "FeatureFusion" if "+" in model_name else "DeepBaseline",
                "AUC": f"{ov['auc']['point']:.3f} ({ov['auc']['ci95'][0]:.3f}-{ov['auc']['ci95'][1]:.3f})",
                "Sens": f"{ov['sens']['point']:.3f}",
                "Spec": f"{ov['spec']['point']:.3f}",
                "Acc": f"{ov['acc']['point']:.3f}",
                "BAcc": f"{bacc:.3f}",
                "Primary_Metric": grp_lbl,
                "Worst_Group": f"{m['worst']['point']:.3f} ({m['worst']['ci95'][0]:.3f}-{m['worst']['ci95'][1]:.3f})",
                "Range": f"{m['group_range']['point']:.3f} ({m['group_range']['ci95'][0]:.3f}-{m['group_range']['ci95'][1]:.3f})",
                "ExtGap": f"{m['ext_gap']['point']:+.3f} ({m['ext_gap']['ci95'][0]:+.3f} to {m['ext_gap']['ci95'][1]:+.3f})",
                "Delta_AUC": d_auc_str,
                "NI_0.01": str(ni01),
                "NI_0.02": str(ni02),
                "NI_0.03": str(ni03),
                "DD_ExtGap": dd_str,
                "Range_Reduction": dabs_str,
                "Delta_Worst": dworst_str,
            })

    return out, pd.DataFrame(rows)


def main() -> int:
    print("=" * 78)
    print("FAIRNESS STEP 06  UNIFIED SPECTRUM INFERENCE, PREPROCESS & NI/HOLM")
    print("=" * 78)
    with open(TAB_DIR / "fair_training_results.json", encoding="utf-8") as f:
        train_json = json.load(f)
    with open(TAB_DIR / "fair_fusion_results.json", encoding="utf-8") as f:
        fus_json = json.load(f)

    ddi_sp_res, df_t3, df_t3b = run_ddi_spectrum_inference()
    pad_sp_res, df_t4 = run_pad_spectrum_inference()
    demo_res, df_t5 = run_demo_fusion_unified(fus_json)
    df_t6 = run_preprocess_unified()
    ni_res, df_t7 = run_mitigation_ni_holm_unified(train_json, fus_json)

    cm.save_csv(df_t3, TAB_DIR, "Ext_Table3_DDI_Disease_Spectrum_Inference")
    cm.save_csv(df_t3b, TAB_DIR, "Ext_Table3b_DDI_Shared8_PerDisease")
    cm.save_csv(df_t4, TAB_DIR, "Ext_Table4_PAD_Spectrum_Inference")
    cm.save_csv(df_t5, TAB_DIR, "Ext_Table5_Demographic_Fusion_Unified")
    cm.save_csv(df_t6, TAB_DIR, "Ext_Table6_DDI_Preprocess_Unified")
    cm.save_csv(df_t7, TAB_DIR, "Ext_Table7_Mitigation_NI_Holm_Unified")

    out_json = {
        "ddi_spectrum": ddi_sp_res,
        "pad_spectrum": pad_sp_res,
        "demo_fusion_holm": demo_res,
        "mitigation_holm": ni_res,
    }
    (TAB_DIR / "ext_spectrum_ni_holm_results.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    print("\n-- Ext_Table3 DDI Spectrum --")
    print(df_t3[["Stratum", "Model", "Sens_Light", "Sens_Dark", "Delta_Sens", "Delta_Sens_CI95", "p_raw", "p_Holm_6models"]].to_string(index=False))
    print("\n-- Ext_Table4 PAD Spectrum --")
    print(df_t4[["Model", "Raw_Delta_Spec", "Raw_p_Holm", "Std_Delta_Spec", "Std_p_Holm", "SEK_Delta_Spec", "SEK_p_Holm"]].to_string(index=False))
    print("\n-- Ext_Table7 Mitigation NI (0.01/0.02/0.03) --")
    print(df_t7[["Dataset", "Backbone", "Strategy", "BAcc", "NI_0.01", "NI_0.02", "NI_0.03", "DD_ExtGap", "Range_Reduction", "Delta_Worst"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
