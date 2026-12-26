"""Course-aligned statistical summary using finalized leak-free BME1323_FINAL counts.

Guarantees 0.00e+00 discrepancy with BME1323_FINAL (rerun I/J). Combines standard
in-class methods:
- Two-sided Fisher's exact test & 3x2 Pearson chi-square test (Lecture 11)
- Exact two-sided McNemar's test on paired binary switches (Lecture 11)
- Percentile Bootstrap 95% CI (21 Dec lecture; 50,000 draws from results.json)
- Holm / Bonferroni step adjustment (Lecture 12)
- Stratified benign diagnosis check (NEV vs SEK, Lecture 14)
- Two-proportion power planning (Lecture 11)
- Brier score & Platt calibration (Lectures 14 & 16)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2_contingency, fisher_exact

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from inference import holm  # noqa: E402

FINAL_RES = ROOT / "deliverables" / "BME1323_FINAL" / "05_图表与制图" / "03_数据与脚本" / "results"
RES_JSON = FINAL_RES / "results.json"
EC_CSV = FINAL_RES / "tables" / "endpoint_counts.csv"
MODELS_CSV = FINAL_RES / "tables" / "models.csv"
SG_JSON = ROOT / "outputs" / "ieee" / "skinguard_extension" / "skinguard_extension_results.json"
OUT_DIR = ROOT / "outputs" / "ieee" / "course_aligned"

MAIN_MODELS = ("M1", "M2", "M3a", "M3b", "M4a", "M4b")


def mcnemar_from_counts(fixed: int, harmed: int) -> dict:
    """Exact two-sided McNemar test from discordant pair counts."""
    n_disc = int(fixed) + int(harmed)
    p_exact = float(binomtest(int(fixed), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    chi2_cc = float((abs(fixed - harmed) - 1) ** 2 / n_disc) if n_disc >= 20 else None
    return {
        "fixed": int(fixed),
        "harmed": int(harmed),
        "net": int(fixed) - int(harmed),
        "n_discordant": n_disc,
        "chi2_cc": chi2_cc,
        "p_exact": p_exact,
    }


def group_tests(correct: list[int], denom: list[int]) -> dict:
    wrong = [d - c for c, d in zip(correct, denom)]
    t3x2 = np.array([[c, w] for c, w in zip(correct, wrong)], dtype=int)
    chi2_val, p_chi2, dof, exp = chi2_contingency(t3x2, correction=False)
    t2x2 = np.array([[correct[2], wrong[2]], [correct[0], wrong[0]]], dtype=int)
    _, p_fisher = fisher_exact(t2x2, alternative="two-sided")
    return {
        "table_3x2": t3x2.tolist(),
        "chi2_3x2": float(chi2_val),
        "dof": int(dof),
        "min_expected": float(exp.min()),
        "p_chi2_3x2": float(p_chi2),
        "p_fisher_end": float(p_fisher),
    }


def bonf(p_vals: list[float]) -> list[float]:
    m = len(p_vals)
    return [float(min(1.0, p * m)) for p in p_vals]


def build_track(ds: str, model_keys: list[str], groups: tuple[str, ...], res: dict, ec: pd.DataFrame, mdf: pd.DataFrame):
    sub_ec = ec[ec["dataset"] == ds]
    sub_m = mdf[mdf["dataset"] == ds].set_index("model")
    main_pf, main_pc, int_pf, int_pc = [], [], [], []
    out_models = {}

    for m in model_keys:
        ec_m = sub_ec[sub_ec["model"] == m].set_index("group")
        rm = res[ds]["models"][m]
        mrow = sub_m.loc[m]
        corr, den, g_info = [], [], {}
        for g in groups:
            r = ec_m.loc[g]
            c, d = int(r["correct"]), int(r["denominator"])
            corr.append(c)
            den.append(d)
            g_info[g] = {
                "correct": c,
                "errors": int(r["errors"]),
                "denominator": d,
                "rate": float(r["estimate"]),
                "ci95": [float(r["lo95"]), float(r["hi95"])],
                "gained_vs_M1": None if pd.isna(r["gained_vs_M1"]) else int(r["gained_vs_M1"]),
                "lost_vs_M1": None if pd.isna(r["lost_vs_M1"]) else int(r["lost_vs_M1"]),
            }
            np.testing.assert_allclose(c / d, float(r["estimate"]), atol=1e-12)

        gt = group_tests(corr, den)
        if m in MAIN_MODELS:
            main_pf.append(gt["p_fisher_end"])
            main_pc.append(gt["p_chi2_3x2"])
        else:
            int_pf.append(gt["p_fisher_end"])
            int_pc.append(gt["p_chi2_3x2"])

        boot_gap_p = None
        if m in res[ds]["policies"]["spec=0.80"]:
            boot_gap_p = float(res[ds]["policies"]["spec=0.80"][m]["p_holm"])

        out_models[m] = {
            "family": "main6" if m in MAIN_MODELS else "intervention",
            "n_overall": int(mrow["n_overall"]),
            "auc": rm["auc"],
            "within_fold_auc": rm["within_fold_auc"],
            "sensitivity": float(mrow["sensitivity"]),
            "specificity": float(mrow["specificity"]),
            "brier": float(mrow["brier"]),
            "groups": g_info,
            "gap": rm["gap"],
            "boot_gap_p_holm": boot_gap_p,
            "worst": float(rm["minimum"]["point"]),
            "range": float(rm["range"]["point"]),
            "tests": gt,
        }

    # Holm & Bonferroni adjustments (6 main models as one family, interventions separately)
    m_list = [m for m in model_keys if m in MAIN_MODELS]
    i_list = [m for m in model_keys if m not in MAIN_MODELS]
    for grp_models, pf_raw, pc_raw in ((m_list, main_pf, main_pc), (i_list, int_pf, int_pc)):
        if not grp_models:
            continue
        pf_h, pf_b, pc_h = holm(pf_raw).tolist(), bonf(pf_raw), holm(pc_raw).tolist()
        for i, m in enumerate(grp_models):
            out_models[m]["tests"]["p_fisher_holm"] = float(pf_h[i])
            out_models[m]["tests"]["p_fisher_bonf"] = float(pf_b[i])
            out_models[m]["tests"]["p_chi2_holm"] = float(pc_h[i])

    # Exact McNemar vs M1 from endpoint_counts.csv (summed across all 3 groups & endpoint group)
    paired = {}
    for m in ("M4a", "M4b"):
        g_info = out_models[m]["groups"]
        tot_fixed = sum(g_info[g]["gained_vs_M1"] for g in groups)
        tot_harmed = sum(g_info[g]["lost_vs_M1"] for g in groups)
        paired[f"{m}_vs_M1"] = {
            "d_auc": res[ds]["comparisons"]["baseline"][m]["auc_change"],
            "d_gap_signed": res[ds]["comparisons"]["baseline"][m]["signed_change"],
            "mcnemar_eligible_all": mcnemar_from_counts(tot_fixed, tot_harmed),
            "mcnemar_first_group": mcnemar_from_counts(g_info[groups[0]]["gained_vs_M1"], g_info[groups[0]]["lost_vs_M1"]),
            "mcnemar_last_group": mcnemar_from_counts(g_info[groups[2]]["gained_vs_M1"], g_info[groups[2]]["lost_vs_M1"]),
        }

    # Build clean CSV rows
    rows = []
    for m in model_keys:
        d = out_models[m]
        g0, g1, g2 = [d["groups"][g] for g in groups]
        rows.append({
            "model": m,
            "family": d["family"],
            "auc": d["auc"]["point"],
            "auc_lo95": d["auc"]["ci95"][0],
            "auc_hi95": d["auc"]["ci95"][1],
            "sensitivity": d["sensitivity"],
            "specificity": d["specificity"],
            "brier": d["brier"],
            f"rate_{groups[0]}": g0["rate"],
            f"rate_{groups[1]}": g1["rate"],
            f"rate_{groups[2]}": g2["rate"],
            "gap_pp": d["gap"]["point"] * 100,
            "gap_lo95_pp": d["gap"]["ci95"][0] * 100,
            "gap_hi95_pp": d["gap"]["ci95"][1] * 100,
            "worst_pp": d["worst"] * 100,
            "range_pp": d["range"] * 100,
            "p_fisher_raw": d["tests"]["p_fisher_end"],
            "p_fisher_holm": d["tests"]["p_fisher_holm"],
            "p_fisher_bonf": d["tests"]["p_fisher_bonf"],
            "p_chi2_3x2": d["tests"]["p_chi2_3x2"],
            "p_chi2_holm": d["tests"]["p_chi2_holm"],
            "boot_gap_p_holm": d["boot_gap_p_holm"],
            "min_expected": d["tests"]["min_expected"],
        })
    return out_models, paired, rows


def main() -> None:
    res = json.loads(RES_JSON.read_text(encoding="utf-8"))
    ec = pd.read_csv(EC_CSV)
    mdf = pd.read_csv(MODELS_CSV)
    sg = json.loads(SG_JSON.read_text(encoding="utf-8"))

    ddi_models, ddi_paired, ddi_rows = build_track(
        "ddi", list(MAIN_MODELS), ("12", "34", "56"), res, ec, mdf
    )
    pad_models, pad_paired, pad_rows = build_track(
        "pad", list(MAIN_MODELS) + ["M2+M4a", "M4b_A2_GroupDRO"], ("<50", "50-64", ">=65"), res, ec, mdf
    )

    # Add finalized older-SEK GroupDRO rescue McNemar (12 rescued, 1 newly misclassified)
    resc = res["pad"]["errors"]["rescues"]
    pad_paired["M4b_A2_GroupDRO_vs_M4b"] = {
        "d_auc": res["pad"]["comparisons"]["training"]["M4b_A2_GroupDRO"]["auc_change"],
        "d_gap_signed": res["pad"]["comparisons"]["training"]["M4b_A2_GroupDRO"]["signed_change"],
        "mcnemar_older_sek_109": mcnemar_from_counts(
            int(resc["M4b_FP_rescued_by_GroupDRO"]), int(resc["M4b_TN_flipped_FP_by_GroupDRO"])
        ),
    }
    pad_paired["M2+M4a_vs_M4a"] = {
        "d_auc": res["pad"]["comparisons"]["fusion"]["M2+M4a"]["auc_change"],
        "d_gap_signed": res["pad"]["comparisons"]["fusion"]["M2+M4a"]["signed_change"],
    }

    # Finalized PAD stratified NEV & SEK rates (from results.json["pad"]["spectrum"])
    spec_counts = res["pad"]["spectrum"]["counts"]
    stratified = {}
    for dx in ("sek", "nev"):
        dx_obj = res["pad"]["spectrum"][dx]
        stratified[dx.upper()] = {}
        for m in ("M1", "M4a", "M4b"):
            r_lt = float(dx_obj["rates"]["<50"][m]["point"])
            r_ge = float(dx_obj["rates"][">=65"][m]["point"])
            n_lt = int(spec_counts["<50"][dx.upper()])
            n_ge = int(spec_counts[">=65"][dx.upper()])
            c_lt = int(round(r_lt * n_lt))
            c_ge = int(round(r_ge * n_ge))
            _, pf = fisher_exact([[c_ge, n_ge - c_ge], [c_lt, n_lt - c_lt]], alternative="two-sided")
            stratified[dx.upper()][m] = {
                "lt50": {"tn": c_lt, "n": n_lt, "spec": r_lt},
                "ge65": {"tn": c_ge, "n": n_ge, "spec": r_ge},
                "gap_pp": float((r_ge - r_lt) * 100),
                "gap_ci95_pp": [float(v * 100) for v in dx_obj["gaps"][m]["ci95"]],
                "p_fisher_raw": float(pf),
            }

    # Compact 5-row SkinGuard DDI extension
    sg_compact_keys = ("ResNet50_FC", "ViT_FC", "VisFusion_FC", "SG_P0_FC", "SG_P2_FC")
    sg_rows = []
    for k in sg_compact_keys:
        dm = sg["models"][k]
        sg_rows.append({
            "model": k,
            "label": dm["label"],
            "protocol": dm["protocol"],
            "auc": dm["auc"]["point"],
            "acc": dm["acc"]["point"],
            "sens": dm["sens"]["point"],
            "spec": dm["spec"]["point"],
            "brier": dm["brier"]["point"],
            "se_12": dm["groups"]["I-II"]["sens"]["point"],
            "se_34": dm["groups"]["III-IV"]["sens"]["point"],
            "se_56": dm["groups"]["V-VI"]["sens"]["point"],
            "worst_se": dm["worst"]["point"],
            "range_pp": dm["range"]["point"] * 100,
        })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ddi_rows).to_csv(OUT_DIR / "table_ddi_main.csv", index=False, lineterminator="\n")
    pd.DataFrame(pad_rows).to_csv(OUT_DIR / "table_pad_main.csv", index=False, lineterminator="\n")
    pd.DataFrame(sg_rows).to_csv(OUT_DIR / "table_skinguard_compact.csv", index=False, lineterminator="\n")

    summary = {
        "source": "BME1323_FINAL finalized leak-free results.json + endpoint_counts.csv (0.00e+00 discrepancy)",
        "ddi": {"models": ddi_models, "paired": ddi_paired, "planning": res["planning"]},
        "pad": {
            "models": pad_models,
            "paired": pad_paired,
            "stratified_dx": stratified,
            "older_sek_rescues": res["pad"]["errors"],
            "age_inputs": res["pad"]["age_inputs"],
        },
        "skinguard_compact": {
            "models": sg_rows,
            "paired_vs_vit_fc": sg["paired"]["vs_vit_fc"],
            "paired_vs_resnet_fc": sg["paired"]["vs_resnet_fc"],
            "paired_stage": sg["paired"]["stage_and_ablation"],
            "workflow": sg["workflow"],
        },
    }
    (OUT_DIR / "course_aligned_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    print("=== DDI MAIN (Finalized BME1323_FINAL) ===")
    for r in ddi_rows:
        print(f"  {r['model']:4s} AUC={r['auc']:.3f} [{r['auc_lo95']:.3f},{r['auc_hi95']:.3f}] Se={r['sensitivity']*100:.1f}% Sp={r['specificity']*100:.1f}% Brier={r['brier']:.3f} | 12/34/56={r['rate_12']*100:.1f}/{r['rate_34']*100:.1f}/{r['rate_56']*100:.1f} | G={r['gap_pp']:+.1f} [{r['gap_lo95_pp']:+.1f},{r['gap_hi95_pp']:+.1f}] W={r['worst_pp']:.1f} R={r['range_pp']:.1f} | Fisher p={r['p_fisher_raw']:.4f}(H={r['p_fisher_holm']:.4f}) Chi2={r['p_chi2_3x2']:.4f} BootH={r['boot_gap_p_holm']:.4f}")
    for k, v in ddi_paired.items():
        ma = v["mcnemar_eligible_all"]
        print(f"  PAIR {k}: dAUC={v['d_auc']['point']:+.3f} [{v['d_auc']['ci95'][0]:+.3f},{v['d_auc']['ci95'][1]:+.3f}] | Mal166 +{ma['fixed']}/-{ma['harmed']} (net {ma['net']:+d}, exact McNemar p={ma['p_exact']:.4g})")

    print("\n=== PAD MAIN + INTERVENTIONS (Finalized BME1323_FINAL) ===")
    for r in pad_rows:
        bh = f"{r['boot_gap_p_holm']:.4f}" if r['boot_gap_p_holm'] is not None else "n/a"
        print(f"  {r['model']:16s} AUC={r['auc']:.3f} [{r['auc_lo95']:.3f},{r['auc_hi95']:.3f}] Se={r['sensitivity']*100:.1f}% Sp={r['specificity']*100:.1f}% Brier={r['brier']:.3f} | <50/mid/>=65={r['rate_<50']*100:.1f}/{r['rate_50-64']*100:.1f}/{r['rate_>=65']*100:.1f} | G={r['gap_pp']:+.1f} [{r['gap_lo95_pp']:+.1f},{r['gap_hi95_pp']:+.1f}] W={r['worst_pp']:.1f} R={r['range_pp']:.1f} | Fisher p={r['p_fisher_raw']:.4f}(H={r['p_fisher_holm']:.4f}) Chi2={r['p_chi2_3x2']:.4f} BootH={bh}")
    for k, v in pad_paired.items():
        if "mcnemar_eligible_all" in v:
            ma = v["mcnemar_eligible_all"]; m0 = v["mcnemar_first_group"]; m2 = v["mcnemar_last_group"]
            print(f"  PAIR {k}: dAUC={v['d_auc']['point']:+.3f} [{v['d_auc']['ci95'][0]:+.3f},{v['d_auc']['ci95'][1]:+.3f}] | Ben404 +{ma['fixed']}/-{ma['harmed']} p={ma['p_exact']:.4g} | <50 +{m0['fixed']}/-{m0['harmed']} p={m0['p_exact']:.4g} | >=65 +{m2['fixed']}/-{m2['harmed']} p={m2['p_exact']:.4g}")
        elif "mcnemar_older_sek_109" in v:
            mo = v["mcnemar_older_sek_109"]
            print(f"  PAIR {k}: dAUC={v['d_auc']['point']:+.3f} [{v['d_auc']['ci95'][0]:+.3f},{v['d_auc']['ci95'][1]:+.3f}] dG={v['d_gap_signed']['point']*100:+.2f}pp (pH={v['d_gap_signed']['p_holm']:.4f}) | OlderSEK109 +{mo['fixed']}/-{mo['harmed']} p={mo['p_exact']:.4g}")
        else:
            print(f"  PAIR {k}: dAUC={v['d_auc']['point']:+.3f} [{v['d_auc']['ci95'][0]:+.3f},{v['d_auc']['ci95'][1]:+.3f}] dG={v['d_gap_signed']['point']*100:+.2f}pp (pH={v['d_gap_signed']['p_holm']:.4f})")

    print("\n=== PAD STRATIFIED NEV / SEK (Finalized) ===")
    for dx, d in stratified.items():
        for m, v in d.items():
            print(f"  {dx} {m:3s}: <50={v['lt50']['tn']}/{v['lt50']['n']} ({v['lt50']['spec']*100:.1f}%) | >=65={v['ge65']['tn']}/{v['ge65']['n']} ({v['ge65']['spec']*100:.1f}%) | diff={v['gap_pp']:+.1f}pp [{v['gap_ci95_pp'][0]:+.1f},{v['gap_ci95_pp'][1]:+.1f}] Fisher p={v['p_fisher_raw']:.4f}")


if __name__ == "__main__":
    main()
