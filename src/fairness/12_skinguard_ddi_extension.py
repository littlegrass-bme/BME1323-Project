"""Retrospective DDI extension: paired 50,000-draw inference for SkinGuard ablations.

Reads frozen out-of-fold predictions from BME1322-dmy / SkinGuard (read-only) and
the locked M3a 36-feature random-forest reference from BME1323. Reuses the exact
stratified bootstrap, Holm adjustment, and Fang-Santos projection routines from
src/audit/precision.py, src/audit/check_core.py, and src/inference.py.

Outputs aggregate-only statistics (no image IDs, no local machine paths) to
outputs/ieee/skinguard_extension/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import binomtest
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "audit"))

SG_REPO = Path(r"D:\大三上\人工智能\BME1322-dmy\project")
sys.path.insert(0, str(SG_REPO / "src"))

from skinguard.phase11_fit import fair, offsets, operating_point  # noqa: E402
from check_core import SEED, weights  # noqa: E402
from fairness.common import ece_and_bias  # noqa: E402
from inference import family, interval  # noqa: E402
from precision import add_comparisons, aucs, rate  # noqa: E402

B = 50_000
MARGINS = (0.01, 0.02, 0.03)
GROUPS = (12, 34, 56)
GROUP_LABELS = {12: "I-II", 34: "III-IV", 56: "V-VI"}

EXP_DIR = Path(r"D:\大三上\人工智能\final\SkinGuard_latest_phase9\.runtime\experiments\expanded41")
VB_OOF = Path(r"D:\大三上\人工智能\final\SkinGuard_ablation\visual_base\oof.csv")
M3A_OOF = ROOT / "outputs" / "ddi" / "predictions" / "oof_probabilities.csv"
OUT_DIR = ROOT / "outputs" / "ieee" / "skinguard_extension"

MODEL_ORDER = (
    "M3a",
    "ResNet50_raw",
    "ResNet50_FC",
    "ViT_raw",
    "ViT_FC",
    "VisFusion_noFC",
    "VisFusion_FC",
    "SG_P0_noFC",
    "SG_P0_FC",
    "SG_P2_noFC",
    "SG_P2_FC",
)

MODEL_META = {
    "M3a": ("RF (M3a, 5x4 ref)", "BME1323 5x4 nested CV", "36 handcrafted features, RF"),
    "ResNet50_raw": ("ResNet-50 (no FC)", "5-fold F/C/D/E", "Frozen ResNet-50 + Platt"),
    "ResNet50_FC": ("ResNet-50 + FC", "5-fold F/C/D/E", "Frozen ResNet-50 + Platt + FairCal"),
    "ViT_raw": ("ViT-B/16 (no FC)", "5-fold F/C/D/E", "Frozen ViT-B/16 + Platt"),
    "ViT_FC": ("ViT-B/16 + FC", "5-fold F/C/D/E", "Frozen ViT-B/16 + Platt + FairCal"),
    "VisFusion_noFC": ("VisFusion (no FC)", "5-fold F/C/D/E", "Skin-tone-weighted B (0.45-0.55), no FairCal"),
    "VisFusion_FC": ("VisFusion + FC", "5-fold F/C/D/E", "Skin-tone-weighted B (0.45-0.55) + FairCal"),
    "SG_P0_noFC": ("SkinGuard P0 (no FC)", "Retrospective 5-fold*", "B+Q+V (36.5/14.5/49.0%), no FairCal"),
    "SG_P0_FC": ("SkinGuard P0 + FC", "Retrospective 5-fold*", "B+Q+V (36.5/14.5/49.0%) + FairCal, initial"),
    "SG_P2_FC": ("SkinGuard P2 + FC", "Retrospective 5-fold*", "B+Q+V + FairCal + 2-round review (n=651)"),
    "SG_P2_noFC": ("SkinGuard P2 (no FC)", "Retrospective 5-fold*", "B+Q+V + 2-round review, no P0 FairCal"),
}

FAMILIES = (
    ("vs_vit_fc", [("VisFusion_FC", "ViT_FC"), ("SG_P0_FC", "ViT_FC"), ("SG_P2_FC", "ViT_FC")]),
    ("vs_resnet_fc", [("VisFusion_FC", "ResNet50_FC"), ("SG_P0_FC", "ResNet50_FC"), ("SG_P2_FC", "ResNet50_FC")]),
    ("stage_and_ablation", [("SG_P2_FC", "SG_P0_FC"), ("SG_P2_FC", "SG_P2_noFC"), ("VisFusion_FC", "ViT_raw")]),
    ("vs_m3a", [("VisFusion_FC", "M3a"), ("SG_P2_FC", "M3a")]),
)


def load_all_predictions() -> tuple[pd.DataFrame, dict, dict, dict]:
    grid = pd.read_csv(SG_REPO / "results" / "single_full" / "development_grid.csv").query("fair==1")
    winner = grid.loc[grid.auc_mean == grid.auc_mean.max()]
    assert len(winner) == 1
    base_w = winner[["B_pct", "Q_pct", "V_pct"]].to_numpy()[0] / 100.0
    np.testing.assert_allclose(base_w, [0.365, 0.145, 0.490], atol=1e-12)

    keys = ["id", "fold", "role"]
    data = pd.read_csv(EXP_DIR / "visual.csv").merge(pd.read_csv(EXP_DIR / "scores.csv"), on=keys, validate="one_to_one")
    assert len(data) == 1451 and np.isfinite(data[["B", "Q", "z"]]).all().all()
    locks = pd.DataFrame(json.loads((EXP_DIR / "locked.json").read_bytes())["locks"])
    original = pd.read_csv(EXP_DIR / "oof.csv")
    later = original[(original.arm == "preset") & (original.fair == 1)][
        ["id", "fold", "y", "skin", "p1", "p2", "cut1", "cut2"]
    ]

    sg_frames = {}
    for fc in (0, 1):
        parts = []
        for fold, part in data.groupby("fold"):
            part = part.copy()
            par = locks[(locks.fold == fold) & (locks.arm == "preset") & (locks.fair == 1)].iloc[0].platt
            part["V"] = expit(par["intercept"] + par["weights"][0] * part.z)
            c, dev = part[part.role == "C"], part[part.role == "D"]
            assert len(c) == len(dev) == 80 and set(c.id).isdisjoint(dev.id)
            z = logit(part[["B", "Q", "V"]].to_numpy() @ base_w)
            cal = offsets(z[part.role == "C"], c.y, c.est.astype(str))
            score = fair(z, part.est.astype(str), cal) if fc else z
            op = operating_point(dev.y, score[part.role == "D"])
            assert op["spec"] >= 0.80
            t = part[part.role == "E"].copy()
            val = score[part.role == "E"]
            t["prob"] = expit(val)
            t["cut"] = expit(op["threshold"])
            t["pred"] = (val >= op["threshold"]).astype(int)
            parts.append(t)
        df = pd.concat(parts).merge(later, on=["id", "fold", "y", "skin"], validate="one_to_one")
        df = df.set_index("id", verify_integrity=True).sort_index()
        assert len(df) == 651 and int(df.y.sum()) == 166
        probs = df[["prob", "p1", "p2"]].to_numpy()
        cuts = df[["cut", "cut1", "cut2"]].to_numpy()
        sc = expit(logit(probs) - logit(cuts))
        np.testing.assert_array_equal(sc[:, 0] >= 0.5, df.pred.to_numpy(bool))
        inside = (sc >= 0.425) & (sc <= 0.575)
        df["p1_used"], df["p2_used"], df["handoff"] = np.logical_and.accumulate(inside, axis=1).T
        df["last"] = np.where(df.p2_used, sc[:, 2] >= 0.5, np.where(df.p1_used, sc[:, 1] >= 0.5, df.pred)).astype(int)
        df["final_prob"] = np.where(df.p2_used, df.p2, np.where(df.p1_used, df.p1, df.prob))
        sg_frames[fc] = df

    meta = sg_frames[1][["fold", "y", "skin"]].copy()
    meta["malignant"] = meta["y"].astype(int)
    meta["skin_tone"] = meta["skin"].astype(int)
    sg_folds = meta["fold"].to_numpy(int)

    # Check 80,510-pair AUROC decomposition against published review_diagnostics.json
    full = sg_frames[1]
    y_bool = full.y.to_numpy(bool)
    entered = full.p1_used.to_numpy(bool)
    first = full.prob.to_numpy()
    last_prob = full.final_prob.to_numpy()
    a_mat = (first[y_bool, None] > first[None, ~y_bool]) + 0.5 * (first[y_bool, None] == first[None, ~y_bool])
    b_mat = (last_prob[y_bool, None] > last_prob[None, ~y_bool]) + 0.5 * (last_prob[y_bool, None] == last_prob[None, ~y_bool])
    cnt_mat = entered[y_bool, None].astype(int) + entered[None, ~y_bool].astype(int)
    decomp = {}
    for k, lbl in enumerate(("neither", "one", "both")):
        msk = cnt_mat == k
        decomp[lbl] = {"n": int(msk.sum()), "initial": float(a_mat[msk].sum()), "final": float(b_mat[msk].sum())}
    expected_diag = json.loads((SG_REPO / "results" / "single_full" / "review_diagnostics.json").read_bytes())
    assert decomp == expected_diag["auc_pairs_by_number_reviewed"], (decomp, expected_diag)
    assert sum(v["n"] for v in decomp.values()) == 166 * 485 == 80510

    # Workflow metadata (direct exit misses, review counts, handoffs)
    direct = ~full.p1_used.to_numpy(bool)
    wf_stats = {
        "n_total": int(len(full)),
        "n_entered_p1": int(full.p1_used.sum()),
        "n_entered_p2": int(full.p2_used.sum()),
        "n_handoff": int(full.handoff.sum()),
        "n_direct_exit": int(direct.sum()),
        "direct_exit_fn": int((direct & (full.y.to_numpy(int) == 1) & (full.pred.to_numpy(int) == 0)).sum()),
        "auto_exit_n": int((~full.handoff).sum()),
        "auto_exit_correct": int(((~full.handoff) & (full["last"] == full.y)).sum()),
        "weights_pct": {"B": float(base_w[0] * 100), "Q": float(base_w[1] * 100), "V": float(base_w[2] * 100)},
        "gray_zone": [0.425, 0.575],
        "auc_pairs_decomposition": decomp,
    }

    vb = pd.read_csv(VB_OOF)
    m3a_all = pd.read_csv(M3A_OOF)
    m3a = m3a_all[m3a_all.model == "M3a"].set_index("DDI_ID", verify_integrity=True).sort_index()
    assert m3a.index.equals(meta.index)
    assert np.array_equal(m3a.malignant.astype(int), meta.y.astype(int))
    assert np.array_equal(m3a.skin_tone.astype(int), meta.skin.astype(int))

    preds: dict[str, dict] = {}
    preds["M3a"] = {
        "prob": m3a.prob.to_numpy(float),
        "pred": m3a.pred_tau80.to_numpy(int),
        "folds": m3a.outer_fold.to_numpy(int) - 1,
    }

    for name, arm, fc in (
        ("ResNet50_raw", "resnet_platt", 0),
        ("ResNet50_FC", "resnet_platt", 1),
        ("ViT_raw", "vit_platt", 0),
        ("ViT_FC", "vit_platt", 1),
        ("VisFusion_noFC", "dynamic_narrow_platt", 0),
        ("VisFusion_FC", "dynamic_narrow_platt", 1),
    ):
        sub = vb[(vb.arm == arm) & (vb.fair == fc)].set_index("id", verify_integrity=True).sort_index()
        assert sub.index.equals(meta.index)
        assert np.array_equal(sub.y.astype(int), meta.y.astype(int))
        assert np.array_equal(sub.skin.astype(int), meta.skin.astype(int))
        folds = sub.fold.str.replace("cv", "", regex=False).astype(int).to_numpy() - 1
        assert np.array_equal(folds, sg_folds)
        preds[name] = {"prob": sub.prob.to_numpy(float), "pred": sub.pred.to_numpy(int), "folds": folds}

    preds["SG_P0_noFC"] = {
        "prob": sg_frames[0].prob.to_numpy(float),
        "pred": sg_frames[0].pred.to_numpy(int),
        "folds": sg_folds,
    }
    preds["SG_P0_FC"] = {
        "prob": sg_frames[1].prob.to_numpy(float),
        "pred": sg_frames[1].pred.to_numpy(int),
        "folds": sg_folds,
    }
    preds["SG_P2_FC"] = {
        "prob": sg_frames[1].final_prob.to_numpy(float),
        "pred": sg_frames[1]["last"].to_numpy(int),
        "folds": sg_folds,
    }
    preds["SG_P2_noFC"] = {
        "prob": sg_frames[0].final_prob.to_numpy(float),
        "pred": sg_frames[0]["last"].to_numpy(int),
        "folds": sg_folds,
    }

    # Exact verification against BME1322 frozen summary CSVs
    wf = pd.read_csv(SG_REPO / "results" / "workflow_comparison.csv")
    check_wf = {
        "M3a": ("M3a", "all"),
        "ResNet50_FC": ("ResNet50", "all"),
        "ViT_FC": ("ViT-B/16", "all"),
        "SG_P0_FC": ("SkinGuard", "all"),
        "SG_P2_FC": ("SkinGuard", "all_provisional"),
    }
    y = meta.y.to_numpy(int)
    skin = meta.skin.to_numpy(int)
    for m_key, (wf_model, wf_cohort) in check_wf.items():
        row = wf[(wf.model == wf_model) & (wf.cohort == wf_cohort)].iloc[0]
        p = preds[m_key]["prob"]
        h = preds[m_key]["pred"]
        np.testing.assert_allclose(roc_auc_score(y, p), row.auc, atol=1e-12)
        np.testing.assert_allclose((h == y).mean(), row.accuracy, atol=1e-12)
        np.testing.assert_allclose(h[y == 1].mean(), row.sensitivity, atol=1e-12)
        np.testing.assert_allclose((h[y == 0] == 0).mean(), row.specificity, atol=1e-12)
        for g in GROUPS:
            np.testing.assert_allclose(h[(y == 1) & (skin == g)].mean(), row[f"sens{g}"], atol=1e-12)

    ta = pd.read_csv(SG_REPO / "results" / "single_full" / "terminal_ablation.csv")
    for m_key, fair_val in (("SG_P2_FC", 1), ("SG_P2_noFC", 0)):
        row = ta[(ta.arm == "auc_fixed") & (ta.fair == fair_val)].iloc[0]
        p = preds[m_key]["prob"]
        h = preds[m_key]["pred"]
        np.testing.assert_allclose(roc_auc_score(y, p), row.auc, atol=1e-12)
        np.testing.assert_allclose((h == y).mean(), row.accuracy, atol=1e-12)
        np.testing.assert_allclose(h[y == 1].mean(), row.sensitivity, atol=1e-12)
        np.testing.assert_allclose((h[y == 0] == 0).mean(), row.specificity, atol=1e-12)
        np.testing.assert_allclose(np.ptp([h[(y == 1) & (skin == g)].mean() for g in GROUPS]), row.gap, atol=1e-12)

    return meta, preds, wf_stats, {
        "n_total": 651,
        "n_malignant": int(y.sum()),
        "n_benign": int((y == 0).sum()),
        "by_group": {
            GROUP_LABELS[g]: {
                "n": int((skin == g).sum()),
                "malignant": int(((skin == g) & (y == 1)).sum()),
                "benign": int(((skin == g) & (y == 0)).sum()),
            }
            for g in GROUPS
        },
    }


def main() -> None:
    meta, preds, wf_stats, cohort_stats = load_all_predictions()
    y = meta.y.to_numpy(int)
    skin = meta.skin.to_numpy(int)
    pos = y == 1
    neg = y == 0

    print(f"Generating B={B:,} stratified paired DDI weights (seed={SEED})...", flush=True)
    w = weights("ddi", meta, B, stratified=True)
    assert w.shape == (B + 1, 651)
    assert np.all(w[0] == 1)

    series: dict[str, dict] = {}
    summary_models: dict[str, dict] = {}
    subgroup_rows: list[dict] = []

    for m in MODEL_ORDER:
        print(f"  Evaluating {m}...", flush=True)
        prob = preds[m]["prob"]
        pred = preds[m]["pred"]
        folds = preds[m]["folds"]
        correct = (pred == y).astype(int)

        pooled_auc, within_auc, pair_counts = aucs(w, y, prob, folds)
        acc = rate(w, np.ones(len(y), bool), correct[:, None]).ravel()
        sens = rate(w, pos, pred[:, None]).ravel()
        spec = rate(w, neg, (1 - pred)[:, None]).ravel()
        brier_vec = ((w.astype(float) @ ((prob - y) ** 2)) / w.sum(axis=1)).ravel()
        np.testing.assert_allclose(brier_vec[0], brier_score_loss(y, prob), atol=1e-14)
        ece10, mean_bias = ece_and_bias(y, prob, n_bins=10)
        ece5, _ = ece_and_bias(y, prob, n_bins=5)
        ece15, _ = ece_and_bias(y, prob, n_bins=15)

        g_rates = np.column_stack([rate(w, pos & (skin == g), pred[:, None]).ravel() for g in GROUPS])
        gap = g_rates[:, 2] - g_rates[:, 0]

        # Simultaneous 95% band over the 3 group rates for non-smooth min and range
        rad = float(np.quantile(np.max(np.abs(g_rates[1:] - g_rates[0]), axis=1), 0.95))
        lo_g = np.maximum(0.0, g_rates[0] - rad)
        hi_g = np.minimum(1.0, g_rates[0] + rad)
        worst_pt = float(g_rates[0].min())
        range_pt = float(np.ptp(g_rates[0]))
        worst_proj = [float(lo_g.min()), float(hi_g.min())]
        range_proj = [float(max(0.0, lo_g.max() - hi_g.min())), float(hi_g.max() - lo_g.min())]

        series[m] = {
            "auc": pooled_auc,
            "within_fold_auc": within_auc,
            "acc": acc,
            "sens": sens,
            "spec": spec,
            "brier": brier_vec,
            "rates": g_rates,
            "gap": gap,
        }

        tp = int((pos & (pred == 1)).sum())
        fn = int((pos & (pred == 0)).sum())
        fp = int((neg & (pred == 1)).sum())
        tn = int((neg & (pred == 0)).sum())
        label, protocol, desc = MODEL_META[m]
        summary_models[m] = {
            "label": label,
            "protocol": protocol,
            "description": desc,
            "n": 651,
            "correct": tp + tn,
            "tp": tp,
            "fn": fn,
            "fp": fp,
            "tn": tn,
            "same_fold_pairs": pair_counts["same_fold"],
            "all_pairs": pair_counts["all"],
            "auc": interval(pooled_auc),
            "within_fold_auc": interval(within_auc),
            "acc": interval(acc),
            "sens": interval(sens),
            "spec": interval(spec),
            "brier": interval(brier_vec),
            "ece5": float(ece5),
            "ece10": float(ece10),
            "ece15": float(ece15),
            "mean_bias": float(mean_bias),
            "gap": interval(gap),
            "worst": {"point": worst_pt, "projected95": worst_proj, "valid": B},
            "range": {"point": range_pt, "projected95": range_proj, "valid": B},
            "groups": {},
        }

        for i, g in enumerate(GROUPS):
            gl = GROUP_LABELS[g]
            gm = pos & (skin == g)
            gn = neg & (skin == g)
            gtp = int((gm & (pred == 1)).sum())
            gfn = int((gm & (pred == 0)).sum())
            gfp = int((gn & (pred == 1)).sum())
            gtn = int((gn & (pred == 0)).sum())
            rec_se = interval(g_rates[:, i])
            summary_models[m]["groups"][gl] = {
                "n": int((skin == g).sum()),
                "n_mal": int(gm.sum()),
                "n_ben": int(gn.sum()),
                "tp": gtp,
                "fn": gfn,
                "fp": gfp,
                "tn": gtn,
                "sens": rec_se,
                "spec": float(gtn / gn.sum()),
                "acc": float((gtp + gtn) / (skin == g).sum()),
            }
            subgroup_rows.append({
                "model": m,
                "label": label,
                "fst_group": gl,
                "n_total": int((skin == g).sum()),
                "n_mal": int(gm.sum()),
                "n_ben": int(gn.sum()),
                "tp": gtp,
                "fn": gfn,
                "fp": gfp,
                "tn": gtn,
                "sens": rec_se["point"],
                "sens_lo95": rec_se["ci95"][0],
                "sens_hi95": rec_se["ci95"][1],
                "spec": float(gtn / gn.sum()),
                "acc": float((gtp + gtn) / (skin == g).sum()),
            })

    # Compute paired comparisons in clean Holm families
    paired_results: dict[str, dict] = {}
    paired_rows: list[dict] = []
    smooth_metrics = ("auc", "within_fold_auc", "acc", "sens", "spec", "brier", "gap")

    for fam_name, pairs in FAMILIES:
        fam_block: dict[str, dict] = {}
        keys = [f"{c}__vs__{r}" for c, r in pairs]
        for k in keys:
            fam_block[k] = {}
        for metric in smooth_metrics:
            raw = {f"{c}__vs__{r}": series[c][metric] - series[r][metric] for c, r in pairs}
            fres = family(raw, f"skinguard_ext.{fam_name}.{metric}")
            for k, rec in fres.items():
                if metric in ("auc", "within_fold_auc"):
                    rec["ni"] = {f"{mg:.2f}": bool(rec["ci95"][0] > -mg) for mg in MARGINS}
                fam_block[k][metric] = rec

        for c, r in pairs:
            k = f"{c}__vs__{r}"
            # Fang-Santos simultaneous projections for worst_gain, range_reduction, absolute_reduction
            add_comparisons(series[c]["rates"], series[r]["rates"], [GROUP_LABELS[g] for g in GROUPS], fam_block, k)

            # Binary decision switch counts & exact McNemar two-sided p-value (accuracy)
            hc = preds[c]["pred"].astype(bool)
            hr = preds[r]["pred"].astype(bool)
            yb = y.astype(bool)
            ok_c = hc == yb
            ok_r = hr == yb
            fixed = int((ok_c & ~ok_r).sum())
            harmed = int((~ok_c & ok_r).sum())
            fn_fixed = int((yb & hc & ~hr).sum())
            fn_added = int((yb & ~hc & hr).sum())
            fp_fixed = int((~yb & ~hc & hr).sum())
            fp_added = int((~yb & hc & ~hr).sum())
            mcnemar_p = float(binomtest(fixed, fixed + harmed, 0.5).pvalue) if (fixed + harmed) > 0 else 1.0
            fam_block[k]["switches"] = {
                "fixed": fixed,
                "harmed": harmed,
                "net_correct": fixed - harmed,
                "fn_fixed": fn_fixed,
                "fn_added": fn_added,
                "fp_fixed": fp_fixed,
                "fp_added": fp_added,
                "mcnemar_p_raw": mcnemar_p,
            }
            fam_block[k]["candidate"] = c
            fam_block[k]["reference"] = r
            fam_block[k]["cross_protocol"] = (c == "M3a") or (r == "M3a")

            for metric in smooth_metrics:
                rec = fam_block[k][metric]
                # Omit within_fold_auc row interpretation when cross-split vs M3a, still keep value flagged
                row = {
                    "family": fam_name,
                    "candidate": c,
                    "reference": r,
                    "cross_protocol": fam_block[k]["cross_protocol"],
                    "metric": metric,
                    "interval_type": "pointwise95",
                    "point": rec["point"],
                    "lo95": rec["ci95"][0],
                    "hi95": rec["ci95"][1],
                    "p_raw": rec["p_raw"],
                    "p_holm": rec["p_holm"],
                    "tail": rec["tail"],
                    "valid": rec["valid"],
                    "ni_001": rec["ni"]["0.01"] if "ni" in rec else "",
                    "ni_002": rec["ni"]["0.02"] if "ni" in rec else "",
                    "ni_003": rec["ni"]["0.03"] if "ni" in rec else "",
                }
                paired_rows.append(row)
            for proj_metric in ("worst_gain", "range_reduction", "absolute_reduction"):
                rec = fam_block[k][proj_metric]
                paired_rows.append({
                    "family": fam_name,
                    "candidate": c,
                    "reference": r,
                    "cross_protocol": fam_block[k]["cross_protocol"],
                    "metric": proj_metric,
                    "interval_type": "projected95",
                    "point": rec["point"],
                    "lo95": rec["projected95"][0],
                    "hi95": rec["projected95"][1],
                    "p_raw": "",
                    "p_holm": "",
                    "tail": "",
                    "valid": rec["valid"],
                    "ni_001": "",
                    "ni_002": "",
                    "ni_003": "",
                })
        paired_results[fam_name] = fam_block

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result_obj = {
        "protocol": {
            "name": "Retrospective DDI Extension (SkinGuard)",
            "seed": SEED,
            "replicates": B,
            "resampling": "Paired stratified image-level bootstrap across 6 (FST, label) strata; fixed OOF predictions and thresholds",
            "denominator": "Full DDI n=651 (166 malignant, 485 benign); terminal P2 includes 18 pre-handoff provisional calls",
            "retrospective_caveat": (
                "Three-module weights (36.5/14.5/49.0%) pooled 400 dev positions (261 unique cases appearing in other outer test folds), "
                "and the 15 pp gray-zone width [42.5%, 57.5%] was selected on the 651 OOF records. "
                "VisFusion_FC and single-backbone FairCal models use only strict per-fold F/C/D/E splits. "
                "M3a originates from BME1323 5x4 nested CV (different fold allocation)."
            ),
            "ni_margins": list(MARGINS),
        },
        "cohort": cohort_stats,
        "workflow": wf_stats,
        "models": summary_models,
        "paired": paired_results,
    }
    (OUT_DIR / "skinguard_extension_results.json").write_text(
        json.dumps(result_obj, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    # Export clean CSVs (proportions kept as fractions; multiply rate diffs by 100 for pp)
    model_rows = []
    for m in MODEL_ORDER:
        d = summary_models[m]
        model_rows.append({
            "model": m,
            "label": d["label"],
            "protocol": d["protocol"],
            "n": d["n"],
            "correct": d["correct"],
            "tp": d["tp"],
            "fn": d["fn"],
            "fp": d["fp"],
            "tn": d["tn"],
            "auc": d["auc"]["point"],
            "auc_lo95": d["auc"]["ci95"][0],
            "auc_hi95": d["auc"]["ci95"][1],
            "within_fold_auc": d["within_fold_auc"]["point"],
            "acc": d["acc"]["point"],
            "acc_lo95": d["acc"]["ci95"][0],
            "acc_hi95": d["acc"]["ci95"][1],
            "sens": d["sens"]["point"],
            "sens_lo95": d["sens"]["ci95"][0],
            "sens_hi95": d["sens"]["ci95"][1],
            "spec": d["spec"]["point"],
            "spec_lo95": d["spec"]["ci95"][0],
            "spec_hi95": d["spec"]["ci95"][1],
            "brier": d["brier"]["point"],
            "ece10": d["ece10"],
            "se_12": d["groups"]["I-II"]["sens"]["point"],
            "se_34": d["groups"]["III-IV"]["sens"]["point"],
            "se_56": d["groups"]["V-VI"]["sens"]["point"],
            "gap_signed": d["gap"]["point"],
            "gap_lo95": d["gap"]["ci95"][0],
            "gap_hi95": d["gap"]["ci95"][1],
            "worst_se": d["worst"]["point"],
            "worst_proj_lo95": d["worst"]["projected95"][0],
            "worst_proj_hi95": d["worst"]["projected95"][1],
            "range_se": d["range"]["point"],
            "range_proj_lo95": d["range"]["projected95"][0],
            "range_proj_hi95": d["range"]["projected95"][1],
        })
    pd.DataFrame(model_rows).to_csv(OUT_DIR / "skinguard_models.csv", index=False, lineterminator="\n")
    pd.DataFrame(paired_rows).to_csv(OUT_DIR / "skinguard_paired.csv", index=False, lineterminator="\n")
    pd.DataFrame(subgroup_rows).to_csv(OUT_DIR / "skinguard_subgroups.csv", index=False, lineterminator="\n")

    # Write concise human-readable markdown summary
    lines = [
        "# SkinGuard Retrospective DDI Extension Summary (B = 50,000, seed = 42)",
        "",
        "## Model Summary (DDI n = 651; 166 malignant, 485 benign)",
        "| Model | Protocol | AUC [95% CI] | Acc | Se | Sp | Brier | ECE10 | Se I-II / III-IV / V-VI | G (V-VI - I-II) [95% CI] | Worst Se | Range |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|",
    ]
    for m in MODEL_ORDER:
        d = summary_models[m]
        g_str = f"{d['groups']['I-II']['sens']['point']*100:.1f}% / {d['groups']['III-IV']['sens']['point']*100:.1f}% / {d['groups']['V-VI']['sens']['point']*100:.1f}%"
        lines.append(
            f"| {d['label']} | {d['protocol']} | {d['auc']['point']:.4f} [{d['auc']['ci95'][0]:.3f}, {d['auc']['ci95'][1]:.3f}] "
            f"| {d['acc']['point']*100:.2f}% | {d['sens']['point']*100:.2f}% | {d['spec']['point']*100:.2f}% "
            f"| {d['brier']['point']:.4f} | {d['ece10']:.4f} | {g_str} "
            f"| {d['gap']['point']*100:+.2f} [{d['gap']['ci95'][0]*100:+.2f}, {d['gap']['ci95'][1]*100:+.2f}] "
            f"| {d['worst']['point']*100:.2f}% | {d['range']['point']*100:.2f} pp |"
        )
    lines.append("")
    lines.append("## Key Paired Comparisons (Holm-adjusted within each family)")
    lines.append("| Family | Contrast | dAUC [95% CI] (p_H, NI@.02) | dAcc pp [95% CI] (p_H) | dSe pp [95% CI] (p_H) | dSp pp [95% CI] (p_H) | dG pp [95% CI] (p_H) | Fixed/Harmed (McNemar p) | W_gain / Rng_red (pp) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for fam_name, pairs in FAMILIES:
        for c, r in pairs:
            k = f"{c}__vs__{r}"
            fb = paired_results[fam_name][k]
            a, ac, se, sp, gp = fb["auc"], fb["acc"], fb["sens"], fb["spec"], fb["gap"]
            sw = fb["switches"]
            lines.append(
                f"| {fam_name} | {c} vs {r} "
                f"| {a['point']:+.4f} [{a['ci95'][0]:+.4f}, {a['ci95'][1]:+.4f}] (pH={a['p_holm']:.4f}, {a['ni']['0.02']}) "
                f"| {ac['point']*100:+.2f} [{ac['ci95'][0]*100:+.2f}, {ac['ci95'][1]*100:+.2f}] (pH={ac['p_holm']:.4f}) "
                f"| {se['point']*100:+.2f} [{se['ci95'][0]*100:+.2f}, {se['ci95'][1]*100:+.2f}] (pH={se['p_holm']:.4f}) "
                f"| {sp['point']*100:+.2f} [{sp['ci95'][0]*100:+.2f}, {sp['ci95'][1]*100:+.2f}] (pH={sp['p_holm']:.4f}) "
                f"| {gp['point']*100:+.2f} [{gp['ci95'][0]*100:+.2f}, {gp['ci95'][1]*100:+.2f}] (pH={gp['p_holm']:.4f}) "
                f"| +{sw['fixed']}/-{sw['harmed']} (net {sw['net_correct']:+d}, p={sw['mcnemar_p_raw']:.4f}) "
                f"| {fb['worst_gain']['point']*100:+.2f} / {fb['range_reduction']['point']*100:+.2f} |"
            )
    (OUT_DIR / "skinguard_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nSaved aggregate outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
