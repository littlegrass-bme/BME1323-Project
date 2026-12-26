"""05_multithreshold_dual_error.py

Multi-threshold and dual-error fairness evaluation for DDI and PAD-UFES-20.
Computes Accuracy, Balanced Accuracy (BAcc), and Youden's J (overall, by subgroup,
extreme-group gap Delta, worst-group, 95% CI, raw p, and Holm-Bonferroni p across
the 6-model family) across aligned and maximized operating points:
- DDI (n=651): spec=0.80, sens=0.80, acc=0.70, tau=0.50, youden_max (frozen tauJ),
  and inner-calibrated youden_aligned (J=0.12).
- PAD-UFES-20 (1236 lesions overall / 1224 age cohort, 961 patients):
  spec=0.80, sens=0.80, acc=0.75, tau=0.50, youden_max (revised pred_youden),
  and inner-calibrated youden_aligned (J=0.50).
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

REPLAY = ROOT / "outputs"
TAB_DIR = REPLAY / "fairness" / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)
MODELS = ["M1", "M2", "M3a", "M3b", "M4a", "M4b"]


def _dual_metrics(y: np.ndarray, d: np.ndarray) -> dict[str, float]:
    pos = y == 1
    neg = ~pos
    tp = int((d[pos] == 1).sum())
    fn = int((d[pos] == 0).sum())
    fp = int((d[neg] == 1).sum())
    tn = int((d[neg] == 0).sum())
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    acc = (tp + tn) / len(y) if len(y) else float("nan")
    bacc = 0.5 * (sens + spec)
    youden = sens + spec - 1.0
    return {"sens": sens, "spec": spec, "acc": acc, "bacc": bacc, "youden": youden}


def _select_youden_aligned_cut(scores: np.ndarray, y: np.ndarray, target_j: float) -> tuple[float, dict]:
    pts = cm.achievable_points(scores, y)
    cand = [pt for pt in pts if pt.spec >= 0.50 - 1e-12]
    used_branch = "spec>=0.50"
    if not cand:
        cand = pts
        used_branch = "all"
    chosen = min(cand, key=lambda pt: (abs(pt.youden - target_j), -pt.spec, -pt.sens))
    return float(chosen.cut), {
        "target_j": float(target_j),
        "inner_youden": float(chosen.youden),
        "inner_sens": float(chosen.sens),
        "inner_spec": float(chosen.spec),
        "branch": used_branch,
    }


def _evaluate_operating_points(
    y: np.ndarray,
    group_arr: np.ndarray,
    in_fair_mask: np.ndarray,
    groups: list,
    hi_grp,
    lo_grp,
    primary_metric: str,
    boot_indices: list[np.ndarray],
    op_preds: dict[str, dict[str, np.ndarray]],  # op -> model -> binary pred array
    family_prefix: str,
) -> tuple[dict, pd.DataFrame]:
    summary: dict = {}
    rows: list[dict] = []

    for op_name, model_preds in op_preds.items():
        pt_map = {}
        boot_map = {
            m: {
                "sens": [], "spec": [], "acc": [], "bacc": [], "youden": [],
                "d_sens": [], "d_spec": [], "d_acc": [], "d_bacc": [],
                "worst_prim": [], "worst_bacc": [],
                "grp_bacc": {g: [] for g in groups},
            }
            for m in MODELS
        }

        def _eval_one(yb, gb, fb, db):
            ov = _dual_metrics(yb, db)
            gm = {}
            for g in groups:
                msk = fb & (gb == g)
                gm[g] = _dual_metrics(yb[msk], db[msk])
            return {
                "overall": ov,
                "groups": gm,
                "d_sens": gm[hi_grp]["sens"] - gm[lo_grp]["sens"],
                "d_spec": gm[hi_grp]["spec"] - gm[lo_grp]["spec"],
                "d_acc": gm[hi_grp]["acc"] - gm[lo_grp]["acc"],
                "d_bacc": gm[hi_grp]["bacc"] - gm[lo_grp]["bacc"],
                "worst_prim": min(gm[g][primary_metric] for g in groups),
                "worst_bacc": min(gm[g]["bacc"] for g in groups),
            }

        for m in MODELS:
            pt_map[m] = _eval_one(y, group_arr, in_fair_mask, model_preds[m])

        n_valid = 0
        for ix in boot_indices:
            yb, gb, fb = y[ix], group_arr[ix], in_fair_mask[ix]
            if yb.sum() == 0 or yb.sum() == len(yb):
                continue
            ok = True
            for g in groups:
                ys = yb[fb & (gb == g)]
                if ys.size == 0 or ys.sum() == 0 or ys.sum() == len(ys):
                    ok = False
                    break
            if not ok:
                continue
            n_valid += 1
            for m in MODELS:
                ev = _eval_one(yb, gb, fb, model_preds[m][ix])
                bm = boot_map[m]
                for k in ("sens", "spec", "acc", "bacc", "youden"):
                    bm[k].append(ev["overall"][k])
                for k in ("d_sens", "d_spec", "d_acc", "d_bacc", "worst_prim", "worst_bacc"):
                    bm[k].append(ev[k])
                for g in groups:
                    bm["grp_bacc"][g].append(ev["groups"][g]["bacc"])

        # Holm-Bonferroni across the 6 models per operating point & gap metric
        p_raw = {k: {} for k in ("d_sens", "d_spec", "d_acc", "d_bacc")}
        for m in MODELS:
            for k in p_raw:
                p_raw[k][m] = float(cm.boot_pvalue(np.asarray(boot_map[m][k]), pt_map[m][k]))

        holm_res = {
            k: cm.holm_bonferroni(p_raw[k], f"{family_prefix}_{op_name}_{k}", f"{op_name}: {k} (6 models)")
            for k in p_raw
        }

        op_summary = {"n_valid_boot": n_valid, "models": {}}
        for m in MODELS:
            pt = pt_map[m]
            bm = boot_map[m]
            rec = {
                "overall": {
                    k: {"point": float(pt["overall"][k]), "ci95": list(cm.ci95(bm[k]))}
                    for k in ("sens", "spec", "acc", "bacc", "youden")
                },
                "groups": {
                    str(g): {
                        "sens": float(pt["groups"][g]["sens"]),
                        "spec": float(pt["groups"][g]["spec"]),
                        "acc": float(pt["groups"][g]["acc"]),
                        "bacc": float(pt["groups"][g]["bacc"]),
                        "youden": float(pt["groups"][g]["youden"]),
                        "bacc_ci95": list(cm.ci95(bm["grp_bacc"][g])),
                    }
                    for g in groups
                },
                "gaps": {
                    k: {
                        "point": float(pt[k]),
                        "ci95": list(cm.ci95(bm[k])),
                        "p_raw": float(p_raw[k][m]),
                        "p_holm": float(holm_res[k]["p_holm"][m]),
                    }
                    for k in ("d_sens", "d_spec", "d_acc", "d_bacc")
                },
                "worst_prim": {"point": float(pt["worst_prim"]), "ci95": list(cm.ci95(bm["worst_prim"]))},
                "worst_bacc": {"point": float(pt["worst_bacc"]), "ci95": list(cm.ci95(bm["worst_bacc"]))},
            }
            op_summary["models"][m] = rec

            row = {
                "Operating_Point": op_name,
                "Model": m,
                "Sens": f"{pt['overall']['sens']:.3f}",
                "Spec": f"{pt['overall']['spec']:.3f}",
                "Acc": f"{pt['overall']['acc']:.3f}",
                "Acc_CI95": f"{rec['overall']['acc']['ci95'][0]:.3f}-{rec['overall']['acc']['ci95'][1]:.3f}",
                "BAcc": f"{pt['overall']['bacc']:.3f}",
                "BAcc_CI95": f"{rec['overall']['bacc']['ci95'][0]:.3f}-{rec['overall']['bacc']['ci95'][1]:.3f}",
                "Youden_J": f"{pt['overall']['youden']:.3f}",
                "Youden_CI95": f"{rec['overall']['youden']['ci95'][0]:.3f}-{rec['overall']['youden']['ci95'][1]:.3f}",
            }
            for g in groups:
                row[f"BAcc_{g}"] = f"{pt['groups'][g]['bacc']:.3f}"
            row.update({
                "Delta_Sens": f"{pt['d_sens']:+.3f}",
                "Delta_Sens_CI95": f"{rec['gaps']['d_sens']['ci95'][0]:+.3f} to {rec['gaps']['d_sens']['ci95'][1]:+.3f}",
                "Delta_Sens_p": f"{p_raw['d_sens'][m]:.3f}",
                "Delta_Sens_Holm": f"{holm_res['d_sens']['p_holm'][m]:.3f}",
                "Delta_Spec": f"{pt['d_spec']:+.3f}",
                "Delta_Spec_CI95": f"{rec['gaps']['d_spec']['ci95'][0]:+.3f} to {rec['gaps']['d_spec']['ci95'][1]:+.3f}",
                "Delta_Spec_p": f"{p_raw['d_spec'][m]:.3f}",
                "Delta_Spec_Holm": f"{holm_res['d_spec']['p_holm'][m]:.3f}",
                "Delta_BAcc": f"{pt['d_bacc']:+.3f}",
                "Delta_BAcc_CI95": f"{rec['gaps']['d_bacc']['ci95'][0]:+.3f} to {rec['gaps']['d_bacc']['ci95'][1]:+.3f}",
                "Delta_BAcc_p": f"{p_raw['d_bacc'][m]:.3f}",
                "Delta_BAcc_Holm": f"{holm_res['d_bacc']['p_holm'][m]:.3f}",
                f"Worst_{primary_metric.capitalize()}": f"{pt['worst_prim']:.3f} ({rec['worst_prim']['ci95'][0]:.3f}-{rec['worst_prim']['ci95'][1]:.3f})",
                "Worst_BAcc": f"{pt['worst_bacc']:.3f} ({rec['worst_bacc']['ci95'][0]:.3f}-{rec['worst_bacc']['ci95'][1]:.3f})",
            })
            rows.append(row)
        summary[op_name] = op_summary

    return summary, pd.DataFrame(rows)


def run_ddi(assignments: Path) -> tuple[dict, pd.DataFrame]:
    oof = pd.read_csv(ROOT / "outputs" / "ddi" / "predictions" / "oof_probabilities.csv")
    obt = pd.read_csv(ROOT / "outputs" / "ddi" / "predictions" / "oof_by_threshold.csv")
    ta = pd.read_csv(assignments)
    in_oof = pd.read_csv(ROOT / "outputs" / "ddi" / "predictions" / "inner_oof_probs.csv")

    ref = oof[oof["model"] == "M1"].reset_index(drop=True)
    y = ref["malignant"].to_numpy().astype(int)
    tone = ref["skin_tone"].to_numpy().astype(int)
    strat = np.array([f"{t}_{bool(m)}" for t, m in zip(tone, y)])
    boot_idx = cm.make_ddi_boot_indices(strat, cm.N_BOOT, cm.SEED)

    op_preds: dict[str, dict[str, np.ndarray]] = {
        "spec=0.80": {},
        "sens=0.80": {},
        "acc=0.70": {},
        "tau=0.50": {},
        "youden_max": {},
        "youden_aligned_J0.12": {},
    }
    youden_cal_log = {}

    for m in MODELS:
        sub = oof[oof["model"] == m].reset_index(drop=True)
        assert np.array_equal(sub["DDI_ID"].values, ref["DDI_ID"].values)

        # Frozen predictions from oof_probabilities / oof_by_threshold / threshold_assignments
        op_preds["spec=0.80"][m] = sub["pred_tau80"].to_numpy().astype(int)

        s_tau05 = obt[(obt["model"] == m) & (obt["rule"] == "tau0.5")].reset_index(drop=True)
        assert np.array_equal(s_tau05["DDI_ID"].values, ref["DDI_ID"].values)
        op_preds["tau=0.50"][m] = s_tau05["pred"].to_numpy().astype(int)

        s_tauj = obt[(obt["model"] == m) & (obt["rule"] == "tauJ")].reset_index(drop=True)
        assert np.array_equal(s_tauj["DDI_ID"].values, ref["DDI_ID"].values)
        op_preds["youden_max"][m] = s_tauj["pred"].to_numpy().astype(int)

        s_sens80 = ta[(ta["model"] == m) & (ta["alignment"] == "sensitivity") & (ta["target"] == 0.8)].reset_index(drop=True)
        assert np.array_equal(s_sens80["DDI_ID"].values, ref["DDI_ID"].values)
        op_preds["sens=0.80"][m] = s_sens80["pred"].to_numpy().astype(int)

        s_acc70 = ta[(ta["model"] == m) & (ta["alignment"] == "accuracy") & (ta["target"] == 0.7)].reset_index(drop=True)
        assert np.array_equal(s_acc70["DDI_ID"].values, ref["DDI_ID"].values)
        op_preds["acc=0.70"][m] = s_acc70["pred"].to_numpy().astype(int)

        # Inner-fold calibrated Youden's J alignment at J=0.12
        in_m = in_oof[in_oof["model"] == m]
        pred_al = np.zeros(len(sub), dtype=int)
        fold_logs = []
        for k in sorted(sub["outer_fold"].unique()):
            sub_in = in_m[in_m["outer_fold"] == k]
            cut, info = _select_youden_aligned_cut(
                sub_in["p_inner"].to_numpy(), sub_in["malignant"].to_numpy().astype(int), target_j=0.12
            )
            msk = (sub["outer_fold"] == k).to_numpy()
            pred_al[msk] = (sub.loc[msk, "prob"].to_numpy() >= cut).astype(int)
            fold_logs.append({"outer_fold": int(k), "cut": cut, **info})
        op_preds["youden_aligned_J0.12"][m] = pred_al
        youden_cal_log[m] = fold_logs

    summary, df_out = _evaluate_operating_points(
        y=y,
        group_arr=tone,
        in_fair_mask=np.ones(len(y), dtype=bool),
        groups=[12, 34, 56],
        hi_grp=56,
        lo_grp=12,
        primary_metric="sens",
        boot_indices=boot_idx,
        op_preds=op_preds,
        family_prefix="F_ddi_multithresh",
    )
    return {"operating_points": summary, "youden_aligned_cal": youden_cal_log}, df_out


def run_pad(lesions: Path) -> tuple[dict, pd.DataFrame]:
    pad_oof = pd.read_csv(lesions, keep_default_na=False, float_precision="round_trip")
    pad_oof["label"] = pad_oof["label"].astype(int)
    pad_oof["in_age_analysis"] = pad_oof["in_age_analysis"].astype(str) == "True"

    ref = pad_oof[pad_oof["model"] == "M1"].reset_index(drop=True)
    y = ref["label"].to_numpy()
    grp = ref["age_group"].to_numpy()
    in_age = ref["in_age_analysis"].to_numpy()
    boot_idx = cm.make_pad_boot_indices(ref, cm.N_BOOT, cm.SEED)

    inner = pd.read_csv(lesions.with_name("pad_inner_lesion_probs.csv"), float_precision="round_trip")
    cal_log = {}

    op_preds: dict[str, dict[str, np.ndarray]] = {
        "spec=0.80": {},
        "sens=0.80": {},
        "acc=0.75": {},
        "tau=0.50": {},
        "youden_max": {},
        "youden_aligned_J0.50": {},
    }
    col_map = {
        "spec=0.80": "pred_spec80",
        "sens=0.80": "pred_sens80",
        "acc=0.75": "pred_acc75",
        "tau=0.50": "pred_05",
        "youden_max": "pred_youden",
    }
    for m in MODELS:
        sub = pad_oof[pad_oof["model"] == m].reset_index(drop=True)
        assert np.array_equal(sub["lesion_key"].values, ref["lesion_key"].values)
        # The exact inner scores from PAD step 02 replace a second fit of all
        # selected estimators. Each score must belong to a training lesion.
        by_fold = inner[inner.model == m]
        pred = np.empty(len(sub), dtype=int)
        cal_log[m] = []
        for fold in sorted(sub.outer_fold.unique()):
            test = sub.outer_fold.eq(fold)
            rows = by_fold[by_fold.held_out_fold == fold]
            if not rows.lesion_key.is_unique or set(rows.lesion_key) != set(sub.loc[~test, "lesion_key"]):
                raise ValueError(f"Invalid PAD calibration membership for {m} {fold}")
            cut, info = _select_youden_aligned_cut(rows.prob.to_numpy(), rows.label.to_numpy(), 0.50)
            pred[test] = (sub.loc[test, "prob"] >= cut).astype(int)
            cal_log[m].append({"outer_fold": fold, "cut": cut, **info})
        op_preds["youden_aligned_J0.50"][m] = pred
        for op_name, col in col_map.items():
            op_preds[op_name][m] = sub[col].to_numpy().astype(int)

    summary, df_out = _evaluate_operating_points(
        y=y,
        group_arr=grp,
        in_fair_mask=in_age,
        groups=["<50", "50-64", ">=65"],
        hi_grp=">=65",
        lo_grp="<50",
        primary_metric="spec",
        boot_indices=boot_idx,
        op_preds=op_preds,
        family_prefix="F_pad_multithresh",
    )
    return {"operating_points": summary, "youden_aligned_cal": cal_log}, df_out


def main() -> int:
    print("=" * 78)
    print("FAIRNESS STEP 05  MULTI-THRESHOLD & DUAL-ERROR (Acc, BAcc, Youden J)")
    print("=" * 78)
    ddi_res, ddi_df = run_ddi(REPLAY / "ddi/predictions/threshold_assignments.csv")
    pad_res, pad_df = run_pad(REPLAY / "pad/predictions/pad_oof_lesion_probs.csv")

    cm.save_csv(ddi_df, TAB_DIR, "Ext_Table1_DDI_MultiThreshold_DualError")
    cm.save_csv(pad_df, TAB_DIR, "Ext_Table2_PAD_MultiThreshold_DualError")
    (TAB_DIR / "ext_multithreshold_results.json").write_text(
        json.dumps({"ddi": ddi_res, "pad": pad_res}, indent=2), encoding="utf-8"
    )

    print("\n-- DDI Multi-Threshold Summary (key cols) --")
    print(ddi_df[["Operating_Point", "Model", "Sens", "Spec", "Acc", "BAcc", "Youden_J", "Delta_Sens", "Delta_Sens_Holm", "Delta_BAcc", "Delta_BAcc_Holm"]].to_string(index=False))
    print("\n-- PAD Multi-Threshold Summary (key cols) --")
    print(pad_df[["Operating_Point", "Model", "Sens", "Spec", "Acc", "BAcc", "Youden_J", "Delta_Spec", "Delta_Spec_Holm", "Delta_BAcc", "Delta_BAcc_Holm"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
