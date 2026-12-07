"""05_robustness.py

Threshold-sensitivity analysis for the fairness conclusions.

Three operating rules are compared, all of them calibrated WITHOUT touching the
outer test fold:

  (1) tau80   : 80% overall specificity, tau_k = empirical inner ROC operating point
                (this is the primary analysis, re-read from 03)
  (2) tau0.5  : fixed probability threshold 0.50
  (3) tauJ    : Youden's J maximiser, tau_k = argmax_t [Sens_inner(t) + Spec_inner(t) - 1]
                computed on the same inner-OOF scores

For each rule we recompute Sensitivity, Specificity, F1 and the V-VI minus I-II
gaps, then check whether the sign and the model ranking of the gaps survive.

Single source of truth
----------------------
Every reported metric value and 95% CI for the primary tau80 rule is taken from
outputs/ddi/tables/stats_results.json, not recomputed here. The per-image labels are
still read so the two alternative rules can be scored, and the tau80 numbers are
re-derived only to assert that they reproduce the sidecar exactly.

Outputs
-------
outputs/ddi/tables/Table5_Robustness_Thresholds.csv
outputs/ddi/predictions/oof_by_threshold.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "outputs" / "ddi" / "predictions"
TABLES = ROOT / "outputs" / "ddi" / "tables"
MODELS = ["M1", "M2", "M3a", "M3b", "M4a", "M4b"]
RULES = ["tau80", "tau0.5", "tauJ"]
SCHEMA_EXPECTED_PREFIX = "2."


def youden_threshold(p: np.ndarray, y: np.ndarray) -> float:
    """Threshold maximising sensitivity + specificity - 1 on given scores."""
    order = np.argsort(p)
    ps, ys = p[order], y[order]
    n_pos = int(ys.sum())
    n_neg = int(len(ys) - n_pos)
    # sweep candidate cut points between distinct scores
    cand = np.unique(ps)
    best_t, best_j = float(cand[0]), -np.inf
    cum_pos = np.cumsum(ys)        # positives at or below index i
    for t in cand:
        k = np.searchsorted(ps, t, side="left")  # predict positive when p >= t
        tp = n_pos - cum_pos[k - 1] if k > 0 else n_pos
        fp = (len(ps) - k) - tp
        sens = tp / n_pos if n_pos else 0.0
        spec = (n_neg - fp) / n_neg if n_neg else 0.0
        j = sens + spec - 1
        if j > best_j:
            best_j, best_t = j, float(t)
    return best_t


def metrics(y, p, d):
    pos, neg = y == 1, y == 0
    tp = int((d[pos] == 1).sum()); fn = int((d[pos] == 0).sum())
    fp = int((d[neg] == 1).sum()); tn = int((d[neg] == 0).sum())
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) > 0 else 0.0
    return dict(sens=sens, spec=spec, f1=f1, auc=rank_auc(y, p),
                brier=float(np.mean((p - y) ** 2)), tp=tp, fn=fn, fp=fp, tn=tn)


def rank_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Rank-based AUC (Mann-Whitney, tie-corrected), same definition as 04."""
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = stats.rankdata(p)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def load_stats() -> dict:
    """Load the single source of truth written by 04_stats_analysis.py."""
    path = TABLES / "stats_results.json"
    if not path.exists():
        raise SystemExit(f"missing {path}; run 04_stats_analysis.py first")
    stats_res = json.loads(path.read_text(encoding="utf-8"))
    version = str(stats_res.get("schema_version", ""))
    if not version.startswith(SCHEMA_EXPECTED_PREFIX):
        raise SystemExit(
            f"stats_results.json schema_version {version!r} is not the "
            f"{SCHEMA_EXPECTED_PREFIX}x contract this script expects"
        )
    for m in MODELS:
        if m not in stats_res.get("metrics", {}):
            raise SystemExit(f"stats_results.json has no metrics block for {m}")
    return stats_res


def main() -> int:
    print("=" * 78)
    print("STEP 05  THRESHOLD ROBUSTNESS")
    print("=" * 78)

    stats_res = load_stats()
    prov = stats_res["provenance"]
    print(f"stats_results.json schema {stats_res['schema_version']}, "
          f"n_boot={prov['n_boot']}, seed={prov['seed']}, "
          f"{prov['n_images']} images")

    oof = pd.read_csv(PRED / "oof_probabilities.csv")
    inner = pd.read_csv(PRED / "inner_oof_probs.csv")
    meta = oof[oof["model"] == "M1"].sort_values("row_index").reset_index(drop=True)
    y = meta["malignant"].to_numpy().astype(int)
    tone = meta["skin_tone"].to_numpy().astype(int)
    print(f"images {len(meta)}, inner-OOF rows {len(inner)}")

    # --- Youden threshold per (model, outer fold) from inner OOF -------------
    youden = {}
    for m in MODELS:
        youden[m] = {}
        sub_m = inner[inner["model"] == m]
        for k in sorted(sub_m["outer_fold"].unique()):
            s = sub_m[sub_m["outer_fold"] == k]
            youden[m][int(k)] = youden_threshold(
                s["p_inner"].to_numpy(), s["malignant"].to_numpy().astype(int)
            )
        vals = list(youden[m].values())
        print(f"  {m}: Youden tau per fold "
              + ", ".join(f"{v:.4f}" for v in vals)
              + f"  (mean {np.mean(vals):.4f} +/- {np.std(vals, ddof=1):.4f})")

    rows = []
    long_rows = []
    summary = {}
    for m in MODELS:
        sub = oof[oof["model"] == m].sort_values("row_index")
        p = sub["prob"].to_numpy()
        fold = sub["outer_fold"].to_numpy()
        tau80 = sub["tau_fold"].to_numpy()
        tauJ = np.array([youden[m][int(f)] for f in fold])

        summary[m] = {}
        for rule in RULES:
            tau = {"tau80": tau80, "tau0.5": np.full(len(p), 0.5), "tauJ": tauJ}[rule]
            d = (p >= tau).astype(int)
            allm = metrics(y, p, d)
            lo = metrics(y[tone == 12], p[tone == 12], d[tone == 12])
            hi = metrics(y[tone == 56], p[tone == 56], d[tone == 56])
            dsens = hi["sens"] - lo["sens"]
            df1 = hi["f1"] - lo["f1"]
            summary[m][rule] = dict(all=allm, lo=lo, hi=hi, dsens=dsens, df1=df1,
                                    tau_mean=float(np.mean(tau)))
            # primary rule: replace the recomputed point estimates with the values
            # published in the sidecar, and attach the bootstrap CIs from there
            if rule == "tau80":
                side = stats_res["metrics"][m]
                recomputed = {"sens": allm["sens"], "spec": allm["spec"],
                              "f1": allm["f1"], "auc": allm["auc"],
                              "brier": allm["brier"]}
                for metric, value in recomputed.items():
                    published = side["Overall"][metric]["point"]
                    if abs(value - published) > 1e-9:
                        raise SystemExit(
                            f"{m}: recomputed overall {metric} {value} != sidecar "
                            f"{published}; stats_results.json is out of date"
                        )
                allm = {
                    "sens": side["Overall"]["sens"]["point"],
                    "spec": side["Overall"]["spec"]["point"],
                    "f1": side["Overall"]["f1"]["point"],
                    "auc": side["Overall"]["auc"]["point"],
                    "brier": side["Overall"]["brier"]["point"],
                    "tp": allm["tp"], "fn": allm["fn"],
                    "fp": allm["fp"], "tn": allm["tn"],
                }
                lo = {
                    "sens": side["FST I-II"]["sens"]["point"],
                    "spec": side["FST I-II"]["spec"]["point"],
                    "f1": side["FST I-II"]["f1"]["point"],
                    "tp": lo["tp"], "fn": lo["fn"], "fp": lo["fp"], "tn": lo["tn"],
                }
                hi = {
                    "sens": side["FST V-VI"]["sens"]["point"],
                    "spec": side["FST V-VI"]["spec"]["point"],
                    "f1": side["FST V-VI"]["f1"]["point"],
                    "tp": hi["tp"], "fn": hi["fn"], "fp": hi["fp"], "tn": hi["tn"],
                }
                dsens = side["FST V-VI"]["sens"]["point"] - side["FST I-II"]["sens"]["point"]
                df1 = side["FST V-VI"]["f1"]["point"] - side["FST I-II"]["f1"]["point"]
                gap_rec = stats_res["gap"][m]
                # consistency: sidecar gap must equal the difference of its own points
                if abs(gap_rec["dsens"] - dsens) > 1e-9:
                    raise SystemExit(
                        f"{m}: sidecar dsens {gap_rec['dsens']} != "
                        f"point difference {dsens}"
                    )
                summary[m][rule] = dict(all=allm, lo=lo, hi=hi, dsens=dsens, df1=df1,
                                        tau_mean=float(np.mean(tau)),
                                        dsens_p_holm=gap_rec["dsens_p_holm"])
                rows.append({
                    "Model": m,
                    "Threshold rule": rule,
                    "tau (mean over folds)": f"{np.mean(tau):.4f}",
                    "Overall Sensitivity": f"{allm['sens']:.3f}",
                    "Overall Sensitivity 95% CI":
                        f"{side['Overall']['sens']['ci95'][0]:.3f}-"
                        f"{side['Overall']['sens']['ci95'][1]:.3f}",
                    "Overall Specificity": f"{allm['spec']:.3f}",
                    "Overall Specificity 95% CI":
                        f"{side['Overall']['spec']['ci95'][0]:.3f}-"
                        f"{side['Overall']['spec']['ci95'][1]:.3f}",
                    "Overall F1": f"{allm['f1']:.3f}",
                    "Overall F1 95% CI":
                        f"{side['Overall']['f1']['ci95'][0]:.3f}-"
                        f"{side['Overall']['f1']['ci95'][1]:.3f}",
                    "Overall AUC": f"{allm['auc']:.3f}",
                    "Overall AUC 95% CI":
                        f"{side['Overall']['auc']['ci95'][0]:.3f}-"
                        f"{side['Overall']['auc']['ci95'][1]:.3f}",
                    "Overall Brier": f"{allm['brier']:.3f}",
                    "Overall Brier 95% CI":
                        f"{side['Overall']['brier']['ci95'][0]:.3f}-"
                        f"{side['Overall']['brier']['ci95'][1]:.3f}",
                    "Sensitivity FST I-II": f"{lo['sens']:.3f}",
                    "Sensitivity FST V-VI": f"{hi['sens']:.3f}",
                    "Delta Sens (V-VI - I-II)": f"{dsens:+.3f}",
                    "Delta Sens 95% CI":
                        f"{gap_rec['dsens_ci95'][0]:+.3f} to {gap_rec['dsens_ci95'][1]:+.3f}",
                    "Delta Sens bootstrap p (raw)": f"{gap_rec['dsens_p_raw']:.4f}",
                    "Delta Sens p (Holm)": f"{gap_rec['dsens_p_holm']:.4f}",
                    "Specificity FST I-II": f"{lo['spec']:.3f}",
                    "Specificity FST V-VI": f"{hi['spec']:.3f}",
                    "F1 FST I-II": f"{lo['f1']:.3f}",
                    "F1 FST V-VI": f"{hi['f1']:.3f}",
                    "Delta F1 (V-VI - I-II)": f"{df1:+.3f}",
                    "Delta F1 95% CI":
                        f"{gap_rec['df1_ci95'][0]:+.3f} to {gap_rec['df1_ci95'][1]:+.3f}",
                    "Metric source": "stats_results.json",
                })
            else:
                rows.append({
                    "Model": m,
                    "Threshold rule": rule,
                    "tau (mean over folds)": f"{np.mean(tau):.4f}",
                    "Overall Sensitivity": f"{allm['sens']:.3f}",
                    "Overall Sensitivity 95% CI": "",
                    "Overall Specificity": f"{allm['spec']:.3f}",
                    "Overall Specificity 95% CI": "",
                    "Overall F1": f"{allm['f1']:.3f}",
                    "Overall F1 95% CI": "",
                    "Overall AUC": f"{allm['auc']:.3f}",
                    "Overall AUC 95% CI": "",
                    "Overall Brier": f"{allm['brier']:.3f}",
                    "Overall Brier 95% CI": "",
                    "Sensitivity FST I-II": f"{lo['sens']:.3f}",
                    "Sensitivity FST V-VI": f"{hi['sens']:.3f}",
                    "Delta Sens (V-VI - I-II)": f"{dsens:+.3f}",
                    "Delta Sens 95% CI": "not bootstrapped (robustness rule)",
                    "Delta Sens bootstrap p (raw)": "",
                    "Delta Sens p (Holm)": "",
                    "Specificity FST I-II": f"{lo['spec']:.3f}",
                    "Specificity FST V-VI": f"{hi['spec']:.3f}",
                    "F1 FST I-II": f"{lo['f1']:.3f}",
                    "F1 FST V-VI": f"{hi['f1']:.3f}",
                    "Delta F1 (V-VI - I-II)": f"{df1:+.3f}",
                    "Delta F1 95% CI": "",
                    "Metric source": "recomputed for this robustness rule",
                })
            for i in range(len(p)):
                long_rows.append({
                    "model": m, "rule": rule, "row_index": int(i),
                    "DDI_ID": int(meta.loc[i, "DDI_ID"]),
                    "skin_tone": int(tone[i]), "malignant": int(y[i]),
                    "prob": float(p[i]), "tau": float(tau[i]), "pred": int(d[i]),
                })

    t5 = pd.DataFrame(rows)
    t5.to_csv(TABLES / "Table5_Robustness_Thresholds.csv", index=False, encoding="utf-8")
    pd.DataFrame(long_rows).to_csv(
        PRED / "oof_by_threshold.csv", index=False, encoding="utf-8"
    )

    # --- direction and ranking consistency ----------------------------------
    print("\n" + "=" * 78)
    print("DELTA SENS UNDER THE THREE THRESHOLD RULES")
    print("=" * 78)
    print(f"{'Model':<6}{'tau80':>10}{'tau0.5':>10}{'tauJ':>10}   sign stable?")
    sign_stable = {}
    for m in MODELS:
        v = [summary[m][r]["dsens"] for r in RULES]
        same = (all(x > 0 for x in v) or all(x < 0 for x in v))
        sign_stable[m] = bool(same)
        print(f"{m:<6}" + "".join(f"{x:>10.3f}" for x in v) + f"   {'yes' if same else 'NO'}")

    print("\nDELTA F1 UNDER THE THREE THRESHOLD RULES")
    print(f"{'Model':<6}{'tau80':>10}{'tau0.5':>10}{'tauJ':>10}   sign stable?")
    sign_stable_f1 = {}
    for m in MODELS:
        v = [summary[m][r]["df1"] for r in RULES]
        same = (all(x > 0 for x in v) or all(x < 0 for x in v))
        sign_stable_f1[m] = bool(same)
        print(f"{m:<6}" + "".join(f"{x:>10.3f}" for x in v) + f"   {'yes' if same else 'NO'}")

    print("\nMODEL RANKING BY DELTA SENS (most negative = largest deep-tone drop)")
    ranking = {}
    for r in RULES:
        order = sorted(MODELS, key=lambda m: summary[m][r]["dsens"])
        ranking[r] = order
        print(f"  {r:<7}: {' < '.join(order)}")
    tau_order = [MODELS.index(m) for m in ranking["tau80"]]
    kendall = {}
    for r in ("tau0.5", "tauJ"):
        ord_r = [ranking["tau80"].index(m) for m in ranking[r]]
        kendall[r] = float(stats.kendalltau(tau_order, ord_r).statistic)
    print(f"  Kendall tau vs tau80: {kendall}")

    print("\nREALISED OVERALL SPECIFICITY (target 0.80 for tau80, target ~0.50 for tau0.5)")
    for m in MODELS:
        vals = [f"{summary[m][r]['all']['spec']:.3f}" for r in RULES]
        print(f"  {m:<6} " + "  ".join(f"{r}={v}" for r, v in zip(RULES, vals)))

    # --- primary-rule values must equal the sidecar -------------------------
    print("\nPRIMARY RULE CROSS-CHECK (Table5 tau80 versus stats_results.json)")
    print(f"{'Model':<6}{'Sens':>7}{'Spec':>7}{'dSens':>8}{'p raw':>9}{'p Holm':>9}")
    for m in MODELS:
        s = summary[m]["tau80"]
        g = stats_res["gap"][m]
        print(f"{m:<6}{s['all']['sens']:>7.3f}{s['all']['spec']:>7.3f}"
              f"{s['dsens']:>+8.3f}{g['dsens_p_raw']:>9.4f}{g['dsens_p_holm']:>9.4f}")
    print(f"  tau80 metrics identical to the sidecar: yes "
          f"(Table5 rows tagged 'Metric source = stats_results.json')")

    # --- which conclusion changes? -----------------------------------------
    print("\n" + "=" * 78)
    print("ROBUSTNESS VERDICT")
    print("=" * 78)
    n_stable_sens = sum(sign_stable.values())
    n_stable_f1 = sum(sign_stable_f1.values())
    print(f"  Delta Sens sign stable in {n_stable_sens}/6 models")
    print(f"  Delta F1   sign stable in {n_stable_f1}/6 models")
    print(f"  Kendall tau of model ranking (tau0.5 vs tau80) = {kendall['tau0.5']:.3f}")
    print(f"  Kendall tau of model ranking (tauJ  vs tau80) = {kendall['tauJ']:.3f}")

    print(f"\nwritten: {TABLES/'Table5_Robustness_Thresholds.csv'}")
    print(f"written: {PRED/'oof_by_threshold.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
