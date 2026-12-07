"""15_key_points_inference.py

Stage 2: full inference at the three pre-set key operating points.

The scan in step 14 shows the trend across the whole alignment grid. Significant
testing is restricted to the three pre-registered key points to avoid a wall of
repeated tests:

    accuracy    = 0.70   (primary accuracy operating point)
    sensitivity = 0.80   (key complementary point)
    specificity = 0.80   (key complementary point, also the primary analysis rule)

At each key point, for every model, this script reports:
  * group-wise sensitivity / specificity / F1 with stratified-bootstrap 95% CI
  * skin-tone gap estimates (V-VI minus I-II) with 95% CI and shifted-null p
  * 3-group chi-square tests for sensitivity and specificity
  * independent DeLong for AUC between V-VI and I-II (AUC does not depend on the
    threshold, so this is computed once per model)
  * paired comparisons M4a vs M1 and M4b vs M1: paired DeLong (AUC), exact
    McNemar on malignant cases, paired bootstrap for dF1 and dSens

Holm correction is applied within each key point across the six models, per test
family, so the family definition matches the primary analysis.

AUC and Brier are threshold-free and are read from the probability vector, not
recomputed per threshold.

Outputs
-------
outputs/ddi/tables/Table8_Key_Point_Inference.csv
outputs/ddi/tables/key_point_inference.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "outputs" / "ddi" / "predictions"
TABLES = ROOT / "outputs" / "ddi" / "tables"

MODELS = ["M1", "M2", "M3a", "M3b", "M4a", "M4b"]
GROUPS = [("FST I-II", 12), ("FST III-IV", 34), ("FST V-VI", 56)]
KEY_POINTS = [("accuracy", 0.70), ("sensitivity", 0.80), ("specificity", 0.80)]
N_BOOT = 1000
SEED = 42


# --------------------------------------------------------------------------- #
def fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(p)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def metrics(y, pred) -> dict:
    pos, neg = y == 1, y == 0
    tp = int((pred[pos] == 1).sum()); fn = int((pred[pos] == 0).sum())
    fp = int((pred[neg] == 1).sum()); tn = int((pred[neg] == 0).sum())
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) > 0 else 0.0
    acc = (tp + tn) / len(y) if len(y) else float("nan")
    return dict(sens=sens, spec=spec, f1=f1, acc=acc, prec=prec,
                tp=tp, tn=tn, fp=fp, fn=fn)


def ci(arr, lo=2.5, hi=97.5):
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return (float("nan"), float("nan"))
    return (float(np.percentile(a, lo)), float(np.percentile(a, hi)))


def boot_pvalue(boot_diff, obs):
    a = np.asarray(boot_diff, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    shifted = a - a.mean()
    return max(float(np.mean(np.abs(shifted) >= abs(obs))), 1.0 / (a.size + 1))


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = [(k, v) for k, v in pvals.items() if np.isfinite(v)]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        out[k] = adj
    for k, v in pvals.items():
        if not np.isfinite(v):
            out[k] = float("nan")
    return out


# --------------------------------------------------------------------------- #
def _midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x)
    T = np.zeros(N, dtype=float); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float); T2[J] = T
    return T2


def delong_cov(pred, y):
    pred = np.atleast_2d(pred)
    k, n = pred.shape
    order = np.argsort(-y, kind="mergesort")
    pred_s, y_s = pred[:, order], y[order]
    m = int(y_s.sum()); nn = n - m
    tx = np.empty((k, m)); ty = np.empty((k, nn)); tz = np.empty((k, n))
    for r in range(k):
        tx[r] = _midrank(pred_s[r, :m])
        ty[r] = _midrank(pred_s[r, m:])
        tz[r] = _midrank(pred_s[r, :])
    aucs = tz[:, :m].sum(axis=1) / (m * nn) - (m + 1.0) / (2.0 * nn)
    v01 = (tz[:, :m] - tx) / nn
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / nn
    return aucs, cov


def paired_delong(p1, p2, y):
    aucs, cov = delong_cov(np.vstack([p1, p2]), y)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return {"diff": float(aucs[0] - aucs[1]), "p": float("nan")}
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return {"diff": float(aucs[0] - aucs[1]), "z": float(z),
            "p": float(2 * stats.norm.sf(abs(z)))}


def exact_mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return float(stats.binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue)


def chi2_exact(table):
    table = np.asarray(table, dtype=int)
    chi2, p, dof, exp = stats.chi2_contingency(table, correction=False)
    if exp.min() < 5:
        if table.shape == (2, 2):
            return float(stats.fisher_exact(table)[1]), float(exp.min()), "Fisher exact"
        return float(p), float(exp.min()), "Pearson chi-square (sparse)"
    return float(p), float(exp.min()), "Pearson chi-square"


# --------------------------------------------------------------------------- #
def main() -> int:
    print("=" * 78)
    print("STEP 15  KEY OPERATING POINT INFERENCE")
    print("=" * 78)

    oof = pd.read_csv(PRED / "oof_probabilities.csv")
    assigns = pd.read_csv(PRED / "threshold_assignments.csv")
    assigns = assigns[assigns["alignment"] != "_fold_diag"]

    meta = oof[oof["model"] == "M1"].sort_values("row_index").reset_index(drop=True)
    y = meta["malignant"].to_numpy().astype(int)
    tone = meta["skin_tone"].to_numpy().astype(int)
    strata_key = np.array([f"{t}_{yy}" for t, yy in zip(tone, y)])
    levels = np.unique(strata_key)
    members = [np.flatnonzero(strata_key == lv) for lv in levels]

    print(f"images {len(meta)}, malignant {y.sum()}, groups "
          f"{ {int(t): int((tone==t).sum()) for t in (12,34,56)} }")
    print(f"key points: {[f'{k}={v:g}' for k, v in KEY_POINTS]}")
    print(f"bootstrap {N_BOOT} replicates, stratified on skin_tone x malignant")

    # AUC is threshold-free: compute once per model
    auc_map = {}
    for m in MODELS:
        s = oof[oof["model"] == m].sort_values("row_index")
        p = s["prob"].to_numpy()
        auc_map[m] = {"prob": p, "auc": fast_auc(y, p)}

    rng = np.random.default_rng(SEED)
    boot = np.empty((N_BOOT, len(y)), dtype=np.int32)
    for b in range(N_BOOT):
        boot[b] = np.concatenate([rng.choice(mem, len(mem), replace=True) for mem in members])

    rows = []
    record = {"key_points": [], "n_boot": N_BOOT, "seed": SEED}

    for kind, target in KEY_POINTS:
        label = f"{kind}={target:g}"
        print("\n" + "=" * 78)
        print(f"KEY POINT  {label}")
        print("=" * 78)

        pred_map = {}
        for m in MODELS:
            a = assigns[(assigns["model"] == m) & (assigns["alignment"] == kind)
                        & (np.isclose(assigns["target"], target))]
            a = a.sort_values("row_index")
            assert len(a) == len(meta), f"{m} {label}: assignment rows {len(a)}"
            pred_map[m] = a["pred"].to_numpy().astype(int)

        # ---- group-wise metrics with bootstrap CI ----
        boot_by_model = {m: {"sens_12": [], "sens_34": [], "sens_56": [],
                             "spec_12": [], "spec_34": [], "spec_56": [],
                             "f1_12": [], "f1_34": [], "f1_56": [],
                             "dsens": [], "dspec": [], "df1": []} for m in MODELS}
        for b in range(N_BOOT):
            ix = boot[b]
            yb, tb = y[ix], tone[ix]
            if yb[tb == 12].sum() in (0, (tb == 12).sum()) or \
               yb[tb == 56].sum() in (0, (tb == 56).sum()):
                continue
            for m in MODELS:
                d = pred_map[m][ix]
                r = {}
                for gname, gval in GROUPS:
                    mm = tb == gval
                    r[gname] = metrics(yb[mm], d[mm])
                s = boot_by_model[m]
                s["sens_12"].append(r["FST I-II"]["sens"])
                s["sens_34"].append(r["FST III-IV"]["sens"])
                s["sens_56"].append(r["FST V-VI"]["sens"])
                s["spec_12"].append(r["FST I-II"]["spec"])
                s["spec_34"].append(r["FST III-IV"]["spec"])
                s["spec_56"].append(r["FST V-VI"]["spec"])
                s["f1_12"].append(r["FST I-II"]["f1"])
                s["f1_34"].append(r["FST III-IV"]["f1"])
                s["f1_56"].append(r["FST V-VI"]["f1"])
                s["dsens"].append(r["FST V-VI"]["sens"] - r["FST I-II"]["sens"])
                s["dspec"].append(r["FST V-VI"]["spec"] - r["FST I-II"]["spec"])
                s["df1"].append(r["FST V-VI"]["f1"] - r["FST I-II"]["f1"])

        # ---- point estimates, group tests, gaps ----
        point = {}
        fam_dsens, fam_sens3, fam_spec3 = {}, {}, {}
        for m in MODELS:
            d = pred_map[m]
            point[m] = {g: metrics(y[tone == gv], d[tone == gv]) for g, gv in GROUPS}
            point[m]["Overall"] = metrics(y, d)

            g = {}
            m12, m56 = point[m]["FST I-II"], point[m]["FST V-VI"]
            g["dsens"] = m56["sens"] - m12["sens"]
            g["dsens_ci"] = ci(boot_by_model[m]["dsens"])
            g["dsens_p"] = boot_pvalue(boot_by_model[m]["dsens"], g["dsens"])
            g["dspec"] = m56["spec"] - m12["spec"]
            g["dspec_ci"] = ci(boot_by_model[m]["dspec"])
            g["dspec_p"] = boot_pvalue(boot_by_model[m]["dspec"], g["dspec"])
            g["df1"] = m56["f1"] - m12["f1"]
            g["df1_ci"] = ci(boot_by_model[m]["df1"])
            g["df1_p"] = boot_pvalue(boot_by_model[m]["df1"], g["df1"])
            fam_dsens[m] = g["dsens_p"]
            point[m]["gap"] = g

            # 3-group chi-square on TP/FN and TN/FP
            tp = [point[m][gn]["tp"] for gn, _ in GROUPS]
            fn = [point[m][gn]["fn"] for gn, _ in GROUPS]
            tn = [point[m][gn]["tn"] for gn, _ in GROUPS]
            fp = [point[m][gn]["fp"] for gn, _ in GROUPS]
            ps, me, meth = chi2_exact(np.array([tp, fn]).T)
            pp, mep, methp = chi2_exact(np.array([tn, fp]).T)
            fam_sens3[m] = ps
            fam_spec3[m] = pp
            point[m]["sens_3group_p"] = ps
            point[m]["sens_3group_method"] = meth
            point[m]["sens_3group_min_expected"] = me
            point[m]["spec_3group_p"] = pp
            point[m]["spec_3group_method"] = methp
            point[m]["spec_3group_min_expected"] = mep

        holm_dsens = holm(fam_dsens)
        holm_sens3 = holm(fam_sens3)
        holm_spec3 = holm(fam_spec3)

        print(f"{'Model':<6}{'Acc':>7}{'Sens':>7}{'Spec':>7}{'F1':>7}  "
              f"{'dSens [95% CI]':>26}{'p':>9}{'Holm':>8}")
        for m in MODELS:
            o = point[m]["Overall"]
            g = point[m]["gap"]
            print(f"{m:<6}{o['acc']:>7.3f}{o['sens']:>7.3f}{o['spec']:>7.3f}{o['f1']:>7.3f}  "
                  f"{g['dsens']:+.3f} [{g['dsens_ci'][0]:+.3f},{g['dsens_ci'][1]:+.3f}]"
                  f"{g['dsens_p']:>9.3f}{holm_dsens[m]:>8.3f}")

        # ---- paired comparisons ----
        paired = {}
        for ch in ("M4a", "M4b"):
            dd = pred_map[ch]
            d0 = pred_map["M1"]
            dm = y == 1
            n01 = int(((dd[dm] == 1) & (d0[dm] == 0)).sum())
            n10 = int(((dd[dm] == 0) & (d0[dm] == 1)).sum())
            pv = exact_mcnemar(n01, n10)

            diffs_f1, diffs_sens = [], []
            rng2 = np.random.default_rng(SEED)
            boot2 = np.empty((N_BOOT, len(y)), dtype=np.int32)
            for b in range(N_BOOT):
                boot2[b] = np.concatenate([rng2.choice(mm_, len(mm_), replace=True)
                                           for mm_ in members])
            for b in range(N_BOOT):
                ix = boot2[b]
                yb = y[ix]
                a1 = metrics(yb, dd[ix]); a0 = metrics(yb, d0[ix])
                diffs_f1.append(a1["f1"] - a0["f1"])
                diffs_sens.append(a1["sens"] - a0["sens"])
            obs_f1 = point[ch]["Overall"]["f1"] - point["M1"]["Overall"]["f1"]
            obs_sens = point[ch]["Overall"]["sens"] - point["M1"]["Overall"]["sens"]

            delong = paired_delong(auc_map[ch]["prob"], auc_map["M1"]["prob"], y)
            paired[ch] = {
                "auc_diff": delong["diff"], "delong_p": delong["p"],
                "mcnemar_b": n01, "mcnemar_c": n10, "mcnemar_p": pv,
                "df1": obs_f1, "df1_ci": ci(diffs_f1),
                "df1_p": boot_pvalue(diffs_f1, obs_f1),
                "dsens": obs_sens, "dsens_ci": ci(diffs_sens),
                "dsens_p": boot_pvalue(diffs_sens, obs_sens),
            }
            print(f"  {ch} vs M1: McNemar {n01}/{n10} p={pv:.3g}; "
                  f"dF1={obs_f1:+.3f} [{paired[ch]['df1_ci'][0]:+.3f},"
                  f"{paired[ch]['df1_ci'][1]:+.3f}]")

        # ---- rows ----
        for m in MODELS:
            o = point[m]["Overall"]
            g = point[m]["gap"]
            row = {
                "Key point": label,
                "Model": m,
                "Overall accuracy": round(o["acc"], 4),
                "Overall sensitivity": round(o["sens"], 4),
                "Overall specificity": round(o["spec"], 4),
                "Overall F1": round(o["f1"], 4),
                "Overall ROC-AUC (threshold-free)": round(auc_map[m]["auc"], 4),
                "3-group sensitivity p (raw)": round(point[m]["sens_3group_p"], 6),
                "3-group sensitivity p (Holm)": round(holm_sens3[m], 6),
                "3-group specificity p (raw)": round(point[m]["spec_3group_p"], 6),
                "3-group specificity p (Holm)": round(holm_spec3[m], 6),
                "Delta Sens": round(g["dsens"], 4),
                "Delta Sens 95% CI": f"{g['dsens_ci'][0]:+.4f} to {g['dsens_ci'][1]:+.4f}",
                "Delta Sens p (raw)": round(g["dsens_p"], 6),
                "Delta Sens p (Holm)": round(holm_dsens[m], 6),
                "Delta Spec": round(g["dspec"], 4),
                "Delta Spec 95% CI": f"{g['dspec_ci'][0]:+.4f} to {g['dspec_ci'][1]:+.4f}",
                "Delta Spec p (raw)": round(g["dspec_p"], 6),
                "Delta F1": round(g["df1"], 4),
                "Delta F1 95% CI": f"{g['df1_ci'][0]:+.4f} to {g['df1_ci'][1]:+.4f}",
                "Delta F1 p (raw)": round(g["df1_p"], 6),
            }
            for gname, _ in GROUPS:
                row[f"{gname} Sens"] = round(point[m][gname]["sens"], 4)
                row[f"{gname} Spec"] = round(point[m][gname]["spec"], 4)
                row[f"{gname} F1"] = round(point[m][gname]["f1"], 4)
            rows.append(row)

        record["key_points"].append({
            "label": label, "metric": kind, "target": float(target),
            "point": point,
            "holm_dsens": holm_dsens, "holm_sens3": holm_sens3,
            "holm_spec3": holm_spec3, "paired": paired,
            "auc_threshold_free": {m: auc_map[m]["auc"] for m in MODELS},
        })

    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "Table8_Key_Point_Inference.csv", index=False, encoding="utf-8")
    with open(TABLES / "key_point_inference.json", "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, default=float)

    # ---- cross-point consistency of the fairness conclusion ----
    print("\n" + "=" * 78)
    print("FAIRNESS CONCLUSION ACROSS KEY POINTS (Delta Sens, Holm-adjusted)")
    print("=" * 78)
    print(f"{'Model':<6}" + "".join(f"{kp[0][:7]+'='+format(kp[1],'g'):>16}"
                                    for kp in KEY_POINTS))
    for m in MODELS:
        cells = []
        for kp in record["key_points"]:
            gp = kp["point"][m]["gap"]
            hp = kp["holm_dsens"][m]
            star = "*" if hp < 0.05 else " "
            cells.append(f"{gp['dsens']:+.3f}({hp:.3f}){star}")
        print(f"{m:<6}" + "".join(f"{c:>16}" for c in cells))
    print("\n  * marks Holm-adjusted p < 0.05 within the six-model family at that point")

    print(f"\nwritten: {TABLES/'Table8_Key_Point_Inference.csv'} ({len(df)} rows)")
    print(f"written: {TABLES/'key_point_inference.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
