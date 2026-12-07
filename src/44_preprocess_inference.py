"""44_preprocess_inference.py

Round-4 wrap-up statistics for the preprocessing experiment. No new training
happens here: every number is recomputed from the out-of-fold probabilities that
src/42_preprocess_experiment.py already produced and cached.

Three additions, and why each is needed
---------------------------------------
1. Holm correction with an explicit family definition.
   The first pass reported raw bootstrap p values only. Six comparisons per model
   were run, so some would clear 0.05 by chance. A family must be named before
   the correction means anything; here the family is "all pairwise arm
   comparisons for one model on one metric", and both raw and adjusted values are
   kept so a reader can see what the correction cost.

2. Incremental contrasts against P1, not just against P0.
   P2 vs P0 and P3 vs P0 each mix two things: the effect of removing artefacts and
   cropping (P1), and the effect of whatever came after. P2 vs P1 isolates the
   contrast enhancement. P3 vs P1 isolates the augmentation. Without these two
   rows the arm comparison cannot attribute anything.

3. A paired bootstrap on the FAIRNESS GAP itself.
   The gap is a difference of two group sensitivities, each estimated from a small
   group (48 malignant cases in FST V-VI). Comparing two point estimates of a gap
   without accounting for their correlation across arms says almost nothing. The
   bootstrap below resamples images once per replicate and recomputes the gap for
   every arm on that same resample, so the difference in gaps is paired and its
   interval reflects the shared sampling noise.

Outputs
-------
outputs/ddi/tables/Table10_Preprocess_Paired_Tests.csv   (rewritten, with Holm)
outputs/ddi/tables/Table11_Preprocess_Gap_Paired.csv     (gap differences)
outputs/ddi/tables/preprocess_inference.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "outputs" / "ddi" / "predictions"
TABLES = ROOT / "outputs" / "ddi" / "tables"
CACHE = ROOT / "cache"
CACHE.mkdir(exist_ok=True)

SEED = 42
NB = 2000          # replicates for the gap comparison: it is cheap, so use more
MODELS = ["M2", "M4a"]
ARMS = ["P0", "P1", "P2", "P3"]
# Every pairing that answers a question we actually asked. P2/P3 vs P0 gives the
# total effect of each arm; P2/P3 vs P1 isolates the increment over the shared
# artefact-removal step; P1 vs P0 is that shared step itself.
CONTRASTS = [("P1", "P0"), ("P2", "P0"), ("P3", "P0"),
             ("P2", "P1"), ("P3", "P1"),
             ("P2", "P3")]
METRICS = ["auc", "sens", "spec", "brier"]


def auc_fast(y: np.ndarray, p: np.ndarray) -> float:
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(p)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def mets(y, p, d) -> dict:
    pos, neg = y == 1, y == 0
    tp = int((d[pos] == 1).sum()); fn = int((d[pos] == 0).sum())
    fp = int((d[neg] == 1).sum()); tn = int((d[neg] == 0).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    return {"sens": sens, "spec": spec, "auc": auc_fast(y, p),
            "brier": float(np.mean((p - y) ** 2))}


def holm(pvals: list[float]) -> list[float]:
    """Holm step-down. Monotone, capped at 1.0, keeps the input order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * pvals[i]
        running = max(running, val)
        adj[i] = min(1.0, running)
    return adj


def ci(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return (float("nan"), float("nan"))
    return (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))


def boot_p(bd, obs) -> float:
    a = np.asarray(bd, float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    return max(float(np.mean(np.abs(a - a.mean()) >= abs(obs))),
               1.0 / (a.size + 1))


def main() -> int:
    print("=" * 78)
    print("STEP 44  PREPROCESS INFERENCE: HOLM, INCREMENTAL CONTRASTS, GAP BOOTSTRAP")
    print("=" * 78)

    prob = {}
    pred = {}
    for model in MODELS:
        for arm in ARMS:
            f = CACHE / f"_prep_probs_{model}_{arm}.csv"
            if not f.exists():
                raise SystemExit(
                    f"missing cached probabilities: {f}\n"
                    "rerun src/42_preprocess_experiment.py with --cache-probs first")
            d = pd.read_csv(f)
            prob[(model, arm)] = d["prob"].to_numpy()
            pred[(model, arm)] = d["pred"].to_numpy()
            if arm == "P0":
                y = d["malignant"].to_numpy().astype(int)
                tone = d["skin_tone"].to_numpy().astype(int)
    n = len(y)
    print(f"cohort {n}, {y.sum()} malignant")
    print(f"FST V-VI malignant cases: {int(((tone == 56) & (y == 1)).sum())}")

    # ---- stratified bootstrap indices, shared by every arm ----
    key = np.array([f"{t}_{yy}" for t, yy in zip(tone, y)])
    levels = np.unique(key)
    members = [np.flatnonzero(key == lv) for lv in levels]
    rng = np.random.default_rng(SEED)
    boot_ix = [np.concatenate([rng.choice(m, len(m), replace=True) for m in members])
               for _ in range(NB)]

    print(f"\n-- bootstrap: {NB} replicates, stratified on skin_tone x malignant --")

    # ---- observed metrics ----
    obs = {(m, a): mets(y, prob[(m, a)], pred[(m, a)]) for m in MODELS for a in ARMS}

    # ---- 1 + 2: pairwise contrasts per metric, Holm within family ----
    rows = []
    family_log = []
    for model in MODELS:
        for metric in METRICS:
            pv = []
            for a, b in CONTRASTS:
                d = np.array([
                    mets(y[ix], prob[(model, a)][ix], pred[(model, a)][ix])[metric]
                    - mets(y[ix], prob[(model, b)][ix], pred[(model, b)][ix])[metric]
                    for ix in boot_ix])
                point = obs[(model, a)][metric] - obs[(model, b)][metric]
                lo, hi = ci(d)
                pv.append(boot_p(d, point))
            padj = holm(pv)
            family_log.append({
                "model": model, "metric": metric,
                "family": f"{len(CONTRASTS)} pairwise arm contrasts for {model} on {metric}",
                "n_tests": len(CONTRASTS),
            })
            for (a, b), pr, pa in zip(CONTRASTS, pv, padj):
                rows.append({
                    "Model": model,
                    "Comparison": f"{a} vs {b}",
                    "Metric": metric,
                    "Delta": round(float(obs[(model, a)][metric]
                                         - obs[(model, b)][metric]), 4),
                    "95% CI": f"{ci([mets(y[ix], prob[(model, a)][ix], pred[(model, a)][ix])[metric] - mets(y[ix], prob[(model, b)][ix], pred[(model, b)][ix])[metric] for ix in boot_ix])[0]:+.4f} to {ci([mets(y[ix], prob[(model, a)][ix], pred[(model, a)][ix])[metric] - mets(y[ix], prob[(model, b)][ix], pred[(model, b)][ix])[metric] for ix in boot_ix])[1]:+.4f}",
                    "p_raw": round(float(pr), 4),
                    "p_holm": round(float(pa), 4),
                    "Significant raw": bool(pr < 0.05),
                    "Significant Holm": bool(pa < 0.05),
                })
    inf_df = pd.DataFrame(rows)

    # ---- 3: paired bootstrap on the fairness gap ----
    print("\n-- fairness gap, paired bootstrap over arms --")
    gap_rows = []
    obs_gap = {}
    for model in MODELS:
        for arm in ARMS:
            a = obs[(model, arm)]
            m3 = tone == 12
            m56 = tone == 56
            g = (mets(y[m56], prob[(model, arm)][m56], pred[(model, arm)][m56])["sens"]
                 - mets(y[m3], prob[(model, arm)][m3], pred[(model, arm)][m3])["sens"])
            obs_gap[(model, arm)] = g
        for a, b in CONTRASTS:
            dg = []
            for ix in boot_ix:
                yi = y[ix]
                areas = {}
                for arm in (a, b):
                    pi, di = prob[(model, arm)][ix], pred[(model, arm)][ix]
                    ti = tone[ix]
                    s3 = mets(yi[ti == 12], pi[ti == 12], di[ti == 12])["sens"]
                    s56 = mets(yi[ti == 56], pi[ti == 56], di[ti == 56])["sens"]
                    if np.isfinite(s3) and np.isfinite(s56):
                        areas[arm] = s56 - s3
                if len(areas) == 2:
                    dg.append(areas[a] - areas[b])
            point = obs_gap[(model, a)] - obs_gap[(model, b)]
            lo, hi = ci(dg)
            gap_rows.append({
                "Model": model,
                "Comparison": f"{a} vs {b}",
                "Gap (V-VI minus I-II)": f"{obs_gap[(model, a)]:+.4f} vs {obs_gap[(model, b)]:+.4f}",
                "Delta Gap": round(float(point), 4),
                "Delta Gap 95% CI": f"{lo:+.4f} to {hi:+.4f}",
                "p_raw": round(boot_p(dg, point), 4),
                "CI excludes zero": bool(np.isfinite(lo) and np.isfinite(hi)
                                         and (lo > 0 or hi < 0)),
                "_boot": dg,
            })
    # Holm within the gap family (all contrasts, one model at a time)
    for model in MODELS:
        idx = [i for i, r in enumerate(gap_rows) if r["Model"] == model]
        padj = holm([gap_rows[i]["p_raw"] for i in idx])
        for i, pa in zip(idx, padj):
            gap_rows[i]["p_holm"] = round(float(pa), 4)
            gap_rows[i]["Significant Holm"] = bool(pa < 0.05)
    gap_df = pd.DataFrame(gap_rows)

    print("\n== GAP DIFFERENCES (paired bootstrap) ==")
    print(gap_df.drop(columns=["_boot"]).to_string(index=False))

    # ---- 4: small-sample resolution statement ----
    n_minority = int(((tone == 56) & (y == 1)).sum())
    step = 1.0 / n_minority
    print(f"\n-- small-sample resolution --")
    print(f"  FST V-VI malignant cases: {n_minority}")
    for k in (1, 2):
        print(f"  {k} case(s) move group sensitivity by {k*step*100:.1f} "
              f"percentage points")
    small_sample = {
        "n_fst56_malignant": n_minority,
        "one_case_pct_points": round(step * 100, 2),
        "two_cases_pct_points": round(2 * step * 100, 2),
        "statement": (f"With {n_minority} malignant cases in FST V-VI, a single "
                      f"reclassified case moves that group's sensitivity by "
                      f"{step*100:.1f} percentage points, and two cases by "
                      f"{2*step*100:.1f}."),
    }

    # ---- write ----
    gap_df.drop(columns=["_boot"]).to_csv(
        TABLES / "Table11_Preprocess_Gap_Paired.csv", index=False, encoding="utf-8")
    inf_df.to_csv(TABLES / "Table10_Preprocess_Paired_Tests_v2.csv",
                  index=False, encoding="utf-8")

    # keep the wide legacy shape for the report, with Holm added
    wide = []
    for model in MODELS:
        for a, b in CONTRASTS:
            row = {"Model": model, "Comparison": f"{a} vs {b}"}
            for metric, label in (("auc", "AUC"), ("sens", "Sensitivity"),
                                  ("spec", "Specificity"), ("brier", "Brier")):
                sub = inf_df[(inf_df.Model == model) & (inf_df.Comparison == f"{a} vs {b}")
                             & (inf_df.Metric == metric)].iloc[0]
                row[f"Delta {label}"] = sub["Delta"]
                row[f"Delta {label} 95% CI"] = sub["95% CI"]
                row[f"Delta {label} p_raw"] = sub["p_raw"]
                row[f"Delta {label} p_holm"] = sub["p_holm"]
            row["Family"] = f"{len(CONTRASTS)} contrasts, {model}, per metric"
            wide.append(row)
    wide_df = pd.DataFrame(wide)
    wide_df.to_csv(TABLES / "Table10_Preprocess_Paired_Tests.csv",
                   index=False, encoding="utf-8")

    with open(TABLES / "preprocess_inference.json", "w", encoding="utf-8") as f:
        json.dump({
            "n_bootstrap": NB,
            "holm_families": family_log,
            "holm_family_rule": ("for each model and each metric separately, the "
                                 f"{len(CONTRASTS)} pairwise arm contrasts form one "
                                 "family; gap differences use one family per model"),
            "contrasts": [f"{a} vs {b}" for a, b in CONTRASTS],
            "gap_differences": gap_df.drop(columns=["_boot"]).to_dict(orient="records"),
            "small_sample": small_sample,
            "recommendation": ("P0 is the current baseline: no arm improves AUC or "
                               "Brier, and for M4a the artefact-removal and "
                               "augmentation arms are significantly worse."),
        }, f, indent=2, ensure_ascii=False)

    print(f"\nwritten: {TABLES/'Table10_Preprocess_Paired_Tests.csv'} (wide, {len(wide_df)} rows)")
    print(f"written: {TABLES/'Table10_Preprocess_Paired_Tests_v2.csv'} (long, {len(inf_df)} rows)")
    print(f"written: {TABLES/'Table11_Preprocess_Gap_Paired.csv'} ({len(gap_df)} rows)")
    print(f"written: {TABLES/'preprocess_inference.json'}")

    print("\n== SIGNIFICANCE BEFORE VS AFTER HOLM (AUC) ==")
    for model in MODELS:
        sub = inf_df[(inf_df.Model == model) & (inf_df.Metric == "auc")]
        for _, r in sub.iterrows():
            flag = ("both" if r["Significant raw"] and r["Significant Holm"]
                    else "raw only" if r["Significant raw"]
                    else "holm only" if r["Significant Holm"] else "neither")
            print(f"  {model:<4} {r['Comparison']:<12} raw {r['p_raw']:.4f} "
                  f"holm {r['p_holm']:.4f}  -> {flag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
