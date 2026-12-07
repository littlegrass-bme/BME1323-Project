"""04_stats_analysis.py

Group-difference tests, runtime tests, paired model comparisons and bootstrap CIs.

Implements
----------
* DeLong AUC variance (fast midrank algorithm), used in two forms:
    - paired DeLong: same 656 images, two models (covariance term retained)
    - independent DeLong: disjoint skin-tone groups, same model
* Stratified bootstrap (1000 replicates, strata = skin_tone x malignant) giving
  95% CIs for all five metrics (Sensitivity, Specificity, F1, ROC-AUC, Brier)
  in every scope, Overall and the middle FST III-IV group included
* Holm-Bonferroni step-down correction for two pre-specified test families,
  with the raw p-values retained alongside the adjusted ones:
    family1_dsens_vvi_vs_iii : 6 models, bootstrap p of the dSens V-VI vs I-II gap
    family2a_sens_3group     : 6 models, 3-group sensitivity chi-square p
    family2b_spec_3group     : 6 models, 3-group specificity chi-square p
* R x 2 chi-square with automatic exact / Monte-Carlo fallback
* Fisher exact test for two-group sensitivity / specificity contrasts
* Exact McNemar (binomial) on the 171 malignant cases
* Shapiro-Wilk, Levene, Kruskal-Wallis, Mann-Whitney U for runtime

Outputs Table1..Table4 as .csv, plus stats_results.json, the single source of
truth every downstream consumer reads for metric values and CIs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
PRED = ROOT / "outputs" / "ddi" / "predictions"
TABLES = ROOT / "outputs" / "ddi" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)

SEED = 42
N_BOOT = 1000
MODELS = ["M1", "M2", "M3a", "M3b", "M4a", "M4b"]
GROUPS = [("Overall", None), ("FST I-II", 12), ("FST III-IV", 34), ("FST V-VI", 56)]
SCOPES = [g for g, _ in GROUPS]
METRIC_KEYS = ["sens", "spec", "f1", "auc", "brier"]
# bootstrap array suffixes: o_* for the overall scope, *_lo / *_mid / *_hi per group
SCOPE_BOOT_SUFFIX = {"Overall": "o", "FST I-II": "lo", "FST III-IV": "mid", "FST V-VI": "hi"}
RNG = np.random.default_rng(SEED)
SCHEMA_VERSION = "2.0.0"


# =========================================================================== #
# metrics
# =========================================================================== #
def fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Rank-based AUC with tie handling (Mann-Whitney U / (n1*n0))."""
    pos = y == 1
    n1 = int(pos.sum())
    n0 = int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(p)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def metrics(y: np.ndarray, p: np.ndarray, d: np.ndarray) -> dict:
    pos = y == 1
    neg = ~pos
    tp = int((d[pos] == 1).sum())
    fn = int((d[pos] == 0).sum())
    fp = int((d[neg] == 1).sum())
    tn = int((d[neg] == 0).sum())
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) > 0 else 0.0
    return {
        "n": int(len(y)),
        "n_mal": int(pos.sum()),
        "n_ben": int(neg.sum()),
        "sens": float(sens),
        "spec": float(spec),
        "f1": float(f1),
        "auc": fast_auc(y, p),
        "brier": float(np.mean((p - y) ** 2)),
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
    }


# =========================================================================== #
# DeLong machinery
# =========================================================================== #
def _compute_midrank(x: np.ndarray) -> np.ndarray:
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def _midrank_fast(pred_sorted: np.ndarray):
    """pred_sorted: (k, n) columns sorted so positives come first."""
    k, total = pred_sorted.shape
    m = int((pred_sorted[0] == pred_sorted[0]).sum())  # placeholder, real m passed below
    return k, total


def delong_cov(pred: np.ndarray, y: np.ndarray):
    """DeLong AUC + covariance matrix for k models scored on the same samples.

    pred : (k, n) predicted probabilities
    y    : (n,)   0/1 labels
    returns (aucs (k,), cov (k, k))
    """
    pred = np.atleast_2d(pred)
    k, n = pred.shape
    order = np.argsort(-y, kind="mergesort")  # positives first
    pred_s = pred[:, order]
    y_s = y[order]
    m = int(y_s.sum())
    nn = n - m
    if m == 0 or nn == 0:
        raise ValueError("DeLong requires both classes")

    tx = np.empty((k, m))
    ty = np.empty((k, nn))
    tz = np.empty((k, n))
    for r in range(k):
        tx[r] = _compute_midrank(pred_s[r, :m])
        ty[r] = _compute_midrank(pred_s[r, m:])
        tz[r] = _compute_midrank(pred_s[r, :])

    aucs = tz[:, :m].sum(axis=1) / (m * nn) - (m + 1.0) / (2.0 * nn)
    v01 = (tz[:, :m] - tx) / nn
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.atleast_2d(np.cov(v01))
    sy = np.atleast_2d(np.cov(v10))
    cov = sx / m + sy / nn
    return aucs, np.atleast_2d(cov)


def paired_delong(p1: np.ndarray, p2: np.ndarray, y: np.ndarray) -> dict:
    aucs, cov = delong_cov(np.vstack([p1, p2]), y)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return {"auc1": aucs[0], "auc2": aucs[1], "diff": aucs[0] - aucs[1],
                "z": float("nan"), "p": float("nan")}
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    p = 2 * stats.norm.sf(abs(z))
    return {"auc1": float(aucs[0]), "auc2": float(aucs[1]),
            "diff": float(aucs[0] - aucs[1]), "z": float(z), "p": float(p)}


def independent_delong(p1, y1, p2, y2) -> dict:
    """Two disjoint samples, same model: z-test on the AUC difference."""
    a1, c1 = delong_cov(np.atleast_2d(p1), y1)
    a2, c2 = delong_cov(np.atleast_2d(p2), y2)
    v = c1[0, 0] + c2[0, 0]
    if v <= 0:
        return {"auc1": float(a1[0]), "auc2": float(a2[0]),
                "diff": float(a1[0] - a2[0]), "z": float("nan"), "p": float("nan")}
    z = (a1[0] - a2[0]) / np.sqrt(v)
    p = 2 * stats.norm.sf(abs(z))
    return {"auc1": float(a1[0]), "auc2": float(a2[0]),
            "diff": float(a1[0] - a2[0]), "z": float(z), "p": float(p)}


# =========================================================================== #
# bootstrap
# =========================================================================== #
def stratified_index_arrays(strata: np.ndarray, n_boot: int, rng) -> np.ndarray:
    """(n_boot, n) index matrix; resampling happens within each stratum."""
    levels = np.unique(strata)
    members = [np.flatnonzero(strata == lv) for lv in levels]
    n = len(strata)
    out = np.empty((n_boot, n), dtype=np.int32)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(mem, size=len(mem), replace=True) for mem in members])
        out[b] = idx
    return out


def holm_bonferroni(p_raw: dict, family: str, description: str) -> dict:
    """Holm-Bonferroni step-down adjustment for one pre-specified test family.

    Sort the m raw p-values ascending, multiply the i-th smallest (1-based) by
    (m - i + 1), then enforce monotonicity with a running maximum and cap at 1.
    Raw p-values are kept untouched in the output; adjusted values are additive.
    """
    names = list(p_raw.keys())
    m = len(names)
    if m == 0:
        return {"family": family, "description": description, "m": 0, "members": []}
    p = np.array([float(p_raw[n]) for n in names], dtype=float)
    if not np.isfinite(p).all():
        raise ValueError(f"{family}: non-finite raw p-value")
    order = np.argsort(p, kind="mergesort")  # ascending, ties keep input order
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order, start=1):
        val = min(1.0, (m - rank + 1) * p[idx])
        running = max(running, val)  # monotone non-decreasing in the sorted order
        adjusted[idx] = running
    members = []
    for rank, idx in enumerate(order, start=1):
        members.append({
            "test": names[idx],
            "p_raw": float(p[idx]),
            "p_holm": float(adjusted[idx]),
            "rank": rank,
            "multiplier": m - rank + 1,
        })
    return {
        "family": family,
        "description": description,
        "method": "Holm-Bonferroni step-down (monotone, capped at 1.0)",
        "m": int(m),
        "members": members,
        "p_holm": {names[i]: float(adjusted[i]) for i in range(m)},
        "p_raw": {names[i]: float(p[i]) for i in range(m)},
    }


def bootstrap_gap(
    y, pred_map, strata, tone, n_boot=N_BOOT, rng=None
):
    """Stratified bootstrap of group metrics and of the V-VI minus I-II gap.

    strata : skin_tone x malignant key used for resampling (keeps both the
             group sizes and the within-group prevalence fixed)
    tone   : integer skin-tone code per image, used to select groups

    Collects all five metrics for the Overall scope, for the two extreme groups
    (FST I-II and FST V-VI) and for the middle group (FST III-IV), so Table 1 can
    report bootstrap CIs for every scope rather than only for the extremes.
    """
    if rng is None:
        rng = np.random.default_rng(SEED)
    boot = stratified_index_arrays(strata, n_boot, rng)
    keys = ["sens", "spec", "f1", "auc", "brier"]
    out = {m: {f"{metric}_{part}": [] for metric in keys for part in ("lo", "mid", "hi")}
           for m in MODELS}
    for m in MODELS:
        out[m].update({f"o_{metric}": [] for metric in keys})
        out[m].update({"dsens": [], "df1": [], "dauc": [], "dbrier": []})
    n_valid = 0
    for b in range(n_boot):
        ix = boot[b]
        yb = y[ix]
        tb = tone[ix]
        mlo_m, mmid_m, mhi_m = tb == 12, tb == 34, tb == 56
        # guard: a resample can in principle miss a class in a tiny stratum
        if yb[mlo_m].sum() == 0 or yb[mhi_m].sum() == 0 \
                or yb[mlo_m].sum() == mlo_m.sum() or yb[mhi_m].sum() == mhi_m.sum() \
                or mlo_m.sum() == 0 or mhi_m.sum() == 0:
            continue
        if yb[mmid_m].sum() == 0 or yb[mmid_m].sum() == mmid_m.sum():
            continue
        n_valid += 1
        for m in MODELS:
            p = pred_map[m]["prob"][ix]
            d = pred_map[m]["pred"][ix]
            mlo = metrics(yb[mlo_m], p[mlo_m], d[mlo_m])
            mmid = metrics(yb[mmid_m], p[mmid_m], d[mmid_m])
            mhi = metrics(yb[mhi_m], p[mhi_m], d[mhi_m])
            mo = metrics(yb, p, d)
            r = out[m]
            r["o_sens"].append(mo["sens"]); r["o_spec"].append(mo["spec"])
            r["o_f1"].append(mo["f1"]); r["o_auc"].append(mo["auc"])
            r["o_brier"].append(mo["brier"])
            for metric in keys:
                r[f"{metric}_lo"].append(mlo[metric])
                r[f"{metric}_mid"].append(mmid[metric])
                r[f"{metric}_hi"].append(mhi[metric])
            r["dsens"].append(mhi["sens"] - mlo["sens"])
            r["df1"].append(mhi["f1"] - mlo["f1"])
            r["dauc"].append(mhi["auc"] - mlo["auc"])
            r["dbrier"].append(mhi["brier"] - mlo["brier"])
    res = {}
    for m in MODELS:
        res[m] = {k: np.asarray(v, dtype=float) for k, v in out[m].items()}
        res[m]["_n_valid"] = n_valid
    return res


def ci(arr: np.ndarray, lo=2.5, hi=97.5) -> tuple[float, float]:
    a = arr[np.isfinite(arr)]
    if a.size == 0:
        return (float("nan"), float("nan"))
    return (float(np.percentile(a, lo)), float(np.percentile(a, hi)))


def validate_sidecar(path: Path) -> dict:
    """Assert that the written stats_results.json is complete enough to be the
    single source of truth for every downstream consumer.

    Checks, for each model and each scope: all five metrics present with a finite
    point estimate and a finite, ordered 95% CI; all group test p-values present
    in raw form, with Holm-adjusted companions and the family label; gap blocks
    with estimates, CIs and p-values; paired and runtime blocks non-empty; and a
    provenance header carrying n_boot, seed and schema_version.
    """
    obj = json.loads(path.read_text(encoding="utf-8"))
    problems: list[str] = []

    for key in ("schema_version", "provenance", "metrics", "gap", "group_tests",
                "holm", "paired", "runtime"):
        if key not in obj:
            problems.append(f"missing top-level key {key!r}")
    prov = obj.get("provenance", {})
    for key in ("n_boot", "seed", "multiple_comparison", "bootstrap"):
        if key not in prov:
            problems.append(f"provenance missing {key!r}")
    if obj.get("schema_version") != SCHEMA_VERSION:
        problems.append(f"schema_version {obj.get('schema_version')!r} != {SCHEMA_VERSION!r}")

    for m in MODELS:
        mm = obj["metrics"].get(m, {})
        for scope in SCOPES:
            cell = mm.get(scope)
            if not cell:
                problems.append(f"{m}/{scope}: metrics block missing")
                continue
            for metric in METRIC_KEYS:
                rec = cell.get(metric)
                if not rec:
                    problems.append(f"{m}/{scope}: metric {metric} missing")
                    continue
                pt = rec.get("point")
                lo, hi = rec.get("ci95", [None, None])
                if pt is None or not np.isfinite(pt):
                    problems.append(f"{m}/{scope}/{metric}: non-finite point estimate")
                if lo is None or hi is None or not (np.isfinite(lo) and np.isfinite(hi)):
                    problems.append(f"{m}/{scope}/{metric}: non-finite CI")
                elif lo > hi:
                    problems.append(f"{m}/{scope}/{metric}: CI reversed {lo} > {hi}")
                elif not (lo - 1e-9 <= pt <= hi + 1e-9):
                    problems.append(f"{m}/{scope}/{metric}: point outside its own CI")
        g = obj["gap"].get(m, {})
        for key in ("dsens", "dsens_ci95", "dsens_p_raw", "dsens_p_holm",
                    "df1", "df1_ci95", "df1_p_raw", "dauc", "dauc_ci95", "dauc_p_raw",
                    "dbrier", "dbrier_ci95", "dbrier_p_raw"):
            if key not in g:
                problems.append(f"gap[{m}] missing {key!r}")
        gt = obj["group_tests"].get(m, {})
        for key in ("sens_3grp", "spec_3grp"):
            rec = gt.get(key)
            if not rec:
                problems.append(f"group_tests[{m}] missing {key!r}")
            elif "p" not in rec or "p_holm" not in rec or "p_family" not in rec:
                problems.append(f"group_tests[{m}][{key}] lacks raw p / p_holm / p_family")
        for key in ("paired", "runtime"):
            if not obj.get(key):
                problems.append(f"{key} block is empty")
    for fam in ("family1_dsens_vvi_vs_iii", "family2a_sens_3group",
                "family2b_spec_3group"):
        rec = obj["holm"].get(fam)
        if not rec:
            problems.append(f"holm family {fam!r} missing")
        elif rec.get("m") != len(MODELS):
            problems.append(f"holm family {fam!r} covers {rec.get('m')} tests, expected 6")
        else:
            for p_raw, p_adj in zip(rec["p_raw"].values(), rec["p_holm"].values()):
                if p_adj < p_raw - 1e-12:
                    problems.append(f"holm {fam}: adjusted {p_adj} < raw {p_raw}")
                if p_adj > 1.0 + 1e-12:
                    problems.append(f"holm {fam}: adjusted {p_adj} > 1")

    if problems:
        raise RuntimeError("stats_results.json failed validation:\n  "
                           + "\n  ".join(problems))
    return obj


def boot_pvalue(boot_diff: np.ndarray, obs: float) -> float:
    """Shifted-null bootstrap test: H0 says the gap is 0."""
    a = boot_diff[np.isfinite(boot_diff)]
    if a.size == 0:
        return float("nan")
    shifted = a - np.mean(a)
    p = float(np.mean(np.abs(shifted) >= abs(obs)))
    return max(p, 1.0 / (a.size + 1))


# =========================================================================== #
# exact tests
# =========================================================================== #
def chi2_or_exact(table: np.ndarray) -> dict:
    """R x 2 table. Pearson chi-square, with exact/Monte-Carlo fallback."""
    table = np.asarray(table, dtype=int)
    chi2, p, dof, exp = stats.chi2_contingency(table, correction=False)
    min_exp = float(exp.min())
    method = "Pearson chi-square"
    p_out = float(p)
    note = ""
    if min_exp < 5:
        if table.shape == (2, 2):
            _, p_out = stats.fisher_exact(table)
            method = "Fisher exact"
        else:
            # R x 2 with sparse cells: Monte-Carlo permutation of chi-square
            rng = np.random.default_rng(SEED)
            row_tot = table.sum(axis=1)
            col_tot = table.sum(axis=0)
            n_tot = table.sum()
            expected = np.outer(row_tot, col_tot) / n_tot
            stat_obs = float(((table - expected) ** 2 / expected).sum())
            col = np.concatenate(
                [np.array([1] * table[i, 1] + [0] * table[i, 0]) for i in range(table.shape[0])]
            )
            cnt = 0
            B = 20000
            starts = np.concatenate([[0], np.cumsum(row_tot)])
            for _ in range(B):
                perm = rng.permutation(col)
                t = np.empty_like(table)
                for i in range(table.shape[0]):
                    row = perm[starts[i]:starts[i + 1]]
                    t[i, 1] = int(row.sum())
                    t[i, 0] = int(row.size - row.sum())
                if ((t - expected) ** 2 / expected).sum() >= stat_obs:
                    cnt += 1
            p_out = (cnt + 1) / (B + 1)
            method = "Monte-Carlo chi-square (20000 permutations)"
            note = f"min expected count {min_exp:.2f} < 5"
    return {"chi2": float(chi2), "p": float(p_out), "method": method,
            "min_expected": min_exp, "note": note}


def exact_mcnemar(b: int, c: int) -> dict:
    """b, c = discordant counts. Two-sided exact binomial."""
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p": 1.0, "stat": 0.0}
    p = stats.binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue
    return {"b": int(b), "c": int(c), "p": float(p),
            "stat": float(min(b, c))}


# =========================================================================== #
# runtime measurement for the classifiers
# =========================================================================== #
FEATURE_FILES = {
    "M1": "m1_features.npy", "M2": "m2_features.npy", "M3a": "m2_features.npy",
    "M3b": "m2_features.npy", "M4a": "resnet50_features.npy", "M4b": "vit_b16_features.npy",
}
DIMS = {"M1": 24, "M2": 36, "M3a": 36, "M3b": 36, "M4a": 2048, "M4b": 768}
COMPLEXITY = {
    "M1": "O(N d) per fit, O(d) per image",
    "M2": "O(N d) per fit, O(d) per image",
    "M3a": "O(T N log N d) per fit, O(T depth) per image",
    "M3b": "O(N^2 d) to O(N^3) per fit, O(N_SV d) per image",
    "M4a": "O(N d) probe; backbone O(1) per image (constant heavy)",
    "M4b": "O(N d) probe; backbone O(1) per image (constant heavy)",
}


def measure_inference_ms(model: str, meta: pd.DataFrame, y: np.ndarray, params: dict) -> np.ndarray:
    """Per-image single-sample predict_proba latency, in milliseconds.

    meta must carry a `cache_row` column so the full 656-row feature cache can be
    subset to the analysis sample. Fitting uses the analysis sample; timing then
    walks the same rows in the same order.
    """
    full = np.load(CACHE / FEATURE_FILES[model])
    rows = meta["cache_row"].to_numpy()
    feats = full[rows]
    if model in ("M1", "M2", "M4a", "M4b"):
        clf = LogisticRegression(penalty="l2", C=params["C"], max_iter=4000,
                                 solver="lbfgs", random_state=SEED)
    elif model == "M3a":
        clf = RandomForestClassifier(n_estimators=300, max_depth=params["max_depth"],
                                     min_samples_leaf=params["min_samples_leaf"],
                                     random_state=SEED, n_jobs=1)
    else:
        clf = SVC(kernel="rbf", C=params["C"], gamma="scale", probability=True,
                  random_state=SEED)
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    pipe.fit(feats, y)

    # warm-up
    for i in range(20):
        pipe.predict_proba(feats[i % len(feats)][None, :])

    out = np.empty(len(feats))
    for i in range(len(feats)):
        x = feats[i][None, :]
        t0 = time.perf_counter()
        pipe.predict_proba(x)
        out[i] = (time.perf_counter() - t0) * 1e3
    return out


def main() -> int:
    print("=" * 78)
    print("STEP 04  STATISTICAL ANALYSIS")
    print("=" * 78)

    oof = pd.read_csv(PRED / "oof_probabilities.csv")
    meta = oof[oof["model"] == "M1"].reset_index(drop=True).copy()
    # attach the full-cache row index so the 656-row feature caches can be
    # subset to the analysis sample by DDI_ID rather than by position
    _key = pd.read_csv(CACHE / "feature_ids.csv")
    _row_of_id = {int(v): int(r) for r, v in enumerate(_key["DDI_ID"])}
    meta["cache_row"] = [ _row_of_id[int(i)] for i in meta["DDI_ID"] ]
    y = meta["malignant"].to_numpy().astype(int)
    tone = meta["skin_tone"].to_numpy().astype(int)
    strata = np.array([f"{t}" for t in tone])
    strata_key = np.array([f"{t}_{yy}" for t, yy in zip(tone, y)])

    pred_map = {}
    for m in MODELS:
        sub = oof[oof["model"] == m].sort_values("row_index")
        assert (sub["row_index"].to_numpy() == np.arange(len(meta))).all()
        pred_map[m] = {
            "prob": sub["prob"].to_numpy(),
            "pred": sub["pred_tau80"].to_numpy().astype(int),
            "tau_fold": sub["tau_fold"].to_numpy(),
            "fold": sub["outer_fold"].to_numpy(),
        }
    print(f"loaded OOF: {len(meta)} images x {len(MODELS)} models")
    print(f"malignant {y.sum()}, groups "
          f"{ {int(t): int((tone==t).sum()) for t in (12,34,56)} }")

    with open(PRED / "fold_params.json", encoding="utf-8") as f:
        fold_params = json.load(f)

    # ------------------------------------------------------------------ point
    point = {}
    for m in MODELS:
        point[m] = {}
        for gname, gval in GROUPS:
            mask = np.ones(len(meta), dtype=bool) if gval is None else (tone == gval)
            point[m][gname] = metrics(y[mask], pred_map[m]["prob"][mask],
                                      pred_map[m]["pred"][mask])

    print("\n-- point estimates (tau = fold-specific empirical 80% specificity) --")
    hdr = f"{'Model':<6}{'Scope':<12}{'N':>5}{'Sens':>7}{'Spec':>7}{'F1':>7}{'AUC':>7}{'Brier':>7}"
    print(hdr)
    for m in MODELS:
        for gname, _ in GROUPS:
            r = point[m][gname]
            print(f"{m:<6}{gname:<12}{r['n']:>5}{r['sens']:>7.3f}{r['spec']:>7.3f}"
                  f"{r['f1']:>7.3f}{r['auc']:>7.3f}{r['brier']:>7.3f}")

    # --- DeLong / rank-AUC cross-check against sklearn ----------------------
    # The DeLong code is unchanged; this asserts it still reproduces sklearn's
    # roc_auc_score to 6 decimals on every scope.
    from sklearn.metrics import roc_auc_score

    max_rank_diff = 0.0
    max_delong_diff = 0.0
    for m in MODELS:
        for gname, gval in GROUPS:
            mask = np.ones(len(meta), dtype=bool) if gval is None else (tone == gval)
            sk = float(roc_auc_score(y[mask], pred_map[m]["prob"][mask]))
            max_rank_diff = max(max_rank_diff, abs(sk - point[m][gname]["auc"]))
            delong_auc, _ = delong_cov(
                np.atleast_2d(pred_map[m]["prob"][mask]), y[mask])
            max_delong_diff = max(max_delong_diff, abs(sk - float(delong_auc[0])))
    if max_rank_diff > 5e-7 or max_delong_diff > 5e-7:
        raise RuntimeError(
            f"AUC cross-check failed: rank diff {max_rank_diff:.2e}, "
            f"DeLong diff {max_delong_diff:.2e} (need < 5e-7)"
        )
    print(f"\n-- AUC cross-check vs sklearn: max |diff| rank-AUC {max_rank_diff:.2e}, "
          f"DeLong {max_delong_diff:.2e} (both < 5e-7, i.e. 6 decimals) --")

    # -------------------------------------------------------------- bootstrap
    print(f"\n-- stratified bootstrap ({N_BOOT} replicates, 6 strata) --")
    t0 = time.perf_counter()
    boot = bootstrap_gap(y, pred_map, strata_key, tone,
                         rng=np.random.default_rng(SEED))
    n_valid_boot = int(boot[MODELS[0]]["_n_valid"])
    print(f"   done in {time.perf_counter()-t0:.1f}s; "
          f"{n_valid_boot}/{N_BOOT} usable replicates")

    # bootstrap 95% CIs for all five metrics in all four scopes
    scope_ci = {}
    for m in MODELS:
        scope_ci[m] = {}
        for gname in SCOPES:
            part = SCOPE_BOOT_SUFFIX[gname]
            scope_ci[m][gname] = {
                metric: ci(boot[m][f"o_{metric}" if part == "o" else f"{metric}_{part}"])
                for metric in METRIC_KEYS
            }

    print("\n-- bootstrap 95% CIs by scope (Sens / Spec / F1 / AUC / Brier) --")
    for m in MODELS:
        for gname in SCOPES:
            cells = "  ".join(
                f"{metric}:{scope_ci[m][gname][metric][0]:.3f}-{scope_ci[m][gname][metric][1]:.3f}"
                for metric in METRIC_KEYS
            )
            print(f"  {m:<4} {gname:<11} {cells}")

    gap = {}
    for m in MODELS:
        sens_obs = point[m]["FST V-VI"]["sens"] - point[m]["FST I-II"]["sens"]
        f1_obs = point[m]["FST V-VI"]["f1"] - point[m]["FST I-II"]["f1"]
        auc_obs = point[m]["FST V-VI"]["auc"] - point[m]["FST I-II"]["auc"]
        brier_obs = point[m]["FST V-VI"]["brier"] - point[m]["FST I-II"]["brier"]
        gap[m] = {
            "dsens": sens_obs, "dsens_ci": ci(boot[m]["dsens"]),
            "dsens_p": boot_pvalue(boot[m]["dsens"], sens_obs),
            "df1": f1_obs, "df1_ci": ci(boot[m]["df1"]),
            "df1_p": boot_pvalue(boot[m]["df1"], f1_obs),
            "dauc": auc_obs, "dauc_ci": ci(boot[m]["dauc"]),
            "dauc_p": boot_pvalue(boot[m]["dauc"], auc_obs),
            "dbrier": brier_obs, "dbrier_ci": ci(boot[m]["dbrier"]),
            "dbrier_p": boot_pvalue(boot[m]["dbrier"], brier_obs),
        }
    print(f"{'Model':<6}{'dSens':>8}{'95% CI':>18}{'p':>8}{'dF1':>8}{'95% CI':>18}{'p':>8}")
    for m in MODELS:
        g = gap[m]
        print(f"{m:<6}{g['dsens']:>8.3f}  [{g['dsens_ci'][0]:>6.3f},{g['dsens_ci'][1]:>7.3f}]"
              f"{g['dsens_p']:>8.3f}{g['df1']:>8.3f}  [{g['df1_ci'][0]:>6.3f},{g['df1_ci'][1]:>7.3f}]"
              f"{g['df1_p']:>8.3f}")

    # --------------------------------------------------------------- group tests
    print("\n-- skin-tone group tests --")
    group_tests = {}
    for m in MODELS:
        gt = {}
        # 3-group sensitivity / specificity: R x 2 table of TP/FN and TN/FP
        tp = [point[m][g]["tp"] for g in ("FST I-II", "FST III-IV", "FST V-VI")]
        fn = [point[m][g]["fn"] for g in ("FST I-II", "FST III-IV", "FST V-VI")]
        tn = [point[m][g]["tn"] for g in ("FST I-II", "FST III-IV", "FST V-VI")]
        fp = [point[m][g]["fp"] for g in ("FST I-II", "FST III-IV", "FST V-VI")]
        gt["sens_3grp"] = chi2_or_exact(np.array([tp, fn]).T)
        gt["spec_3grp"] = chi2_or_exact(np.array([tn, fp]).T)

        # Fisher for V-VI vs I-II and all pairwise
        lo, hi = 0, 2
        gt["sens_fisher_lo_hi"] = {
            "p": float(stats.fisher_exact([[tp[hi], fn[hi]], [tp[lo], fn[lo]]])[1]),
            "table": [[tp[hi], fn[hi]], [tp[lo], fn[lo]]],
        }
        gt["spec_fisher_lo_hi"] = {
            "p": float(stats.fisher_exact([[tn[hi], fp[hi]], [tn[lo], fp[lo]]])[1]),
            "table": [[tn[hi], fp[hi]], [tn[lo], fp[lo]]],
        }
        gt["sens_fisher_pairs"] = {}
        gt["spec_fisher_pairs"] = {}
        names = ("FST I-II", "FST III-IV", "FST V-VI")
        for a in range(3):
            for b in range(a + 1, 3):
                key = f"{names[a]} vs {names[b]}"
                gt["sens_fisher_pairs"][key] = float(
                    stats.fisher_exact([[tp[a], fn[a]], [tp[b], fn[b]]])[1])
                gt["spec_fisher_pairs"][key] = float(
                    stats.fisher_exact([[tn[a], fp[a]], [tn[b], fp[b]]])[1])

        # independent DeLong: AUC of V-VI vs I-II, plus all pairs
        gt["delong_indep"] = {}
        for a in range(3):
            for b in range(a + 1, 3):
                ma = (tone == (12, 34, 56)[a])
                mb = (tone == (12, 34, 56)[b])
                r = independent_delong(pred_map[m]["prob"][ma], y[ma],
                                       pred_map[m]["prob"][mb], y[mb])
                gt["delong_indep"][f"{names[a]} vs {names[b]}"] = r
        gt["gap"] = gap[m]
        group_tests[m] = gt

    print(f"{'Model':<6}{'chi2 sens p':>13}{'chi2 spec p':>13}{'Fisher sens p':>15}"
          f"{'Fisher spec p':>15}{'DeLong AUC p':>14}")
    for m in MODELS:
        gt = group_tests[m]
        print(f"{m:<6}{gt['sens_3grp']['p']:>13.4f}{gt['spec_3grp']['p']:>13.4f}"
              f"{gt['sens_fisher_lo_hi']['p']:>15.4f}{gt['spec_fisher_lo_hi']['p']:>15.4f}"
              f"{gt['delong_indep']['FST I-II vs FST V-VI']['p']:>14.4f}")

    # ------------------------------------------------- Holm-Bonferroni families
    # Two pre-specified families only. Raw p-values are always kept alongside.
    holm = {
        "family1_dsens_vvi_vs_iii": holm_bonferroni(
            {m: gap[m]["dsens_p"] for m in MODELS},
            family="family1_dsens_vvi_vs_iii",
            description=("Primary: stratified-bootstrap p for the FST V-VI minus "
                         "FST I-II sensitivity gap, one test per model (m=6)"),
        ),
        "family2a_sens_3group": holm_bonferroni(
            {m: group_tests[m]["sens_3grp"]["p"] for m in MODELS},
            family="family2a_sens_3group",
            description=("Secondary: 3-group sensitivity chi-square p, one test per "
                         "model (m=6)"),
        ),
        "family2b_spec_3group": holm_bonferroni(
            {m: group_tests[m]["spec_3grp"]["p"] for m in MODELS},
            family="family2b_spec_3group",
            description=("Secondary: 3-group specificity chi-square p, one test per "
                         "model (m=6)"),
        ),
    }
    # fold the adjusted values into the gap / group-test records
    for m in MODELS:
        gap[m]["dsens_p_holm"] = holm["family1_dsens_vvi_vs_iii"]["p_holm"][m]
        gap[m]["dsens_p_family"] = "family1_dsens_vvi_vs_iii"
        group_tests[m]["sens_3grp"]["p_holm"] = holm["family2a_sens_3group"]["p_holm"][m]
        group_tests[m]["spec_3grp"]["p_holm"] = holm["family2b_spec_3group"]["p_holm"][m]
        group_tests[m]["sens_3grp"]["p_family"] = "family2a_sens_3group"
        group_tests[m]["spec_3grp"]["p_family"] = "family2b_spec_3group"

    print("\n-- Holm-Bonferroni adjustment (raw p retained) --")
    print(f"{'Family':<28}{'Model':<6}{'rank':>5}{'x':>4}{'p raw':>11}{'p Holm':>11}")
    for fam_key in ("family1_dsens_vvi_vs_iii", "family2a_sens_3group",
                    "family2b_spec_3group"):
        for member in holm[fam_key]["members"]:
            print(f"{fam_key:<28}{member['test']:<6}{member['rank']:>5}"
                  f"{member['multiplier']:>4}{member['p_raw']:>11.5f}"
                  f"{member['p_holm']:>11.5f}")

    # ------------------------------------------------------- paired comparisons
    print("\n-- paired model comparisons (M4a vs M1, M4b vs M1) --")
    paired = {}
    for challenger in ("M4a", "M4b"):
        d = {}
        y_ = y
        d["delong_overall"] = paired_delong(pred_map[challenger]["prob"],
                                            pred_map["M1"]["prob"], y_)
        d["delong_by_group"] = {}
        for gname, gval in (("FST I-II", 12), ("FST III-IV", 34), ("FST V-VI", 56)):
            mask = tone == gval
            d["delong_by_group"][gname] = paired_delong(
                pred_map[challenger]["prob"][mask], pred_map["M1"]["prob"][mask], y_[mask])

        # exact McNemar on the 171 malignant cases
        mal = y_ == 1
        a = pred_map[challenger]["pred"][mal]
        b = pred_map["M1"]["pred"][mal]
        n01 = int(((a == 1) & (b == 0)).sum())  # challenger detects, M1 misses
        n10 = int(((a == 0) & (b == 1)).sum())
        d["mcnemar_malignant"] = exact_mcnemar(n01, n10)
        d["mcnemar_malignant"]["challenger_only_detected"] = n01
        d["mcnemar_malignant"]["m1_only_detected"] = n10

        # paired bootstrap of difference-in-differences
        rng = np.random.default_rng(SEED)
        boot_ix = stratified_index_arrays(strata_key, N_BOOT, rng)
        dauc, df1, dbrier, dsens, ddsens = [], [], [], [], []
        for bi in range(N_BOOT):
            ix = boot_ix[bi]
            yb, tb = y[ix], tone[ix]
            pc, pm = pred_map[challenger]["prob"][ix], pred_map["M1"]["prob"][ix]
            dc, dm = pred_map[challenger]["pred"][ix], pred_map["M1"]["pred"][ix]
            mc = metrics(yb, pc, dc)
            mm = metrics(yb, pm, dm)
            dauc.append(mc["auc"] - mm["auc"])
            df1.append(mc["f1"] - mm["f1"])
            dbrier.append(mc["brier"] - mm["brier"])
            dsens.append(mc["sens"] - mm["sens"])
            lo, hi = tb == 12, tb == 56
            s_c = (np.mean(dc[hi][yb[hi] == 1]) - np.mean(dc[lo][yb[lo] == 1]))
            s_m = (np.mean(dm[hi][yb[hi] == 1]) - np.mean(dm[lo][yb[lo] == 1]))
            ddsens.append(s_c - s_m)
        dauc, df1, dbrier = map(np.asarray, (dauc, df1, dbrier))
        dsens, ddsens = np.asarray(dsens), np.asarray(ddsens)
        obs_dauc = point[challenger]["Overall"]["auc"] - point["M1"]["Overall"]["auc"]
        obs_df1 = point[challenger]["Overall"]["f1"] - point["M1"]["Overall"]["f1"]
        obs_dbrier = point[challenger]["Overall"]["brier"] - point["M1"]["Overall"]["brier"]
        obs_dsens = point[challenger]["Overall"]["sens"] - point["M1"]["Overall"]["sens"]
        obs_ddsens = (gap[challenger]["dsens"] - gap["M1"]["dsens"])
        d["boot"] = {
            "dauc": obs_dauc, "dauc_ci": ci(dauc), "dauc_p": boot_pvalue(dauc, obs_dauc),
            "df1": obs_df1, "df1_ci": ci(df1), "df1_p": boot_pvalue(df1, obs_df1),
            "dbrier": obs_dbrier, "dbrier_ci": ci(dbrier),
            "dbrier_p": boot_pvalue(dbrier, obs_dbrier),
            "dsens": obs_dsens, "dsens_ci": ci(dsens),
            "dsens_p": boot_pvalue(dsens, obs_dsens),
            "dd_sens": obs_ddsens, "dd_sens_ci": ci(ddsens),
            "dd_sens_p": boot_pvalue(ddsens, obs_ddsens),
        }
        paired[challenger] = d
        print(f"  {challenger} vs M1: dAUC={obs_dauc:+.3f} "
              f"[{d['boot']['dauc_ci'][0]:+.3f},{d['boot']['dauc_ci'][1]:+.3f}] "
              f"DeLong p={d['delong_overall']['p']:.4f} | dF1={obs_df1:+.3f} "
              f"p={d['boot']['df1_p']:.4f} | McNemar p={d['mcnemar_malignant']['p']:.4f} "
              f"| ddSens={obs_ddsens:+.3f} [{d['boot']['dd_sens_ci'][0]:+.3f},"
              f"{d['boot']['dd_sens_ci'][1]:+.3f}]")

    # ------------------------------------------------------------------ runtime
    print("\n-- runtime instrumentation --")
    rt = pd.read_csv(PRED / "per_image_runtime.csv")
    # per_image_runtime.csv covers all 656 raw images; keep only the analysis
    # sample, then order it to match the OOF rows by DDI_ID
    rt = rt[rt["DDI_ID"].isin(meta["DDI_ID"])].copy()
    rt = rt.merge(meta[["DDI_ID", "row_index"]], on="DDI_ID", how="left")
    rt = rt.sort_values("row_index").reset_index(drop=True)
    assert len(rt) == len(meta)

    # per-image classifier inference latency
    infer_ms = {}
    for m in MODELS:
        taus = [r["best_params"] for r in fold_params[m]["folds"]]
        params = taus[0] if m != "M1" else {"C": 0.1}
        infer_ms[m] = measure_inference_ms(m, meta, y, params)
        print(f"  {m}: inference median {np.median(infer_ms[m]):.4f} ms")

    total_ms = {}
    total_ms["M1"] = rt["t_load_ms"] + rt["t_hsv_ms"] + rt["m1_extract_ms"] + infer_ms["M1"]
    total_ms["M2"] = (rt["t_load_ms"] + rt["t_hsv_ms"] + rt["m1_extract_ms"]
                      + rt["m2_extract_ms"] + infer_ms["M2"])
    total_ms["M3a"] = (rt["t_load_ms"] + rt["t_hsv_ms"] + rt["m1_extract_ms"]
                       + rt["m2_extract_ms"] + infer_ms["M3a"])
    total_ms["M3b"] = (rt["t_load_ms"] + rt["t_hsv_ms"] + rt["m1_extract_ms"]
                       + rt["m2_extract_ms"] + infer_ms["M3b"])
    total_ms["M4a"] = rt["t_load_ms"] + rt["resnet_pre_ms"] + rt["resnet_forward_ms"] + infer_ms["M4a"]
    total_ms["M4b"] = rt["t_load_ms"] + rt["vit_pre_ms"] + rt["vit_forward_ms"] + infer_ms["M4b"]

    rt_rows = []
    runtime_tests = {}
    for m in MODELS:
        t = total_ms[m].to_numpy()
        groups = {g: t[tone == v] for g, v in (("FST I-II", 12), ("FST III-IV", 34), ("FST V-VI", 56))}
        shapiro = {g: stats.shapiro(v) for g, v in groups.items()}
        levene = stats.levene(*groups.values())
        normal = all(s.pvalue >= 0.05 for s in shapiro.values())
        if normal:
            kw = stats.kruskal(*groups.values())
            mwu = {
                "I-II vs III-IV": stats.ttest_ind(groups["FST I-II"], groups["FST III-IV"], equal_var=False),
                "III-IV vs V-VI": stats.ttest_ind(groups["FST III-IV"], groups["FST V-VI"], equal_var=False),
                "I-II vs V-VI": stats.ttest_ind(groups["FST I-II"], groups["FST V-VI"], equal_var=False),
            }
            test_used = "one-way ANOVA / Welch t"
            overall_test = stats.f_oneway(*groups.values())
        else:
            kw = stats.kruskal(*groups.values())
            mwu = {
                "I-II vs III-IV": stats.mannwhitneyu(groups["FST I-II"], groups["FST III-IV"], alternative="two-sided"),
                "III-IV vs V-VI": stats.mannwhitneyu(groups["FST III-IV"], groups["FST V-VI"], alternative="two-sided"),
                "I-II vs V-VI": stats.mannwhitneyu(groups["FST I-II"], groups["FST V-VI"], alternative="two-sided"),
            }
            test_used = "Kruskal-Wallis / Mann-Whitney U"
            overall_test = kw

        mp = (rt["width"].to_numpy() * rt["height"].to_numpy()) / 1e6
        rho, rho_p = stats.spearmanr(t, mp)

        # Resolution-adjusted check: the three skin-tone groups differ sharply in
        # native image size (see data audit), so raw per-image latency is
        # confounded by megapixels. Test the per-megapixel latency as well.
        t_per_mp = t / mp
        g_mp = {g: t_per_mp[tone == v] for g, v in
                (("FST I-II", 12), ("FST III-IV", 34), ("FST V-VI", 56))}
        kw_mp = stats.kruskal(*g_mp.values())
        mwu_mp = stats.mannwhitneyu(g_mp["FST I-II"], g_mp["FST V-VI"], alternative="two-sided")

        # Stronger confound control: compare groups only WITHIN megapixel
        # quartiles, so that native resolution is held roughly constant.
        q = pd.qcut(mp, 4, labels=False, duplicates="drop")
        within = {}
        for qi in np.unique(q):
            sel = q == qi
            if sel.sum() < 30:
                continue
            strata_g = [t[sel & (tone == v)] for v in (12, 34, 56)]
            if min(len(s) for s in strata_g) < 8:
                continue
            within[int(qi)] = float(stats.kruskal(*strata_g).pvalue)
        n_sig_within = int(sum(p < 0.05 for p in within.values()))

        runtime_tests[m] = {
            "shapiro": {g: {"W": float(s.statistic), "p": float(s.pvalue)} for g, s in shapiro.items()},
            "levene": {"W": float(levene.statistic), "p": float(levene.pvalue)},
            "normal": bool(normal),
            "test_used": test_used,
            "overall": {"stat": float(kw.statistic), "p": float(kw.pvalue)},
            "pairwise": {k: {"stat": float(v.statistic), "p": float(v.pvalue)} for k, v in mwu.items()},
            "spearman_time_vs_megapixel": {"rho": float(rho), "p": float(rho_p)},
            "per_megapixel": {
                "kw_stat": float(kw_mp.statistic), "kw_p": float(kw_mp.pvalue),
                "mwu_i_ii_vs_v_vi_p": float(mwu_mp.pvalue),
                "group_median": {g: float(np.median(v)) for g, v in g_mp.items()},
            },
            "within_megapixel_quartile": {
                "p_by_quartile": within,
                "n_quartiles_significant": n_sig_within,
                "n_quartiles_tested": len(within),
            },
            "group_median": {g: float(np.median(v)) for g, v in groups.items()},
            "group_iqr": {g: [float(np.percentile(v, 25)), float(np.percentile(v, 75))] for g, v in groups.items()},
        }
        rt_rows.append({
            "Model": m,
            "Feature dim": DIMS[m],
            "Theoretical complexity": COMPLEXITY[m],
            "Mean fold training time (s)": fold_params[m]["mean_fit_seconds"],
            "Overall median [IQR] (ms)": f"{np.median(t):.3f} [{np.percentile(t,25):.3f}-{np.percentile(t,75):.3f}]",
            "FST I-II median [IQR] (ms)": f"{np.median(groups['FST I-II']):.3f} [{np.percentile(groups['FST I-II'],25):.3f}-{np.percentile(groups['FST I-II'],75):.3f}]",
            "FST III-IV median [IQR] (ms)": f"{np.median(groups['FST III-IV']):.3f} [{np.percentile(groups['FST III-IV'],25):.3f}-{np.percentile(groups['FST III-IV'],75):.3f}]",
            "FST V-VI median [IQR] (ms)": f"{np.median(groups['FST V-VI']):.3f} [{np.percentile(groups['FST V-VI'],25):.3f}-{np.percentile(groups['FST V-VI'],75):.3f}]",
            "Shapiro p (min over groups)": f"{min(s.pvalue for s in shapiro.values()):.3e}",
            "Levene p": f"{levene.pvalue:.3e}",
            "Omnibus test": test_used,
            "3-group p": f"{kw.pvalue:.3e}",
            "MWU I-II vs V-VI p": f"{mwu['I-II vs V-VI'].pvalue:.3e}",
            "KW p (per megapixel)": f"{kw_mp.pvalue:.3e}",
            "MWU I-II vs V-VI p (per megapixel)": f"{mwu_mp.pvalue:.3e}",
            "Within-MP-quartile KW significant": f"{n_sig_within}/{len(within)}",
            "Spearman rho (time vs megapixels)": f"{rho:.3f}",
            "Spearman p": f"{rho_p:.3e}",
        })
        print(f"  {m}: median {np.median(t):8.3f} ms | KW p={kw.pvalue:.3e} | "
              f"MWU V-VI vs I-II p={mwu['I-II vs V-VI'].pvalue:.3e} | "
              f"rho(time,MP)={rho:.3f} | KW p per-MP={kw_mp.pvalue:.3e}")

    # ------------------------------------------------------------------ tables
    # Table 1: long format, four scopes plus a gap row block.
    # Every scope now carries bootstrap 95% CIs for all five metrics; the gap
    # block additionally reports the raw bootstrap p and its Holm-adjusted
    # counterpart from the pre-specified primary family.
    t1_rows = []
    for m in MODELS:
        for gname, _ in GROUPS:
            r = point[m][gname]
            c = scope_ci[m][gname]

            def _ci(cell) -> str:
                lo, hi = cell
                if not (np.isfinite(lo) and np.isfinite(hi)):
                    return "n/a"
                return f"{lo:.3f}-{hi:.3f}"

            fmt = lambda x: "n/a" if not np.isfinite(x) else f"{x:.3f}"  # noqa: E731
            t1_rows.append({
                "Model": m,
                "Scope": gname,
                "N": r["n"],
                "Malignant": r["n_mal"],
                "Sensitivity": fmt(r["sens"]),
                "Sensitivity 95% CI": _ci(c["sens"]),
                "Specificity": fmt(r["spec"]),
                "Specificity 95% CI": _ci(c["spec"]),
                "F1-score": fmt(r["f1"]),
                "F1 95% CI": _ci(c["f1"]),
                "ROC-AUC": fmt(r["auc"]),
                "AUC 95% CI": _ci(c["auc"]),
                "Brier": fmt(r["brier"]),
                "Brier 95% CI": _ci(c["brier"]),
                "Bootstrap p (raw)": "",
                "Holm-adjusted p": "",
                "Test family": "",
            })
        g = gap[m]
        t1_rows.append({
            "Model": m,
            "Scope": "Gap V-VI minus I-II",
            "N": "",
            "Malignant": "",
            "Sensitivity": f"{g['dsens']:+.3f}",
            "Sensitivity 95% CI": f"{g['dsens_ci'][0]:+.3f} to {g['dsens_ci'][1]:+.3f}",
            "Specificity": "",
            "Specificity 95% CI": "",
            "F1-score": f"{g['df1']:+.3f}",
            "F1 95% CI": f"{g['df1_ci'][0]:+.3f} to {g['df1_ci'][1]:+.3f}",
            "ROC-AUC": f"{g['dauc']:+.3f}",
            "AUC 95% CI": f"{g['dauc_ci'][0]:+.3f} to {g['dauc_ci'][1]:+.3f}",
            "Brier": f"{g['dbrier']:+.3f}",
            "Brier 95% CI": f"{g['dbrier_ci'][0]:+.3f} to {g['dbrier_ci'][1]:+.3f}",
            "Bootstrap p (raw)": f"{g['dsens_p']:.4f}",
            "Holm-adjusted p": f"{g['dsens_p_holm']:.4f}",
            "Test family": "F1: dSens V-VI vs I-II (primary)",
        })
    t1 = pd.DataFrame(t1_rows)
    t1.to_csv(TABLES / "Table1_Main_Performance_Fairness.csv", index=False, encoding="utf-8")

    # Table 2: skin tone group tests, raw and Holm-adjusted p side by side
    t2_rows = []
    for m in MODELS:
        gt = group_tests[m]
        g = gt["gap"]
        t2_rows.append({
            "Model": m,
            "3-group sensitivity test": gt["sens_3grp"]["method"],
            "3-group sensitivity p (raw)": f"{gt['sens_3grp']['p']:.4f}",
            "3-group sensitivity p (Holm)": f"{gt['sens_3grp']['p_holm']:.4f}",
            "3-group specificity p (raw)": f"{gt['spec_3grp']['p']:.4f}",
            "3-group specificity p (Holm)": f"{gt['spec_3grp']['p_holm']:.4f}",
            "Holm family (sensitivity)": gt["sens_3grp"]["p_family"],
            "Holm family (specificity)": gt["spec_3grp"]["p_family"],
            "Fisher sensitivity V-VI vs I-II p": f"{gt['sens_fisher_lo_hi']['p']:.4f}",
            "Fisher specificity V-VI vs I-II p": f"{gt['spec_fisher_lo_hi']['p']:.4f}",
            "Fisher sensitivity I-II vs III-IV p": f"{gt['sens_fisher_pairs']['FST I-II vs FST III-IV']:.4f}",
            "Fisher sensitivity III-IV vs V-VI p": f"{gt['sens_fisher_pairs']['FST III-IV vs FST V-VI']:.4f}",
            "Independent DeLong AUC V-VI vs I-II p": f"{gt['delong_indep']['FST I-II vs FST V-VI']['p']:.4f}",
            "Independent DeLong AUC I-II vs III-IV p": f"{gt['delong_indep']['FST I-II vs FST III-IV']['p']:.4f}",
            "Independent DeLong AUC III-IV vs V-VI p": f"{gt['delong_indep']['FST III-IV vs FST V-VI']['p']:.4f}",
            "Delta Sens (V-VI - I-II)": f"{g['dsens']:+.3f}",
            "Delta Sens 95% CI": f"{g['dsens_ci'][0]:+.3f} to {g['dsens_ci'][1]:+.3f}",
            "Delta Sens bootstrap p (raw)": f"{g['dsens_p']:.4f}",
            "Delta Sens p (Holm)": f"{g['dsens_p_holm']:.4f}",
            "Delta Sens Holm family": g["dsens_p_family"],
            "Delta F1 (V-VI - I-II)": f"{g['df1']:+.3f}",
            "Delta F1 95% CI": f"{g['df1_ci'][0]:+.3f} to {g['df1_ci'][1]:+.3f}",
            "Delta F1 bootstrap p": f"{g['df1_p']:.4f}",
            "Delta AUC 95% CI": f"{g['dauc_ci'][0]:+.3f} to {g['dauc_ci'][1]:+.3f}",
            "Delta AUC bootstrap p": f"{g['dauc_p']:.4f}",
            "Delta Brier 95% CI": f"{g['dbrier_ci'][0]:+.3f} to {g['dbrier_ci'][1]:+.3f}",
        })
    t2 = pd.DataFrame(t2_rows)
    t2.to_csv(TABLES / "Table2_SkinTone_Group_Tests.csv", index=False, encoding="utf-8")

    # Table 3: paired model tests
    t3_rows = []
    for ch in ("M4a", "M4b"):
        d = paired[ch]
        b = d["boot"]
        row = {
            "Comparison": f"{ch} vs M1",
            "Delta AUC": f"{b['dauc']:+.3f}",
            "Delta AUC 95% CI": f"{b['dauc_ci'][0]:+.3f} to {b['dauc_ci'][1]:+.3f}",
            "Paired DeLong p (overall)": f"{d['delong_overall']['p']:.4g}",
            "Delta AUC (FST I-II)": f"{d['delong_by_group']['FST I-II']['diff']:+.3f}",
            "Delta AUC (FST III-IV)": f"{d['delong_by_group']['FST III-IV']['diff']:+.3f}",
            "Paired DeLong p (FST I-II)": f"{d['delong_by_group']['FST I-II']['p']:.4g}",
            "Paired DeLong p (FST III-IV)": f"{d['delong_by_group']['FST III-IV']['p']:.4g}",
            "Delta AUC (FST V-VI)": f"{d['delong_by_group']['FST V-VI']['diff']:+.3f}",
            "Paired DeLong p (FST V-VI)": f"{d['delong_by_group']['FST V-VI']['p']:.4g}",
            "Delta F1": f"{b['df1']:+.3f}",
            "Delta F1 95% CI": f"{b['df1_ci'][0]:+.3f} to {b['df1_ci'][1]:+.3f}",
            "Delta F1 bootstrap p": f"{b['df1_p']:.4g}",
            "Delta Brier": f"{b['dbrier']:+.4f}",
            "Delta Brier 95% CI": f"{b['dbrier_ci'][0]:+.4f} to {b['dbrier_ci'][1]:+.4f}",
            "Delta Brier bootstrap p": f"{b['dbrier_p']:.4g}",
            "Delta Sens": f"{b['dsens']:+.3f}",
            "Delta Sens 95% CI": f"{b['dsens_ci'][0]:+.3f} to {b['dsens_ci'][1]:+.3f}",
            "Exact McNemar p (171 malignant)": f"{d['mcnemar_malignant']['p']:.4g}",
            "McNemar discordant b/c": f"{d['mcnemar_malignant']['b']}/{d['mcnemar_malignant']['c']}",
            "Delta-Delta Sens (V-VI - I-II)": f"{b['dd_sens']:+.3f}",
            "Delta-Delta Sens 95% CI": f"{b['dd_sens_ci'][0]:+.3f} to {b['dd_sens_ci'][1]:+.3f}",
            "Delta-Delta Sens bootstrap p": f"{b['dd_sens_p']:.4g}",
        }
        t3_rows.append(row)
    t3 = pd.DataFrame(t3_rows)
    t3.to_csv(TABLES / "Table3_Model_Paired_Tests.csv", index=False, encoding="utf-8")

    # Table 4: runtime
    t4 = pd.DataFrame(rt_rows)
    t4.to_csv(TABLES / "Table4_Runtime_Complexity_Tests.csv", index=False, encoding="utf-8")

    # ------------------------------------------------------------- sidecar json
    # Single source of truth for every downstream consumer (05_robustness,
    # 06_plot_figures). For each model and scope it carries the point estimates,
    # the bootstrap 95% CIs of all five metrics, every group-test p-value in raw
    # and Holm-adjusted form, the gap estimates with CIs and p-values, the paired
    # comparisons and the runtime tests. The legacy "point" / "gap" / "runtime"
    # layouts are preserved so existing readers keep working.
    metrics_block = {}
    for m in MODELS:
        metrics_block[m] = {}
        for gname in SCOPES:
            r = point[m][gname]
            c = scope_ci[m][gname]
            metrics_block[m][gname] = {
                "n": r["n"], "n_malignant": r["n_mal"], "n_benign": r["n_ben"],
                "tp": r["tp"], "fn": r["fn"], "fp": r["fp"], "tn": r["tn"],
            }
            for metric in METRIC_KEYS:
                metrics_block[m][gname][metric] = {
                    "point": float(r[metric]),
                    "ci95": [float(c[metric][0]), float(c[metric][1])],
                    "ci_method": "stratified bootstrap percentile, 6 strata",
                    "n_boot": N_BOOT,
                    "seed": SEED,
                }

    gap_block = {}
    for m in MODELS:
        g = gap[m]
        gap_block[m] = {
            "contrast": "FST V-VI minus FST I-II",
            "dsens": float(g["dsens"]),
            "dsens_ci95": [float(g["dsens_ci"][0]), float(g["dsens_ci"][1])],
            "dsens_p_raw": float(g["dsens_p"]),
            "dsens_p_holm": float(g["dsens_p_holm"]),
            "dsens_holm_family": g["dsens_p_family"],
            "df1": float(g["df1"]),
            "df1_ci95": [float(g["df1_ci"][0]), float(g["df1_ci"][1])],
            "df1_p_raw": float(g["df1_p"]),
            "dauc": float(g["dauc"]),
            "dauc_ci95": [float(g["dauc_ci"][0]), float(g["dauc_ci"][1])],
            "dauc_p_raw": float(g["dauc_p"]),
            "dbrier": float(g["dbrier"]),
            "dbrier_ci95": [float(g["dbrier_ci"][0]), float(g["dbrier_ci"][1])],
            "dbrier_p_raw": float(g["dbrier_p"]),
            # back-compatible aliases used by 06_plot_figures
            "dsens_ci": [float(g["dsens_ci"][0]), float(g["dsens_ci"][1])],
            "dsens_p": float(g["dsens_p"]),
            "df1_ci": [float(g["df1_ci"][0]), float(g["df1_ci"][1])],
            "df1_p": float(g["df1_p"]),
            "dauc_ci": [float(g["dauc_ci"][0]), float(g["dauc_ci"][1])],
            "dauc_p": float(g["dauc_p"]),
            "dbrier_ci": [float(g["dbrier_ci"][0]), float(g["dbrier_ci"][1])],
            "dbrier_p": float(g["dbrier_p"]),
        }

    def _clean(obj):
        """Recursively convert numpy scalars / tuples into JSON-native types."""
        if isinstance(obj, dict):
            return {str(k): _clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_clean(v) for v in obj]
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return [_clean(v) for v in obj.tolist()]
        return obj

    sidecar = {
        "schema_version": SCHEMA_VERSION,
        "provenance": {
            "n_boot": N_BOOT,
            "seed": SEED,
            "n_images": int(len(meta)),
            "n_malignant": int(y.sum()),
            "n_benign": int(len(y) - y.sum()),
            "strata": {str(k): int(v) for k, v in
                       pd.Series([f"{t}_{yy}" for t, yy in zip(tone, y)]
                                 ).value_counts().items()},
            "bootstrap": {
                "n_boot": N_BOOT,
                "seed": SEED,
                "strata": "skin_tone x malignant (6 levels)",
                "ci": "percentile 2.5 / 97.5",
                "usable_replicates": n_valid_boot,
                "p_value_rule": "shifted-null bootstrap, two-sided",
            },
            "threshold_rule": {
                "name": "empirical inner ROC operating point",
                "target_specificity": 0.80,
                "calibrated_inside": "inner OOF benign scores of each outer fold",
                "tau_source": "outputs/ddi/predictions/fold_params.json",
            },
            "multiple_comparison": {
                "method": "Holm-Bonferroni step-down, monotone, capped at 1.0",
                "families": {
                    k: {"description": v["description"], "m": v["m"]}
                    for k, v in holm.items()
                },
                "note": "raw p-values are never replaced; adjusted values are additional",
            },
            "metric_definitions": {
                "sens": "TP / (TP + FN)",
                "spec": "TN / (TN + FP), realised at the fold-specific tau_k",
                "f1": "harmonic mean of precision and sensitivity",
                "auc": "rank-based (Mann-Whitney), tie-corrected",
                "brier": "mean squared error of the predicted probability",
            },
        },
        "models": {
            m: {"description": str(fold_params[m].get("description", m)),
                "feature_dim": int(fold_params[m]["feature_dim"])}
            for m in MODELS
        },
        "metrics": metrics_block,
        "gap": gap_block,
        "group_tests": _clean({
            m: {
                "sens_3grp": group_tests[m]["sens_3grp"],
                "spec_3grp": group_tests[m]["spec_3grp"],
                "sens_fisher_vvi_vs_iii": group_tests[m]["sens_fisher_lo_hi"],
                "spec_fisher_vvi_vs_iii": group_tests[m]["spec_fisher_lo_hi"],
                "sens_fisher_pairs": group_tests[m]["sens_fisher_pairs"],
                "spec_fisher_pairs": group_tests[m]["spec_fisher_pairs"],
                "delong_independent": group_tests[m]["delong_indep"],
            }
            for m in MODELS
        }),
        "holm": _clean(holm),
        "paired": _clean(paired),
        "runtime": _clean(runtime_tests),
        "runtime_table": t4.to_dict(orient="records"),
        # ---- back-compatible blocks (existing readers) ----
        "point": _clean(point),
        "n_boot": N_BOOT,
        "seed": SEED,
    }
    with open(TABLES / "stats_results.json", "w", encoding="utf-8") as f:
        json.dump(_clean(sidecar), f, indent=2, default=float, ensure_ascii=False)

    # fail loudly rather than ship a half-empty sidecar
    validate_sidecar(TABLES / "stats_results.json")

    print("\n" + "=" * 78)
    print("TABLES WRITTEN")
    for p in ["Table1_Main_Performance_Fairness.csv", "Table2_SkinTone_Group_Tests.csv",
              "Table3_Model_Paired_Tests.csv", "Table4_Runtime_Complexity_Tests.csv",
              "stats_results.json"]:
        print(f"  {TABLES / p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
