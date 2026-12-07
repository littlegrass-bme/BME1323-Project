"""common.py

Shared, leak-free utilities for the fairness optimization phase:
- Exact reconstruction of locked DDI (651 images) and PAD (1546 images / 1236 lesions)
  nested CV splits and cached features.
- Shared metric computation (Sens, Spec, Acc, F1, ROC-AUC, Brier), worst-group,
  max absolute 3-group gap, and pre-specified extreme-group gap.
- Paired stratified bootstrap (DDI) and patient-clustered paired bootstrap (PAD)
  for direct Delta-Delta, Delta-|Gap|, Delta-Worst, and non-inferiority testing.
- Holm-Bonferroni correction and markdown/csv output helpers.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from thresholds import achievable_points, specificity_floor_cut  # noqa: E402

SEED = 42
N_BOOT = 1000
NI_MARGIN_AUC = -0.020


def load_ddi_stats_mod():
    spec = importlib.util.spec_from_file_location(
        "_ddi_stats_mod", ROOT / "src" / "04_stats_analysis.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_DDI_MOD = load_ddi_stats_mod()
fast_auc = _DDI_MOD.fast_auc
holm_bonferroni = _DDI_MOD.holm_bonferroni
boot_pvalue = _DDI_MOD.boot_pvalue


def ci95(arr: np.ndarray) -> tuple[float, float]:
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return (float("nan"), float("nan"))
    return (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))


def compute_metrics(y: np.ndarray, p: np.ndarray, d: np.ndarray) -> dict:
    pos = y == 1
    neg = ~pos
    tp = int((d[pos] == 1).sum())
    fn = int((d[pos] == 0).sum())
    fp = int((d[neg] == 1).sum())
    tn = int((d[neg] == 0).sum())
    n = len(y)
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    acc = (tp + tn) / n if n else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) > 0 else 0.0
    return {
        "n": int(n), "n_mal": int(pos.sum()), "n_ben": int(neg.sum()),
        "sens": float(sens), "spec": float(spec), "acc": float(acc),
        "f1": float(f1), "auc": float(fast_auc(y, p)),
        "brier": float(np.mean((p - y) ** 2)),
    }


def load_ddi_bundle() -> dict:
    """Load exact locked 651-image DDI sample, cached features, and 5x4 splits."""
    man = pd.read_csv(ROOT / "outputs" / "ddi" / "predictions" / "inclusion_manifest.csv")
    man["included"] = man["included"].astype(str).str.lower().isin(["true", "1"])
    man["malignant"] = man["malignant"].astype(str).str.lower().isin(["true", "1"])
    inc = man[man["included"]].reset_index(drop=True)
    assert len(inc) == 651

    key = pd.read_csv(ROOT / "cache" / "feature_ids.csv")
    row_of = {int(v): i for i, v in enumerate(key["DDI_ID"].astype(int))}
    cache_rows = np.array([row_of[int(v)] for v in inc["DDI_ID"].astype(int)], dtype=int)

    feats = {
        "M1": np.load(ROOT / "cache" / "m1_features.npy")[cache_rows],
        "M2": np.load(ROOT / "cache" / "m2_features.npy")[cache_rows],
        "M4a": np.load(ROOT / "cache" / "resnet50_features.npy")[cache_rows],
        "M4b": np.load(ROOT / "cache" / "vit_b16_features.npy")[cache_rows],
    }
    y = inc["malignant"].to_numpy().astype(int)
    tone = inc["skin_tone"].to_numpy().astype(int)
    strat = np.array([f"{t}_{bool(m)}" for t, m in zip(tone, y)])

    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    outer_splits = []
    for k, (tr_idx, te_idx) in enumerate(outer.split(feats["M1"], strat), start=1):
        inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
        inner_splits = list(inner.split(tr_idx, strat[tr_idx]))
        outer_splits.append((k, tr_idx, te_idx, inner_splits))

    return {
        "meta": inc, "y": y, "group": tone, "strat": strat,
        "feats": feats, "outer_splits": outer_splits,
        "groups": [12, 34, 56], "group_labels": {12: "FST I-II", 34: "FST III-IV", 56: "FST V-VI"},
    }


def load_pad_bundle() -> dict:
    """Load exact locked 1546-image / 1236-lesion PAD data, features, and folds."""
    df = pd.read_csv(ROOT / "cache" / "padufes" / "final_locked_analysis.csv", keep_default_na=False)
    df["label"] = df["label"].astype(int)
    df["in_age_analysis"] = df["in_age_analysis"].astype(str) == "True"
    df["patient_age"] = df["patient_age"].astype(float)
    assert len(df) == 1546

    idx_df = pd.read_csv(ROOT / "cache" / "padufes" / "features" / "feature_index.csv", keep_default_na=False)
    assert np.array_equal(df["img_id"].values, idx_df["img_id"].values)

    fdir = ROOT / "cache" / "padufes" / "features"
    feats = {
        "M1": np.load(fdir / "m1_features.npy"),
        "M2": np.load(fdir / "m2_features.npy"),
        "M4a": np.load(fdir / "resnet50_features.npy"),
        "M4b": np.load(fdir / "vit_b16_features.npy"),
    }

    les_ref = pd.read_csv(ROOT / "cache" / "padufes" / "final_locked_lesions.csv", keep_default_na=False)
    les_ref["label"] = les_ref["label"].astype(int)
    les_ref["in_age_analysis"] = les_ref["in_age_analysis"].astype(str) == "True"
    assert len(les_ref) == 1236

    outer_folds = sorted(df["outer_fold"].unique())
    inner_folds = sorted(df["inner_fold"].unique())
    outer_splits = []
    for k, of in enumerate(outer_folds, start=1):
        tr_idx = np.flatnonzero((df["outer_fold"] != of).values)
        te_idx = np.flatnonzero((df["outer_fold"] == of).values)
        df_tr = df.iloc[tr_idx]
        inner_splits = [
            (np.flatnonzero((df_tr["inner_fold"] != inf).values),
             np.flatnonzero((df_tr["inner_fold"] == inf).values))
            for inf in inner_folds
        ]
        outer_splits.append((of, tr_idx, te_idx, inner_splits))

    return {
        "df": df, "les_ref": les_ref, "y_img": df["label"].to_numpy(),
        "feats": feats, "outer_splits": outer_splits,
        "groups": ["<50", "50-64", ">=65"],
    }


def aggregate_pad_lesions(df_sub: pd.DataFrame, probs: np.ndarray) -> pd.DataFrame:
    tmp = pd.DataFrame({
        "lesion_key": df_sub["lesion_key"].values,
        "patient_id": df_sub["patient_id"].values,
        "label": df_sub["label"].values,
        "age_group": df_sub["age_group"].values,
        "in_age_analysis": df_sub["in_age_analysis"].values,
        "outer_fold": df_sub["outer_fold"].values,
        "prob": probs,
    })
    return (
        tmp.groupby("lesion_key", sort=False)
        .agg(
            patient_id=("patient_id", "first"),
            label=("label", "first"),
            age_group=("age_group", "first"),
            in_age_analysis=("in_age_analysis", "first"),
            outer_fold=("outer_fold", "first"),
            prob=("prob", "mean"),
        )
        .reset_index()
    )


def calibrate_operating_points(p: np.ndarray, y: np.ndarray) -> dict:
    """Calibrate spec=0.80 (primary), sens=0.80, and acc target on inner OOF."""
    cal_spec = specificity_floor_cut(p[y == 0], 0.80)
    tau_spec80 = float(cal_spec["tau"])

    pts = achievable_points(p, y)
    feas_sens = [pt for pt in pts if pt.sens >= 0.80 - 1e-12]
    pt_sens = max(feas_sens, key=lambda pt: (pt.spec, pt.sens)) if feas_sens else max(pts, key=lambda pt: pt.sens)

    acc_target = 0.70 if y.mean() < 0.5 else 0.75
    errs = [abs(pt.acc - acc_target) for pt in pts]
    err_min = min(errs)
    closest = [pt for pt, e in zip(pts, errs) if e <= err_min + 1e-12]
    pt_acc = max(closest, key=lambda pt: (pt.sens, -abs(pt.acc - acc_target)))

    return {
        "tau_spec80": tau_spec80,
        "tau_sens80": float(pt_sens.cut),
        "tau_acc": float(pt_acc.cut),
    }


def make_ddi_boot_indices(strat: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    levels = np.unique(strat)
    members = [np.flatnonzero(strat == lv) for lv in levels]
    out = []
    for _ in range(n_boot):
        out.append(np.concatenate([rng.choice(m, size=len(m), replace=True) for m in members]))
    return out


def make_pad_boot_indices(les_ref: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    pat_indices, pat_age, pat_mal, pat_ben = {}, {}, {}, {}
    for idx, row in enumerate(les_ref.itertuples(index=False)):
        pid = row.patient_id
        pat_indices.setdefault(pid, []).append(idx)
        pat_age[pid] = row.age_group
        pat_mal[pid] = pat_mal.get(pid, 0) + (1 if row.label == 1 else 0)
        pat_ben[pid] = pat_ben.get(pid, 0) + (1 if row.label == 0 else 0)

    strata_map: dict[str, list[np.ndarray]] = {}
    for pid, idxs in pat_indices.items():
        key = f"{pat_age[pid]}|{int(pat_mal[pid] > 0)}|{int(pat_ben[pid] > 0)}"
        strata_map.setdefault(key, []).append(np.asarray(idxs, dtype=np.int32))
    strata_groups = [strata_map[k] for k in sorted(strata_map)]

    out = []
    for _ in range(n_boot):
        parts = []
        for grp in strata_groups:
            chosen = rng.integers(0, len(grp), size=len(grp))
            for c in chosen:
                parts.append(grp[c])
        out.append(np.concatenate(parts))
    return out


def summarize_dataset_eval(
    y: np.ndarray,
    group_arr: np.ndarray,
    in_fair_mask: np.ndarray,
    groups: list,
    hi_grp,
    lo_grp,
    primary_metric: str,  # "sens" for DDI, "spec" for PAD
    boot_indices: list[np.ndarray],
    preds: dict[str, tuple[np.ndarray, np.ndarray]],  # name -> (prob, pred_spec80)
    comparisons: list[tuple[str, str, str]],  # (label, candidate, baseline)
) -> dict:
    """Compute point estimates, 95% CIs, worst-group, max abs gap, and paired deltas."""

    def _eval_one(yb, gb, fb, pb, db):
        mo = compute_metrics(yb, pb, db)
        gm = {}
        for g in groups:
            msk = fb & (gb == g)
            gm[g] = compute_metrics(yb[msk], pb[msk], db[msk])
        vals = [gm[g][primary_metric] for g in groups]
        worst = float(min(vals))
        max_abs_gap = float(max(vals) - min(vals))
        ext_gap = float(gm[hi_grp][primary_metric] - gm[lo_grp][primary_metric])
        ext_sens = float(gm[hi_grp]["sens"] - gm[lo_grp]["sens"])
        ext_spec = float(gm[hi_grp]["spec"] - gm[lo_grp]["spec"])
        return {
            "overall": mo, "groups": gm, "worst": worst,
            "max_abs_gap": max_abs_gap, "ext_gap": ext_gap,
            "ext_sens": ext_sens, "ext_spec": ext_spec,
        }

    point = {name: _eval_one(y, group_arr, in_fair_mask, p, d) for name, (p, d) in preds.items()}

    boot_res = {
        name: {
            "auc": [], "sens": [], "spec": [], "acc": [], "f1": [], "brier": [],
            "worst": [], "max_abs_gap": [], "ext_gap": [], "ext_sens": [], "ext_spec": [],
            "grp_prim": {g: [] for g in groups},
        }
        for name in preds
    }
    boot_cmp = {
        lbl: {"d_auc": [], "d_sens": [], "d_spec": [], "d_brier": [],
              "dd_ext_gap": [], "d_abs_gap": [], "d_worst": []}
        for lbl, _, _ in comparisons
    }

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
        ev_b = {}
        for name, (p, d) in preds.items():
            ev = _eval_one(yb, gb, fb, p[ix], d[ix])
            ev_b[name] = ev
            br = boot_res[name]
            for k in ("auc", "sens", "spec", "acc", "f1", "brier"):
                br[k].append(ev["overall"][k])
            br["worst"].append(ev["worst"])
            br["max_abs_gap"].append(ev["max_abs_gap"])
            br["ext_gap"].append(ev["ext_gap"])
            br["ext_sens"].append(ev["ext_sens"])
            br["ext_spec"].append(ev["ext_spec"])
            for g in groups:
                br["grp_prim"][g].append(ev["groups"][g][primary_metric])

        for lbl, cand, base in comparisons:
            ec, eb = ev_b[cand], ev_b[base]
            bc = boot_cmp[lbl]
            bc["d_auc"].append(ec["overall"]["auc"] - eb["overall"]["auc"])
            bc["d_sens"].append(ec["overall"]["sens"] - eb["overall"]["sens"])
            bc["d_spec"].append(ec["overall"]["spec"] - eb["overall"]["spec"])
            bc["d_brier"].append(ec["overall"]["brier"] - eb["overall"]["brier"])
            bc["dd_ext_gap"].append(ec["ext_gap"] - eb["ext_gap"])
            bc["d_abs_gap"].append(eb["max_abs_gap"] - ec["max_abs_gap"])  # >0 = gap shrank
            bc["d_worst"].append(ec["worst"] - eb["worst"])  # >0 = worst group improved

    summary_models = {}
    for name in preds:
        pt = point[name]
        br = boot_res[name]
        summary_models[name] = {
            "overall": {
                k: {"point": pt["overall"][k], "ci95": list(ci95(br[k]))}
                for k in ("sens", "spec", "acc", "f1", "auc", "brier")
            },
            "groups": {
                str(g): {
                    "sens": pt["groups"][g]["sens"],
                    "spec": pt["groups"][g]["spec"],
                    "auc": pt["groups"][g]["auc"],
                    "prim_ci95": list(ci95(br["grp_prim"][g])),
                }
                for g in groups
            },
            "worst": {"point": pt["worst"], "ci95": list(ci95(br["worst"]))},
            "max_abs_gap": {"point": pt["max_abs_gap"], "ci95": list(ci95(br["max_abs_gap"]))},
            "ext_gap": {
                "point": pt["ext_gap"],
                "ci95": list(ci95(br["ext_gap"])),
                "p_raw": float(boot_pvalue(np.asarray(br["ext_gap"]), pt["ext_gap"])),
            },
            "ext_sens": {"point": pt["ext_sens"], "ci95": list(ci95(br["ext_sens"]))},
            "ext_spec": {"point": pt["ext_spec"], "ci95": list(ci95(br["ext_spec"]))},
        }

    summary_cmps = {}
    for lbl, cand, base in comparisons:
        pc, pb = point[cand], point[base]
        bc = boot_cmp[lbl]
        obs_map = {
            "d_auc": pc["overall"]["auc"] - pb["overall"]["auc"],
            "d_sens": pc["overall"]["sens"] - pb["overall"]["sens"],
            "d_spec": pc["overall"]["spec"] - pb["overall"]["spec"],
            "d_brier": pc["overall"]["brier"] - pb["overall"]["brier"],
            "dd_ext_gap": pc["ext_gap"] - pb["ext_gap"],
            "d_abs_gap": pb["max_abs_gap"] - pc["max_abs_gap"],
            "d_worst": pc["worst"] - pb["worst"],
        }
        rec = {}
        for k, obs in obs_map.items():
            arr = np.asarray(bc[k], dtype=float)
            lo, hi = ci95(arr)
            rec[k] = {
                "point": float(obs),
                "ci95": [lo, hi],
                "p_raw": float(boot_pvalue(arr, obs)),
            }
        rec["auc_non_inferior"] = bool(rec["d_auc"]["ci95"][0] > NI_MARGIN_AUC)
        summary_cmps[lbl] = rec

    return {"n_valid_boot": n_valid, "models": summary_models, "comparisons": summary_cmps}


def save_csv_md(df: pd.DataFrame, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{stem}.csv", index=False, encoding="utf-8-sig")
    (out_dir / f"{stem}.md").write_text(df.to_markdown(index=False), encoding="utf-8")
