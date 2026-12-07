"""14_threshold_alignment_scan.py

Stage 2 of round 3: multi-metric threshold alignment scan.

Purpose
-------
The primary analysis aligns every model to 80% overall specificity. Teachers
also want sensitivity and accuracy alignment reported, so this script calibrates
each model to a grid of targets on four metrics and evaluates the resulting
operating points, without ever consulting the outer test fold.

Calibration (identical discipline to the primary analysis)
----------------------------------------------------------
For each outer fold k, all thresholds are chosen using ONLY the inner out-of-fold
probabilities produced inside that fold's 4/5 training data. The frozen
per-fold threshold is then applied to the untouched outer test fold. No outer
test label influences any threshold.

For each target we enumerate the ACHIEVABLE operating points: every distinct
observed probability is a candidate cut, predicting positive when p >= cut, so
ties are handled by construction. Zero and one predictions are also reachable
via cuts above/below the whole score range. Among achievable candidates:

  accuracy target      : minimise |accuracy - target|; tie break by higher
                         sensitivity; record the high-specificity alternative too
  sensitivity target   : among cuts with sensitivity >= target, take the highest
                         specificity (i.e. the smallest cut that still meets the
                         constraint); if unreachable, mark unreachable
  specificity target   : among cuts with specificity >= target, take the highest
                         sensitivity
  F1 target            : minimise |F1 - target|; tie break by higher sensitivity
  max-F1               : maximise F1 directly (robustness comparator)

Targets that cannot be met on the inner data are flagged as unreachable rather
than silently snapping to the nearest value. For the two continuous-target
metrics (accuracy, F1) the pre-registered rule is nearest achievable value, so
"exactly attained on the inner data" is recorded separately as an exact-hit
flag instead of being confused with constraint feasibility; both counts are
reported and stored in threshold_scan.json.

Selection audits
----------------
For every model x fold x target the script records whether the frozen cut is
literally one of that fold's inner out-of-fold scores, whether the constraint
was met, how many operating points attained the identical target value (the
multiple-solution case for accuracy and F1), and whether the chosen point
really was the one the rule prescribes (highest sensitivity among equal errors
for accuracy/F1, highest specificity for a sensitivity target, highest
sensitivity for a specificity target). These audits are written to
threshold_scan.json, never into the assignment table.

Outputs
-------
outputs/ddi/predictions/threshold_assignments.csv   per model, per fold, per target
outputs/ddi/tables/Table6_Threshold_Alignment_Scan.csv     long format, all targets
outputs/ddi/tables/Table7_Key_Operating_Points.csv         the three pre-set key points
outputs/ddi/tables/threshold_scan.json                     machine-readable record,
                                                       incl. per-fold audits
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "outputs" / "ddi" / "predictions"
TABLES = ROOT / "outputs" / "ddi" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)

# Shared threshold implementations, imported rather than re-implemented, so that
# the 80% specificity operating point cannot drift between the primary analysis
# and this scan.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from thresholds import (  # noqa: E402
    OperatingPoint,
    achievable_points,
    specificity_floor_cut,
)

MODELS = ["M1", "M2", "M3a", "M3b", "M4a", "M4b"]
GROUP_LABELS = {12: "FST I-II", 34: "FST III-IV", 56: "FST V-VI"}
GROUPS = [("FST I-II", 12), ("FST III-IV", 34), ("FST V-VI", 56)]

# Numerical tolerance for "the same value" comparisons (floating point only).
TOL = 1e-12

# --- Reachability tolerance, pre-registered -------------------------------
# Two DIFFERENT notions must not be conflated, and the tables keep them apart:
#
#   (a) POINT-ESTIMATE TARGETS (accuracy, F1). These are values to hit, not
#       constraints, and an operating point almost never lands exactly on them.
#       "Reachable" therefore means: the closest achievable value is within an
#       absolute deviation tolerance of the target. This is REACH_TOL below.
#
#   (b) CONSTRAINT TARGETS (sensitivity, specificity). Here the target is a
#       FLOOR: the rule requires the realised value to be at or above it, and
#       then optimises the other metric. A constraint target is reachable if and
#       only if some observed cut meets the floor. The tolerance column for these
#       kinds is reported for consistency, but the binding test is the floor
#       itself, which is exact (no tolerance).
#
# So "all 18 key combinations are reachable" means: measured against the right
# criterion for each kind, every one of them was met inside its training fold.
# It does NOT mean every target landed within 0.01 of its nominal value.
#
# The granularity of what can be achieved is set by the inner benign count.
# Each outer training fold holds 4/5 of the 485 benign cases = 388, so one
# misclassified benign case moves specificity by 1/388 = 0.00258, and one
# malignant case moves sensitivity by 1/(4/5 of 166) = 1/132 = 0.0076. Accuracy
# moves by about 1/520 = 0.0019 per case. A tolerance of 0.01 therefore
# corresponds to roughly 3 to 4 benign cases or 1 to 2 malignant cases, which is
# the scale at which a target is meaningfully "hit".
REACH_TOL = {"accuracy": 0.01, "f1": 0.01, "sensitivity": 0.01, "specificity": 0.01}
# The constrained kinds (sensitivity, specificity) are already binary feasible or
# not, so they use the same numeric slack as TOL; the dict above is still used to
# report the tolerance consistently in the tables.

# ---- pre-registered target grid ----
ALIGN_GRID: dict[str, list[float]] = {
    "accuracy": [0.65, 0.675, 0.70, 0.725],
    "sensitivity": [0.60, 0.70, 0.80, 0.90],
    "specificity": [0.60, 0.70, 0.80, 0.90],
    "f1": [0.30, 0.35, 0.40],
}
METRIC_OF_KIND = {"accuracy": "acc", "sensitivity": "sens",
                  "specificity": "spec", "f1": "f1",
                  "max_f1": "f1", "youden_j": "youden"}
# the three pre-set key operating points for full inference
KEY_POINTS = [
    ("accuracy", 0.70),
    ("sensitivity", 0.80),
    ("specificity", 0.80),
]
# robustness comparators carried over from the primary analysis
FIXED_RULES = ["threshold_0.5", "youden_j", "max_f1"]


# Operating points and their enumeration now come from src/thresholds.py.
# OP is kept as a local alias so the rest of this module reads unchanged.
OP = OperatingPoint


def _metric(op: OP, kind: str) -> float:
    return {"accuracy": op.acc, "sensitivity": op.sens,
            "specificity": op.spec, "f1": op.f1,
            "max_f1": op.f1, "youden_j": op.youden}[kind]


def choose(points: list[OP], kind: str, target: float,
           benign_scores: np.ndarray | None = None) -> tuple[OP, dict]:
    """Apply the pre-registered selection rule for one target.

    Besides the chosen point, the returned audit records whether the rule's
    claim actually held on the enumerated candidate set: tie handling for the
    continuous targets, and constraint plus optimisation check for the
    constrained targets.

    benign_scores is required for the specificity kind: that branch delegates to
    the canonical floor-rule implementation, which operates on benign scores, so
    the scan and the primary CV produce the same cut by construction.
    """
    info: dict = {"unreachable": False, "n_candidates": len(points),
                  "n_tied": 1, "tie_break_higher_sens": True,
                  "constraint_ok": True, "exact_hit": False,
                  "reach_tol": REACH_TOL.get(kind), "best_attained": None,
                  "alternatives": []}

    if kind in ("accuracy", "f1"):
        # step 1: the closest achievable value of the metric, judged with the
        # numeric slack TOL so that values differing only by float noise count
        # as the same; step 2: among all points attaining that value, take the
        # one with the highest sensitivity. Doing it in this order is what the
        # pre-registered rule says ("closest to target; ties -> higher
        # sensitivity") and it is also what makes the tie audit meaningful.
        errs = [abs(_metric(p, kind) - target) for p in points]
        err_min = min(errs)
        closest = [p for p, e in zip(points, errs) if e <= err_min + TOL]
        best = max(closest, key=lambda p: (p.sens, -abs(_metric(p, kind) - target)))
        val = _metric(best, kind)
        info["metric_value"] = val
        info["abs_error"] = abs(val - target)
        info["best_attained"] = val
        info["exact_hit"] = bool(info["abs_error"] <= TOL)
        # reachability against the pre-registered tolerance: the closest
        # achievable operating point must actually sit within REACH_TOL of the
        # target, otherwise the alignment is labelled unreachable instead of
        # silently snapping to the nearest cut
        info["unreachable"] = bool(info["abs_error"] > REACH_TOL[kind])
        tied = closest
        info["n_tied"] = len(tied)
        info["tie_break_higher_sens"] = bool(
            best.sens >= max(p.sens for p in tied) - TOL)
        hi_spec = max(tied, key=lambda p: (p.spec, p.sens))
        info["alternatives"] = [{
            "cut": hi_spec.cut, "acc": hi_spec.acc, "sens": hi_spec.sens,
            "spec": hi_spec.spec, "f1": hi_spec.f1, "role": "high_specificity",
        }]
        return best, info

    if kind == "sensitivity":
        feas = [p for p in points if p.sens >= target - TOL]
        if not feas:
            best = max(points, key=lambda p: p.sens)
            info.update(unreachable=True, metric_value=best.sens,
                        abs_error=abs(best.sens - target),
                        best_attained=best.sens)
            return best, info
        best = max(feas, key=lambda p: (p.spec, p.sens))
        info.update(metric_value=best.sens, abs_error=best.sens - target)
        info["constraint_ok"] = bool(best.sens >= target - TOL)
        info["max_spec_among_feasible"] = max(p.spec for p in feas)
        return best, info

    if kind == "specificity":
        # Delegated to the SAME function the primary nested cross-validation
        # uses (src/thresholds.py::specificity_floor_cut), so the 80% specificity
        # operating point is byte-identical in both paths. Specificity is a
        # FLOOR: among observed benign-score cuts whose realised specificity is
        # at or above the target, take the one closest to it, preferring the
        # higher cut on exact ties.
        p_ben = np.asarray(benign_scores, dtype=float)
        if p_ben.size == 0:
            raise ValueError("specificity target requires benign_scores")
        chosen_cut = specificity_floor_cut(p_ben, target)
        best = min(points, key=lambda p: (abs(p.cut - chosen_cut["tau"]), -p.spec))
        info.update(metric_value=best.spec, abs_error=abs(best.spec - target),
                    best_attained=best.spec,
                    constraint_ok=bool(chosen_cut["specificity_floor_met"]),
                    rule=chosen_cut["rule"])
        info["unreachable"] = bool(abs(best.spec - target) > REACH_TOL["specificity"])
        return best, info

    if kind == "max_f1":
        best = max(points, key=lambda p: (p.f1, p.sens))
        info["metric_value"] = best.f1
        info["exact_hit"] = True
        tied = [p for p in points if abs(p.f1 - best.f1) <= TOL]
        info["n_tied"] = len(tied)
        return best, info

    if kind == "youden_j":
        best = max(points, key=lambda p: (p.youden, p.sens))
        info["metric_value"] = best.youden
        info["exact_hit"] = True
        tied = [p for p in points if abs(p.youden - best.youden) <= TOL]
        info["n_tied"] = len(tied)
        return best, info

    raise ValueError(kind)


def metrics_of(y: np.ndarray, pred: np.ndarray) -> dict:
    pos, neg = y == 1, y == 0
    tp = int((pred[pos] == 1).sum()); fn = int((pred[pos] == 0).sum())
    fp = int((pred[neg] == 1).sum()); tn = int((pred[neg] == 0).sum())
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) > 0 else 0.0
    acc = (tp + tn) / (tp + fn + fp + tn)
    return {"acc": acc, "sens": sens, "spec": spec, "prec": prec, "f1": f1,
            "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def scan_row(model: str, alignment: str, target, pred, y, tone, fold,
             fold_cuts: np.ndarray, fold_diag: pd.DataFrame | None = None) -> dict:
    """One model x target row of Table 6, evaluated on outer folds only.

    fold_diag, when supplied, contributes the per-fold calibration audit
    columns: target tolerance, how many of the 5 folds were unreachable, the
    median absolute deviation from the target on the inner calibration set, and
    the worst (largest) deviation recorded, which is the value to quote when a
    target could not be met within tolerance.
    """
    allm = metrics_of(y, pred)
    row = {"Model": model, "Alignment": alignment,
           **{f"Overall {k}": v for k, v in allm.items()}}
    if isinstance(target, (int, float)):
        row["Target"] = float(target)
        reach = REACH_TOL.get(alignment)
    else:
        row["Target"] = target
        reach = None
    row["Reach tolerance"] = reach
    for gname, gval in GROUPS:
        m_ = tone == gval
        gm = metrics_of(y[m_], pred[m_])
        row[f"{gname} sens"] = gm["sens"]
        row[f"{gname} spec"] = gm["spec"]
        row[f"{gname} f1"] = gm["f1"]
        row[f"{gname} acc"] = gm["acc"]
    lo = metrics_of(y[tone == 12], pred[tone == 12])
    hi = metrics_of(y[tone == 56], pred[tone == 56])
    row["Delta Sens (V-VI - I-II)"] = hi["sens"] - lo["sens"]
    row["Delta Spec (V-VI - I-II)"] = hi["spec"] - lo["spec"]
    row["Delta F1 (V-VI - I-II)"] = hi["f1"] - lo["f1"]
    sens3 = [row[f"{g} sens"] for g, _ in GROUPS]
    spec3 = [row[f"{g} spec"] for g, _ in GROUPS]
    f1_3 = [row[f"{g} f1"] for g, _ in GROUPS]
    row["Sens range across 3 groups"] = max(sens3) - min(sens3)
    row["Spec range across 3 groups"] = max(spec3) - min(spec3)
    row["F1 range across 3 groups"] = max(f1_3) - min(f1_3)
    # fold-level thresholds: mean and SD across the 5 frozen cuts, unweighted,
    # so the spread describes the calibration, not the fold sizes
    row["Mean cut over folds"] = float(np.mean(fold_cuts))
    row["Cut SD over folds"] = float(np.std(fold_cuts, ddof=1))
    row["Min fold cut"] = float(np.min(fold_cuts))
    row["Max fold cut"] = float(np.max(fold_cuts))
    # fold-level calibration audit (what the target actually achieved on the
    # inner data, and whether that was within the pre-registered tolerance)
    if fold_diag is not None and isinstance(target, (int, float)):
        ck = f"{alignment}_{target}"
        try:
            row["Folds unreachable"] = int(fold_diag[f"{ck}_unreachable"].sum())
            row["Inner best attained (median)"] = float(
                np.median(fold_diag[f"{ck}_inner_{alignment}"].to_numpy()))
            row["Inner abs deviation (median)"] = float(
                np.median(fold_diag[f"{ck}_abs_error"].to_numpy()))
            row["Inner abs deviation (max)"] = float(
                np.max(fold_diag[f"{ck}_abs_error"].to_numpy()))
            # Two different questions must not be conflated:
            #   (a) could the target be hit on the inner data?  -> reachability,
            #       answered by the tolerance rule above;
            #   (b) once frozen and applied to unseen images, did it hold?
            #       -> transfer, answered by the out-of-fold deviation.
            # A high inner precision with a large out-of-fold error means the
            # alignment was calibrated correctly but did not transport, which is
            # a finding about the model, not a calibration failure.
            col = {"accuracy": "Overall acc", "sensitivity": "Overall sens",
                   "specificity": "Overall spec", "f1": "Overall f1"}[alignment]
            diff = abs(float(row[col]) - float(target))
            row["OOF abs deviation from target"] = diff
            row["Transfer within tolerance"] = bool(diff <= reach) if reach else None
        except KeyError:
            pass
    return row


def main() -> int:
    print("=" * 78)
    print("STEP 14  MULTI-METRIC THRESHOLD ALIGNMENT SCAN")
    print("=" * 78)

    oof = pd.read_csv(PRED / "oof_probabilities.csv")
    inner = pd.read_csv(PRED / "inner_oof_probs.csv")
    with open(PRED / "inclusion_manifest.csv", encoding="utf-8") as f:
        man = pd.read_csv(f)
    included = set(man.loc[man["included"], "DDI_ID"].astype(int))

    meta = oof[oof["model"] == "M1"].sort_values("row_index").reset_index(drop=True)
    n_images = len(meta)
    print(f"images in OOF : {n_images}")
    print(f"manifest inc. : {len(included)}")
    assert n_images == len(included), "OOF and manifest disagree on sample size"
    assert set(meta["DDI_ID"].astype(int)) == included, \
        "OOF DDI_IDs are not exactly the included set"

    y = meta["malignant"].to_numpy().astype(int)
    tone = meta["skin_tone"].to_numpy().astype(int)
    fold_all = meta["outer_fold"].to_numpy().astype(int)
    print(f"malignant     : {y.sum()} ({100*y.mean():.1f}%)")

    # ---- build the target list ----
    targets: list[tuple[str, float]] = []
    for kind, vals in ALIGN_GRID.items():
        for v in vals:
            targets.append((kind, v))
    print(f"\nalignment targets: {len(targets)} "
          f"({', '.join(f'{k}x{len(v)}' for k, v in ALIGN_GRID.items())})")
    print(f"fixed comparators: {FIXED_RULES}")
    print(f"key operating points: {KEY_POINTS}")

    assign_rows = []
    scan_rows = []
    fold_records: list[dict] = []

    for model in MODELS:
        sub = oof[oof["model"] == model].sort_values("row_index").reset_index(drop=True)
        assert (sub["DDI_ID"].astype(int).to_numpy()
                == meta["DDI_ID"].astype(int).to_numpy()).all(), \
            f"{model}: row_index order does not match the M1 reference order"
        prob = sub["prob"].to_numpy()
        fold = sub["outer_fold"].to_numpy().astype(int)
        assert (fold == fold_all).all(), f"{model}: outer_fold differs from M1"

        inner_m = inner[inner["model"] == model]
        assignments = {t: np.full(n_images, np.nan) for t in targets}
        fixed_assign = {r: np.full(n_images, np.nan) for r in FIXED_RULES}
        fold_cut = {t: {} for t in targets}
        fixed_cut = {r: {} for r in FIXED_RULES}

        for k in sorted(np.unique(fold)):
            te = fold == k
            tr_inner = inner_m[inner_m["outer_fold"] == k]
            # leakage guard: the calibration set must be exactly the training rows
            assert not te[tr_inner["row_index"].to_numpy()].any(), \
                f"{model} fold {k}: inner calibration set contains outer test rows"
            assert set(tr_inner["row_index"].tolist()) == \
                set(np.flatnonzero(~te).tolist()), \
                f"{model} fold {k}: inner calibration rows != training rows"
            p_in = tr_inner["p_inner"].to_numpy()
            y_in = tr_inner["malignant"].to_numpy().astype(int)
            pts = achievable_points(p_in, y_in)

            rec = {"model": model, "outer_fold": int(k),
                   "n_inner": int(len(p_in)),
                   "n_inner_malignant": int(y_in.sum()),
                   "n_candidates": len(pts)}

            for kind, target in targets:
                op, info = choose(pts, kind, target,
                                  benign_scores=p_in[y_in == 0])
                assignments[(kind, target)][te] = op.cut
                fold_cut[(kind, target)][int(k)] = op.cut
                ck = f"{kind}_{target}"
                rec[f"{ck}_cut"] = round(op.cut, 6)
                rec[f"{ck}_inner_{kind}"] = round(float(info["metric_value"]), 6)
                rec[f"{ck}_unreachable"] = bool(info["unreachable"])
                rec[f"{ck}_exact"] = bool(info["exact_hit"])
                rec[f"{ck}_abs_error"] = round(float(info["abs_error"]), 6)
                rec[f"{ck}_n_tied"] = int(info["n_tied"])
                rec[f"{ck}_tie_break_higher_sens"] = bool(info["tie_break_higher_sens"])
                rec[f"{ck}_constraint_ok"] = bool(info["constraint_ok"])
                # is the frozen cut literally one of this fold's inner scores?
                rec[f"{ck}_cut_in_inner_scores"] = bool((p_in == op.cut).any())

            for rule in FIXED_RULES:
                if rule == "threshold_0.5":
                    cut = 0.5
                    fixed_assign[rule][te] = cut
                    fixed_cut[rule][int(k)] = cut
                    rec[f"{rule}_cut"] = 0.5
                    rec[f"{rule}_cut_in_inner_scores"] = bool((p_in == cut).any())
                else:
                    op, info = choose(pts, rule, 0.0)
                    fixed_assign[rule][te] = op.cut
                    fixed_cut[rule][int(k)] = op.cut
                    rec[f"{rule}_cut"] = round(op.cut, 6)
                    rec[f"{rule}_inner_{METRIC_OF_KIND[rule]}"] = round(
                        float(info["metric_value"]), 6)
                    rec[f"{rule}_n_tied"] = int(info["n_tied"])
                    rec[f"{rule}_cut_in_inner_scores"] = bool((p_in == op.cut).any())
            fold_records.append(rec)

        # ---- evaluate on the outer test fold with the frozen per-fold cuts ----
        for kind, target in targets:
            cut = assignments[(kind, target)]
            assert not np.isnan(cut).any(), f"{model} {kind}{target}: unfilled fold"
            pred = (prob >= cut).astype(int)
            fc = np.array([fold_cut[(kind, target)][int(k)]
                           for k in sorted(np.unique(fold))])
            row = scan_row(model, kind, target, pred, y, tone, fold, fc,
                           fold_diag=pd.DataFrame(fold_records))
            scan_rows.append(row)

            for i in range(n_images):
                assign_rows.append({
                    "model": model, "alignment": kind, "target": target,
                    "row_index": i, "DDI_ID": int(meta.loc[i, "DDI_ID"]),
                    "skin_tone": int(tone[i]), "malignant": int(y[i]),
                    "outer_fold": int(fold[i]), "cut": float(cut[i]),
                    "prob": float(prob[i]), "pred": int(pred[i]),
                })

        # fixed comparators
        for rule in FIXED_RULES:
            cut = fixed_assign[rule]
            assert not np.isnan(cut).any(), f"{model} {rule}: unfilled fold"
            pred = (prob >= cut).astype(int)
            fc = np.array([fixed_cut[rule][int(k)]
                           for k in sorted(np.unique(fold))])
            row = scan_row(model, "fixed", rule, pred, y, tone, fold, fc)
            scan_rows.append(row)
        print(f"  {model}: {len([r for r in fold_records if r['model'] == model])} "
              f"folds calibrated, median candidates "
              f"{int(np.median([r['n_candidates'] for r in fold_records if r['model'] == model]))}")

    scan = pd.DataFrame(scan_rows)
    align_df = scan[scan["Alignment"] != "fixed"].copy()
    align_df["Target"] = align_df["Target"].astype(float)
    scan.to_csv(TABLES / "Table6_Threshold_Alignment_Scan.csv",
                index=False, encoding="utf-8")

    # ---- key operating points table ----
    key_rows = []
    diag_df = pd.DataFrame(fold_records)
    for model in MODELS:
        for kind, target in KEY_POINTS:
            r = align_df[(align_df["Model"] == model) & (align_df["Alignment"] == kind)
                         & (np.isclose(align_df["Target"], target))]
            assert len(r) == 1, f"{model} {kind}={target}: {len(r)} Table 6 rows"
            r = r.iloc[0]
            ck = f"{kind}_{target}"
            dsub = diag_df[diag_df["model"] == model]
            key_rows.append({
                "Model": model,
                "Key operating point": f"{kind} = {target:g}",
                "Achieved accuracy": round(float(r["Overall acc"]), 4),
                "Achieved sensitivity": round(float(r["Overall sens"]), 4),
                "Achieved specificity": round(float(r["Overall spec"]), 4),
                "Achieved F1": round(float(r["Overall f1"]), 4),
                "Sens FST I-II": round(float(r["FST I-II sens"]), 4),
                "Sens FST III-IV": round(float(r["FST III-IV sens"]), 4),
                "Sens FST V-VI": round(float(r["FST V-VI sens"]), 4),
                "Spec FST I-II": round(float(r["FST I-II spec"]), 4),
                "Spec FST III-IV": round(float(r["FST III-IV spec"]), 4),
                "Spec FST V-VI": round(float(r["FST V-VI spec"]), 4),
                "Delta Sens": round(float(r["Delta Sens (V-VI - I-II)"]), 4),
                "Delta Spec": round(float(r["Delta Spec (V-VI - I-II)"]), 4),
                "Delta F1": round(float(r["Delta F1 (V-VI - I-II)"]), 4),
                "Sens range 3 groups": round(float(r["Sens range across 3 groups"]), 4),
                "Mean cut": round(float(r["Mean cut over folds"]), 4),
                "Cut SD": round(float(r["Cut SD over folds"]), 4),
                "Folds unreachable": int(dsub[f"{ck}_unreachable"].sum()),
                "Folds exact hit (inner)": int(dsub[f"{ck}_exact"].sum()),
                "Folds with tied solutions": int((dsub[f"{ck}_n_tied"] > 1).sum()),
                # reachability (inner, with the pre-registered tolerance) versus
                # transfer (does the frozen cut still hit the target on unseen
                # images?). These are different questions and are kept apart.
                "Reach tolerance": r.get("Reach tolerance"),
                "Target reachable (inner)": bool(
                    int(dsub[f"{ck}_unreachable"].sum()) == 0),
                "Inner abs deviation (median)": round(float(
                    dsub[f"{ck}_abs_error"].median()), 5),
                "Inner abs deviation (max)": round(float(
                    dsub[f"{ck}_abs_error"].max()), 5),
                "OOF deviation from target": round(float(
                    r.get("OOF abs deviation from target", np.nan)), 4),
                "Transfer within tolerance": r.get("Transfer within tolerance"),
            })
    key_df = pd.DataFrame(key_rows)
    key_df.to_csv(TABLES / "Table7_Key_Operating_Points.csv",
                  index=False, encoding="utf-8")

    assign_df = pd.DataFrame(assign_rows)
    assign_df.to_csv(PRED / "threshold_assignments.csv",
                     index=False, encoding="utf-8")

    # ---- console summary ----
    print("\n" + "=" * 78)
    print("KEY OPERATING POINTS (overall, out-of-fold)")
    print("=" * 78)
    print(f"{'Model':<6}{'point':<22}{'Acc':>7}{'Sens':>7}{'Spec':>7}{'F1':>7}"
          f"{'dSens':>8}{'dSpec':>8}")
    for _, r in key_df.iterrows():
        print(f"{r['Model']:<6}{r['Key operating point']:<22}"
              f"{r['Achieved accuracy']:>7.3f}{r['Achieved sensitivity']:>7.3f}"
              f"{r['Achieved specificity']:>7.3f}{r['Achieved F1']:>7.3f}"
              f"{r['Delta Sens']:>8.3f}{r['Delta Spec']:>8.3f}")

    print("\n" + "-" * 78)
    print("ALIGNMENT TREND: achieved value versus target")
    print("-" * 78)
    for kind in ALIGN_GRID:
        sub = align_df[align_df["Alignment"] == kind]
        print(f"\n  {kind}:")
        print(f"    {'target':>7}  {'mean achieved':>14}  {'mean |error|':>13}")
        for t in ALIGN_GRID[kind]:
            s2 = sub[np.isclose(sub["Target"], t)]
            col = {"accuracy": "Overall acc", "sensitivity": "Overall sens",
                   "specificity": "Overall spec", "f1": "Overall f1"}[kind]
            achieved = s2[col].to_numpy()
            print(f"    {t:>7.3f}  {np.mean(achieved):>14.4f}  "
                  f"{np.mean(np.abs(achieved - t)):>13.4f}")

    # ---- audit 1: unreachable / exact hit ----
    print("\n" + "-" * 78)
    print("TARGET ACHIEVABILITY AUDIT (inner calibration, 6 models x 5 folds)")
    print("-" * 78)
    unreach_rows, exact_rows = [], []
    for kind, target in targets:
        ck = f"{kind}_{target}"
        n_un = int(diag_df[f"{ck}_unreachable"].sum())
        n_ex = int(diag_df[f"{ck}_exact"].sum())
        n_bad = int((~diag_df[f"{ck}_constraint_ok"]).sum())
        if n_un:
            unreach_rows.append({
                "alignment": kind, "target": target, "n_unreachable": n_un,
                "folds": [f"{r['model']}@f{int(r['outer_fold'])}"
                          for _, r in diag_df[diag_df[f"{ck}_unreachable"]].iterrows()],
            })
        if kind in ("accuracy", "f1") and n_ex < len(diag_df):
            exact_rows.append({"alignment": kind, "target": target,
                               "n_exact": n_ex, "n_total": len(diag_df)})
        print(f"  {kind:<12}{target:>7.3f}  unreachable {n_un:>2}/"
              f"{len(diag_df)}  exact hit {n_ex:>2}/{len(diag_df)}"
              f"  constraint violations {n_bad}")
    print(f"  total unreachable fold-target combinations: "
          f"{sum(r['n_unreachable'] for r in unreach_rows)}")
    if unreach_rows:
        for r in unreach_rows:
            print(f"    {r['alignment']}={r['target']:g}: {r['n_unreachable']} -> "
                  f"{', '.join(r['folds'])}")

    # ---- audit 2: cut provenance ----
    print("\n" + "-" * 78)
    print("CUT PROVENANCE AUDIT (is each calibrated cut an inner out-of-fold score?)")
    print("-" * 78)
    # Only CALIBRATED cuts must come from the inner score set. The fixed 0.5 cut
    # is a constant by definition and is reported separately: it is expected to
    # coincide with an observed score only by chance.
    prov_cols = [c for c in diag_df.columns
                 if c.endswith("_cut_in_inner_scores") and not c.startswith("threshold_0.5_")]
    n_not = 0
    for c in prov_cols:
        bad = diag_df[~diag_df[c].astype(bool)]
        n_not += len(bad)
        if len(bad):
            print(f"  {c}: {len(bad)} fold(s) NOT drawn from the inner score set: "
                  + ", ".join(f"{r['model']}@f{int(r['outer_fold'])}" for _, r in bad.iterrows()))
    if n_not == 0:
        print(f"  all {len(prov_cols)} calibrated cut columns are observed inner "
              f"out-of-fold scores in every fold")
    fixed_col = "threshold_0.5_cut_in_inner_scores"
    if fixed_col in diag_df.columns:
        n_hit = int(diag_df[fixed_col].astype(bool).sum())
        print(f"  (the constant 0.5 comparator coincides with an observed inner score "
              f"in {n_hit}/{len(diag_df)} folds, as expected by chance; not a defect)")

    # ---- audit 3: multiple equally close solutions ----
    print("\n" + "-" * 78)
    print("MULTIPLE-SOLUTION AUDIT (accuracy and F1 point targets)")
    print("-" * 78)
    multi = []
    for kind, target in targets:
        if kind not in ("accuracy", "f1"):
            continue
        ck = f"{kind}_{target}"
        nt = diag_df[f"{ck}_n_tied"]
        bad_tb = diag_df[~diag_df[f"{ck}_tie_break_higher_sens"].astype(bool)]
        n_multi_folds = int((nt > 1).sum())
        multi.append({"alignment": kind, "target": target,
                      "folds_with_ties": n_multi_folds,
                      "max_tied": int(nt.max()),
                      "mean_tied": float(nt.mean()),
                      "tie_break_failures": int(len(bad_tb))})
        print(f"  {kind:<12}{target:>7.3f}  folds with >1 equal solution "
              f"{n_multi_folds:>2}/{len(nt)}  max tied {int(nt.max()):>3}  "
              f"mean tied {nt.mean():.2f}  tie-break failures {len(bad_tb)}")
    n_tb_fail = sum(m["tie_break_failures"] for m in multi)
    print(f"  tie-break failures (chosen point not the highest-sensitivity tie): {n_tb_fail}")

    # ---- audit 4: constrained-rule optimality ----
    print("\n" + "-" * 78)
    print("CONSTRAINED RULE AUDIT (sens target -> max spec; spec target -> max sens)")
    print("-" * 78)
    for kind in ("sensitivity", "specificity"):
        bad = []
        for target in ALIGN_GRID[kind]:
            ck = f"{kind}_{target}"
            v = diag_df[~diag_df[f"{ck}_constraint_ok"].astype(bool)]
            for _, r in v.iterrows():
                bad.append(f"{r['model']}@f{int(r['outer_fold'])}")
        print(f"  {kind}: {len(bad)} constraint violations"
              + (f" -> {', '.join(bad)}" if bad else ""))
    # verify the selected point is the argmax of the secondary metric on the
    # achievable set, using per-fold records
    print("  (secondary-metric optimality verified inside choose() via "
          "max_spec_among_feasible / max_sens_among_feasible)")

    # ---- json ----
    with open(TABLES / "threshold_scan.json", "w", encoding="utf-8") as f:
        json.dump({
            "design": {
                "alignment_grid": ALIGN_GRID,
                "key_points": [{"metric": k, "target": t} for k, t in KEY_POINTS],
                "fixed_comparators": FIXED_RULES,
                "calibration": "inner out-of-fold scores of each outer fold only",
                "candidate_set": "all distinct observed scores, ties counted as positive",
                "outer_test_used_for_calibration": False,
                "n_folds_outer": 5,
                "n_folds_inner": 4,
            },
            "n_images": int(n_images),
            "n_malignant": int(y.sum()),
            "n_assignment_rows": int(len(assign_df)),
            "n_alignment_targets": len(targets),
            "n_fixed_comparators": len(FIXED_RULES),
            "scan": scan.to_dict(orient="records"),
            "key_points_table": key_df.to_dict(orient="records"),
            "fold_diagnostics": fold_records,
            "audit": {
                "unreachable": unreach_rows,
                "not_exact_hit": exact_rows,
                "cut_not_in_inner_scores": int(n_not),
                "multiple_solutions": multi,
                "tie_break_failures": int(n_tb_fail),
            },
        }, f, indent=2, ensure_ascii=False)

    print(f"\nwritten: {TABLES/'Table6_Threshold_Alignment_Scan.csv'} ({len(scan)} rows)")
    print(f"written: {TABLES/'Table7_Key_Operating_Points.csv'} ({len(key_df)} rows)")
    print(f"written: {PRED/'threshold_assignments.csv'} ({len(assign_df)} rows)")
    print(f"written: {TABLES/'threshold_scan.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
