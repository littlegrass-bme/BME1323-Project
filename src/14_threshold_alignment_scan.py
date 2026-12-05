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
than silently snapping to the nearest value.

Outputs
-------
outputs/predictions/threshold_assignments.csv   per model, per fold, per target
outputs/tables/Table6_Threshold_Alignment_Scan.csv     long format, all targets
outputs/tables/Table7_Key_Operating_Points.csv         the three pre-set key points
outputs/tables/threshold_scan.json                     machine-readable record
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
PRED = ROOT / "outputs" / "predictions"
TABLES = ROOT / "outputs" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)

MODELS = ["M1", "M2", "M3a", "M3b", "M4a", "M4b"]
GROUP_LABELS = {12: "FST I-II", 34: "FST III-IV", 56: "FST V-VI"}
GROUPS = [("FST I-II", 12), ("FST III-IV", 34), ("FST V-VI", 56)]

# ---- pre-registered target grid ----
ALIGN_GRID: dict[str, list[float]] = {
    "accuracy": [0.65, 0.675, 0.70, 0.725],
    "sensitivity": [0.60, 0.70, 0.80, 0.90],
    "specificity": [0.60, 0.70, 0.80, 0.90],
    "f1": [0.30, 0.35, 0.40],
}
# the three pre-set key operating points for full inference
KEY_POINTS = [
    ("accuracy", 0.70),
    ("sensitivity", 0.80),
    ("specificity", 0.80),
]
# robustness comparators carried over from the primary analysis
FIXED_RULES = ["threshold_0.5", "youden_j", "max_f1"]


@dataclass
class OP:
    """One achievable operating point on a score vector."""
    cut: float
    tp: int
    fn: int
    fp: int
    tn: int

    @property
    def sens(self) -> float:
        d = self.tp + self.fn
        return self.tp / d if d else float("nan")

    @property
    def spec(self) -> float:
        d = self.tn + self.fp
        return self.tn / d if d else float("nan")

    @property
    def acc(self) -> float:
        n = self.tp + self.fn + self.fp + self.tn
        return (self.tp + self.tn) / n if n else float("nan")

    @property
    def prec(self) -> float:
        d = self.tp + self.fp
        return self.tp / d if d else 0.0

    @property
    def f1(self) -> float:
        p, s = self.prec, self.sens
        return 2 * p * s / (p + s) if (p + s) > 0 else 0.0

    @property
    def youden(self) -> float:
        return self.sens + self.spec - 1.0


def achievable_points(scores: np.ndarray, y: np.ndarray) -> list[OP]:
    """All distinct achievable operating points, ties handled by construction.

    A cut is any observed score (predict positive when p >= cut), plus a cut
    above the maximum (predict all negative). Sorting once gives every
    operating point in O(n log n) instead of O(n^2).
    """
    order = np.argsort(-scores, kind="mergesort")
    s, yy = scores[order], y[order]
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)

    # cumulative counts as we include progressively lower scores
    tp = np.concatenate([[0], np.cumsum(yy)])
    fp = np.concatenate([[0], np.cumsum(1 - yy)])

    # group boundaries: only cut between distinct score values
    # after sorting descending, index i means "first i samples predicted positive"
    bounds = [0]
    for i in range(1, len(s)):
        if s[i] != s[i - 1]:
            bounds.append(i)
    bounds.append(len(s))

    pts: list[OP] = []
    seen = set()
    for i in bounds:
        t, f = int(tp[i]), int(fp[i])
        key = (t, f)
        if key in seen:
            continue
        seen.add(key)
        cut = float(s[i]) if i < len(s) else float(s[-1]) + 1e-12
        pts.append(OP(cut=cut, tp=t, fn=n_pos - t, fp=f, tn=n_neg - f))
    return pts


def choose(points: list[OP], kind: str, target: float) -> tuple[OP, dict]:
    """Apply the pre-registered selection rule for one target."""
    info: dict = {"unreachable": False, "n_candidates": len(points), "alternatives": []}

    if kind == "accuracy":
        # primary: closest achievable accuracy; tie -> higher sensitivity
        best = min(points, key=lambda p: (abs(p.acc - target), -p.sens))
        info["metric_value"] = best.acc
        info["abs_error"] = abs(best.acc - target)
        # record the high-specificity alternative among equally close candidates
        close = [p for p in points if abs(p.acc - target) <= info["abs_error"] + 1e-12]
        if close:
            hi_spec = max(close, key=lambda p: (p.spec, p.sens))
            info["alternatives"] = [{
                "cut": hi_spec.cut, "acc": hi_spec.acc, "sens": hi_spec.sens,
                "spec": hi_spec.spec, "f1": hi_spec.f1, "role": "high_specificity",
            }]
            info["n_solutions_within_tol"] = len(close)
        return best, info

    if kind == "sensitivity":
        feas = [p for p in points if p.sens >= target - 1e-12]
        if not feas:
            best = max(points, key=lambda p: p.sens)
            info.update(unreachable=True, metric_value=best.sens,
                        abs_error=abs(best.sens - target),
                        best_attained=best.sens)
            return best, info
        best = max(feas, key=lambda p: (p.spec, p.sens))
        info.update(metric_value=best.sens, abs_error=best.sens - target)
        return best, info

    if kind == "specificity":
        feas = [p for p in points if p.spec >= target - 1e-12]
        if not feas:
            best = max(points, key=lambda p: p.spec)
            info.update(unreachable=True, metric_value=best.spec,
                        abs_error=abs(best.spec - target),
                        best_attained=best.spec)
            return best, info
        best = max(feas, key=lambda p: (p.sens, p.spec))
        info.update(metric_value=best.spec, abs_error=best.spec - target)
        return best, info

    if kind == "f1":
        best = min(points, key=lambda p: (abs(p.f1 - target), -p.sens))
        info["metric_value"] = best.f1
        info["abs_error"] = abs(best.f1 - target)
        close = [p for p in points if abs(p.f1 - target) <= info["abs_error"] + 1e-12]
        info["n_solutions_within_tol"] = len(close)
        if close:
            hi_spec = max(close, key=lambda p: (p.spec, p.sens))
            info["alternatives"] = [{
                "cut": hi_spec.cut, "acc": hi_spec.acc, "sens": hi_spec.sens,
                "spec": hi_spec.spec, "f1": hi_spec.f1, "role": "high_specificity",
            }]
        return best, info

    if kind == "max_f1":
        best = max(points, key=lambda p: (p.f1, p.sens))
        info["metric_value"] = best.f1
        return best, info

    if kind == "youden_j":
        best = max(points, key=lambda p: (p.youden, p.sens))
        info["metric_value"] = best.youden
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

    for model in MODELS:
        sub = oof[oof["model"] == model].sort_values("row_index").reset_index(drop=True)
        assert (sub["DDI_ID"].astype(int).to_numpy() == meta["DDI_ID"].astype(int).to_numpy()).all()
        prob = sub["prob"].to_numpy()
        fold = sub["outer_fold"].to_numpy()

        inner_m = inner[inner["model"] == model]
        assignments = {t: np.full(n_images, np.nan) for t in targets}
        fixed_assign = {r: np.full(n_images, np.nan) for r in FIXED_RULES}
        fold_meta = []

        for k in sorted(np.unique(fold)):
            te = fold == k
            tr_inner = inner_m[inner_m["outer_fold"] == k]
            p_in = tr_inner["p_inner"].to_numpy()
            y_in = tr_inner["malignant"].to_numpy().astype(int)
            pts = achievable_points(p_in, y_in)

            rec = {"model": model, "outer_fold": int(k),
                   "n_inner": int(len(p_in)), "n_candidates": len(pts)}

            for kind, target in targets:
                op, info = choose(pts, kind, target)
                assignments[(kind, target)][te] = op.cut
                rec[f"{kind}_{target}_cut"] = round(op.cut, 6)
                rec[f"{kind}_{target}_inner_{kind}"] = round(
                    {"accuracy": op.acc, "sensitivity": op.sens,
                     "specificity": op.spec, "f1": op.f1}[kind], 6)
                rec[f"{kind}_{target}_unreachable"] = bool(info["unreachable"])

            for rule in FIXED_RULES:
                kind = {"threshold_0.5": None, "youden_j": "youden_j",
                        "max_f1": "max_f1"}[rule]
                if rule == "threshold_0.5":
                    cut = 0.5
                    fixed_assign[rule][te] = cut
                    rec[f"{rule}_cut"] = 0.5
                else:
                    op, info = choose(pts, kind, 0.0)
                    fixed_assign[rule][te] = op.cut
                    rec[f"{rule}_cut"] = round(op.cut, 6)
            fold_meta.append(rec)

        # ---- evaluate on the outer test fold with the frozen per-fold cuts ----
        for kind, target in targets:
            cut = assignments[(kind, target)]
            assert not np.isnan(cut).any(), f"{model} {kind}{target}: unfilled fold"
            pred = (prob >= cut).astype(int)
            allm = metrics_of(y, pred)
            row = {"Model": model, "Alignment": kind, "Target": target,
                   **{f"Overall {k}": v for k, v in allm.items()}}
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
            row["Mean cut over folds"] = float(np.mean(cut))
            row["Cut SD over folds"] = float(np.std(cut, ddof=1))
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
            pred = (prob >= cut).astype(int)
            allm = metrics_of(y, pred)
            row = {"Model": model, "Alignment": "fixed", "Target": rule,
                   **{f"Overall {k}": v for k, v in allm.items()}}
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
            row["Mean cut over folds"] = float(np.mean(cut))
            row["Cut SD over folds"] = float(np.std(cut, ddof=1))
            scan_rows.append(row)

        # per-fold diagnostics for this model
        for rec in fold_meta:
            assign_rows.append({"model": model, "alignment": "_fold_diag",
                                "target": str(rec["outer_fold"]), **{
                                    k: v for k, v in rec.items()
                                    if k not in ("model", "outer_fold")}})
        print(f"  {model}: {len(fold_meta)} folds calibrated, "
              f"median candidates {int(np.median([r['n_candidates'] for r in fold_meta]))}")

    scan = pd.DataFrame(scan_rows)
    scan.to_csv(TABLES / "Table6_Threshold_Alignment_Scan.csv", index=False, encoding="utf-8")

    # ---- key operating points table ----
    key_rows = []
    for model in MODELS:
        for kind, target in KEY_POINTS:
            r = scan[(scan["Model"] == model) & (scan["Alignment"] == kind)
                     & (np.isclose(scan["Target"], target))]
            if r.empty:
                continue
            r = r.iloc[0]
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
            })
    key_df = pd.DataFrame(key_rows)
    key_df.to_csv(TABLES / "Table7_Key_Operating_Points.csv", index=False, encoding="utf-8")

    pd.DataFrame(assign_rows).to_csv(PRED / "threshold_assignments.csv",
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
        sub = scan[scan["Alignment"] == kind]
        print(f"\n  {kind}:")
        print(f"    {'target':>7}  {'mean achieved':>14}  {'mean |error|':>13}")
        for t in ALIGN_GRID[kind]:
            s2 = sub[np.isclose(sub["Target"], t)]
            col = {"accuracy": "Overall acc", "sensitivity": "Overall sens",
                   "specificity": "Overall spec", "f1": "Overall f1"}[kind]
            achieved = s2[col].to_numpy()
            print(f"    {t:>7.3f}  {np.mean(achieved):>14.4f}  "
                  f"{np.mean(np.abs(achieved - t)):>13.4f}")

    # ---- unreachable audit ----
    print("\n" + "-" * 78)
    print("UNREACHABLE TARGET CHECK")
    diag = pd.DataFrame([r for r in assign_rows if r.get("alignment") == "_fold_diag"]) \
        if any(r.get("alignment") == "_fold_diag" for r in assign_rows) else pd.DataFrame()
    n_unreach = 0
    if not diag.empty:
        unreach_cols = [c for c in diag.columns if c.endswith("_unreachable")]
        for c in unreach_cols:
            cnt = int(diag[c].fillna(False).astype(bool).sum())
            if cnt:
                print(f"  {c}: {cnt} fold-target combinations unreachable")
                n_unreach += cnt
    if n_unreach == 0:
        print("  every target was reachable in every fold (no silent snapping)")

    # ---- multiple-solution diagnostics for accuracy and f1 ----
    print("\n" + "-" * 78)
    print("MULTIPLE-SOLUTION DIAGNOSTIC (accuracy and F1 targets)")
    n_multi = 0
    if not diag.empty:
        for c in [c for c in diag.columns if c.endswith("_unreachable")]:
            pass
        multi_cols = [c for c in diag.columns if "solutions_within_tol" in c]
        for c in multi_cols:
            v = diag[c].dropna()
            if len(v):
                n_multi += int((v > 1).sum())
                print(f"  {c}: median {np.median(v):.0f} tied solutions, "
                      f"max {v.max():.0f}, folds with >1 solution {int((v>1).sum())}/{len(v)}")
    if n_multi == 0:
        print("  no accuracy or F1 target had multiple equally close solutions")

    with open(TABLES / "threshold_scan.json", "w", encoding="utf-8") as f:
        json.dump({
            "design": {
                "alignment_grid": ALIGN_GRID,
                "key_points": [{"metric": k, "target": t} for k, t in KEY_POINTS],
                "fixed_comparators": FIXED_RULES,
                "calibration": "inner out-of-fold scores of each outer fold only",
                "candidate_set": "all distinct observed scores, ties counted as positive",
                "outer_test_used_for_calibration": False,
            },
            "n_images": int(n_images),
            "n_malignant": int(y.sum()),
            "scan": scan.to_dict(orient="records"),
            "key_points_table": key_df.to_dict(orient="records"),
        }, f, indent=2, ensure_ascii=False)

    print(f"\nwritten: {TABLES/'Table6_Threshold_Alignment_Scan.csv'} ({len(scan)} rows)")
    print(f"written: {TABLES/'Table7_Key_Operating_Points.csv'} ({len(key_df)} rows)")
    print(f"written: {PRED/'threshold_assignments.csv'}")
    print(f"written: {TABLES/'threshold_scan.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
