"""thresholds.py

Single source of truth for threshold calibration.

Calibration discipline (shared by every caller)
-----------------------------------------------
* The primary specificity floor uses observed benign scores only. General
  scans also allow the all-negative endpoint, one float above the maximum.
* Predicting positive when p >= cut means every case tied at the cut is positive,
  so ties are accounted for explicitly rather than assumed away.
* Nothing here looks at any label outside the scores it is given. Callers pass
  the inner out-of-fold scores of one outer training fold; the outer test fold is
  never visible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NUM_TOL = 1e-12


@dataclass(frozen=True)
class OperatingPoint:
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


def achievable_points(scores: np.ndarray, y: np.ndarray) -> list[OperatingPoint]:
    """Enumerate p >= cut in descending order, including both endpoints.

    After consuming a tie block ending at offset i, s[i-1] is the smallest
    positive score. Using s[i] would silently include the *next* block.
    """
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y)
    if scores.ndim != 1 or not scores.size or scores.shape != y.shape:
        raise ValueError("expected two nonempty, aligned score/label vectors")
    if not np.isfinite(scores).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("expected finite scores and binary labels")
    order = np.argsort(-scores, kind="mergesort")
    s = scores[order]
    tp = np.cumsum(y[order], dtype=np.int64)
    pos = int(tp[-1])
    neg = len(y) - pos
    points = [OperatingPoint(float(np.nextafter(s[0], np.inf)), 0, pos, 0, neg)]
    for last in np.flatnonzero(np.r_[s[1:] != s[:-1], True]):
        t = int(tp[last])
        f = int(last) + 1 - t
        points.append(OperatingPoint(float(s[last]), t, pos - t, f, neg - f))
    return points


def specificity_floor_cut(p_benign: np.ndarray, target: float) -> dict:
    """Select the lowest observed benign cutoff with specificity at least target.

    Scores at the cutoff are positive. Each distinct score therefore has a
    distinct attainable specificity. A target between steps is valid, but
    a floor above the highest attainable step has no admissible cutoff.
    """
    p_benign = np.asarray(p_benign, dtype=float)
    if p_benign.ndim != 1 or not p_benign.size or not np.isfinite(p_benign).all():
        raise ValueError("expected a nonempty vector of finite benign scores")
    if not 0 <= target <= 1:
        raise ValueError("specificity target must lie in [0, 1]")
    n_ben = p_benign.size
    candidates, ties = np.unique(p_benign, return_counts=True)
    specs = (ties.cumsum() - ties) / n_ben
    idx = int(np.searchsorted(specs, target - NUM_TOL))
    if idx == len(specs):
        raise ValueError(f"No observed benign cutoff reaches specificity {target:g}. "
                         f"Maximum {specs[-1]:.9g} with {n_ben} benign scores.")
    below = int(np.searchsorted(specs, target + NUM_TOL, side="right")) - 1
    return {
        "tau": float(candidates[idx]),
        "realised_specificity": float(specs[idx]),
        "tied_benign_at_cut": int(ties[idx]),
        "target": float(target),
        "target_attainable": bool(abs(specs[idx] - target) <= NUM_TOL),
        "specificity_floor_met": bool(specs[idx] >= target - NUM_TOL),
        "nearest_attainable_above": float(specs[idx]),
        "nearest_attainable_below": float(specs[below]),
        "n_benign": int(n_ben),
        "n_candidates": int(candidates.size),
        "rule": "lowest observed benign cutoff at or above the specificity target",
    }


def youden_point(points: list[OperatingPoint]) -> OperatingPoint:
    return max(points, key=lambda p: (p.youden, p.sens))


def sensitivity_point(points, target):
    """Maximize specificity subject to sensitivity >= target, then prefer higher sensitivity."""
    feasible = [p for p in points if p.sens >= target - NUM_TOL]
    if not feasible:
        raise ValueError("No feasible sensitivity threshold. Check the positive class.")
    return max(feasible, key=lambda p: (p.spec, p.sens))


def nearest_point(points, metric, target):
    """Return the best point and all ties for the nearest accuracy or F1 target."""
    if metric not in ("accuracy", "f1"):
        raise ValueError(metric)
    errors = [abs((p.acc if metric == "accuracy" else p.f1) - target) for p in points]
    cutoff = min(errors) + NUM_TOL
    tied = [(p, err) for p, err in zip(points, errors) if err <= cutoff]
    return max(tied, key=lambda item: (item[0].sens, -item[1]))[0], [p for p, _ in tied]


# Baseline decisions and the preprocessing sensitivity study share these rules.
ACCURACY = {"ddi": .70, "pad": .75}
INDEX = {"ddi": .12, "pad": .50}


def policy_names(dataset):
    return ("spec=0.80", "sens=0.80", f"acc={ACCURACY[dataset]:.2f}", "tau=0.50",
            "youden_max", f"youden_aligned_J{INDEX[dataset]:.2f}")


def policy_cuts(p, y, dataset, *, scan=False):
    """Learn all cutoffs on one outer training set's inner out-of-fold scores."""
    p, y = np.asarray(p, dtype=float), np.asarray(y)
    points = achievable_points(p, y)
    if not 0 < y.sum() < y.size:
        raise ValueError("Each inner score vector must contain both outcomes")

    def floor(t):
        return specificity_floor_cut(p[y == 0], t)["tau"]

    j = INDEX[dataset]
    aligned = min((q for q in points if q.spec >= .50 - NUM_TOL),
                  key=lambda q: (abs(q.youden - j), -q.spec, -q.sens))
    cuts = dict(zip(policy_names(dataset), (
        floor(.8), sensitivity_point(points, .8).cut, nearest_point(points, "accuracy", ACCURACY[dataset])[0].cut,
        .50, youden_point(points).cut, aligned.cut)))
    if scan:
        for value in (.60, .70, .90):
            cuts[f"sens={value:.2f}"] = sensitivity_point(points, value).cut
            cuts[f"spec={value:.2f}"] = floor(value)
        for value in (.65, .675, .725):
            cuts[f"acc={value}"] = nearest_point(points, "accuracy", value)[0].cut
        for value in (.30, .35, .40):
            cuts[f"f1={value:.2f}"] = nearest_point(points, "f1", value)[0].cut
        cuts["f1_max"] = max(points, key=lambda q: (q.f1, q.sens)).cut
    return cuts


def dual_metrics(y, pred):
    """Point estimates over one nonempty set of positive and negative cases."""
    y, pred = np.asarray(y), np.asarray(pred, dtype=int)
    if not 0 < y.sum() < y.size:
        raise ValueError("Sensitivity and specificity require both labels")
    sen, sp = float(pred[y == 1].mean()), float((1 - pred[y == 0]).mean())
    return {"sens": sen, "spec": sp, "acc": float(np.mean(pred == y)),
            "bacc": (sen + sp) / 2, "youden": sen + sp - 1}
