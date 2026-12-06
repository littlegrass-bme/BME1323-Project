"""thresholds.py

Single source of truth for threshold calibration.

Both the primary nested cross-validation (03) and the multi-metric alignment
scan (14) import from this module, so the 80% specificity operating point is
computed by exactly one piece of code. Before this module existed the two paths
used subtly different tie and floor rules, which shifted a handful of frozen
cuts in the third or fourth decimal and flipped one to three predictions per
model. That is small but it is exactly the kind of drift that makes a figure and
a table disagree, so it is removed at the source rather than patched downstream.

Calibration discipline (shared by every caller)
-----------------------------------------------
* Only *observed* scores are eligible cuts. A threshold that no classifier output
  ever produces is not realisable and is never returned by linear interpolation.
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
    """Every distinct achievable operating point, ties handled by construction.

    Sorting once yields all operating points in O(n log n). A cut is placed only
    between distinct score values, so no two returned points share the same
    (tp, fp) pair.
    """
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y, dtype=int)
    order = np.argsort(-scores, kind="mergesort")
    s, yy = scores[order], y[order]
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)

    tp = np.concatenate([[0], np.cumsum(yy)])
    fp = np.concatenate([[0], np.cumsum(1 - yy)])

    bounds = [0]
    for i in range(1, len(s)):
        if s[i] != s[i - 1]:
            bounds.append(i)
    bounds.append(len(s))

    points: list[OperatingPoint] = []
    seen: set[tuple[int, int]] = set()
    for i in bounds:
        t, f = int(tp[i]), int(fp[i])
        if (t, f) in seen:
            continue
        seen.add((t, f))
        cut = float(s[i]) if i < len(s) else float(s[-1]) + 1e-12
        points.append(OperatingPoint(cut=cut, tp=t, fn=n_pos - t, fp=f, tn=n_neg - f))
    return points


def specificity_floor_point(points: list[OperatingPoint], target: float) -> dict:
    """The operating point for a specificity FLOOR.

    This is the primary analysis rule. Specificity is treated as a constraint
    ("do not fall below the target"), not as a value to hit exactly, because a
    classifier cannot be tuned to an arbitrary specificity to the third decimal.

    Among the points whose realised specificity is at or above the target, the
    one CLOSEST TO THE TARGET is taken. Closeness to the target is the primary
    criterion; sensitivity is only a tie-break when two points share the same
    specificity, in which case the higher sensitivity wins, since with
    specificity held equal a higher sensitivity is unambiguously better.

    Returning to the target from above rather than maximising sensitivity is what
    keeps the primary operating point comparable across models: every model is
    pinned near 80% specificity, so their sensitivities are then read off at
    like-for-like error rates.

    If no point reaches the floor (heavy ties can jump over it), the closest
    attainable value from below is returned and the result is flagged.
    """
    if not points:
        raise ValueError("no candidate operating points")
    tol = NUM_TOL
    floor = target - tol

    ok = [p for p in points if p.spec >= floor]
    if ok:
        # closest to the target from above; tie -> higher sensitivity
        best = min(ok, key=lambda p: (abs(p.spec - target), -p.sens))
        return {"point": best, "floor_met": True,
                "target_attainable": bool(abs(best.spec - target) <= tol),
                "max_sens_at_floor": max(p.sens for p in ok)}
    # nothing reaches the floor: closest attainable from below
    best = max(points, key=lambda p: p.spec)
    return {"point": best, "floor_met": False,
            "target_attainable": False, "max_sens_at_floor": float("nan")}


def specificity_floor_cut(p_benign: np.ndarray, target: float) -> dict:
    """Convenience wrapper used by the primary CV: benign scores in, cut out.

    Benign scores alone determine specificity, so candidates are enumerated over
    the benign score distribution. Each candidate is scored by its realised
    specificity, that is the fraction of benign cases strictly BELOW the cut
    (cases tied at the cut are predicted positive, so they count against
    specificity). Sensitivity is unknown here because malignant scores are not
    part of this call; it therefore cannot be used as a tie-break, and among
    candidates with identical realised specificity the higher cut is taken,
    which is the more conservative choice and never lowers specificity.
    """
    p_benign = np.asarray(p_benign, dtype=float)
    if p_benign.size == 0:
        raise ValueError("no benign scores to calibrate the threshold on")
    n_ben = p_benign.size

    candidates = np.unique(p_benign)[::-1]  # descending
    specs = np.array([np.mean(p_benign < t) for t in candidates])
    ties = np.array([np.count_nonzero(p_benign == t) for t in candidates])

    floor = target - NUM_TOL
    ok = np.flatnonzero(specs >= floor)
    if ok.size:
        # closest to the target from above; the score array is descending so
        # idx increases as specificity rises. Ties on |spec - target| resolve to
        # the SMALLER index (higher cut / higher specificity).
        dist = np.abs(specs[ok] - target)
        idx = int(ok[int(np.argmin(dist))])
        floor_met = True
    else:
        idx = int(np.argmax(specs))
        floor_met = False

    above = specs[specs >= target - NUM_TOL]
    below = specs[specs <= target + NUM_TOL]
    return {
        "tau": float(candidates[idx]),
        "realised_specificity": float(specs[idx]),
        "tied_benign_at_cut": int(ties[idx]),
        "target": float(target),
        "target_attainable": bool(abs(specs[idx] - target) <= NUM_TOL),
        "specificity_floor_met": bool(floor_met),
        "nearest_attainable_above": float(above.min()) if above.size else float("nan"),
        "nearest_attainable_below": float(below.max()) if below.size else float("nan"),
        "n_benign": int(n_ben),
        "n_candidates": int(candidates.size),
        "rule": "floor: closest realised specificity at or above target; "
                "tie -> higher cut",
    }


def youden_point(points: list[OperatingPoint]) -> OperatingPoint:
    return max(points, key=lambda p: (p.youden, p.sens))


def max_f1_point(points: list[OperatingPoint]) -> OperatingPoint:
    return max(points, key=lambda p: (p.f1, p.sens))
