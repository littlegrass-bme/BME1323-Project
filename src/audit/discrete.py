"""Finite, stratified empirical bootstrap check of the primary contrasts.

This evaluates the resampling distribution conditional on the predictions.
It is not an exact test of the population null. No fitted models are changed.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction

import numpy as np

from check_core import MODELS
from inference import holm


def distribution(strata):
    """Convolve (eligible count, numerator) jointly. Numerators can be negative.

    The 2-D mass uses only sums of nonnegative terms. Integer counts and first
    moments indexed by denominator give E[numerator / denominator] as a rational.
    """
    mass = np.ones((1, 1))
    moments = {0: (1, 0)}
    offset_d = offset_z = 0
    n_cases = n_correct = 0
    for units in strata:
        n = len(units)
        freq = Counter(units)
        dd, zz = zip(*freq)
        d0, z0 = min(dd), min(zz)
        n_cases += sum(d for d, _ in units)
        n_correct += sum(z for _, z in units)
        for _ in range(n):
            rows, cols = mass.shape
            new = np.zeros((rows + max(dd) - d0, cols + max(zz) - z0))
            following = {}
            for (d, z), count in freq.items():
                i, j = d - d0, z - z0
                new[i:i + rows, j:j + cols] += mass * (count / n)
                for k, (ways, total) in moments.items():
                    a, b = following.get(k + d, (0, 0))
                    following[k + d] = a + count * ways, b + count * (total + z * ways)
            mass, moments = new, following
            offset_d += d0
            offset_z += z0
    assert min(moments) > 0 and abs(mass.sum() - 1) < 1e-12
    center = sum(Fraction(s, d) for d, (_, s) in moments.items()) / sum(n for n, _ in moments.values())
    i, j = np.nonzero(mass)
    values, index = np.unique((j + offset_z) / (i + offset_d), return_inverse=True)
    probability = np.bincount(index, weights=mass[i, j])
    probability /= probability.sum()
    assert abs(values @ probability - float(center)) < 1e-12
    return values, probability, center, Fraction(n_correct, n_cases), max(moments)


def tails(low, high, sample):
    """Use the nearest possible rational to distinguish ties from strict tails."""
    x, px, cx, ox, dx = low
    y, py, cy, oy, dy = high
    center, obs = cy - cx, oy - ox
    assert abs(sample[0] - float(obs)) < 1e-12
    cdf_y = np.r_[0., np.cumsum(py)]
    cdf_y[-1] = 1.
    D = dx * dy
    # Any distinct reduced fractions with denominator <= D are >= 1/D^2 apart.
    # Shift a comparison just inside that gap to include or exclude a tie.
    step = .25 / D**2
    if step <= 32 * np.finfo(float).eps:
        raise ValueError("Support too fine for double-precision comparisons")

    def boundary(t, include):
        q = t.limit_denominator(D)
        return float(q) + (step if q < t or (q == t and include) else -step)

    def below(t):
        return float(px @ cdf_y[np.searchsorted(y, x + t)])

    def tail(include):
        if include and not obs:
            return 1., len(sample) - 1
        left = boundary(center - abs(obs), include)
        right = boundary(center + abs(obs), not include)
        # Use the survival series for the upper tail to avoid cancellation.
        sf_y = np.r_[np.cumsum(py[::-1])[::-1], 0.]
        p = below(left) + float(px @ sf_y[np.searchsorted(y, x + right)])
        n = np.count_nonzero((sample[1:] < left) | (sample[1:] > right))
        return min(1., p), int(n)

    def quantile(target):
        a, b = -2., 2.
        while b - a > step / 2:
            mid = (a + b) / 2
            if below(mid) < target:
                a = mid
            else:
                b = mid
        return float(Fraction((a + b) / 2).limit_denominator(D))

    p, count = tail(True)
    strict, _ = tail(False)
    assert 0 <= strict <= p + 1.e-13
    return dict(point=float(obs), center=float(center), ci95=[quantile(.025), quantile(.975)],
                p_raw=p, strict_raw=strict, boundary_mass=max(0., p - strict),
                sample_center=float(np.mean(sample[1:])), tail_at_distribution_center=count)


def primary_check(ds, ref, correct, rates, names):
    """Separate six within-model group contrasts and five changes relative to M1."""
    values = {}
    for j in (0, 2):
        if ds == "ddi":
            keep = ref.skin_tone.eq(names[j]) & ref.malignant.eq(1)
            clusters = [[np.array([i]) for i in np.flatnonzero(keep)]]
        else:
            bins = {0: [], 1: []}
            for _, group in ref[ref.age_group == names[j]].groupby("patient_id"):
                neg = group.index[group.label == 0].to_numpy()
                if len(neg):
                    bins[int(group.label.max())].append(neg)
            clusters = [b for b in bins.values() if b]
        values[j] = [[(len(idx), correct[idx, :len(MODELS)].sum(0)) for idx in units] for units in clusters]
    result = {}
    for kind, models in (("gap", MODELS), ("signed_change", MODELS[1:])):
        rows = {}
        for name in models:
            i = MODELS.index(name)
            def effect(v):
                return v[i] if kind == "gap" else v[i] - v[0]
            dist = [distribution([[(d, int(effect(s))) for d, s in units] for units in values[j]])
                    for j in (0, 2)]
            observed_draws = effect((rates[:, :len(MODELS), 2] - rates[:, :len(MODELS), 0]).T)
            rows[name] = tails(*dist, observed_draws)
        for field, adj in (("p_raw", "p_holm"), ("strict_raw", "strict_holm")):
            for row, value in zip(rows.values(), holm([r[field] for r in rows.values()])):
                row[adj] = float(value)
        result[kind] = rows
    return result
