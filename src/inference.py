"""Unit-level metrics and paired resampling summaries shared across experiments."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Rank-based AUC with tie handling (Mann-Whitney U / (n1*n0))."""
    pos = y == 1
    n1 = int(pos.sum())
    n0 = int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(p)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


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
        "n": int(n),
        "n_mal": int(pos.sum()),
        "n_ben": int(neg.sum()),
        "sens": float(sens),
        "spec": float(spec),
        "acc": float(acc),
        "f1": float(f1),
        "auc": float(fast_auc(y, p)),
        "brier": float(np.mean((p - y) ** 2)),
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
    }


def holm(p):
    """Adjust one family in input order using step-down Holm correction."""
    values = np.asarray(p, float)
    if values.ndim != 1 or not np.all((values >= 0) & (values <= 1)):
        raise ValueError("Invalid p-values in Holm family")
    order = np.argsort(values, kind="stable")
    result = np.empty_like(values)
    scaled = values[order] * np.arange(len(order), 0, -1)
    result[order] = np.minimum(1., np.maximum.accumulate(scaled))
    return result


def interval(x):
    x = np.asarray(x, float)
    data = x[1:][np.isfinite(x[1:])]
    if not np.isfinite(x[0]) or not len(data):
        raise ValueError("Undefined point or no valid resamples")
    return {"point": float(x[0]), "ci95": np.percentile(data, [2.5, 97.5]).tolist(), "valid": len(data)}


def family(series, label):
    """Apply Holm within exactly one named set, never across unrelated endpoints."""
    rows = {}
    for key, values in series.items():
        record = interval(values)
        samples = values[1:][np.isfinite(values[1:])]
        tail = int(np.count_nonzero(np.abs(samples - samples.mean()) >= abs(values[0])))
        p = tail / len(samples)
        record.update(family=label, m=len(series), tail=tail,
                      p_raw=max(p, 1 / (len(samples) + 1)),
                      mcse_raw=float(np.sqrt(p * (1 - p) / len(samples))) if tail else None)
        rows[key] = record
    adjusted = holm([r["p_raw"] for r in rows.values()])
    for record, q in zip(rows.values(), adjusted):
        record["p_holm"] = float(q)
    return rows


def make_ddi_boot_indices(strat: np.ndarray, n_boot: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    levels = np.unique(strat)
    members = [np.flatnonzero(strat == lv) for lv in levels]
    out = []
    for _ in range(n_boot):
        out.append(np.concatenate([rng.choice(m, size=len(m), replace=True) for m in members]))
    return out
