"""Descriptive errors and planning calculations from the aligned validation rows."""

import numpy as np
from scipy.stats import norm


def _two_prop_power(p0, delta, n0, n1, alpha):
    """Normal approximation for a downward change in the second group."""
    if not 0 < p0 < 1 or not 0 <= delta <= p0:
        raise ValueError("Invalid reference probability or downward change")
    p1 = p0 - delta
    pooled = (n0 * p0 + n1 * p1) / (n0 + n1)
    critical = norm.isf(alpha / 2) * np.sqrt(pooled * (1 - pooled) * (1/n0 + 1/n1))
    se = np.sqrt(p0 * (1 - p0) / n0 + p1 * (1 - p1) / n1)
    return float(norm.sf((critical + delta) / se) + norm.cdf((delta - critical) / se))


def _find_mde(p0, n0, n1, alpha):
    from scipy.optimize import brentq
    return brentq(lambda d: _two_prop_power(p0, d, n0, n1, alpha) - .80, 0, p0)


def planning(ds, ref, y, group, names, models):
    """Approximate detectable declines for a future two-sided comparison.

    Preserve the observed size of each patient's cluster. For a hypothetical
    exchangeable correlation rho, the design variance uses sum[m + rho*m*(m-1)].
    """
    ddi = ds == "ddi"
    masks = [(y == int(ddi)) & (group == g) for g in (names[0], names[-1])]
    sizes = [np.ones(mask.sum()) if ddi else ref.loc[mask].groupby("patient_id").size().to_numpy()
             for mask in masks]
    records = {}
    for model in ("M4a", "M4b"):
        p0 = float((models[model][1][masks[0]] == int(ddi)).mean())
        for rho in ((0.,) if ddi else (0., .5, 1.)):
            n0, n1 = (float(s.sum()**2 / (s.sum() + rho * (s @ s - s.sum()))) for s in sizes)
            key = f"{ds}_{model}_rho{rho:.1f}"
            records[key] = dict(dataset=ds, model=model, assumed_icc=rho, reference_rate=p0,
                                n_reference=int(masks[0].sum()), n_comparison=int(masks[1].sum()),
                                effective_reference=n0, effective_comparison=n1,
                                mde_alpha05=_find_mde(p0, n0, n1, .05),
                                mde_alpha05_over6=_find_mde(p0, n0, n1, .05/6),
                                power_15pp_alpha05=_two_prop_power(p0, .15, n0, n1, .05),
                                power_15pp_alpha05_over6=_two_prop_power(p0, .15, n0, n1, .05/6))
    return records


def error_counts(ds, ref, y, group, names, models):
    """Describe paired errors within two selected subsets without sharing case identifiers."""
    basic = ("M1", "M2", "M4a", "M4b")
    diagnosis = ref.diagnosis.to_numpy()
    if ds == "ddi":
        mask = (y == 1) & (group == names[-1])
        n = int(mask.sum())
        mf = int((diagnosis[mask] == "mycosis-fungoides").sum())
        fn = {m: models[m][1][mask] == 0 for m in basic}
        both = fn["M4a"] & fn["M4b"]
        simple = fn["M1"] & fn["M2"]
        return {"errors": {
            "n_dark_mal": n, "n_mf": mf, "n_non_mf": n - mf,
            "overlap": {
                "fn_all4": int((both & simple).sum()),
                "fn_deep_both_M4a_M4b": int(both.sum()),
                "caught_by_deep_missed_by_M1_M2": int((simple & ~both).sum()),
                "missed_by_deep_caught_by_M1_or_M2": int((both & ~simple).sum()),
            },
            "fn_counts": {m: int(a.sum()) for m, a in fn.items()},
        }}

    mask = (y == 0) & (group == names[-1]) & (diagnosis == "SEK")
    n = int(mask.sum())
    dro = "M4b_A2_GroupDRO"
    fp = {m: pred[mask] == 1 for m, (_, pred) in models.items()}

    def corrected(old, new):
        return int((fp[old] & ~fp[new]).sum())

    def shift(old, new):
        return float(np.median(models[new][0][mask] - models[old][0][mask]))

    errors = {
        "n_older_sek": n, "n_patients": int(ref.loc[mask, "patient_id"].nunique()),
        "fp_counts": {m: int(fp[m].sum()) for m in (*basic, dro)},
        "rescues": {
            "M4a_FP_caught_by_M2": corrected("M4a", "M2"),
            "M4b_FP_caught_by_M2": corrected("M4b", "M2"),
            "M4b_FP_rescued_by_GroupDRO": corrected("M4b", dro),
            "M4b_TN_flipped_FP_by_GroupDRO": corrected(dro, "M4b"),
            "median_prob_shift_GroupDRO_minus_ERM": shift("M4b", dro),
        },
    }
    fusion = {}
    for old in ("M4a", "M4b"):
        new = "M2+" + old
        before, after = int(fp[old].sum()), int(fp[new].sum())
        fusion[new] = dict(
            baseline=old, fp_base=before, fp_cand=after, fp_rate_base=before/n, fp_rate_cand=after/n,
            rescued_from_base_fp=corrected(old, new), tn_flipped_to_fp=corrected(new, old),
            net_fp_change=after - before, median_prob_shift=shift(old, new))
    return {"errors": errors, "fusion_sek": fusion}
