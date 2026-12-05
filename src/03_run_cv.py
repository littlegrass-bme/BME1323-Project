"""03_run_cv.py

Nested cross-validation with leak-free threshold calibration.

Design (fixed by AI_EXECUTION_PLAN.md sections 4.1-4.2)
-------------------------------------------------------
Outer : StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        stratification key = skin_tone + "_" + malignant  (6 joint strata)
Inner : StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
        run only on the 4/5 outer-training data, and *explicitly* stratified on
        the same 6-level joint key. The resulting split list is built once per
        outer fold and handed as `cv=` to both cross_val_score and
        cross_val_predict, so the hyper-parameter search and the threshold
        calibration see exactly the same inner folds. Passing the splitter
        object instead would silently re-derive the splits from y alone
        (malignancy only) and leak the skin-tone balance across inner folds.

Per outer fold k:
  1. inner CV picks the hyper-parameter minimising neg_log_loss
  2. inner OOF probabilities p_inner are produced with that hyper-parameter
  3. tau_k = empirical ROC operating point on p_inner over inner BENIGN cases:
     the smallest observed benign score whose realised specificity
     mean(p_benign < tau) is still at or above the 80% target, i.e. the tightest
     attainable cut point. Ties at the cut count as positive, so the realised
     specificity is an exact value the score distribution can produce, not an
     interpolated quantile.
  4. the model is refitted on the whole 4/5 training fold
  5. p_test is predicted for the held-out 1/5 fold and thresholded with the
     frozen tau_k, never touching test labels

No class_weight='balanced', no oversampling: probabilities stay on the
natural prevalence scale so that Brier score and calibration are honest.

Analysis sample (round 3)
-------------------------
The raw metadata still holds 656 images, but 5 of them are excluded by the
derived inclusion manifest (`outputs/predictions/inclusion_manifest.csv`):
291/405, 292/406, 293/407 are one photograph at two encodings and the
lower-resolution member is dropped (291, 292, 293); 297 and 546 are the same
photograph but carry CONFLICTING skin-tone labels, so the whole group is
excluded rather than inheriting one of two contradictory fairness-axis labels.
That leaves 651 images / 166 malignant.

The feature caches are keyed by the row order of ALL 656 images
(`cache/feature_ids.csv`). The 651-row sample is therefore built by looking up
each included DDI_ID in that key and taking the matching cache row. Row
position is never used for alignment; `assert_sample_alignment()` proves this by
recomputing the 24-d M1 vector from the raw image for sampled DDI_IDs and
requiring an exact match (< 1e-6) against the row reached through the ID lookup,
while reporting how far the naive "first 651 rows" slice would be off.

Outputs
-------
outputs/predictions/oof_probabilities.csv   long format, 651 x 6 models
outputs/predictions/inner_oof_probs.csv     inner OOF probs per outer fold
outputs/predictions/fold_params.json        per-fold hyper-params, tau_k, timings,
                                            plus a _provenance block (sample size,
                                            excluded DDI_IDs, alignment evidence)
outputs/tables/TableS2_Fold_Thresholds.csv  tau_k stability across folds
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
DATA = ROOT / "ddi_data"
IMG_DIR = DATA / "Files_files"
PRED = ROOT / "outputs" / "predictions"
TABLES = ROOT / "outputs" / "tables"
for d in (PRED, TABLES):
    d.mkdir(parents=True, exist_ok=True)

MANIFEST = PRED / "inclusion_manifest.csv"
FEATURE_KEY = CACHE / "feature_ids.csv"

# Round-3 analysis sample, fixed by the derived inclusion manifest
N_EXPECTED = 651
N_MAL_EXPECTED = 166
EXPECTED_STRATA = {
    "12_False": 159, "12_True": 45,
    "34_False": 167, "34_True": 73,
    "56_False": 159, "56_True": 48,
}
EXCLUDED_EXPECTED = [291, 292, 293, 297, 546]

SEED = 42
# Serial execution on purpose: the workspace path contains non-ASCII characters
# and joblib's memmapping resource tracker crashes on such TEMP paths
# (UnicodeEncodeError in multiprocessing.resource_tracker). With n=651 the
# multiprocessing overhead is larger than the gain, so n_jobs=1 everywhere.
N_JOBS = 1
N_OUTER = 5
N_INNER = 4
SPEC_TARGET = 0.80
C_GRID = [1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0]
SVM_C_GRID = [0.1, 1.0, 10.0, 50.0]

MODELS = ["M1", "M2", "M3a", "M3b", "M4a", "M4b"]

FEATURE_FILES = {
    "M1": "m1_features.npy",
    "M2": "m2_features.npy",
    "M3a": "m2_features.npy",
    "M3b": "m2_features.npy",
    "M4a": "resnet50_features.npy",
    "M4b": "vit_b16_features.npy",
}

DESCRIPTIONS = {
    "M1": "RGB+HSV statistics (24-d) + L2 logistic regression",
    "M2": "M1 + center-outer contrast (36-d) + L2 logistic regression",
    "M3a": "M2 features + random forest",
    "M3b": "M2 features + RBF-SVM (Platt scaling)",
    "M4a": "frozen ResNet50 features (2048-d) + L2 logistic regression",
    "M4b": "frozen ViT-B/16 features (768-d) + L2 logistic regression",
}


def build_estimator(model: str, params: dict):
    """Pipeline: StandardScaler -> classifier (scaler fitted inside each fold)."""
    if model in ("M1", "M2", "M4a", "M4b"):
        clf = LogisticRegression(
            penalty="l2",
            C=params["C"],
            max_iter=4000,
            solver="lbfgs",
            random_state=SEED,
        )
    elif model == "M3a":
        clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            random_state=SEED,
            n_jobs=1,
        )
    elif model == "M3b":
        clf = SVC(
            kernel="rbf",
            C=params["C"],
            gamma="scale",
            probability=True,
            random_state=SEED,
        )
    else:
        raise ValueError(model)
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def param_grid(model: str) -> list[dict]:
    if model in ("M1", "M2", "M4a", "M4b"):
        return [{"C": c} for c in C_GRID]
    if model == "M3a":
        return [
            {"max_depth": d, "min_samples_leaf": l}
            for d in (3, 5, 8, 12)
            for l in (2, 5)
        ]
    if model == "M3b":
        return [{"C": c} for c in SVM_C_GRID]
    raise ValueError(model)


# =========================================================================== #
# analysis sample: 651 images, aligned to the feature caches by DDI_ID
# =========================================================================== #
def load_analysis_sample(verbose: bool = True):
    """Load the 651-image analysis sample and its cache row indices.

    The manifest is the single source of truth for inclusion. Features are
    keyed by the row order of all 656 images, so the mapping from an included
    image to its cache row goes through `cache/feature_ids.csv` -> DDI_ID. Row
    position is never assumed.

    Returns (meta, provenance) where meta carries one row per included image in
    manifest order with a `cache_row` column pointing into the cache arrays.
    """
    man = pd.read_csv(MANIFEST)
    if list(man.columns[:8]) != ["DDI_ID", "DDI_file", "skin_tone", "malignant",
                                 "disease", "decision", "decision_reason", "included"]:
        raise RuntimeError(f"unexpected manifest columns: {man.columns.tolist()}")
    man["included"] = man["included"].astype(str).str.lower().isin(["true", "1"])
    man["malignant"] = man["malignant"].astype(str).str.lower().isin(["true", "1"])
    man["skin_tone"] = man["skin_tone"].astype(int)
    man["DDI_ID"] = man["DDI_ID"].astype(int)

    key = pd.read_csv(FEATURE_KEY)
    key["DDI_ID"] = key["DDI_ID"].astype(int)
    if not key["DDI_ID"].is_unique:
        dup = key.loc[key["DDI_ID"].duplicated(), "DDI_ID"].tolist()
        raise RuntimeError(f"cache/feature_ids.csv has duplicated DDI_IDs: {dup[:10]}")
    cache_row_of = {int(v): i for i, v in enumerate(key["DDI_ID"])}

    inc = man[man["included"]].reset_index(drop=True)
    exc = man[~man["included"]]

    # ---- sample-size and label-count assertions (the contract of round 3)
    if len(inc) != N_EXPECTED:
        raise RuntimeError(f"included images {len(inc)} != {N_EXPECTED}")
    if int(inc["malignant"].sum()) != N_MAL_EXPECTED:
        raise RuntimeError(
            f"included malignant {int(inc['malignant'].sum())} != {N_MAL_EXPECTED}")
    excluded_ids = sorted(int(v) for v in exc["DDI_ID"])
    if excluded_ids != sorted(EXCLUDED_EXPECTED):
        raise RuntimeError(f"excluded DDI_IDs {excluded_ids} != {EXCLUDED_EXPECTED}")

    # ---- every included DDI_ID exists in the cache exactly once
    missing = [int(v) for v in inc["DDI_ID"] if int(v) not in cache_row_of]
    if missing:
        raise RuntimeError(f"{len(missing)} included DDI_IDs absent from the cache: "
                           f"{missing[:10]}")
    cache_rows = np.array([cache_row_of[int(v)] for v in inc["DDI_ID"]], dtype=int)
    if np.unique(cache_rows).size != len(cache_rows):
        raise RuntimeError("two included images map to the same cache row")
    if len(inc) + len(exc) != len(key):
        raise RuntimeError(
            f"manifest rows {len(man)} do not cover the {len(key)} cached images")

    meta = inc[["DDI_ID", "DDI_file", "skin_tone", "malignant"]].copy()
    meta["malignant"] = meta["malignant"].astype(bool)
    meta["cache_row"] = cache_rows

    # ---- joint-stratum sizes must match the pre-specified design
    strata = (meta["skin_tone"].astype(str) + "_"
              + meta["malignant"].astype(str))
    counts = {str(k): int(v) for k, v in strata.value_counts().items()}
    if counts != EXPECTED_STRATA:
        raise RuntimeError(f"stratum sizes {counts} != {EXPECTED_STRATA}")

    # ---- manifest and cache must agree on the label columns
    key_by_id = key.set_index("DDI_ID")
    for col in ("skin_tone",):
        got = meta[col].to_numpy()
        want = key_by_id.loc[meta["DDI_ID"], col].to_numpy().astype(int)
        if not np.array_equal(got, want):
            raise RuntimeError(f"manifest and cache disagree on {col}")
    cache_mal = (key_by_id.loc[meta["DDI_ID"], "malignant"]
                 .astype(str).str.lower().isin(["true", "1"]).to_numpy())
    if not np.array_equal(meta["malignant"].to_numpy(), cache_mal):
        raise RuntimeError("manifest and cache disagree on malignant")

    provenance = {
        "manifest": str(MANIFEST.relative_to(ROOT)).replace("\\", "/"),
        "feature_key": str(FEATURE_KEY.relative_to(ROOT)).replace("\\", "/"),
        "n_images": int(len(meta)),
        "n_malignant": int(meta["malignant"].sum()),
        "n_benign": int((~meta["malignant"]).sum()),
        "n_excluded": int(len(exc)),
        "excluded_DDI_ID": excluded_ids,
        "excluded_decisions": [
            {"DDI_ID": int(r.DDI_ID), "decision": str(r.decision),
             "reason": str(r.decision_reason), "skin_tone": int(r.skin_tone),
             "malignant": bool(r.malignant)}
            for r in exc.itertuples(index=False)
        ],
        "strata": counts,
        "alignment_method": "DDI_ID lookup into cache/feature_ids.csv (never row position)",
        "sample_order": "manifest row order (included rows only)",
    }

    if verbose:
        print(f"analysis sample  : {len(meta)} images "
              f"({int(meta['malignant'].sum())} malignant, "
              f"{int((~meta['malignant']).sum())} benign)")
        print(f"excluded         : {len(exc)} -> {excluded_ids}")
        print(f"strata           : {counts}")
        print(f"alignment        : DDI_ID -> cache row, "
              f"cache rows {cache_rows.min()}..{cache_rows.max()}")
    return meta, provenance


def assert_feature_alignment(meta: pd.DataFrame, n_spot: int = 6) -> dict:
    """Prove the feature caches are read through the ID lookup, not by position.

    Three independent pieces of evidence:

    1. Recompute the 24-d M1 vector from the raw image for a handful of sampled
       DDI_IDs, using the exact functions of 02_extract_features.py, and require
       it to match the cache row reached via DDI_ID to better than 1e-6.
    2. Report the mismatch of the same recomputation against the cache row at
       the image's POSITION in the 651-row sample, which is what a positional
       (row-order) alignment would have used. This number must be large, i.e.
       positional alignment is demonstrably wrong.
    3. Cross-matrix consistency: M2's first 24 columns equal M1's 24 columns
       row by row, and the four duplicate pairs share near-identical deep
       features when looked up by ID.
    """
    spec = importlib.util.spec_from_file_location(
        "_extract_features_ref", ROOT / "src" / "02_extract_features.py")
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)

    m1 = np.load(CACHE / "m1_features.npy")
    m2 = np.load(CACHE / "m2_features.npy")
    rows = meta["cache_row"].to_numpy()

    # deterministic spread over the sample: ends plus evenly spaced interior
    positions = sorted(set(
        [0, len(meta) - 1]
        + [int(round(x)) for x in np.linspace(0, len(meta) - 1, n_spot + 2)[1:-1]]
    ))

    spot = []
    worst_id = 0.0
    worst_pos = 0.0
    for p in positions:
        row = meta.iloc[p]
        with Image.open(IMG_DIR / row["DDI_file"]) as im:
            rgb_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
        rgb = rgb_u8.astype(np.float32) / 255.0
        stack = np.concatenate([rgb, ref.rgb_to_hsv_float(rgb)], axis=-1)
        recomputed = ref.channel_stats(stack)
        by_id = m1[int(row["cache_row"])]
        by_pos = m1[p]  # what a naive positional slice would have used
        d_id = float(np.abs(recomputed.astype(np.float64)
                            - by_id.astype(np.float64)).max())
        d_pos = float(np.abs(recomputed.astype(np.float64)
                             - by_pos.astype(np.float64)).max())
        if d_id > 1e-6:
            raise RuntimeError(
                f"ID-aligned M1 row for DDI_ID {int(row['DDI_ID'])} differs from the "
                f"recomputed vector by {d_id:.3e} (> 1e-6): the cache is not aligned "
                f"the way this script assumes")
        worst_id = max(worst_id, d_id)
        worst_pos = max(worst_pos, d_pos)
        spot.append({
            "DDI_ID": int(row["DDI_ID"]),
            "sample_position": int(p),
            "cache_row_by_id": int(row["cache_row"]),
            "max_abs_diff_by_id": d_id,
            "max_abs_diff_by_position": d_pos,
        })

    # cross-matrix consistency between the two hand-crafted caches
    m2_head_diff = float(np.abs(m2[rows, :24].astype(np.float64)
                                - m1[rows].astype(np.float64)).max())
    if m2_head_diff != 0.0:
        raise RuntimeError(
            f"M2[:24] and M1 differ by {m2_head_diff:.3e} on the analysis sample; "
            f"the two caches are not row-aligned to each other")

    # deep-feature evidence: duplicate pairs must look almost identical by ID.
    # Both members cannot be in the analysis sample by construction (that is the
    # point of de-duplication), so look both up in the FULL cache key and check
    # the near-identity there. This validates that the cache itself is ID-aligned,
    # which is the property the sample subsetting relies on.
    pos_of_id = {int(v): int(r) for v, r in zip(meta["DDI_ID"], meta["cache_row"])}
    full_ids = pd.read_csv(CACHE / "feature_ids.csv")
    row_of_id_all = {int(v): int(r) for r, v in enumerate(full_ids["DDI_ID"])}
    pairs = [(291, 405), (292, 406), (293, 407), (297, 546)]
    pair_stats = []
    for a, b in pairs:
        if a not in row_of_id_all or b not in row_of_id_all:
            raise RuntimeError(f"duplicate pair {a}/{b} is missing from the feature cache key")
        entry = {"pair": f"{a}-{b}"}
        for name, fn in (("resnet50", "resnet50_features.npy"),
                         ("vit_b16", "vit_b16_features.npy")):
            X = np.load(CACHE / fn)
            va = X[row_of_id_all[a]].astype(np.float64)
            vb = X[row_of_id_all[b]].astype(np.float64)
            cos = float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb)))
            entry[f"{name}_cosine"] = round(cos, 6)
            if cos < 0.90:
                raise RuntimeError(
                    f"duplicate pair {a}/{b} has {name} cosine {cos:.4f} < 0.90; "
                    f"the deep-feature caches are not ID-aligned")
        pair_stats.append(entry)

    # and confirm the de-duplication actually took effect: for each pair exactly
    # one member is in the sample, except the tone-conflict pair where neither is
    dropped_check = []
    for a, b in pairs:
        in_a = a in pos_of_id
        in_b = b in pos_of_id
        dropped_check.append({"pair": f"{a}-{b}", "a_included": in_a, "b_included": in_b})
    n_both = sum(1 for d in dropped_check if d["a_included"] and d["b_included"])
    if n_both:
        raise RuntimeError(f"{n_both} duplicate pair(s) still have both members in the sample")

    return {
        "method": ("recompute 24-d M1 from the raw image with the exact functions of "
                   "02_extract_features.py and compare against the cache row reached "
                   "via DDI_ID (tolerance 1e-6); plus M1/M2 row consistency and "
                   "duplicate-pair deep-feature cosine"),
        "spot_checks": spot,
        "n_spot_checks": len(spot),
        "tolerance": 1e-6,
        "max_abs_diff_by_id": worst_id,
        "max_abs_diff_by_position": worst_pos,
        "by_id_within_tolerance": bool(worst_id <= 1e-6),
        "positional_alignment_would_fail": bool(worst_pos > 1e-6),
        "m2_head_equals_m1_max_abs_diff": m2_head_diff,
        "duplicate_pair_cosine": pair_stats,
    }


def subset_features(model: str, meta: pd.DataFrame) -> np.ndarray:
    """Cache matrix rows for the analysis sample, selected by parsed cache row."""
    feats_all = np.load(CACHE / FEATURE_FILES[model])
    feats = feats_all[meta["cache_row"].to_numpy()]
    if feats.shape[0] != len(meta):
        raise RuntimeError(f"{model}: subset has {feats.shape[0]} rows, expected {len(meta)}")
    if not np.isfinite(feats).all():
        raise RuntimeError(f"{model}: non-finite features on disk")
    return feats



def specificity_threshold(p_benign: np.ndarray, target: float = SPEC_TARGET) -> dict:
    """Empirical ROC operating point realising `target` specificity.

    Predict positive when p >= tau. Only *observed* score values are eligible as
    cut points, so the returned threshold is always realisable: no linear
    interpolation between two benign scores can produce a tau that no classifier
    output actually hits.

    Ties matter. If several benign cases sit exactly at tau they all count as
    positive (p >= tau), which lowers the realised specificity below the nominal
    1 - target quantile. Enumerating the unique benign scores descending and
    evaluating mean(p_benign < tau) explicitly accounts for that.

    Selection rule
    --------------
    The target is a floor on specificity, so the operating point must not fall
    below it. Among the candidates whose realised specificity is at least
    `target` (within 1e-12), the tightest one is chosen: the smallest tau, hence
    the realised specificity closest to the target from above. If no candidate
    reaches the target (possible only with heavy ties that jump over it), the
    closest attainable value from below is used instead. Either way the returned
    specificity is an exact value realised by the observed score distribution.

    Returns a dict with tau, the realised specificity at it, the tie count at the
    cut, and the nearest attainable values on both sides for verification.
    """
    p_benign = np.asarray(p_benign, dtype=float)
    if p_benign.size == 0:
        raise ValueError("no benign scores to calibrate the threshold on")
    n_ben = p_benign.size
    tol = 1e-12

    candidates = np.unique(p_benign)[::-1]  # descending: spec increases left->right
    specs = np.array([np.mean(p_benign < t) for t in candidates])
    # tie count: benign cases scoring exactly at the cut, classified positive
    ties = np.array([np.count_nonzero(p_benign == t) for t in candidates])

    ok = np.flatnonzero(specs >= target - tol)  # attainable, not below target
    if ok.size:
        idx = int(ok[-1])       # tightest point at or above the target
        attained = True
    else:
        idx = int(np.argmax(specs))  # nothing reaches the target: closest below
        attained = False

    above = specs[specs >= target - tol]
    below = specs[specs <= target + tol]
    return {
        "tau": float(candidates[idx]),
        "realised_specificity": float(specs[idx]),
        "tied_benign_at_cut": int(ties[idx]),
        "target": float(target),
        "target_attainable": bool(abs(specs[idx] - target) <= tol),
        "specificity_floor_met": bool(attained),
        "nearest_attainable_above": float(above.min()) if above.size else float("nan"),
        "nearest_attainable_below": float(below.max()) if below.size else float("nan"),
        "n_benign": int(n_ben),
        "n_candidates": int(candidates.size),
    }


def splits_digest(splits) -> str:
    """Short stable fingerprint of a split list, used to prove both calls match."""
    h = hashlib.sha1()
    for itr, iva in splits:
        h.update(np.asarray(itr, dtype=np.int64).tobytes())
        h.update(b"|")
        h.update(np.asarray(iva, dtype=np.int64).tobytes())
        h.update(b"#")
    return h.hexdigest()[:12]


class RecordingSplits(list):
    """List of (train, valid) index pairs that records the pairs it hands out.

    sklearn accepts any iterable of splits as `cv` (it wraps it in
    _CVIterableWrapper, which materialises it once with list(cv)), so wrapping
    the list lets us prove that cross_val_score and cross_val_predict really
    consumed the same splits instead of silently re-deriving their own from y.
    """

    def __init__(self, splits):
        super().__init__(splits)
        self.consumed = []

    def __iter__(self):
        for pair in super().__iter__():
            self.consumed.append(pair)
            yield pair

    def reset(self):
        self.consumed = []


def assert_same_splits(consumed, reference, context: str) -> int:
    """Raise unless `consumed` consists only of copies of `reference` splits."""
    n = len(reference)
    if not consumed:
        raise RuntimeError(f"{context}: sklearn consumed no splits at all")
    if len(consumed) % n != 0:
        raise RuntimeError(
            f"{context}: consumed {len(consumed)} split pairs, not a multiple of {n}"
        )
    ref = splits_digest(reference)
    for start in range(0, len(consumed), n):
        if splits_digest(consumed[start:start + n]) != ref:
            raise RuntimeError(
                f"{context}: consumed inner splits differ from the explicit joint-key "
                f"splits (pass {start // n + 1}); sklearn re-derived its own folds"
            )
    return len(consumed) // n


def main() -> int:
    t_all = time.perf_counter()
    print("=" * 78)
    print("STEP 03  NESTED 5x4 CROSS-VALIDATION  (651-image analysis sample)")
    print("=" * 78)

    meta, provenance = load_analysis_sample(verbose=True)
    y = meta["malignant"].to_numpy().astype(int)
    strat = (meta["skin_tone"].astype(str) + "_"
             + meta["malignant"].astype(str)).to_numpy()
    n = len(meta)
    n_strata_all = int(len(np.unique(strat)))
    if n_strata_all != len(EXPECTED_STRATA):
        raise RuntimeError(f"expected {len(EXPECTED_STRATA)} joint strata, got {n_strata_all}")

    print("\n-- feature alignment proof (ID lookup vs naive row position) --")
    alignment = assert_feature_alignment(meta)
    print(f"  spot checks          : {alignment['n_spot_checks']} DDI_IDs, M1 recomputed "
          f"from the raw image")
    print(f"  max |diff| via ID    : {alignment['max_abs_diff_by_id']:.2e} "
          f"(tolerance {alignment['tolerance']:.0e}) -> "
          f"{'PASS' if alignment['by_id_within_tolerance'] else 'FAIL'}")
    print(f"  max |diff| by row    : {alignment['max_abs_diff_by_position']:.2e} "
          f"-> positional alignment would be wrong by this much")
    print(f"  M1 vs M2[:24]        : max |diff| "
          f"{alignment['m2_head_equals_m1_max_abs_diff']:.2e}")
    print("  duplicate pairs by ID: " + ", ".join(
        f"{d['pair']} cos(resnet)={d['resnet50_cosine']:.4f}" for d in
        alignment["duplicate_pair_cosine"]))
    provenance["feature_alignment"] = alignment

    print(f"\nimages           : {n}")
    print(f"malignant        : {y.sum()} ({100*y.mean():.1f}%)")
    print(f"strata           : {dict(pd.Series(strat).value_counts())}")
    print(f"outer folds      : {N_OUTER} (StratifiedKFold, shuffle, seed={SEED})")
    print(f"inner folds      : {N_INNER} (explicit splits from the {n_strata_all}-level "
          f"joint key, shared by search and calibration)")
    print(f"threshold rule   : tau_k = empirical ROC point on p_inner[benign], "
          f"realised specificity nearest {SPEC_TARGET:.0%}")
    print(f"class_weight     : none (probabilities on natural prevalence scale)")

    oof_rows = []
    inner_rows = []
    fold_records = {m: [] for m in MODELS}
    train_times = {m: [] for m in MODELS}

    for model in MODELS:
        feats = subset_features(model, meta)
        probs = np.full(n, np.nan)
        folds_assigned = np.zeros(n, dtype=int)
        grid = param_grid(model)

        print("\n" + "-" * 78)
        print(f"{model}: {DESCRIPTIONS[model]}")
        print(f"  feature dim {feats.shape[1]}, candidate configs {len(grid)}")
        t_model = time.perf_counter()

        outer = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=SEED)
        for k, (tr_idx, te_idx) in enumerate(outer.split(feats, strat), start=1):
            t_fold = time.perf_counter()
            X_tr, y_tr = feats[tr_idx], y[tr_idx]
            X_te = feats[te_idx]
            strat_tr = strat[tr_idx]

            inner = StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=SEED)
            # Build the inner splits ONCE from the 6-level joint key and reuse the
            # exact same index list for both cross_val_score and
            # cross_val_predict. Handing sklearn the splitter object would make it
            # call split(X_tr, y_tr) internally and stratify on malignancy alone,
            # losing the skin-tone balance between inner folds.
            inner_splits = list(inner.split(X_tr, strat_tr))
            if len(inner_splits) != N_INNER:
                raise RuntimeError(f"unexpected inner fold count {len(inner_splits)}")
            for j, (itr, iva) in enumerate(inner_splits):
                n_strata_tr = len(np.unique(strat_tr[itr]))
                n_strata_va = len(np.unique(strat_tr[iva]))
                if n_strata_tr != n_strata_all or n_strata_va != n_strata_all:
                    raise RuntimeError(
                        f"{model} fold {k} inner {j}: only {n_strata_tr} strata in "
                        f"inner-train / {n_strata_va} in inner-valid, "
                        f"expected {n_strata_all}"
                    )
            digest = splits_digest(inner_splits)

            # --- 1. inner hyper-parameter search by log loss ----------------
            losses, configs = [], []
            search_cv = RecordingSplits(inner_splits)
            for params in grid:
                est = build_estimator(model, params)
                search_cv.reset()
                scores = cross_val_score(
                    est, X_tr, y_tr, cv=search_cv, scoring="neg_log_loss",
                    n_jobs=N_JOBS,
                )
                assert_same_splits(
                    search_cv.consumed, inner_splits,
                    f"{model} fold {k} inner log-loss search",
                )
                losses.append(-float(np.mean(scores)))
                configs.append(params)
            best_i = int(np.argmin(losses))
            best = configs[best_i]
            best_loss = losses[best_i]

            # --- 2. inner OOF probabilities with the selected config --------
            est = build_estimator(model, best)
            calib_cv = RecordingSplits(inner_splits)
            p_inner = cross_val_predict(
                est, X_tr, y_tr, cv=calib_cv, method="predict_proba",
                n_jobs=N_JOBS,
            )[:, 1]
            assert_same_splits(
                calib_cv.consumed, inner_splits,
                f"{model} fold {k} inner threshold calibration",
            )
            if p_inner.shape[0] != len(tr_idx):
                raise RuntimeError("inner OOF length mismatch")
            inner_fold_of_case = np.full(len(tr_idx), -1, dtype=int)
            for j, (_, iva) in enumerate(inner_splits):
                inner_fold_of_case[iva] = j + 1
            if (inner_fold_of_case < 1).any():
                raise RuntimeError("some inner cases were never in a validation fold")

            # --- 3. leak-free threshold from inner benign scores ------------
            # Empirical ROC operating point on the inner OOF benign scores only:
            # the outer test fold plays no part in this choice.
            cal = specificity_threshold(p_inner[y_tr == 0])
            tau = cal["tau"]
            inner_spec = float(np.mean(p_inner[y_tr == 0] < tau))
            inner_sens = float(np.mean(p_inner[y_tr == 1] >= tau))
            if abs(inner_spec - cal["realised_specificity"]) > 1e-12:
                raise RuntimeError(
                    f"{model} fold {k}: realised specificity {inner_spec:.6f} does not "
                    f"match the calibrated value {cal['realised_specificity']:.6f}"
                )

            # --- 4. refit on the full outer-training fold -------------------
            t_fit0 = time.perf_counter()
            est.fit(X_tr, y_tr)
            t_fit = time.perf_counter() - t_fit0
            train_times[model].append(t_fit)

            # --- 5. predict the untouched outer test fold ------------------
            p_te = est.predict_proba(X_te)[:, 1]
            probs[te_idx] = p_te
            folds_assigned[te_idx] = k

            for local_i, global_i in enumerate(tr_idx):
                inner_rows.append(
                    {
                        "model": model,
                        "outer_fold": k,
                        "inner_fold": int(inner_fold_of_case[local_i]),
                        "row_index": int(global_i),
                        "DDI_ID": int(meta.loc[global_i, "DDI_ID"]),
                        "skin_tone": int(meta.loc[global_i, "skin_tone"]),
                        "malignant": int(y[global_i]),
                        "p_inner": float(p_inner[local_i]),
                    }
                )

            fold_records[model].append(
                {
                    "outer_fold": k,
                    "n_train": int(len(tr_idx)),
                    "n_test": int(len(te_idx)),
                    "best_params": best,
                    "inner_log_loss": round(best_loss, 6),
                    "tau_k": round(tau, 6),
                    "tau_rule": "empirical ROC operating point on inner benign scores",
                    "inner_specificity_at_tau": round(inner_spec, 4),
                    "inner_specificity_target": SPEC_TARGET,
                    "inner_specificity_gap": round(inner_spec - SPEC_TARGET, 6),
                    "inner_specificity_target_attainable": bool(cal["target_attainable"]),
                    "inner_specificity_floor_met": bool(cal["specificity_floor_met"]),
                    "inner_specificity_nearest_above": round(
                        cal["nearest_attainable_above"], 6),
                    "inner_specificity_nearest_below": round(
                        cal["nearest_attainable_below"], 6),
                    "inner_n_benign": int(cal["n_benign"]),
                    "inner_benign_tied_at_cut": int(cal["tied_benign_at_cut"]),
                    "inner_sensitivity_at_tau": round(inner_sens, 4),
                    "inner_folds_all_strata": int(len(inner_splits) * n_strata_all),
                    "inner_splits_digest": digest,
                    "fit_seconds": round(t_fit, 4),
                }
            )
            print(
                f"  fold {k}: best={best} logloss={best_loss:.4f} "
                f"tau_k={tau:.6f} inSpec={inner_spec:.4f} "
                f"(target {SPEC_TARGET:.2f}, gap {inner_spec-SPEC_TARGET:+.4f}, "
                f"ties={cal['tied_benign_at_cut']}) inSens={inner_sens:.3f} "
                f"| inner {N_INNER} folds x {n_strata_all} strata OK "
                f"| splits {digest} "
                f"| fit={t_fit:.2f}s"
            )

        # --- OOF sanity -----------------------------------------------------
        if np.isnan(probs).any():
            raise RuntimeError(f"{model}: OOF probabilities contain NaN")
        if probs.min() < 0 or probs.max() > 1:
            raise RuntimeError(f"{model}: OOF probabilities outside [0, 1]")

        # realised specificity at the fold-specific thresholds
        taus = np.array([r["tau_k"] for r in fold_records[model]])
        tau_per_img = np.array([taus[f - 1] for f in folds_assigned])
        pred = (probs >= tau_per_img).astype(int)
        spec_all = float(np.mean(pred[y == 0] == 0))
        sens_all = float(np.mean(pred[y == 1] == 1))
        print(
            f"  OOF check: min={probs.min():.4f} max={probs.max():.4f} NaN=0 "
            f"| realised sens={sens_all:.3f} spec={spec_all:.3f} "
            f"| tau {taus.mean():.4f} +/- {taus.std(ddof=1):.4f} "
            f"| {time.perf_counter() - t_model:.1f}s"
        )

        for i in range(n):
            oof_rows.append(
                {
                    "model": model,
                    "row_index": i,
                    "DDI_ID": int(meta.loc[i, "DDI_ID"]),
                    "DDI_file": meta.loc[i, "DDI_file"],
                    "skin_tone": int(meta.loc[i, "skin_tone"]),
                    "malignant": int(y[i]),
                    "outer_fold": int(folds_assigned[i]),
                    "prob": float(probs[i]),
                    "tau_fold": float(tau_per_img[i]),
                    "pred_tau80": int(pred[i]),
                }
            )

    # ---------------------------------------------------------------- write
    oof = pd.DataFrame(oof_rows)
    oof.to_csv(PRED / "oof_probabilities.csv", index=False, encoding="utf-8")
    pd.DataFrame(inner_rows).to_csv(
        PRED / "inner_oof_probs.csv", index=False, encoding="utf-8"
    )

    summary = {}
    for m in MODELS:
        taus = [r["tau_k"] for r in fold_records[m]]
        evolved = [r["inner_specificity_at_tau"] for r in fold_records[m]]
        ties = [r["inner_benign_tied_at_cut"] for r in fold_records[m]]
        attainable = [r["inner_specificity_target_attainable"] for r in fold_records[m]]
        summary[m] = {
            "description": DESCRIPTIONS[m],
            "feature_dim": int(np.load(CACHE / FEATURE_FILES[m], mmap_mode="r").shape[1]),
            "folds": fold_records[m],
            "tau_mean": round(float(np.mean(taus)), 6),
            "tau_sd": round(float(np.std(taus, ddof=1)), 6),
            "tau_min": round(float(np.min(taus)), 6),
            "tau_max": round(float(np.max(taus)), 6),
            "tau_cv": round(float(np.std(taus, ddof=1) / np.mean(taus)), 4),
            "tau_rule": "empirical ROC operating point on inner benign scores",
            "specificity_target": SPEC_TARGET,
            "inner_specificity_mean": round(float(np.mean(evolved)), 4),
            "inner_specificity_min": round(float(np.min(evolved)), 4),
            "inner_specificity_max": round(float(np.max(evolved)), 4),
            "inner_specificity_max_abs_gap": round(
                float(max(abs(e - SPEC_TARGET) for e in evolved)), 4),
            "n_folds_target_exactly_attained": int(sum(attainable)),
            "inner_benign_tied_at_cut_total": int(sum(ties)),
            "inner_splits_stratified_on_joint_key": True,
            "inner_strata_per_fold": n_strata_all,
            "mean_fit_seconds": round(float(np.mean(train_times[m])), 4),
            "sd_fit_seconds": round(float(np.std(train_times[m], ddof=1)), 4),
        }
    with open(PRED / "fold_params.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Table S2: threshold stability
    rows = []
    for m in MODELS:
        s = summary[m]
        rows.append(
            {
                "Model": m,
                "Description": DESCRIPTIONS[m],
                "Feature dim": s["feature_dim"],
                "tau_1": s["folds"][0]["tau_k"],
                "tau_2": s["folds"][1]["tau_k"],
                "tau_3": s["folds"][2]["tau_k"],
                "tau_4": s["folds"][3]["tau_k"],
                "tau_5": s["folds"][4]["tau_k"],
                "tau mean": s["tau_mean"],
                "tau SD": s["tau_sd"],
                "tau range": f"{s['tau_min']:.4f}-{s['tau_max']:.4f}",
                "tau CV": s["tau_cv"],
                "Realised inner specificity mean": s["inner_specificity_mean"],
                "Realised inner specificity range":
                    f"{s['inner_specificity_min']:.3f}-{s['inner_specificity_max']:.3f}",
                "Max abs gap to 0.80": s["inner_specificity_max_abs_gap"],
                "Folds hitting target exactly": f"{s['n_folds_target_exactly_attained']}/5",
                "Benign cases tied at cut (sum)": s["inner_benign_tied_at_cut_total"],
                "Inner strata per fold": s["inner_strata_per_fold"],
                "Mean fit time (s)": s["mean_fit_seconds"],
            }
        )
    t2 = pd.DataFrame(rows)
    t2.to_csv(TABLES / "TableS2_Fold_Thresholds.csv", index=False, encoding="utf-8")

    print("\n" + "=" * 78)
    print("THRESHOLD STABILITY ACROSS OUTER FOLDS")
    print("=" * 78)
    print(f"{'Model':<6}{'tau mean':>10}{'tau SD':>9}{'tau min':>9}{'tau max':>9}{'CV':>8}"
          f"{'inSpec':>8}{'maxgap':>8}{'fit(s)':>9}")
    for m in MODELS:
        s = summary[m]
        print(
            f"{m:<6}{s['tau_mean']:>10.4f}{s['tau_sd']:>9.4f}{s['tau_min']:>9.4f}"
            f"{s['tau_max']:>9.4f}{s['tau_cv']:>8.3f}"
            f"{s['inner_specificity_mean']:>8.3f}"
            f"{s['inner_specificity_max_abs_gap']:>8.3f}{s['mean_fit_seconds']:>9.2f}"
        )

    print("\n-- per-fold tau_k and realised inner specificity (target 0.80) --")
    for m in MODELS:
        parts = [
            f"f{r['outer_fold']}:{r['tau_k']:.4f}/{r['inner_specificity_at_tau']:.3f}"
            + (f"(tie={r['inner_benign_tied_at_cut']})"
               if r["inner_benign_tied_at_cut"] > 1 else "")
            for r in summary[m]["folds"]
        ]
        print(f"  {m:<5} " + "  ".join(parts)
              + f"  | exact target in {summary[m]['n_folds_target_exactly_attained']}/5 folds")

    print("\n-- OOF realised operating points (tau = empirical inner ROC point) --")
    print(f"{'Model':<6}{'Sens':>8}{'Spec':>8}{'AUC':>8}{'Brier':>8}")
    from sklearn.metrics import brier_score_loss, roc_auc_score

    for m in MODELS:
        sub = oof[oof["model"] == m]
        yy, pp, dd = sub["malignant"].to_numpy(), sub["prob"].to_numpy(), sub["pred_tau80"].to_numpy()
        print(
            f"{m:<6}{np.mean(dd[yy==1]):>8.3f}{np.mean(dd[yy==0]==0):>8.3f}"
            f"{roc_auc_score(yy,pp):>8.3f}{brier_score_loss(yy,pp):>8.3f}"
        )

    print(f"\nwritten: {PRED/'oof_probabilities.csv'}  ({len(oof)} rows)")
    print(f"written: {PRED/'inner_oof_probs.csv'}   ({len(inner_rows)} rows)")
    print(f"written: {PRED/'fold_params.json'}")
    print(f"written: {TABLES/'TableS2_Fold_Thresholds.csv'}")
    print(f"total wall time: {time.perf_counter()-t_all:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
