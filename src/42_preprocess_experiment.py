"""36_preprocess_experiment.py

Stage 2 of round 4: does preprocessing help? A paired comparison, not a hunt for
the best number.

Design
------
Models    : M2 (36-d hand-crafted colour + centre-outer contrast) and M4a
            (frozen ResNet50 linear probe). Both re-trained from scratch on the
            SAME 651 images and the SAME outer/inner splits as the main analysis,
            so P0 here reproduces the published baseline and every other arm is a
            paired comparison against it on identical folds.

Arms      : P0 original, P1 artefact removal + lesion-centred crop (keeps a wide
            ring of normal skin), P2 = P1 + mild luminance stretch, P3 = P1 +
            training-fold augmentation (flips, small rotations, mild brightness).

Leakage   : augmentation and any parameter fit happen ONLY on the training rows
            of each fold. The threshold is calibrated inside the inner folds by
            the SAME shared function the main analysis uses. A derived image of
            an original is never allowed to cross a fold boundary: augmentation
            is generated on the fly from the training indices, so no augmented
            row can appear in a held-out fold.

Fairness   : the gap is reported alongside AUC / sensitivity / specificity /
            Brier. A smaller gap on its own is not success, so each arm is judged
            on both discrimination and fairness, and the paired bootstrap gives
            the uncertainty of every improvement over P0.

Outputs
-------
outputs/ddi/tables/Table9_Preprocess_Comparison.csv
outputs/ddi/tables/Table10_Preprocess_Paired_Tests.csv
outputs/ddi/tables/preprocess_experiment.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50

sys.path.insert(0, str(Path(__file__).resolve().parent))
from thresholds import specificity_floor_cut  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "ddi_data"
IMG = DATA / "Files_files"
CACHE = ROOT / "cache"
PRED = ROOT / "outputs" / "ddi" / "predictions"
TABLES = ROOT / "outputs" / "ddi" / "tables"
PCACHE = CACHE / "preprocess"

SEED = 42
N_OUTER = 5
N_INNER = 4
SPEC_TARGET = 0.80
C_GRID = [1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0]
EPS = 1e-4
CHANNELS = ["R", "G", "B", "H", "S", "V"]
MODELS = ["M2", "M4a"]
ARMS = ["P0", "P1", "P2", "P3"]
GROUP = {12: "FST I-II", 34: "FST III-IV", 56: "FST V-VI"}

# ---- P1 / P2 operator, identical to src/41_preprocess_variants.py ----
P1_PARAMS = {
    "border_detect_threshold": 30, "border_strip_px": 3, "min_border_frac": 0.02,
    "line_min_length_frac": 0.35, "line_dilate_px": 5,
    "min_leak_margin": 1.20, "crop_padding_frac": 0.55,
    "crop_max_area_frac": 0.92, "crop_min_area_frac": 0.18, "min_crop_side_px": 96,
}
P2_PARAMS = {"clip_percentile": (1.0, 99.0), "max_scale": 1.35}


def load_rgb(ddi_id: int, files: dict) -> np.ndarray:
    with Image.open(IMG / files[ddi_id]) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def rgb_to_hsv_float(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(axis=-1), rgb.min(axis=-1)
    diff = mx - mn
    h = np.zeros_like(mx)
    nz = diff > 1e-12
    mr = nz & (mx == r)
    h[mr] = (60.0 * ((g[mr] - b[mr]) / diff[mr])) % 360.0
    mg = nz & (mx == g) & ~mr
    h[mg] = 60.0 * ((b[mg] - r[mg]) / diff[mg]) + 120.0
    mb = nz & (mx == b) & ~mr & ~mg
    h[mb] = 60.0 * ((r[mb] - g[mb]) / diff[mb]) + 240.0
    s = np.where(mx > 1e-12, diff / np.maximum(mx, 1e-12), 0.0)
    return np.stack([h, s, mx], axis=-1).astype(np.float32)


def features_m2(rgb_u8: np.ndarray) -> np.ndarray:
    """The 36-d M2 vector, computed exactly as in src/02_extract_features.py."""
    rgb = rgb_u8.astype(np.float32) / 255.0
    stack = np.concatenate([rgb, rgb_to_hsv_float(rgb)], axis=-1)
    flat = stack.reshape(-1, 6)
    stats = np.empty(24, dtype=np.float32)
    stats[0::4] = flat.mean(axis=0)
    stats[1::4] = flat.std(axis=0)
    stats[2::4] = np.percentile(flat, 25, axis=0)
    stats[3::4] = np.percentile(flat, 75, axis=0)
    h, w, c = stack.shape
    r0, r1 = int(round(0.25 * h)), int(round(0.75 * h))
    c0, c1 = int(round(0.25 * w)), int(round(0.75 * w))
    centre = stack[r0:r1, c0:c1, :].reshape(-1, c)
    outer = np.concatenate([stack[:r0].reshape(-1, c), stack[r1:].reshape(-1, c),
                            stack[r0:r1, :c0].reshape(-1, c),
                            stack[r0:r1, c1:].reshape(-1, c)], axis=0)
    d = centre.mean(axis=0) - outer.mean(axis=0)
    rel = d / (np.abs(outer.mean(axis=0)) + EPS)
    return np.concatenate([stats, d, rel]).astype(np.float32)


def lesion_box(img: np.ndarray):
    h, w = img.shape[:2]
    grey = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(grey, (0, 0), 15)
    diff = cv2.absdiff(grey, blur).astype(np.float32)
    diff /= (diff.max() + 1e-6)
    m = (diff > 0.25).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lbl, st, cent = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return 0, 0, w, h, 0.0
    areas = st[1:, cv2.CC_STAT_AREA]
    k = int(np.argmax(areas)) + 1
    return (int(st[k, cv2.CC_STAT_LEFT]), int(st[k, cv2.CC_STAT_TOP]),
            int(st[k, cv2.CC_STAT_WIDTH]), int(st[k, cv2.CC_STAT_HEIGHT]),
            float(areas[k - 1] / (h * w)))


def apply_p1(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    out = img.copy()
    strip = P1_PARAMS["border_strip_px"]
    thr = P1_PARAMS["border_detect_threshold"]
    mask = np.zeros((h, w), np.uint8)
    for sl in (np.s_[:strip, :], np.s_[-strip:, :], np.s_[:, :strip], np.s_[:, -strip:]):
        band = out[sl].reshape(-1, 3)
        if float((band.mean(axis=1) < thr).mean()) > 0.5:
            mask[sl] = 255
    if mask.mean() / 255 > P1_PARAMS["min_border_frac"]:
        out = cv2.inpaint(out, mask, 3, cv2.INPAINT_TELEA)

    grey = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(grey, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80,
                            minLineLength=int(P1_PARAMS["line_min_length_frac"] * min(h, w)),
                            maxLineGap=6)
    if lines is not None:
        lm = np.zeros((h, w), np.uint8)
        for x1, y1, x2, y2 in lines[:, 0]:
            cv2.line(lm, (x1, y1), (x2, y2), 255, P1_PARAMS["line_dilate_px"])
        if 0 < lm.mean() / 255 < 0.006:
            out = cv2.inpaint(out, lm, 3, cv2.INPAINT_TELEA)

    x, y, bw, bh, frac = lesion_box(out)
    if 0.0 < frac < 0.40:
        pad = int(max(bw, bh) * P1_PARAMS["crop_padding_frac"])
        ring = int(max(bw, bh) * P1_PARAMS["min_leak_margin"])
        x0, y0 = max(0, x - pad - ring // 2), max(0, y - pad - ring // 2)
        x1, y1 = min(w, x + bw + pad + ring // 2), min(h, y + bh + pad + ring // 2)
        af = ((x1 - x0) * (y1 - y0)) / (w * h)
        if (x1 - x0) >= P1_PARAMS["min_crop_side_px"] and \
                (y1 - y0) >= P1_PARAMS["min_crop_side_px"] and \
                P1_PARAMS["crop_min_area_frac"] <= af <= P1_PARAMS["crop_max_area_frac"]:
            out = out[y0:y1, x0:x1]
    return out


def apply_p2(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    L = lab[..., 0].astype(np.float32)
    lo, hi = np.percentile(L, P2_PARAMS["clip_percentile"])
    if hi - lo < 1e-6:
        return img
    scale = min(255.0 / (hi - lo), P2_PARAMS["max_scale"])
    L2 = np.clip((L - lo) * scale + lo, 0, 255)
    L2 = np.clip(L2 - L2.mean() + L.mean(), 0, 255)
    lab[..., 0] = L2.astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Training-fold augmentation: flips, small rotations, mild brightness."""
    out = img
    if rng.random() < 0.5:
        out = out[:, ::-1]
    if rng.random() < 0.5:
        out = out[::-1, :]
    if rng.random() < 0.5:
        h, w = out.shape[:2]
        ang = rng.uniform(-10, 10)
        Mx = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        out = cv2.warpAffine(out, Mx, (w, h), borderMode=cv2.BORDER_REFLECT)
    if rng.random() < 0.5:
        f = rng.uniform(0.92, 1.08)
        out = np.clip(out.astype(np.float32) * f, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(out)


# ---------------------------------------------------------------- metrics
def auc_fast(y, p):
    from scipy.stats import rankdata
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(p)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def mets(y, p, d):
    pos, neg = y == 1, y == 0
    tp = int((d[pos] == 1).sum()); fn = int((d[pos] == 0).sum())
    fp = int((d[neg] == 1).sum()); tn = int((d[neg] == 0).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * sens / (prec + sens) if prec + sens > 0 else 0.0
    return dict(sens=sens, spec=spec, f1=f1, acc=(tp + tn) / len(y),
                auc=auc_fast(y, p), brier=float(np.mean((p - y) ** 2)))


def ci(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))) if a.size else (np.nan, np.nan)


def boot_p(bd, obs):
    a = np.asarray(bd, float); a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    return max(float(np.mean(np.abs(a - a.mean()) >= abs(obs))), 1.0 / (a.size + 1))


# ---------------------------------------------------------------- backbones
class Deep:
    def __init__(self, device):
        net = resnet50(weights=ResNet50_Weights.DEFAULT)
        net.fc = torch.nn.Identity()
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        self.net = net.to(device)
        self.device = device
        self.tf = transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    @torch.no_grad()
    def feats(self, arr: np.ndarray) -> np.ndarray:
        x = self.tf(Image.fromarray(arr)).unsqueeze(0).to(self.device)
        return self.net(x).float().cpu().numpy()[0]


def build_lr(C):
    return Pipeline([("sc", StandardScaler()),
                     ("clf", LogisticRegression(penalty="l2", C=C, max_iter=4000,
                                                solver="lbfgs", random_state=SEED))])


def main() -> int:
    t0 = time.perf_counter()
    print("=" * 78)
    print("STEP 36  PREPROCESS EXPERIMENT (P0/P1/P2/P3, paired, same folds)")
    print("=" * 78)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    md = pd.read_csv(DATA / "ddi_metadata.csv")
    md["malignant"] = md["malignant"].astype(str).str.lower().isin(["true", "1", "yes"])
    md["skin_tone"] = md["skin_tone"].astype(int)
    # Reuse the EXACT row order and outer-fold assignment of the main analysis.
    # StratifiedKFold depends on row order, so re-sorting the cohort by DDI_ID
    # silently produces a different split, and then "P0" is no longer the
    # published baseline. The first version of this script sorted by DDI_ID and
    # its M2 reference differed from the main analysis by 0.035 AUC purely
    # because of that. The OOF file carries the canonical row_index and fold.
    oof_ref = pd.read_csv(PRED / "oof_probabilities.csv")
    ref = (oof_ref[oof_ref["model"] == "M2"]
           .sort_values("row_index").reset_index(drop=True))
    man = pd.read_csv(PRED / "inclusion_manifest.csv")
    inc = man[man["included"]][["DDI_ID"]].astype(int)
    meta = inc.merge(md[["DDI_ID", "DDI_file", "skin_tone", "malignant"]], on="DDI_ID")
    meta = meta.set_index("DDI_ID").loc[ref["DDI_ID"].astype(int)].reset_index()
    assert (meta["DDI_ID"].astype(int).to_numpy()
            == ref["DDI_ID"].astype(int).to_numpy()).all(), \
        "experiment cohort order does not match the main analysis"
    y = meta["malignant"].to_numpy().astype(int)
    tone = meta["skin_tone"].to_numpy().astype(int)
    assert (y == ref["malignant"].astype(int).to_numpy()).all()
    assert (tone == ref["skin_tone"].astype(int).to_numpy()).all()
    strat = np.array([f"{t}_{yy}" for t, yy in zip(tone, y)])
    files = dict(zip(meta["DDI_ID"].astype(int), meta["DDI_file"]))
    ids = meta["DDI_ID"].astype(int).tolist()
    n = len(meta)
    print(f"cohort: {n} images, {y.sum()} malignant, strata "
          f"{dict(pd.Series(strat).value_counts())}")
    print(f"canonical row order taken from the main analysis OOF file")

    # ---- cache the processed variants (deterministic, no fitting involved) ----
    print("\n-- building variant caches --")
    variants = {a: [None] * n for a in ("P1", "P2")}
    for i, ddi in enumerate(ids):
        img = load_rgb(ddi, files)
        p1 = apply_p1(img)
        variants["P1"][i] = p1
        variants["P2"][i] = apply_p2(p1)
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{n}")

    deep = Deep(device)
    print(f"device: {device}")

    outer = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=SEED)
    folds = list(outer.split(np.zeros(n), strat))
    # prove the fold assignment equals the main analysis before anything else
    fold_from_split = np.zeros(n, dtype=int)
    for k, (_, te) in enumerate(folds, start=1):
        fold_from_split[te] = k
    ref_fold = ref["outer_fold"].to_numpy().astype(int)
    assert (fold_from_split == ref_fold).all(), \
        "fold assignment differs from the main analysis; P0 would not be the baseline"
    print(f"fold assignment identical to the main analysis "
          f"(sizes {np.bincount(fold_from_split)[1:].tolist()})")

    # M2 features per arm (P3 reuses P1 pixels, augmentation applied at fit time)
    print("\n-- M2 features --")
    F = {a: np.zeros((n, 36), np.float32) for a in ARMS}
    for i, ddi in enumerate(ids):
        img = load_rgb(ddi, files)
        F["P0"][i] = features_m2(img)
        F["P1"][i] = features_m2(variants["P1"][i])
        F["P2"][i] = features_m2(variants["P2"][i])
        F["P3"][i] = F["P1"][i]
    print("  done")

    print("\n-- M4a features --")
    D = {a: np.zeros((n, 2048), np.float32) for a in ARMS}
    for i, ddi in enumerate(ids):
        img = load_rgb(ddi, files)
        D["P0"][i] = deep.feats(img)
        D["P1"][i] = deep.feats(variants["P1"][i])
        D["P2"][i] = deep.feats(variants["P2"][i])
        D["P3"][i] = D["P1"][i]
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{n}")

    results = {}
    for model in MODELS:
        feats = F if model == "M2" else D
        print(f"\n{'='*78}\n{model}\n{'='*78}")
        for arm in ARMS:
            X = feats[arm]
            prob = np.full(n, np.nan)
            cuts = np.zeros(n)
            for k, (tr, te) in enumerate(folds, start=1):
                Xtr, ytr = X[tr], y[tr]
                # P3 augments only the training rows. The augmented copies carry
                # their own source-row index so the inner splitter can keep a
                # whole original (and all of its augmented views) on one side.
                src_tr = np.arange(len(tr))
                if arm == "P3":
                    arng = np.random.default_rng(SEED + k)
                    extra_X, extra_y, extra_src = [], [], []
                    for pos, j in enumerate(tr):
                        aug = augment(variants["P1"][j], arng)
                        extra_X.append(features_m2(aug) if model == "M2" else deep.feats(aug))
                        extra_y.append(y[j])
                        extra_src.append(pos)
                    Xtr = np.vstack([Xtr, np.asarray(extra_X, np.float32)])
                    ytr = np.concatenate([ytr, np.asarray(extra_y, int)])
                    src_tr = np.concatenate([src_tr, np.asarray(extra_src, int)])

                inner = StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=SEED)
                inner_splits = list(inner.split(X[tr], strat[tr]))

                def _rows(split_rows: np.ndarray) -> np.ndarray:
                    """Map original-row positions to their rows in Xtr.

                    Without augmentation this is the identity. With augmentation
                    an original row expands to several rows (itself plus every
                    augmented view), and all of them must follow it into the same
                    side of the split.
                    """
                    if arm != "P3":
                        return split_rows
                    return np.flatnonzero(np.isin(src_tr, split_rows))

                best_C, best_loss = C_GRID[0], np.inf
                for C in C_GRID:
                    ls = []
                    for itr, iva in inner_splits:
                        m = build_lr(C).fit(Xtr[_rows(itr)], ytr[_rows(itr)])
                        pp = np.clip(m.predict_proba(X[tr][iva])[:, 1], 1e-9, 1 - 1e-9)
                        yy = y[tr][iva]
                        ls.append(-np.mean(yy * np.log(pp) + (1 - yy) * np.log(1 - pp)))
                    if np.mean(ls) < best_loss:
                        best_loss, best_C = float(np.mean(ls)), C

                # inner OOF probabilities for the threshold, same split list
                p_in = np.full(len(tr), np.nan)
                for itr, iva in inner_splits:
                    m = build_lr(best_C).fit(Xtr[_rows(itr)], ytr[_rows(itr)])
                    p_in[iva] = m.predict_proba(X[tr][iva])[:, 1]
                cut = specificity_floor_cut(p_in[y[tr] == 0], SPEC_TARGET)["tau"]

                mdl = build_lr(best_C).fit(Xtr, ytr)
                prob[te] = mdl.predict_proba(X[te])[:, 1]
                cuts[te] = cut
            pred = (prob >= cuts).astype(int)
            results[(model, arm)] = {"prob": prob, "pred": pred,
                                     "m": mets(y, prob, pred),
                                     "cut_mean": float(np.mean(cuts))}
            # Persist the out-of-fold probabilities so downstream inference
            # (src/44: Holm, incremental contrasts, paired gap bootstrap) can be
            # recomputed without retraining anything. These are intermediate, so
            # they sit in the git-ignored cache.
            pd.DataFrame({
                "DDI_ID": meta["DDI_ID"].astype(int),
                "skin_tone": tone, "malignant": y,
                "prob": prob, "pred": pred, "cut": cuts,
            }).to_csv(CACHE / f"_prep_probs_{model}_{arm}.csv", index=False)
            r = results[(model, arm)]["m"]
            print(f"  {arm}: AUC {r['auc']:.3f}  sens {r['sens']:.3f}  "
                  f"spec {r['spec']:.3f}  Brier {r['brier']:.3f}  F1 {r['f1']:.3f}")

    # ---- stratified paired bootstrap over arms ----
    print("\n-- paired bootstrap (1000, stratified on skin_tone x malignant) --")
    levels = np.unique(strat)
    members = [np.flatnonzero(strat == lv) for lv in levels]
    NB = 1000
    brng = np.random.default_rng(SEED)
    boot_ix = [np.concatenate([brng.choice(m, len(m), replace=True) for m in members])
               for _ in range(NB)]

    rows_cmp, rows_paired = [], []
    for model in MODELS:
        p0 = results[(model, "P0")]
        for arm in ARMS:
            res = results[(model, arm)]
            m = res["m"]
            g = {}
            for gname, gval in (("FST I-II", 12), ("FST III-IV", 34), ("FST V-VI", 56)):
                g[gname] = mets(y[tone == gval], res["prob"][tone == gval],
                                res["pred"][tone == gval])
            dsens = g["FST V-VI"]["sens"] - g["FST I-II"]["sens"]
            dspec = g["FST V-VI"]["spec"] - g["FST I-II"]["spec"]
            dauc = g["FST V-VI"]["auc"] - g["FST I-II"]["auc"]
            rows_cmp.append({
                "Model": model, "Arm": arm,
                "Overall ROC-AUC": round(m["auc"], 4),
                "Overall Sensitivity": round(m["sens"], 4),
                "Overall Specificity": round(m["spec"], 4),
                "Overall F1": round(m["f1"], 4),
                "Overall Brier": round(m["brier"], 4),
                "Overall Accuracy": round(m["acc"], 4),
                "Sens FST I-II": round(g["FST I-II"]["sens"], 4),
                "Sens FST III-IV": round(g["FST III-IV"]["sens"], 4),
                "Sens FST V-VI": round(g["FST V-VI"]["sens"], 4),
                "Delta Sens (V-VI - I-II)": round(dsens, 4),
                "Delta Spec (V-VI - I-II)": round(dspec, 4),
                "Delta AUC (V-VI - I-II)": round(dauc, 4),
                "Brier FST I-II": round(g["FST I-II"]["brier"], 4),
                "Brier FST V-VI": round(g["FST V-VI"]["brier"], 4),
                "Mean cut": round(res["cut_mean"], 4),
            })
            if arm == "P0":
                continue
            d_auc, d_sens, d_spec, d_brier, d_dsens = [], [], [], [], []
            for ix in boot_ix:
                ya = y[ix]
                if ya.sum() in (0, len(ix)):
                    continue
                ma = mets(ya, res["prob"][ix], res["pred"][ix])
                mb = mets(ya, p0["prob"][ix], p0["pred"][ix])
                d_auc.append(ma["auc"] - mb["auc"])
                d_sens.append(ma["sens"] - mb["sens"])
                d_spec.append(ma["spec"] - mb["spec"])
                d_brier.append(ma["brier"] - mb["brier"])
            obs = {k: res["m"][k] - p0["m"][k] for k in ("auc", "sens", "spec", "brier")}
            rows_paired.append({
                "Model": model, "Comparison": f"{arm} vs P0",
                "Delta AUC": round(obs["auc"], 4),
                "Delta AUC 95% CI": f"{ci(d_auc)[0]:+.4f} to {ci(d_auc)[1]:+.4f}",
                "Delta AUC p": round(boot_p(d_auc, obs["auc"]), 4),
                "Delta Sensitivity": round(obs["sens"], 4),
                "Delta Sensitivity 95% CI": f"{ci(d_sens)[0]:+.4f} to {ci(d_sens)[1]:+.4f}",
                "Delta Sensitivity p": round(boot_p(d_sens, obs["sens"]), 4),
                "Delta Specificity": round(obs["spec"], 4),
                "Delta Specificity p": round(boot_p(d_spec, obs["spec"]), 4),
                "Delta Brier": round(obs["brier"], 4),
                "Delta Brier 95% CI": f"{ci(d_brier)[0]:+.4f} to {ci(d_brier)[1]:+.4f}",
                "Delta Brier p": round(boot_p(d_brier, obs["brier"]), 4),
            })

    cmp_df = pd.DataFrame(rows_cmp)
    paired_df = pd.DataFrame(rows_paired)
    cmp_df.to_csv(TABLES / "Table9_Preprocess_Comparison.csv", index=False, encoding="utf-8")
    paired_df.to_csv(TABLES / "Table10_Preprocess_Paired_Tests.csv", index=False, encoding="utf-8")

    print("\n" + "=" * 78)
    print("PAIRED COMPARISON AGAINST P0")
    print("=" * 78)
    print(paired_df.to_string(index=False))

    with open(TABLES / "preprocess_experiment.json", "w", encoding="utf-8") as f:
        json.dump({
            "cohort": {"n": int(n), "n_malignant": int(y.sum())},
            "models": MODELS, "arms": ARMS,
            "P1_params": P1_PARAMS, "P2_params": P2_PARAMS,
            "augmentation": "hflip, vflip, rotate +/-10 deg, brightness x[0.92,1.08]; train folds only",
            "threshold_rule": "specificity floor 0.80 via shared src/thresholds.py",
            "comparison": cmp_df.to_dict(orient="records"),
            "paired_tests": paired_df.to_dict(orient="records"),
        }, f, indent=2, ensure_ascii=False)

    print(f"\nwritten: {TABLES/'Table9_Preprocess_Comparison.csv'}")
    print(f"written: {TABLES/'Table10_Preprocess_Paired_Tests.csv'}")
    print(f"total wall time: {time.perf_counter()-t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
