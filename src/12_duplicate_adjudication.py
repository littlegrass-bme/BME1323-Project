"""Screen all DDI image pairs and adjudicate candidates at a common resolution.

The hash screen uses only pixels. The reference sample draws pairs of distinct
image records with the same recorded diagnosis outside the candidate set. DDI
provides no patient key, so these pairs are not verified independent lesions.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial.distance import pdist
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ["BME_DATA_ROOT"]) / "ddi_data"
OUT = ROOT / "outputs" / "ddi" / "tables"
N_CONTROL = 400
SIDE = 256
SEED = 42


def screen(meta):
    """Reduce once per image. Compare 64-bit hashes and 64 by 64 grayscale views."""
    views = {}
    shapes = {}
    hashes, gradients, thumbs = [], [], []
    for row in meta.itertuples(index=False):
        with Image.open(DATA / "Files_files" / row.DDI_file) as original:
            rgb = original.convert("RGB")
        gray = rgb.convert("L")
        small = np.asarray(gray.resize((8, 8), Image.Resampling.LANCZOS))
        hashes.append((small > small.mean()).ravel())
        grad = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS))
        gradients.append((grad[:, 1:] > grad[:, :-1]).ravel())
        thumbs.append(np.asarray(gray.resize((64, 64), Image.Resampling.LANCZOS)).ravel())
        views[row.DDI_ID] = np.asarray(rgb.resize((SIDE, SIDE), Image.Resampling.LANCZOS))
        shapes[row.DDI_ID] = rgb.size
    i, j = np.triu_indices(len(meta), k=1)
    # pdist yields pairs in the same triangular order. Its Hamming metric is a fraction.
    da = np.rint(64 * pdist(hashes, metric="hamming")).astype(int)
    dd = np.rint(64 * pdist(gradients, metric="hamming")).astype(int)
    both = (da <= 4) & (dd <= 4)
    candidates = []
    ids = meta.DDI_ID.to_numpy()
    for k in np.flatnonzero(both):
        score = float(np.corrcoef(thumbs[i[k]], thumbs[j[k]])[0, 1])
        if score >= .98:
            a, b = sorted((int(ids[i[k]]), int(ids[j[k]])))
            candidates.append(dict(ID_a=a, ID_b=b, aHash=int(da[k]), dHash=int(dd[k]), pixel_ncc=score))
    evidence = dict(n_images=len(meta), pairs_scanned=len(i), aHash_le4=int((da <= 4).sum()),
                    dHash_le4=int((dd <= 4).sum()), both_le4=int(both.sum()),
                    both_le4_and_ncc_ge098=len(candidates))
    return sorted(candidates, key=lambda x: (x["ID_a"], x["ID_b"])), views, shapes, evidence


def metrics(views, i, j):
    a = views[i].astype(float) / 255
    b = views[j].astype(float) / 255
    x, y = a.mean(axis=2), b.mean(axis=2)
    return dict(ncc=float(np.corrcoef(x.ravel(), y.ravel())[0, 1]),
                agreement=float(1 - np.mean(np.abs(a - b))),
                ssim=float(structural_similarity(x, y, data_range=1.0)))


def reference_pairs(meta, exclude, views):
    rng = np.random.default_rng(SEED)
    pool = meta.loc[~meta.DDI_ID.isin(exclude)]
    strata = [g.DDI_ID.to_numpy() for _, g in pool.groupby("disease", sort=True) if len(g) >= 3]
    rows = []
    for _ in range(N_CONTROL):
        i, j = rng.choice(strata[rng.integers(len(strata))], size=2, replace=False)
        rows.append(dict(DDI_a=int(i), DDI_b=int(j), **metrics(views, i, j)))
    return pd.DataFrame(rows)


def main():
    meta = pd.read_csv(DATA / "ddi_metadata.csv")
    by_id = meta.set_index("DDI_ID", verify_integrity=True)
    pairs, views, shapes, evidence = screen(meta)
    exclude = [row[k] for row in pairs for k in ("ID_a", "ID_b")]
    if not pairs or len(set(exclude)) != len(exclude):
        raise ValueError("The study expects nonoverlapping DDI pairs. Inspect the image release.")
    control = reference_pairs(meta, exclude, views)
    maximum = control[["ncc", "agreement", "ssim"]].max().to_dict()
    unique = {tuple(sorted(pair)) for pair in control[["DDI_a", "DDI_b"]].itertuples(index=False, name=None)}
    records = []
    for row in pairs:
        a, b = row["ID_a"], row["ID_b"]
        results = metrics(views, a, b)
        same = (results["ncc"] > maximum["ncc"] and
                (results["agreement"] > maximum["agreement"] or results["ssim"] > maximum["ssim"]))
        if by_id.at[a, "malignant"] != by_id.at[b, "malignant"]:
            raise ValueError("DDI candidate pair has inconsistent malignant labels")
        pixels = {key: shapes[key][0] * shapes[key][1] for key in (a, b)}
        hi, lo = sorted((a, b), key=pixels.get, reverse=True)
        records.append({**row, **results, "id_larger": hi, "id_smaller": lo,
                        "MP_larger": pixels[hi] / 1e6, "MP_smaller": pixels[lo] / 1e6,
                        "tone_conflict": bool(by_id.at[a, "skin_tone"] != by_id.at[b, "skin_tone"]),
                        "verdict": "SAME_PHOTO" if same else "REVIEW"})
    result = {"screen": evidence, "common_side_px": SIDE,
              "reference_draws": len(control), "distinct_unordered_reference_pairs": len(unique),
              "control_max": maximum, "pairs": records,
              "rule": "NCC and at least one of (1 - RGB MAE) or SSIM exceed reference maxima."}
    (OUT / "duplicate_adjudication.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(evidence, "Distinct reference pairs:", len(unique), "Candidate pairs:", len(records))


if __name__ == "__main__":
    main()
