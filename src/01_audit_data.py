"""01_audit_data.py

Data audit for the BME1323 DDI pilot.

Checks
------
1. Metadata schema, missing values, duplicate IDs.
2. Every image path in the metadata resolves to a readable file.
3. Skin-tone x malignancy contingency table against Research Plan v4.
4. Native resolution distribution (width, height, aspect ratio, megapixels).
5. Per-group disease composition for the malignant subset.

Outputs
-------
outputs/tables/data_audit.json          machine-readable audit record
outputs/tables/TableS1_Data_Audit.csv   group-level audit table
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "ddi_data"
META_PATH = DATA_DIR / "ddi_metadata.csv"
IMG_DIR = DATA_DIR / "Files_files"
OUT_DIR = ROOT / "outputs" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GROUP_LABELS = {12: "FST I-II", 34: "FST III-IV", 56: "FST V-VI"}
EXPECTED = {12: (208, 49), 34: (241, 74), 56: (207, 48)}


def main() -> int:
    audit: dict = {}

    md = pd.read_csv(META_PATH)
    md["malignant"] = md["malignant"].astype(str).str.lower().isin(["true", "1", "yes"])
    md["skin_tone"] = md["skin_tone"].astype(int)

    print("=" * 78)
    print("STEP 01  DATA AUDIT")
    print("=" * 78)
    print(f"metadata file      : {META_PATH}")
    print(f"image directory    : {IMG_DIR}")
    print(f"rows x columns     : {md.shape[0]} x {md.shape[1]}")
    print(f"columns            : {list(md.columns)}")

    # --- 1. schema / missing / duplicates -----------------------------------
    nulls = {k: int(v) for k, v in md.isna().sum().items()}
    dup_ids = int(md["DDI_ID"].duplicated().sum())
    dup_files = int(md["DDI_file"].duplicated().sum())
    print(f"missing values     : {nulls}")
    print(f"duplicate DDI_ID   : {dup_ids}")
    print(f"duplicate DDI_file : {dup_files}")
    audit["n_rows"] = int(md.shape[0])
    audit["columns"] = list(md.columns)
    audit["nulls"] = nulls
    audit["duplicate_DDI_ID"] = dup_ids
    audit["duplicate_DDI_file"] = dup_files
    audit["has_patient_id"] = bool("patient_id" in md.columns)

    # --- 2. group contingency ------------------------------------------------
    print("\n-- Skin tone x malignancy --")
    rows = []
    ok_groups = True
    for tone in (12, 34, 56):
        sub = md[md["skin_tone"] == tone]
        n_tot = len(sub)
        n_mal = int(sub["malignant"].sum())
        n_ben = n_tot - n_mal
        exp_tot, exp_mal = EXPECTED[tone]
        match = (n_tot == exp_tot) and (n_mal == exp_mal)
        ok_groups &= match
        rows.append(
            {
                "Skin tone group": GROUP_LABELS[tone],
                "skin_tone": tone,
                "N images": n_tot,
                "Malignant": n_mal,
                "Benign": n_ben,
                "Malignant %": round(100.0 * n_mal / n_tot, 1),
                "Matches plan v4": "yes" if match else "NO",
            }
        )
        print(
            f"  {GROUP_LABELS[tone]:<11} N={n_tot:>3}  mal={n_mal:>3}  ben={n_ben:>3}  "
            f"({100.0 * n_mal / n_tot:5.1f}%)  plan={exp_tot}/{exp_mal}  "
            f"{'OK' if match else 'MISMATCH'}"
        )
    total_mal = int(md["malignant"].sum())
    rows.append(
        {
            "Skin tone group": "Overall",
            "skin_tone": -1,
            "N images": len(md),
            "Malignant": total_mal,
            "Benign": len(md) - total_mal,
            "Malignant %": round(100.0 * total_mal / len(md), 1),
            "Matches plan v4": "yes" if total_mal == 171 else "NO",
        }
    )
    print(f"  {'Overall':<11} N={len(md):>3}  mal={total_mal:>3}  ben={len(md)-total_mal:>3}  "
          f"({100.0 * total_mal / len(md):5.1f}%)")
    audit["group_contingency"] = rows
    audit["matches_plan_v4"] = bool(ok_groups and total_mal == 171)

    # --- 3. image readability ------------------------------------------------
    print("\n-- Image readability --")
    widths, heights, bad = [], [], []
    for _, r in md.iterrows():
        p = IMG_DIR / r["DDI_file"]
        if not p.exists():
            bad.append({"DDI_ID": int(r["DDI_ID"]), "file": r["DDI_file"], "error": "missing"})
            continue
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im2:
                w, h = im2.size
                mode = im2.mode
        except Exception as exc:  # noqa: BLE001
            bad.append({"DDI_ID": int(r["DDI_ID"]), "file": r["DDI_file"], "error": str(exc)})
            continue
        widths.append(w)
        heights.append(h)
    n_ok = len(widths)
    print(f"  readable images  : {n_ok} / {len(md)}")
    print(f"  unreadable       : {len(bad)}")
    audit["n_readable"] = n_ok
    audit["n_unreadable"] = len(bad)
    audit["unreadable_detail"] = bad[:20]

    extra = sorted(
        {p.name for p in IMG_DIR.iterdir() if p.is_file()} - set(md["DDI_file"])
    )
    audit["extra_files_in_image_dir"] = extra
    print(f"  extra files      : {extra}")

    # --- 4. resolution distribution -----------------------------------------
    print("\n-- Native resolution --")
    w_arr, h_arr = np.array(widths), np.array(heights)
    aspect = w_arr / h_arr
    mp = (w_arr * h_arr) / 1e6
    res_counter = Counter(f"{w}x{h}" for w, h in zip(w_arr, h_arr))
    stats = {
        "width_min": int(w_arr.min()),
        "width_max": int(w_arr.max()),
        "width_median": float(np.median(w_arr)),
        "width_iqr": [float(np.percentile(w_arr, 25)), float(np.percentile(w_arr, 75))],
        "height_min": int(h_arr.min()),
        "height_max": int(h_arr.max()),
        "height_median": float(np.median(h_arr)),
        "height_iqr": [float(np.percentile(h_arr, 25)), float(np.percentile(h_arr, 75))],
        "megapixel_median": round(float(np.median(mp)), 3),
        "megapixel_max": round(float(mp.max()), 3),
        "aspect_median": round(float(np.median(aspect)), 3),
        "n_unique_resolutions": len(res_counter),
        "portrait_share": round(float(np.mean(h_arr > w_arr)), 3),
        "top5_resolutions": res_counter.most_common(5),
    }
    for k, v in stats.items():
        if k != "top5_resolutions":
            print(f"  {k:<22}: {v}")
    print(f"  top5_resolutions      : {stats['top5_resolutions']}")
    audit["resolution_stats"] = stats

    # resolution spread per group
    print("\n-- Resolution by skin tone group (median [IQR]) --")
    for tone in (12, 34, 56):
        mask = (md["skin_tone"] == tone).values
        wg, hg = w_arr[mask], h_arr[mask]
        print(
            f"  {GROUP_LABELS[tone]:<11} width {np.median(wg):.0f} "
            f"[{np.percentile(wg,25):.0f}, {np.percentile(wg,75):.0f}]  "
            f"height {np.median(hg):.0f} [{np.percentile(hg,25):.0f}, {np.percentile(hg,75):.0f}]"
        )

    # --- 5. disease composition of the malignant subset ---------------------
    print("\n-- Disease composition within malignant subset --")
    mal = md[md["malignant"]]
    comp = {}
    for tone in (12, 34, 56):
        sub = mal[mal["skin_tone"] == tone]
        counts = sub["disease"].value_counts()
        comp[GROUP_LABELS[tone]] = {
            "n_malignant": int(len(sub)),
            "n_unique_diseases": int(counts.size),
            "top5": {k: int(v) for k, v in counts.head(5).items()},
        }
        print(f"  {GROUP_LABELS[tone]:<11} n={len(sub):>2}  unique={counts.size}")
        for k, v in counts.head(4).items():
            print(f"      {k:<34} {v:>3}  ({100.0*v/len(sub):4.1f}%)")
    audit["malignant_disease_composition"] = comp

    bcc = {g: comp[g]["top5"].get("basal-cell-carcinoma", 0) for g in comp}
    mf = {g: comp[g]["top5"].get("mycosis-fungoides", 0) for g in comp}
    audit["bcc_by_group"] = bcc
    audit["mycosis_fungoides_by_group"] = mf
    print(f"\n  BCC by group            : {bcc}")
    print(f"  Mycosis fungoides group : {mf}")

    # --- 6. write ------------------------------------------------------------
    pd.DataFrame(rows).to_csv(OUT_DIR / "TableS1_Data_Audit.csv", index=False, encoding="utf-8")
    with open(OUT_DIR / "data_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 78)
    verdict = "PASS" if (ok_groups and total_mal == 171 and n_ok == 656 and not bad) else "FAIL"
    print(f"AUDIT VERDICT: {verdict}  (656 readable images, 171 malignant, groups match plan v4)")
    print(f"written: {OUT_DIR / 'data_audit.json'}")
    print(f"written: {OUT_DIR / 'TableS1_Data_Audit.csv'}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
