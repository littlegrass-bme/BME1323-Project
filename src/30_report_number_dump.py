"""30_report_number_dump.py

Dump every number the Chinese progress report needs, straight from the
current 651-sample statistics file, so the prose cannot drift from the data.

Usage: python src/30_report_number_dump.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "outputs" / "ddi" / "tables"
MODELS = ["M1", "M2", "M3a", "M3b", "M4a", "M4b"]
SCOPES = ["Overall", "FST I-II", "FST III-IV", "FST V-VI"]


def main() -> int:
    s = json.loads((T / "stats_results.json").read_text(encoding="utf-8"))
    prov = s["provenance"]
    print("=" * 78)
    print("SAMPLE")
    print("=" * 78)
    print(f"n_images   {prov['n_images']}")
    print(f"n_malignant {prov['n_malignant']}")
    print(f"n_benign    {prov['n_benign']}")
    print(f"strata      {prov['strata']}")

    print("\n" + "=" * 78)
    print("MAIN TABLE (651 cohort): point and 95% CI")
    print("=" * 78)
    for model in MODELS:
        print(f"\n{model}")
        for sc in SCOPES:
            node = s["metrics"][model][sc]
            cells = []
            for k in ("sens", "spec", "f1", "auc", "brier"):
                p = node[k]["point"]
                lo, hi = node[k]["ci95"]
                cells.append(f"{k} {p:.3f} ({lo:.3f}-{hi:.3f})")
            print(f"  {sc:<11} " + "  ".join(cells))

    print("\n" + "=" * 78)
    print("FAIRNESS GAP (FST V-VI minus FST I-II)")
    print("=" * 78)
    print(f"{'Model':<6}{'dSens':>9}{'95% CI':>20}{'raw p':>9}{'Holm p':>9}"
          f"{'cross0':>8}")
    for model in MODELS:
        g = s["gap"][model]
        lo, hi = g["dsens_ci95"]
        cross = (lo < 0 < hi)
        print(f"{model:<6}{g['dsens']:>9.4f}"
              f"{f'[{lo:+.4f},{hi:+.4f}]':>20}"
              f"{g['dsens_p_raw']:>9.4f}{g['dsens_p_holm']:>9.4f}"
              f"{str(cross):>8}")

    print("\ndF1 and dAUC for the same contrast")
    for model in MODELS:
        g = s["gap"][model]
        print(f"  {model:<5} dF1 {g['df1']:+.3f} [{g['df1_ci95'][0]:+.3f},"
              f"{g['df1_ci95'][1]:+.3f}]   dAUC {g['dauc']:+.3f} "
              f"[{g['dauc_ci95'][0]:+.3f},{g['dauc_ci95'][1]:+.3f}] "
              f"p={g['dauc_p_raw']:.4f}")

    print("\n" + "=" * 78)
    print("3-GROUP TESTS (raw and Holm)")
    print("=" * 78)
    for fam, label in (("family2a_sens_3group", "sensitivity"),
                       ("family2b_spec_3group", "specificity")):
        f = s["holm"][fam]
        print(f"\n{label}:")
        for mem in f["members"]:
            print(f"  {mem['test']:<5} raw {mem['p_raw']:.6f}  holm {mem['p_holm']:.6f}")

    print("\n" + "=" * 78)
    print("PAIRED COMPARISONS vs M1")
    print("=" * 78)
    for ch in ("M4a", "M4b"):
        p = s["paired"][ch]
        d = p["delong_overall"]
        mc = p["mcnemar_malignant"]
        b = p["boot"]
        print(f"\n{ch} vs M1")
        print(f"  dAUC {d['diff']:+.4f}  paired DeLong p {d['p']:.3e}")
        print(f"  bootstrap dAUC CI [{b['dauc_ci'][0]:+.4f},{b['dauc_ci'][1]:+.4f}]")
        print(f"  McNemar b/c {mc['b']}/{mc['c']}  p {mc['p']:.3e}")
        print(f"  dF1 {b['df1']:+.4f} [{b['df1_ci'][0]:+.4f},{b['df1_ci'][1]:+.4f}]")
        print(f"  ddSens {b['dd_sens']:+.4f} "
              f"[{b['dd_sens_ci'][0]:+.4f},{b['dd_sens_ci'][1]:+.4f}] "
              f"p {b['dd_sens_p']:.4f}")

    print("\n" + "=" * 78)
    print("RUNTIME")
    print("=" * 78)
    for model in MODELS:
        r = s["runtime"][model]
        gm = r["group_median"]
        print(f"  {model:<5} median " + " ".join(f"{g}={gm[g]:.1f}" for g in gm)
              + f"  KW p={r['overall']['p']:.2e}"
              + f"  rho(MP)={r['spearman_time_vs_megapixel']['rho']:.3f}")

    print("\n" + "=" * 78)
    print("THRESHOLD / COHORT FACTS")
    print("=" * 78)
    man = json.loads((T / "inclusion_manifest.json").read_text(encoding="utf-8"))
    print(f"raw images {man['n_raw']}, included {man['n_included']}, "
          f"excluded {man['n_excluded']}")
    print("  reasons", pd.Series([e["reason"] for e in man["excluded"]]).value_counts().to_dict())
    adj = json.loads((T / "duplicate_adjudication.json").read_text(encoding="utf-8"))
    print(f"adjudication exceedance {adj['per_metric_exceedance']}")

    ss = pd.read_csv(T / "TableS2_Fold_Thresholds.csv")
    print("\ntau stability (651):")
    for _, r in ss.iterrows():
        print(f"  {r['Model']:<5} mean {r['tau mean']:.4f} sd {r['tau SD']:.4f} "
              f"CV {r['tau CV']:.4f}")

    # optional: stage-2 key points if they exist
    kp = ROOT / "outputs/reviewed/ddi/Table8_Key_Point_Inference.csv"
    if kp.exists():
        print("\n" + "=" * 78)
        print("STAGE 2 KEY OPERATING POINTS")
        print("=" * 78)
        df = pd.read_csv(kp)
        print(df.to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
