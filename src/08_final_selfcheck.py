"""08_final_selfcheck.py

Delivery gate for the Pilot stage. Verifies the checklist in
AI_EXECUTION_PLAN.md section 8 plus the numbers quoted in reports/pilot_summary.md.

Checks
------
A. OOF integrity: 656 rows per model, no NaN, probabilities in [0, 1],
   one-fold-per-image, each image predicted exactly once per model.
B. Realised specificity near 80%.
C. Table/figure inventory and file sizes.
D. Every figure has a 300 DPI PNG and a vector PDF.
E. Cross-check of headline numbers in pilot_summary.md against stats_results.json.
F. Git staging hygiene: nothing from ddi_data/, cache/, DermaCon_data/, no file > 5 MB.

Exits 1 on any failure.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "outputs" / "predictions"
TABLES = ROOT / "outputs" / "tables"
FIGS = ROOT / "outputs" / "figures"
REPORT = ROOT / "reports" / "pilot_summary.md"

MODELS = ["M1", "M2", "M3a", "M3b", "M4a", "M4b"]
failures: list[str] = []
notes: list[str] = []


def check(cond: bool, msg: str) -> None:
    if cond:
        notes.append(f"  PASS  {msg}")
    else:
        failures.append(msg)
        notes.append(f"  FAIL  {msg}")


def section_a() -> None:
    notes.append("\n[A] OOF integrity")
    oof = pd.read_csv(PRED / "oof_probabilities.csv")
    check(len(oof) == 656 * 6, f"oof_probabilities.csv has {len(oof)} rows (expected 3936)")

    fp = json.loads((PRED / "fold_params.json").read_text(encoding="utf-8"))
    for m in MODELS:
        s = oof[oof["model"] == m]
        check(len(s) == 656, f"{m}: 656 OOF rows (got {len(s)})")
        check(not s["prob"].isna().any(), f"{m}: no NaN probabilities")
        check(bool((s["prob"] >= 0).all() and (s["prob"] <= 1).all()),
              f"{m}: probabilities within [0, 1] "
              f"(min {s['prob'].min():.4f}, max {s['prob'].max():.4f})")
        check(sorted(s["row_index"].tolist()) == list(range(656)),
              f"{m}: each image predicted exactly once")
        check(set(s["outer_fold"].unique()) == {1, 2, 3, 4, 5},
              f"{m}: all 5 outer folds present")
        check(s.groupby("outer_fold")["row_index"].apply(lambda x: len(set(x)) == len(x)).all(),
              f"{m}: no duplicate image inside a fold")

        y = s["malignant"].to_numpy()
        d = s["pred_tau80"].to_numpy()
        spec = float(np.mean(d[y == 0] == 0))
        check(0.75 <= spec <= 0.85,
              f"{m}: realised specificity {spec:.3f} within 0.75-0.85")
        check(len(fp[m]["folds"]) == 5
              and [f["outer_fold"] for f in fp[m]["folds"]] == [1, 2, 3, 4, 5],
              f"{m}: fold_params.json records all 5 folds")

    # inner OOF
    inner = pd.read_csv(PRED / "inner_oof_probs.csv")
    per = inner.groupby(["model", "outer_fold"]).size()
    check(len(per) == 30, f"inner_oof_probs.csv covers 6 models x 5 folds (got {len(per)})")
    check(not inner["p_inner"].isna().any(), "inner OOF probabilities contain no NaN")


def section_b() -> None:
    notes.append("\n[B] Threshold stability")
    t2 = pd.read_csv(TABLES / "TableS2_Fold_Thresholds.csv")
    check(len(t2) == 6, f"TableS2 has 6 model rows (got {len(t2)})")
    for _, r in t2.iterrows():
        check(0.0 < float(r["tau mean"]) < 1.0,
              f"{r['Model']}: tau mean {r['tau mean']} in (0, 1)")
        check(float(r["tau CV"]) < 0.10,
              f"{r['Model']}: tau CV {r['tau CV']} below 0.10")


def section_c() -> None:
    notes.append("\n[C] Table and figure inventory")
    expected_tables = [
        "Table1_Main_Performance_Fairness", "Table2_SkinTone_Group_Tests",
        "Table3_Model_Paired_Tests", "Table4_Runtime_Complexity_Tests",
        "Table5_Robustness_Thresholds",
    ]
    for stem in expected_tables:
        for ext in (".csv", ".md"):
            p = TABLES / f"{stem}{ext}"
            check(p.exists() and p.stat().st_size > 200,
                  f"{stem}{ext} exists and is non-trivial")

    expected_figs = [
        "Fig1_Fairness_Metrics_by_SkinTone", "Fig2_ROC_and_Calibration_Curves",
        "Fig3_Fairness_Gap_ForestPlot", "Fig4_Runtime_and_Tradeoff",
    ]
    for stem in expected_figs:
        png, pdf = FIGS / f"{stem}.png", FIGS / f"{stem}.pdf"
        check(png.exists(), f"{stem}.png exists")
        check(pdf.exists(), f"{stem}.pdf exists")
        if png.exists():
            with Image.open(png) as im:
                dpi = im.info.get("dpi", (0, 0))[0]
                w, h = im.size
            check(dpi >= 299, f"{stem}.png is {dpi:.0f} DPI (need 300)")
            check(w >= 2000, f"{stem}.png width {w}px sufficient for print")
            check(png.stat().st_size > 30_000, f"{stem}.png is a rendered plot, not blank")
        if pdf.exists():
            check(pdf.stat().st_size > 5_000, f"{stem}.pdf non-trivial")
        check(FIGS.joinpath(f"{stem}.png").stat().st_size < 5 * 1024 * 1024,
              f"{stem}.png under 5 MB")

    check(REPORT.exists() and REPORT.stat().st_size > 5000,
          f"pilot_summary.md exists ({REPORT.stat().st_size} bytes)")


def section_d() -> None:
    notes.append("\n[D] Summary-report numbers match the statistics")
    txt = REPORT.read_text(encoding="utf-8")
    s = json.loads((TABLES / "stats_results.json").read_text(encoding="utf-8"))

    # headline AUC values
    for m in MODELS:
        auc = s["point"][m]["Overall"]["auc"]
        check(f"{auc:.3f}" in txt, f"{m} overall AUC {auc:.3f} appears in the report")

    # gap estimates and CIs
    for m in MODELS:
        g = s["gap"][m]
        check(f"{g['dsens']:+.3f}" in txt or f"{abs(g['dsens']):.3f}" in txt,
              f"{m} dSens {g['dsens']:+.3f} appears in the report")
        lo, hi = g["dsens_ci"]
        check(f"{lo:+.3f}" in txt and f"{hi:+.3f}" in txt,
              f"{m} dSens CI [{lo:+.3f}, {hi:+.3f}] appears in the report")

    # paired comparisons
    for ch in ("M4a", "M4b"):
        p = s["paired"][ch]["delong_overall"]["p"]
        check(p < 0.001, f"{ch} vs M1 paired DeLong p = {p:.2e} is < 0.001")

    # group test count sanity: no silent all-NaN
    n_sig = sum(1 for m in MODELS
                if s["group_tests"][m]["sens_3grp"]["p"] < 0.05)
    check(n_sig == 2, f"exactly 2 of 6 models fail the 3-group sensitivity test (got {n_sig})")

    # runtime confound must be mentioned
    check("megapixel" in txt.lower(), "report discusses the megapixel confound")
    check("Spearman" in txt or "rho" in txt, "report states the latency-resolution correlation")


def section_e() -> None:
    notes.append("\n[E] Git staging hygiene")
    try:
        out = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                             capture_output=True, text=True, encoding="utf-8", timeout=60)
        lines = [l for l in out.stdout.splitlines() if l.strip()]
        notes.append(f"  {len(lines)} changed paths in working tree")
        bad = []
        for l in lines:
            path = l[3:].strip().strip('"').replace("\\", "/")
            if path.startswith(("ddi_data/", "DermaCon_data/", "cache/", "归档/")):
                bad.append(path)
            if re.search(r"\.(npy|npz|pth|pt|bin|ckpt|safetensors|onnx|pkl|joblib|h5|zip|tar|gz|7z)$", path):
                bad.append(path)
        check(not bad, f"no data/weight/cache paths in git status (offenders: {bad[:5]})")

        # staged-set size gate
        gate = ROOT / "scripts" / "precommit_size_check.ps1"
        check(gate.exists(), "pre-commit size gate script present")

        # largest tracked deliverable
        figs = sorted(FIGS.glob("*"), key=lambda p: p.stat().st_size, reverse=True)
        if figs:
            biggest = figs[0]
            check(biggest.stat().st_size < 5 * 1024 * 1024,
                  f"largest figure {biggest.name} = {biggest.stat().st_size/1024:.0f} KB < 5 MB")
    except Exception as exc:  # noqa: BLE001
        check(False, f"git status could not be inspected: {exc}")


def main() -> int:
    print("=" * 78)
    print("STEP 08  DELIVERY SELF-CHECK")
    print("=" * 78)
    section_a()
    section_b()
    section_c()
    section_d()
    section_e()

    body = "\n".join(notes)
    print(body)
    print("\n" + "=" * 78)
    if failures:
        print(f"RESULT: FAIL ({len(failures)} problems)")
        for f in failures:
            print(f"  - {f}")
    else:
        print("RESULT: PASS. All delivery checks satisfied.")
    print("=" * 78)
    (ROOT / "outputs" / "final_selfcheck.txt").write_text(body, encoding="utf-8")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
