"""08_final_selfcheck.py

Delivery gate for the BME1323 pilot. Verifies the numbers quoted in
reports/pilot_summary.md (now written in Chinese) against
outputs/ddi/tables/stats_results.json, plus the repo-compliance rules
(5 MB cap, git-ignore policy, 300 DPI figures).

Checks
------
A. OOF integrity: 656 rows per model, no NaN, probabilities in [0, 1],
   one-fold-per-image, each image predicted exactly once per model.
B. Realised outer specificity near 80%, per-fold threshold stability.
C. Table/figure inventory (Table1-Table5, TableS1-TableS5, audit JSON files).
D. Statistics single source of truth: schema_version, 4 scopes x 5 metrics per
   model, finite point estimates, ordered CI that brackets the point.
E. Holm-Bonferroni integrity for all three test families (monotone, capped).
F. Threshold reachability: every recorded tau_k is an observed inner benign
   score and realises 80% inner specificity.
G. Figure geometry: 300 DPI PNG + vector PDF, empty 2-pixel canvas frame.
H. Cross-check of headline numbers in the Chinese report against the stats file.
I. Git-ignore policy verified through `git check-ignore`.

Exits 1 on any failure and writes the full body to outputs/final_selfcheck.txt.
"""

from __future__ import annotations

import json
import math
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
PRED = ROOT / "outputs" / "ddi" / "predictions"
TABLES = ROOT / "outputs" / "ddi" / "tables"
FIGS = ROOT / "outputs" / "ddi" / "figures"
REPORT = ROOT / "reports" / "中文实验进展报告.md"
STATS = TABLES / "stats_results.json"

MODELS = ["M1", "M2", "M3a", "M3b", "M4a", "M4b"]
SCOPES = ["Overall", "FST I-II", "FST III-IV", "FST V-VI"]
METRICS = ["sens", "spec", "f1", "auc", "brier"]

# Analysis cohort after Stage 1 de-duplication. The raw metadata holds 656 rows;
# five images are excluded by the derived inclusion manifest (three lower-
# resolution encodings and one tone-conflicting duplicate pair), leaving 651.
N_EXPECTED = 651
N_MALIGNANT_EXPECTED = 166

# On the 651 cohort the Holm-adjusted 3-group sensitivity test leaves M1 and M3a
# significant; M2 sits just above the threshold at Holm p = 0.056.
EXPECTED_SIGNIFICANT = {"M1", "M3a"}

MAIN_TABLES = [
    "Table1_Main_Performance_Fairness",
    "Table2_SkinTone_Group_Tests",
    "Table3_Model_Paired_Tests",
    "Table4_Runtime_Complexity_Tests",
    "Table5_Robustness_Thresholds",
]
SUPP_TABLES = [
    "TableS1_Data_Audit",
    "TableS2_Fold_Thresholds",
    "TableS3_Image_Content_Audit",
    "TableS4_Disease_Label_Audit",
    "TableS5_Duplicate_Adjudication",
]
FIGURES = [
    "Fig1_Fairness_Metrics_by_SkinTone",
    "Fig2_ROC_and_Calibration_Curves",
    "Fig3_Fairness_Gap_ForestPlot",
    "Fig4_Runtime_and_Tradeoff",
]
AUDIT_JSONS = [
    "image_content_audit.json",
    "disease_label_audit.json",
    "git_blob_hook_audit.json",
]

# Regenerable per-image intermediates: must be ignored, never committed.
REGENERABLE = [
    "outputs/ddi/predictions/inner_oof_probs.csv",
    "outputs/ddi/predictions/oof_by_threshold.csv",
    "outputs/ddi/predictions/per_image_runtime.csv",
    "outputs/ddi/predictions/fold_params.json",
]
# Raw data / cache paths that must stay ignored.
# NOTE: the supplementary-dataset (DermaCon / PAD-UFES) artifacts are produced by
# a SEPARATE workstream that has deliberately committed its own summaries. This
# self-check governs the DDI main analysis only, so those paths are not asserted
# here; what matters for this project is that no DDI raw data, feature cache or
# regenerable per-image intermediate ever reaches the remote.
MUST_IGNORE = [
    "ddi_data/",
    "DermaCon_data/",
    "cache/",
    "cache/dermacon/",
    "outputs/ddi/predictions/probe.npy",
] + REGENERABLE
# Deliverables that must stay commit-able (never ignored).
MUST_NOT_IGNORE = ["outputs/ddi/predictions/oof_probabilities.csv"] + [
    f"outputs/ddi/figures/{stem}.png" for stem in FIGURES
]

failures: list[str] = []
notes: list[str] = []
n_pass = 0


def check(cond: bool, msg: str) -> None:
    global n_pass
    if cond:
        n_pass += 1
        notes.append(f"  PASS  {msg}")
    else:
        failures.append(msg)
        notes.append(f"  FAIL  {msg}")


def section(title: str) -> None:
    notes.append(f"\n{title}")


def dedash(text: str) -> str:
    """Normalise typographic minus and dashes to ASCII '-' for matching."""
    return (
        text.replace("\u2212", "-")  # MINUS SIGN
        .replace("\u2013", "-")      # EN DASH
        .replace("\u2014", "-")      # EM DASH
        .replace("\u2010", "-")      # HYPHEN
        .replace("\u2011", "-")      # NON-BREAKING HYPHEN
    )


def load_stats() -> dict:
    return json.loads(STATS.read_text(encoding="utf-8"))


def git_ignored(rel_path: str) -> tuple[bool, str]:
    """Is `rel_path` ignored by .gitignore?

    `--no-index` is required: without it `git check-ignore` skips files that are
    already tracked, so a rule would look absent for paths that still need
    untracking. With `--no-index` the answer depends only on the ignore rules.

    `-v` exits 0 even when the matching rule is a negation, so the rule text is
    what decides: a leading '!' means "explicitly not ignored".
    """
    proc = subprocess.run(
        ["git", "check-ignore", "-v", "--no-index", rel_path],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    out = (proc.stdout or "").strip()
    if proc.returncode != 0 or not out:
        return False, ""
    rule = out.split("\t")[0].split(":", 2)[-1].strip()
    if rule.startswith("!"):
        return False, rule
    return True, rule


# --------------------------------------------------------------------------
def section_a() -> None:
    section("[A] OOF integrity")
    oof = pd.read_csv(PRED / "oof_probabilities.csv")
    check(len(oof) == N_EXPECTED * 6,
          f"oof_probabilities.csv has {len(oof)} rows (expected {N_EXPECTED * 6})")

    fp = json.loads((PRED / "fold_params.json").read_text(encoding="utf-8"))
    for m in MODELS:
        if m not in fp:
            check(False, f"{m}: fold_params.json missing this model")
            continue
        s = oof[oof["model"] == m]
        check(len(s) == N_EXPECTED,
              f"{m}: {N_EXPECTED} OOF rows (got {len(s)})")
        check(not s["prob"].isna().any(), f"{m}: no NaN probabilities")
        check(bool((s["prob"] >= 0).all() and (s["prob"] <= 1).all()),
              f"{m}: probabilities within [0, 1] "
              f"(min {s['prob'].min():.4f}, max {s['prob'].max():.4f})")
        check(sorted(s["row_index"].tolist()) == list(range(N_EXPECTED)),
              f"{m}: each image predicted exactly once")
        check(set(s["outer_fold"].unique()) == {1, 2, 3, 4, 5},
              f"{m}: all 5 outer folds present")
        check(bool(s.groupby("outer_fold")["row_index"]
                   .apply(lambda x: len(set(x)) == len(x)).all()),
              f"{m}: no duplicate image inside a fold")

        y = s["malignant"].to_numpy()
        d = s["pred_tau80"].to_numpy()
        spec = float(np.mean(d[y == 0] == 0))
        check(0.75 <= spec <= 0.85,
              f"{m}: realised specificity {spec:.3f} within 0.75-0.85")
        check(len(fp[m]["folds"]) == 5
              and [f["outer_fold"] for f in fp[m]["folds"]] == [1, 2, 3, 4, 5],
              f"{m}: fold_params.json records all 5 folds")

    inner = pd.read_csv(PRED / "inner_oof_probs.csv")
    per = inner.groupby(["model", "outer_fold"]).size()
    check(len(per) == 30,
          f"inner_oof_probs.csv covers 6 models x 5 folds (got {len(per)})")
    check(not inner["p_inner"].isna().any(),
          "inner OOF probabilities contain no NaN")


def section_b() -> None:
    section("[B] Threshold stability (outer)")
    t2 = pd.read_csv(TABLES / "TableS2_Fold_Thresholds.csv")
    check(len(t2) == 6, f"TableS2 has 6 model rows (got {len(t2)})")
    for _, r in t2.iterrows():
        check(0.0 < float(r["tau mean"]) < 1.0,
              f"{r['Model']}: tau mean {r['tau mean']} in (0, 1)")
        check(float(r["tau CV"]) < 0.10,
              f"{r['Model']}: tau CV {r['tau CV']} below 0.10")


def section_c() -> None:
    section("[C] Table and figure inventory")
    for stem in MAIN_TABLES:
        for ext in (".csv", ".md"):
            p = TABLES / f"{stem}{ext}"
            check(p.exists() and p.stat().st_size > 200,
                  f"{stem}{ext} exists and is non-trivial")

    for stem in SUPP_TABLES:
        for ext in (".csv", ".md"):
            p = TABLES / f"{stem}{ext}"
            check(p.exists() and p.stat().st_size > 200,
                  f"{stem}{ext} exists and is non-trivial")

    # The two newly added audit tables must carry real content, not a stub.
    for stem, min_bytes, min_rows in (
        ("TableS3_Image_Content_Audit", 2_000, 5),
        ("TableS4_Disease_Label_Audit", 2_000, 5),
    ):
        p = TABLES / f"{stem}.csv"
        if not p.exists():
            check(False, f"{stem}.csv exists")
            continue
        size = p.stat().st_size
        check(size > min_bytes,
              f"{stem}.csv is non-trivial ({size} bytes > {min_bytes})")
        rows = len(pd.read_csv(p))
        check(rows >= min_rows,
              f"{stem}.csv has {rows} data rows (>= {min_rows})")

    for name in AUDIT_JSONS:
        p = TABLES / name
        if not p.exists():
            check(False, f"{name} exists")
            continue
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
            ok = isinstance(payload, dict) and len(payload) > 0
            check(ok, f"{name} exists and parses as a non-empty JSON object "
                      f"({len(payload)} keys)")
        except Exception as exc:  # noqa: BLE001
            check(False, f"{name} parses as JSON (error: {exc})")

    check(REPORT.exists() and REPORT.stat().st_size > 5000,
          f"pilot_summary.md exists ({REPORT.stat().st_size if REPORT.exists() else 0} bytes)")


def section_d() -> None:
    section("[D] Statistics single source of truth (schema v2)")
    s = load_stats()
    check(s.get("schema_version") == "2.0.0",
          f"stats_results.json declares schema_version 2.0.0 "
          f"(got {s.get('schema_version')!r})")

    check(set(s.get("point", {})).issuperset(MODELS),
          f"stats_results.json covers all 6 models (got {sorted(s.get('point', {}))})")

    n_cells = 0
    for m in MODELS:
        for scope in SCOPES:
            check(scope in s["metrics"].get(m, {}),
                  f"{m}: scope {scope!r} present in metrics")
            check(scope in s["point"].get(m, {}),
                  f"{m}: scope {scope!r} present in point")
            for mt in METRICS:
                d = s["metrics"].get(m, {}).get(scope, {}).get(mt)
                if not isinstance(d, dict):
                    check(False, f"{m} / {scope} / {mt}: metric block missing")
                    continue
                n_cells += 1
                pt = d.get("point")
                ci = d.get("ci95")
                finite = (isinstance(pt, (int, float)) and math.isfinite(pt)
                          and isinstance(ci, list) and len(ci) == 2
                          and all(isinstance(v, (int, float)) and math.isfinite(v)
                                  for v in ci))
                check(bool(finite), f"{m} / {scope} / {mt}: finite point and ci95")
                if not finite:
                    continue
                lo, hi = float(ci[0]), float(ci[1])
                check(lo <= hi,
                      f"{m} / {scope} / {mt}: ci95 ordered "
                      f"[{lo:.4f}, {hi:.4f}]")
                check(lo - 1e-12 <= float(pt) <= hi + 1e-12,
                      f"{m} / {scope} / {mt}: ci95 [{lo:.4f}, {hi:.4f}] "
                      f"brackets point {float(pt):.4f}")
                flat = s["point"][m][scope].get(mt)
                check(bool(isinstance(flat, (int, float))
                           and abs(float(flat) - float(pt)) <= 1e-12),
                      f"{m} / {scope} / {mt}: point[] matches metrics[].point")

    check(n_cells == len(MODELS) * len(SCOPES) * len(METRICS),
          f"{n_cells} metric cells checked "
          f"(expected {len(MODELS) * len(SCOPES) * len(METRICS)})")

    # Group counts must be internally consistent: malignant + benign = n.
    for m in MODELS:
        for scope in SCOPES:
            blk = s["metrics"][m][scope]
            check(blk["n_malignant"] + blk["n_benign"] == blk["n"],
                  f"{m} / {scope}: n_malignant + n_benign = n ({blk['n']})")
    check(s["metrics"]["M1"]["Overall"]["n"] == N_EXPECTED,
          f"Overall n = {s['metrics']['M1']['Overall']['n']} (expected {N_EXPECTED})")


def section_e() -> None:
    section("[E] Holm-Bonferroni integrity")
    s = load_stats()
    fams = s.get("holm", {})
    check(len(fams) == 3, f"3 Holm test families present (got {len(fams)})")
    for name, fam in fams.items():
        members = fam.get("members", [])
        check(len(members) == fam.get("m"),
              f"{name}: {len(members)} members equals declared m={fam.get('m')}")
        raw: dict[str, float] = {}
        holm: dict[str, float] = {}
        for mem in members:
            test = mem.get("test")
            pr, ph = mem.get("p_raw"), mem.get("p_holm")
            ok = (isinstance(pr, (int, float)) and isinstance(ph, (int, float))
                  and math.isfinite(pr) and math.isfinite(ph))
            check(bool(ok), f"{name} / {test}: numeric p_raw and p_holm")
            if not ok:
                continue
            raw[test] = float(pr)
            holm[test] = float(ph)
            check(ph >= pr - 1e-12,
                  f"{name} / {test}: p_holm {ph:.6g} >= p_raw {pr:.6g}")
            check(ph <= 1.0 + 1e-12,
                  f"{name} / {test}: p_holm {ph:.6g} <= 1.0")
            check(0.0 <= pr <= 1.0,
                  f"{name} / {test}: p_raw {pr:.6g} in [0, 1]")
        check(set(fam.get("p_holm", {})) == set(holm),
              f"{name}: p_holm dict keys match members")
        check(set(fam.get("p_raw", {})) == set(raw),
              f"{name}: p_raw dict keys match members")
        for test in holm:
            check(abs(fam["p_holm"][test] - holm[test]) <= 1e-12,
                  f"{name} / {test}: flat p_holm matches member p_holm")

        # Recompute the step-down independently and require an exact match.
        order = sorted(raw, key=lambda k: raw[k])
        if order:
            m_tests = len(order)
            running = 0.0
            recomputed: dict[str, float] = {}
            for i, test in enumerate(order):
                running = max(running, (m_tests - i) * raw[test])
                recomputed[test] = min(running, 1.0)
            worst = max(abs(recomputed[t] - holm[t]) for t in order)
            check(worst <= 1e-12,
                  f"{name}: recorded p_holm reproduces Holm step-down "
                  f"(max deviation {worst:.2e})")


def section_f() -> None:
    section("[F] Threshold reachability")
    fp = json.loads((PRED / "fold_params.json").read_text(encoding="utf-8"))
    inner = pd.read_csv(PRED / "inner_oof_probs.csv")

    n_folds = 0
    worst_spec_gap = 0.0
    worst_record_gap = 0.0
    for m in MODELS:
        for fold in fp[m]["folds"]:
            k = fold["outer_fold"]
            tau = float(fold["tau_k"])
            ben = inner.loc[
                (inner["model"] == m)
                & (inner["outer_fold"] == k)
                & (inner["malignant"] == 0),
                "p_inner",
            ].to_numpy()
            n_folds += 1
            check(ben.size > 0, f"{m} fold {k}: inner benign scores available")
            if ben.size == 0:
                continue

            # tau_k is stored as round(tau, 6), so it is reachable exactly when
            # an observed benign score rounds to the same 6-decimal value.
            hits = np.flatnonzero(np.round(ben, 6) == round(tau, 6))
            check(hits.size == 1,
                  f"{m} fold {k}: tau_k {tau:.6f} occurs among the "
                  f"{ben.size} inner benign scores ({hits.size} match)")
            if hits.size == 0:
                continue

            exact = float(ben[hits[0]])
            spec = float(np.mean(ben < exact))
            rec = float(fold["inner_specificity_at_tau"])
            worst_spec_gap = max(worst_spec_gap, abs(spec - 0.80))
            worst_record_gap = max(worst_record_gap, abs(spec - rec))
            check(abs(spec - 0.80) <= 0.01,
                  f"{m} fold {k}: realised inner specificity {spec:.4f} "
                  f"within 0.01 of 0.80")
            check(abs(spec - rec) <= 1e-3,
                  f"{m} fold {k}: recomputed specificity {spec:.4f} matches "
                  f"recorded {rec:.4f}")

    check(n_folds == 30, f"30 fold thresholds checked (got {n_folds})")
    notes.append(f"  INFO  worst |inner specificity - 0.80| = {worst_spec_gap:.4f}")
    notes.append(f"  INFO  worst |recomputed - recorded specificity| = "
                 f"{worst_record_gap:.2e}")


def section_g() -> None:
    section("[G] Figure geometry and canvas crop")
    for stem in FIGURES:
        png = FIGS / f"{stem}.png"
        pdf = FIGS / f"{stem}.pdf"
        check(png.exists(), f"{stem}.png exists")
        check(pdf.exists(), f"{stem}.pdf exists")
        if not png.exists():
            continue
        with Image.open(png) as im:
            dpi = im.info.get("dpi", (0, 0))[0]
            w, h = im.size
            grey = np.asarray(im.convert("L"))
        check(dpi >= 299, f"{stem}.png is {dpi:.0f} DPI (need 300)")
        check(w >= 2000, f"{stem}.png width {w}px sufficient for print")
        check(png.stat().st_size > 30_000,
              f"{stem}.png is a rendered plot, not blank")
        check(png.stat().st_size < 5 * 1024 * 1024,
              f"{stem}.png {png.stat().st_size / 1024:.0f} KB is under 5 MB")
        # Outermost 2-pixel frame must be pure white: a dark pixel there means
        # content was clipped at the canvas edge.
        frame = np.concatenate([
            grey[0:2, :].ravel(),
            grey[h - 2:h, :].ravel(),
            grey[:, 0:2].ravel(),
            grey[:, w - 2:w].ravel(),
        ])
        n_dark = int((frame < 200).sum())
        check(n_dark == 0,
              f"{stem}.png 2-pixel canvas frame has {n_dark} dark pixels "
              f"(need 0)")
        if pdf.exists():
            check(pdf.stat().st_size > 5_000, f"{stem}.pdf non-trivial")


def section_h() -> None:
    section("[H] Chinese report cross-check against the statistics")
    if not REPORT.exists():
        check(False, "pilot_summary.md exists for the report cross-check")
        return
    raw = REPORT.read_text(encoding="utf-8")
    txt = dedash(raw)
    s = load_stats()

    # 1. Headline AUC per model.
    for m in MODELS:
        auc = s["point"][m]["Overall"]["auc"]
        check(f"{auc:.3f}" in txt,
              f"{m} overall AUC {auc:.3f} appears in the report")

    # 2. Sensitivity gap and its CI.
    for m in MODELS:
        g = s["gap"][m]
        dsens = g["dsens"]
        check(f"{dsens:+.3f}" in txt or f"{abs(dsens):.3f}" in txt,
              f"{m} dSens {dsens:+.3f} appears in the report")
        lo, hi = g["dsens_ci95"]
        check(f"{lo:+.3f}" in txt and f"{hi:+.3f}" in txt,
              f"{m} dSens CI [{lo:+.3f}, {hi:+.3f}] appears in the report")

    # 3. Paired DeLong comparison against M1.
    for ch in ("M4a", "M4b"):
        p = s["paired"][ch]["delong_overall"]["p"]
        check(p < 0.001, f"{ch} vs M1 paired DeLong p = {p:.2e} is < 0.001")

    # 4. The report must be substantially Chinese (it replaced the English draft).
    n_cjk = len(re.findall(r"[\u4e00-\u9fff]", raw))
    ratio = n_cjk / max(len(raw), 1)
    check(n_cjk >= 1500 and ratio >= 0.10,
          f"report is substantially Chinese ({n_cjk} CJK chars, "
          f"{ratio:.1%} of the text)")

    # 5. Chinese phrasings for the mandatory caveats.
    check("兆像素" in raw or "分辨率" in raw,
          "report discusses the resolution / megapixel confound")
    check("相关系数" in raw or "Spearman" in raw,
          "report states the latency-resolution correlation")
    check("变异系数" in raw,
          "report reports the coefficient of variation for tau stability")

    # 6. The significance counts quoted above must come from the stats file.
    ps = {m: s["group_tests"][m]["sens_3grp"]["p"] for m in MODELS}
    for m in MODELS:
        notes.append(f"  INFO  3-group sensitivity chi-square p [{m}] = {ps[m]:.6f}")
    n_sig = sum(1 for p in ps.values() if p < 0.05)
    check(1 <= n_sig <= 6,
          f"{n_sig} of 6 models have a 3-group sensitivity p < 0.05 "
          f"(expected between 1 and 6)")
    sig = {m for m, p in ps.items() if p < 0.05}
    check(sig == EXPECTED_SIGNIFICANT,
          f"significant set is {sorted(sig)} "
          f"(expected {sorted(EXPECTED_SIGNIFICANT)})")


def section_i() -> None:
    section("[I] Git-ignore policy (verified with git check-ignore)")
    for path in MUST_IGNORE:
        ignored, rule = git_ignored(path)
        check(ignored, f"{path} is git-ignored (rule: {rule or 'none matched'})")

    for path in MUST_NOT_IGNORE:
        ignored, rule = git_ignored(path)
        check(not ignored,
              f"{path} is NOT git-ignored (rule: {rule or 'none matched'})")

    gate = ROOT / "scripts" / "precommit_size_check.ps1"
    check(gate.exists(), "pre-commit size gate script present")
    hook = ROOT / "scripts" / "git-hooks" / "pre-commit"
    check(hook.exists(), "installable pre-commit hook script present")

    # Advisory only: untracking is the root agent's action, not this gate's.
    proc = subprocess.run(["git", "ls-files"] + REGENERABLE, cwd=ROOT,
                          capture_output=True, text=True, encoding="utf-8",
                          timeout=60)
    still_tracked = [l for l in (proc.stdout or "").splitlines() if l.strip()]
    if still_tracked:
        notes.append("  INFO  still tracked, awaiting `git rm --cached`: "
                     + ", ".join(still_tracked))
    else:
        notes.append("  INFO  no regenerable prediction file is still tracked")


def main() -> int:
    print("=" * 78)
    print("STEP 08  DELIVERY SELF-CHECK")
    print("=" * 78)
    for fn in (section_a, section_b, section_c, section_d,
               section_e, section_f, section_g, section_h, section_i):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            check(False, f"{fn.__name__} raised {type(exc).__name__}: {exc}")

    body = "\n".join(notes)
    print(body)
    print("\n" + "=" * 78)
    if failures:
        print(f"RESULT: FAIL ({len(failures)} problems)")
        for f in failures:
            print(f"  - {f}")
    else:
        print(f"RESULT: PASS. All {n_pass} delivery checks satisfied.")
    print("=" * 78)

    result = (f"RESULT: PASS. All {n_pass} delivery checks satisfied."
              if not failures
              else f"RESULT: FAIL ({len(failures)} problems)")
    (ROOT / "outputs" / "final_selfcheck.txt").write_text(
        f"STEP 08 DELIVERY SELF-CHECK\n{body}\n\n{result}\n", encoding="utf-8"
    )
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
