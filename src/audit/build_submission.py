"""Build a deterministic, aggregate-only code and manuscript archive."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

from primary_from_source import ROOT, SCRIPT_FILES
from extensions_from_source import SOURCES

OUT = ROOT / "outputs"
DEL = ROOT / "deliverables"
DEST = DEL / "BME1323_Final_Report_and_Code.zip"
ENTRY = ("audit/primary_from_source.py", "audit/extensions_from_source.py")
ARTICLE = ("main.tex", "IEEEtran.cls", "figures/flow02_validation_EN.pdf",
           "figures/flow03_disparity_EN.pdf", "figures/model_gaps.pdf")
PRIVATE = re.compile(r"(?:\bPAT[_-]?\d+|\bSUB\d{4,}|\b[a-z]:[\\/]|(?:\b|_)DDI_\d+\.jpg\b)", re.I)


def content(files, key, data):
    if key in files:
        raise ValueError(f"Duplicate archive entry {key}")
    if key.endswith((".csv", ".json", ".md", ".py", ".tex", ".txt")):
        text = data.decode("utf-8-sig")
        if PRIVATE.search(text):
            raise ValueError(f"Check for a record identifier or local path in {key}")
        if key.endswith((".csv", ".json")) and re.search(
                r"(?i)\b(?:patient_id|img_id|lesion_key|DDI_ID|DDI_file|subject_id)\b", text):
            raise ValueError(f"Record field in {key}")
        if key.endswith(".json"):
            def invalid(v):
                raise ValueError(f"Invalid JSON value in {key}: {v}")
            json.loads(text, parse_constant=invalid)
    files[key] = data


def gather():
    result = {}
    def add(file, name=None):
        content(result, name or file.relative_to(ROOT).as_posix(), file.read_bytes())
    add(ROOT / "requirements.txt")
    for name in sorted(set(SCRIPT_FILES + SOURCES + ENTRY)):
        add(ROOT / "src" / name)
    for n in (1, 2, 3, "3b", 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14):
        source = OUT / ("reviewed/fairness" if n in (1, 2, 5, 8, 9) else "fairness/tables")
        f, = source.glob(f"Ext_Table{n}_*.csv")
        add(f)
    for name in ("reviewed/fairness/ext_multithreshold_results.json",
                 "reviewed/fairness/demographic_results.json", "reviewed/fairness/ext_error_analysis.json",
                 "reviewed/pad/cohort_reconciliation.json", "reviewed/ddi/preprocess_operating_points.csv",
                 "reviewed/ddi/Table8_Key_Point_Inference.csv", "reviewed/pad/PAD_Table_Key_Operating_Points.csv",
                 "fairness/tables/fair_training_results.json", "fairness/tables/ext_lightweight_addons.json",
                 "fairness/tables/ext_posthoc_calibration.json", "ddi/tables/Table9_Preprocess_Comparison.csv",
                 "ddi/tables/Table10_Preprocess_Paired_Tests_v2.csv",
                 "ddi/tables/Table11_Preprocess_Gap_Paired.csv", "audit/core_checks.json",
                 "audit/pad_age_sensitivity.json", "audit/pad_grouped_calibration.json"):
        add(OUT / name)
    # This field predates the move to per-cohort paths. Normalize it only in the copy.
    ddi_path = "ddi/tables/stats_results.json"
    ddi = json.loads((OUT / ddi_path).read_text(encoding="utf-8"))
    ddi["provenance"]["threshold_rule"]["tau_source"] = "outputs/ddi/predictions/fold_params.json"
    content(result, "outputs/" + ddi_path,
            (json.dumps(ddi, indent=2, allow_nan=False)+"\n").encode())
    # The frozen PAD JSON embeds stale secondary decisions. Keep one current
    # source for those rules without altering its original file on disk.
    pad_path = "pad/tables/pad_stats_results.json"
    pad = json.loads((OUT / pad_path).read_text(encoding="utf-8"))
    del pad["operating_points"]
    content(result, "outputs/" + pad_path,
            (json.dumps(pad, indent=2, allow_nan=False)+"\n").encode())
    # Do not ship the superseded demographic arms from the historical fusion file.
    for filename, keys in [("fair_fusion_results.json", ("ddi_fusion", "pad_fusion")),
                            ("ext_spectrum_ni_holm_results.json", ("ddi_spectrum", "pad_spectrum", "mitigation_holm"))]:
        src = json.loads((OUT / "fairness/tables" / filename).read_text(encoding="utf-8"))
        content(result, "outputs/fairness/tables/" + filename,
                (json.dumps({k: src[k] for k in keys}, indent=2, allow_nan=False)+"\n").encode())
    info = json.loads((OUT / "audit/primary_replay_summary.json").read_text(encoding="utf-8"))
    fields = ("versions", "weight_sha256", "input_images", "source_sha256", "ddi_image_digest_definition")
    cfg = {k:info[k] for k in fields}
    cfg.update(seed=42, outer_folds=5, inner_folds=4, primary_specificity_floor=0.8, paired_replicates=1000,
               preprocessing_replicates=2000, noninferiority_margins=[0.01, 0.02, 0.03])
    content(result, "study.json", (json.dumps(cfg, indent=2)+"\n").encode())
    for name in ARTICLE:
        add(DEL / "paper" / name, "paper/" + name)
    add(DEL / "paper/BME1323_Final_Report_EN.pdf", "BME1323_Final_Report_EN.pdf")
    add(ROOT / "src/audit/README_submission.md", "README.md")
    add(ROOT / "src/audit/check_aggregates.py", "check_aggregates.py")
    manifest = "".join(f"{hashlib.sha256(data).hexdigest()}  {key}\n" for key,data in sorted(result.items()))
    content(result, "SHA256SUMS.txt", manifest.encode())
    return result


def inspect_bundle(unpacked, files):
    """Check the distributed bytes and the paper recompiled in the extracted directory."""
    import fitz
    with zipfile.ZipFile(DEST) as z:
        if sorted(z.namelist()) != sorted(files) or z.testzip():
            raise ValueError("Archive membership or ZIP checksum differs")
        for name, data in files.items():
            if z.read(name) != data or (unpacked / name).read_bytes() != data:
                raise ValueError(f"Archived, extracted and current bytes disagree for {name}")
    pdfs = {}
    for name in files:
        if not name.endswith(".pdf"):
            continue
        with fitz.open(unpacked / name) as doc:
            if doc.embfile_count() or any(page.get_images() for page in doc):
                raise ValueError(f"Check attachments or photos in {name}")
            pdfs[name] = len(doc)
    with fitz.open(unpacked / "main.pdf") as built, fitz.open(unpacked / "BME1323_Final_Report_EN.pdf") as article:
        equal = len(built) == len(article) and all(
            a.get_text() == b.get_text() and a.get_pixmap().digest == b.get_pixmap().digest
            for a, b in zip(built, article))
        if not equal:
            raise ValueError("Recompiled paper does not match the distributed rendering")
    return {"archive": DEST.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256(DEST.read_bytes()).hexdigest(),
            "bytes": DEST.stat().st_size, "entries_checked": len(files), "manifest_entries": len(files)-1,
            "python_files": sum(k.endswith(".py") for k in files),
            "pdfs_without_embedded_files_or_raster_images": pdfs,
            "paper_recompiled_text_and_render_match": equal}


def compare_aggregates(files, tree):
    """Check unrounded published leaves in the new trial, including paired inference."""
    import math

    def visit(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict):
            for key, value in a.items():
                yield from visit(value, b[key], path + (key,))
        elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            for i, (x, y) in enumerate(zip(a, b)):
                yield from visit(x, y, path + (str(i),))
        elif type(a) in (int, float) and type(b) in (int, float):
            error = abs(a - b)
            # The historical PAD training run has tiny Brier score differences.
            brier = "brier" in path or "d_brier" in path
            if not math.isfinite(error) or error > (1e-8 if brier else 2e-11):
                raise ValueError(f"Check {'/'.join(path)}: {a} vs {b}")
            yield error, brier
        elif type(a) != type(b) or a != b:
            raise ValueError("Check " + "/".join(path))

    results = {}
    for name, blob in files.items():
        if not name.startswith("outputs/") or not name.endswith(".json"):
            continue
        expected = json.loads(blob)
        measured = json.loads((tree / name).read_text(encoding="utf-8"))
        for key in ("runtime", "runtime_table"):
            expected.pop(key, None)
        if name.endswith("/core_checks.json"):
            for ds in ("ddi", "pad"):
                del expected[ds]["changed"]  # Only defined relative to the historical archive.
        if name.endswith("/pad_grouped_calibration.json"):
            for rel in expected.pop("inputs_sha256"):
                for base, checks in ((ROOT, json.loads(blob)), (tree, measured)):
                    if hashlib.sha256((base / rel).read_bytes()).hexdigest() != checks["inputs_sha256"][rel]:
                        raise ValueError(f"Stale calibration input digest for {rel}")
        differences = list(visit(expected, measured, (name,)))
        results[name] = dict(numeric_values=len(differences),
                             max_abs_brier=max((e for e, flag in differences if flag), default=0),
                             max_abs_other=max((e for e, flag in differences if not flag), default=0))
    return results


def verify_release(unpacked, files):
    """Author-side verification. The archive itself requires no private reference outputs."""
    import subprocess
    import sys
    import numpy as np
    import pandas as pd
    from primary_from_source import reconcile
    from extensions_from_source import read_json, verify_tables, verify_additional_outputs, STAGES

    result = inspect_bundle(unpacked, files)
    subprocess.run([sys.executable, "-X", "utf8", "-B", "check_aggregates.py"], cwd=unpacked, check=True)
    base = unpacked / "cache/source_trial"
    meta = read_json(base / "primary_replay_summary.json")
    tree = (unpacked / meta["evidence"]["run_tree"]).resolve()
    if tree.parent != base or not tree.name.startswith("primary_"):
        raise ValueError("Expected the extracted archive's own private run")
    manifest = read_json(unpacked / "study.json")
    for key in ("source_sha256", "weight_sha256"):
        if manifest[key] != meta[key]:
            raise ValueError(f"Input mismatch in {key}")
    for name, value in meta["source_script_sha256"].items():
        if hashlib.sha256(files[name]).hexdigest() != value:
            raise ValueError(f"Primary run used different code in {name}")
    for name, value in meta["staged_script_sha256"].items():
        if hashlib.sha256((tree / name).read_bytes()).hexdigest() != value:
            raise ValueError(f"Changed staged primary script {name}")
    for script in SOURCES:
        name = "src/" + script
        source = files[name].decode("utf-8-sig")
        bound = source.replace('ROOT / "ddi_data"', f"Path({str(ROOT / 'ddi_data')!r})")
        if (tree / name).read_bytes() != bound.encode("utf-8"):
            raise ValueError(f"Check the local data root or a changed staged extension script: {name}")
    result.update(run_tree=tree.relative_to(ROOT).as_posix(), primary_seconds=meta["total_seconds"],
                  source_and_weight_digests_match=True, seed=manifest["seed"],
                  primary_stage_sources=len(meta["source_script_sha256"]), extension_stage_sources=len(SOURCES))
    provenance = unpacked / "cache/release_provenance.json"
    if provenance.exists():
        history = read_json(provenance)
        if history["extension_and_final_archive"] != result["sha256"]:
            raise ValueError("Archive digest differs from the release change record")
        result["run_provenance"] = history
    # Compare these two reconstructions separately from the historical scores.
    first = ROOT / read_json(OUT / "audit/primary_replay_summary.json")["evidence"]["run_tree"]
    paired = ("ddi/predictions/oof_probabilities.csv", "ddi/predictions/inner_oof_probs.csv",
              "ddi/predictions/threshold_assignments.csv", "pad/predictions/pad_oof_lesion_probs.csv",
              "pad/predictions/pad_oof_image_probs.csv", "pad/predictions/pad_inner_lesion_probs.csv")
    if first.is_dir() and first.resolve() != tree:
        matches = {name: (first / "outputs" / name).read_bytes() == (tree / "outputs" / name).read_bytes()
                   for name in paired}
        result["two_reconstructions_byte_identical"] = matches
        if not all(matches.values()):
            raise ValueError("Rebuilt prediction files differ between the project and the extracted copy")
    summary = reconcile(tree)
    result["primary_vs_local_freeze"] = {}
    for label in ["ddi_image_oof", "pad_lesion_oof", "pad_image_oof"]:
        models = summary[label].values()
        checks = dict(rows=sum(x["rows"] for x in models),
                      max_abs_probability_drift=max(x["max_abs_probability_drift"] for x in models),
                      primary_flips=sum(x["primary_classification_flips"] for x in models))
        if checks["primary_flips"]:
            raise ValueError(f"Primary decisions changed: {label}")
        result["primary_vs_local_freeze"][label] = checks
    result["feature_differences"] = summary["feature_reference_comparison"]
    result["key_point_tables"] = summary["reviewed_tables"]
    if len(summary["reviewed_tables"]) != 3 or not all(x["exact_cell_match"] for x in summary["reviewed_tables"].values()):
        raise ValueError("Check the reviewed key point tables")
    stages = {k: read_json(tree / "logs" / (k + ".json")) for k in STAGES}
    cells = verify_tables(tree)
    verify_additional_outputs(tree)
    if cells != stages["tables"]["matched_cells"]:
        raise ValueError("Current tables differ from the logged comparison")
    result["extension_stages"] = stages
    result["extended_table_cells"] = sum(cells.values())
    for name in ("Table9_Preprocess_Comparison.csv", "Table10_Preprocess_Paired_Tests_v2.csv",
                 "Table11_Preprocess_Gap_Paired.csv"):
        rel = "outputs/ddi/tables/" + name
        pd.testing.assert_frame_equal(pd.read_csv(unpacked / rel), pd.read_csv(tree / rel), check_exact=True)
    result["preprocess_companion_tables_matched"] = 3
    result["aggregate_comparison"] = compare_aggregates(files, tree)
    result["comparison_scope"] = ("Published JSON fields excluding timings and the two historical change "
                                  "counts. Calibration input hashes checked against each run's own files. "
                                  "Absolute tolerance 1e-8 for Brier scores and 2e-11 for other estimates.")
    fig = tree / "outputs"
    drawings, workflows = (read_json(fig / "audit" / (n + "_checks.json")) for n in ("figure", "workflow"))
    if len(drawings) != 18 or any(v["issues"] for v in drawings.values()):
        raise ValueError("Check the regenerated conference figures")
    if len(workflows) != 6 or any(v["text_intersections"] for v in workflows.values()):
        raise ValueError("Check the regenerated workflows")
    differing = []
    for stem in drawings:
        name = f"report_figures/{stem}.png"
        if (OUT / name).read_bytes() != (fig / name).read_bytes():
            differing.append(stem)
    if any(not stem.startswith("fig12_") for stem in differing):
        raise ValueError(f"Check the rendering changes: {differing}")
    if differing:
        # Figure 12 displays median inference times in two right-aligned table columns.
        from PIL import Image
        name = f"report_figures/{differing[0]}.png"
        with Image.open(OUT / name) as left, Image.open(fig / name) as right:
            width, height = left.size
            y, x = np.where((np.asarray(left) != np.asarray(right)).any(axis=-1))
            if np.any((y < height*.37) | (y > height*.75) |
                      ((abs(x/width-.627) > .022) & (abs(x/width-.828) > .022))):
                raise ValueError("Figure 12 changed outside the timing columns")
    for path in (OUT / "workflows").rglob("*.png"):
        if path.read_bytes() != (fig / "workflows" / path.relative_to(OUT / "workflows")).read_bytes():
            raise ValueError(f"Workflow differs: {path.name}")
    for name in ARTICLE[2:]:
        # Vector creation metadata may vary. Compare rendered pages.
        import fitz
        with fitz.open(unpacked / "paper" / name) as ref, fitz.open(tree / "deliverables/paper" / name) as fresh:
            if fresh[0].get_pixmap(matrix=fitz.Matrix(2, 2)).digest != ref[0].get_pixmap(matrix=fitz.Matrix(2, 2)).digest:
                raise ValueError(f"Check the regenerated paper asset {name}")
    result["graphics"] = dict(english_figures=len(drawings), bilingual_workflows=len(workflows),
                              paper_assets_render_matched=3, png_differences=differing,
                              png_differences_outside_timing_columns=0,
                              explanation="Figure 12 includes inference times remeasured during each run.")
    result["scope"] = ("A fresh same-machine rebuild from authorized data. The comparison against the original "
                       "case-level freeze is performed only by the author, outside the released archive.")
    dest = OUT / "audit/submission_checks.json"
    dest.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    print("Verified", DEST.name, len(cells), "tables,", sum(cells.values()), "displayed cells")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true", help="Write a private pre-release copy under cache.")
    mode.add_argument("--verify-extracted", type=Path, metavar="DIR",
                      help="Verify a completed rebuild and the recompiled main.pdf inside an unpacked release.")
    opts = parser.parse_args()
    files = gather()
    if opts.verify_extracted:
        verify_release(opts.verify_extracted.resolve(), files)
        return
    path = ROOT / "cache/submission_probe.zip" if opts.test else DEST
    path.parent.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for key, data in sorted(files.items()):
            bundle.writestr(zipfile.ZipInfo(key, (2026, 12, 16, 0, 0, 0)), data,
                            compress_type=zipfile.ZIP_DEFLATED, compresslevel=8)
    with zipfile.ZipFile(path) as check:
        assert set(check.namelist()) == set(files) and check.testzip() is None
        assert all(data == check.read(name) for name, data in files.items())
    print(path.name, len(files), "files", path.stat().st_size, "bytes", hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
