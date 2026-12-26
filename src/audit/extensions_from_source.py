"""Rebuild supplementary analyses inside a completed, private primary trial.

Use --data-root as for primary_from_source.py. By default all statistical stages
are run in order. --stage figures additionally regenerates the print assets.
No predictions from the author's project directory are needed.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from filelock import FileLock
from primary_from_source import ROOT, TRIAL, check, sha256, stage_sources, verify_inputs

STAGES = {
    "preprocess": ("05_robustness.py", "40_preprocess_profile.py", "42_preprocess_experiment.py",
                   "44_preprocess_inference.py"),
    "training": ("fairness/02_fairness_aware_training.py", "fairness/03_demographic_and_feature_fusion.py"),
    "tables": ("fairness/05_multithreshold_dual_error.py", "fairness/06_spectrum_ni_holm_unified.py",
               "fairness/07_error_case_analysis.py", "fairness/10_lightweight_addons.py",
               "fairness/11_posthoc_calibration.py"),
    "sensitivity": ("audit/pad_grouped_calibration.py", "audit/pad_age_sensitivity.py"),
    "figures": ("report/build_report_figures.py", "report/build_workflows.py", "report/paper_figures.py"),
}
HELPERS = ("ddi_preprocess.py", "33_padufes_criteria.py", "fairness/common.py", "fairness/palette.py",
           "audit/check_core.py", "audit/rebuild_reviewed.py", "audit/preprocess_replay.py", "report/figure_style.py",
           "report/extension_figures.py", "report/export_figures.py")
SOURCES = (*HELPERS, *(s for steps in STAGES.values() for s in steps))


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def verify_tables(tree):
    """Compare displayed values, leaving full precision in the per-run JSON files."""
    import pandas as pd
    sizes = {}
    for i in (1, 2, 3, "3b", 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14):
        ref = "reviewed/fairness" if i in (1, 2, 5, 8, 9) else "fairness/tables"
        trial = "reviewed/fairness" if i in (1, 2) else "fairness/tables"
        f, = (ROOT / "outputs" / ref).glob(f"Ext_Table{i}_*.csv")
        def read(path):
            return pd.read_csv(path, keep_default_na=False)
        expected, actual = read(f), read(tree / "outputs" / trial / f.name)
        pd.testing.assert_frame_equal(expected, actual, check_exact=True, obj=f.name)
        sizes[f.name] = int(actual.size)
    print("Matched", len(sizes), "tables and", sum(sizes.values()), "displayed cells", flush=True)
    return sizes


def stage_inputs(tree):
    """Map new trial results to the same file layout used by the figures."""
    output, replay = tree / "outputs", tree / "cache/reviewed"
    for rel in ("audit", "reviewed/ddi", "reviewed/pad", "reviewed/fairness", "fairness/predictions", "fairness/tables"):
        (output / rel).mkdir(parents=True, exist_ok=True)
    for rel in ("ddi/predictions/threshold_assignments.csv", "pad/predictions/pad_inner_lesion_probs.csv",
                "pad/predictions/pad_oof_lesion_probs.csv", "pad/predictions/pad_oof_image_probs.csv",
                "fairness/predictions/pad_demo_lesion_oof.csv"):
        dest = replay / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(output / rel, dest)


def export_reviewed(tree):
    tables = tree / "outputs/fairness/tables"
    reviewed = tree / "outputs/reviewed/fairness"
    fusion = read_json(tables / "fair_fusion_results.json")
    holm = read_json(tables / "ext_spectrum_ni_holm_results.json")["demo_fusion_holm"]
    data = {"ddi_demo": fusion["ddi_demo"], "pad_demo": fusion["pad_demo"], "holm": holm}
    (reviewed / "demographic_results.json").write_text(
        json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    shutil.copyfile(tables / "ext_error_analysis.json", reviewed / "ext_error_analysis.json")
    for i in (5, 8, 9):
        src, = tables.glob(f"Ext_Table{i}_*.csv")
        shutil.copyfile(src, reviewed / src.name)
    output = tree / "outputs"
    for dataset, name in (("ddi", "Table7_Key_Operating_Points.csv"), ("ddi", "Table8_Key_Point_Inference.csv"),
                          ("pad", "PAD_Table_Key_Operating_Points.csv")):
        shutil.copyfile(output / dataset / "tables" / name, output / "reviewed" / dataset / name)
    # Recompute the paired M1 contrasts and the four P0–P3 operating rules.
    # No author-only archive or historical predictions are required.
    subprocess.run([sys.executable, "-X", "utf8", "-B", "-c",
                    "import check_core, importlib, preprocess_replay; check_core.main(trial=True); "
                    "preprocess_replay.summarize(importlib.import_module('42_preprocess_experiment'), trial=True)"],
                   cwd=tree / "src/audit", check=True)


def verify_additional_outputs(tree):
    import pandas as pd
    ref, actual = ROOT / "outputs", tree / "outputs"
    name = "reviewed/ddi/preprocess_operating_points.csv"
    pd.testing.assert_frame_equal(pd.read_csv(ref / name), pd.read_csv(actual / name), check_exact=True)
    name = "audit/core_checks.json"
    old, trial = read_json(ref / name), read_json(actual / name)
    for dataset in ("ddi", "pad"):
        published = {k: v for k, v in old[dataset].items() if k != "changed"}
        if trial[dataset] != published:
            raise ValueError(f"Inspect {dataset} counts and direct paired effects in the trial core_checks.json")
    print("Matched 32 preprocessing rows and both five-comparison families against M1.", flush=True)


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--data-root", type=Path, default=ROOT)
    arg.add_argument("--stage", choices=("all", "verify", *STAGES), default="all")
    args = arg.parse_args()
    summary = read_json(TRIAL / "primary_replay_summary.json")
    tree = (ROOT / summary["evidence"]["run_tree"]).resolve()
    if tree.parent != TRIAL.resolve() or not tree.name.startswith("primary_") or not (tree/"logs").is_dir():
        raise ValueError("Run primary_from_source.py --run first")
    data = args.data_root.resolve()
    stages = list(STAGES)[:-1] if args.stage == "all" else [args.stage]
    with FileLock(tree / "extensions.lock", timeout=0):
        if stages == ["verify"]:
            verify_tables(tree)
            verify_additional_outputs(tree)
            return
        for name, expected in summary["staged_script_sha256"].items():
            if sha256(tree / name) != expected:
                raise ValueError(f"Staged source changed: {name}")
        if "preprocess" in stages:
            info, names, _ = check(data, compare=False)
            verify_inputs(data, info["weight_sha256"], names, expected=summary)
        stage_sources(tree, data, SOURCES)
        env = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(tree / "mpl"), PYTHONUTF8="1")
        for stage in stages:
            if stage == "tables":
                stage_inputs(tree)
            times = {}
            for script in STAGES[stage]:
                tick = time.perf_counter()
                dest = tree / "logs" / (script.replace("/", "_") + ".log")
                print("Running", script, flush=True)
                with dest.open("w", encoding="utf-8") as stream:
                    done = subprocess.run([sys.executable, "-X", "utf8", "-B", "-u", str(tree / "src" / script)],
                                          cwd=tree, env=env, stdout=stream, stderr=subprocess.STDOUT)
                if done.returncode:
                    raise RuntimeError(f"See {dest.relative_to(ROOT)}")
                times[script] = round(time.perf_counter() - tick, 2)
                print("Completed", script, times[script], "s", flush=True)
            record = {"seconds": times}
            if stage == "tables":
                export_reviewed(tree)
                record["matched_cells"] = verify_tables(tree)
                verify_additional_outputs(tree)
                record.update(preprocessing_rows=32, paired_effects_vs_m1=10)
            (tree / "logs" / (stage + ".json")).write_text(json.dumps(record, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
