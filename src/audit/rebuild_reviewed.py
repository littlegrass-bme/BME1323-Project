"""Rebuild only audited results, keeping the historical release read-only.

Run from any directory. Individual predictions and refit logs stay under cache.
Each numbered module retains its own statistical contract. This runner selects
the input and output paths, with no editing of old CSVs or model checkpoints.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys

# Small linear fits are faster and repeatable with one BLAS thread.
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

from filelock import FileLock, Timeout
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
OLD = ROOT / "outputs"
NEW = OLD / "reviewed"
CACHE = ROOT / "cache" / "reviewed"
sys.path[:0] = [str(SRC), str(SRC / "fairness")]


def load(path):
    name = Path(path).stem
    spec = importlib.util.spec_from_file_location(name, SRC / path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def run(script, dataset):
    mod = load(script)
    tables = CACHE / dataset / "tables"
    predictions = CACHE / dataset / "predictions"
    if script.startswith("44_"):
        predictions = OLD / dataset / "predictions"
    for name, dest in (("TABLES", tables), ("TAB_DIR", tables),
                       ("PRED", predictions), ("PRED_DIR", predictions)):
        if hasattr(mod, name):
            setattr(mod, name, dest)
    log = CACHE / (Path(script).stem + ".log")
    print(f"Running {script} -> {log}", flush=True)
    with log.open("w", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        if mod.main() not in (None, 0):
            raise RuntimeError(f"{script} failed, see {log}")
    return tables


def publish(tables, filenames):
    dest = NEW / tables.parent.name
    for name in filenames:
        shutil.copyfile(tables / name, dest / name)


def demo():
    table = run("fairness/03_demographic_and_feature_fusion.py", "fairness")
    res = json.loads((table / "fair_fusion_results.json").read_text(encoding="utf-8"))
    # Step 10 consumes the OOF table from step 03. Compare the complete
    # calibration and error summaries before reusing the historical release.
    run("fairness/10_lightweight_addons.py", "fairness")
    for f in table.glob("Ext_Table1[012]_*.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(f), pd.read_csv(OLD / "fairness" / "tables" / f.name))
    uni = load("fairness/06_spectrum_ni_holm_unified.py")
    holm, df = uni.run_demo_fusion_unified(res)
    dest = NEW / "fairness"
    uni.cm.save_csv_md(df, dest, "Ext_Table5_Demographic_Fusion_Unified")
    write_json(dest / "demographic_results.json",
               {"ddi_demo": res["ddi_demo"], "pad_demo": res["pad_demo"], "holm": holm})


def compare_refit(dataset):
    key, file, pred = (("DDI_ID", "oof_probabilities.csv", "pred_tau80")
                       if dataset == "ddi" else ("lesion_key", "pad_oof_lesion_probs.csv", "pred_spec80"))
    def get(folder):
        return pd.read_csv(folder / dataset / "predictions" / file, keep_default_na=False,
                           float_precision="round_trip").set_index(["model", key], verify_integrity=True).sort_index()
    a, b = get(OLD), get(CACHE)
    if not a.index.equals(b.index) or not a.outer_fold.equals(b.outer_fold):
        raise ValueError(f"{dataset}: fitted rows or folds differ from the freeze")
    checks = {}
    for model in a.index.get_level_values(0).unique():
        first, second = a.loc[model], b.loc[model]
        checks[model] = {"max_abs_probability_drift": float(abs(first.prob-second.prob).max()),
                         "primary_flips": int((first[pred] != second[pred]).sum())}
    write_json(NEW / dataset / "refit_check.json", checks)
    if any(x["primary_flips"] or not x["max_abs_probability_drift"] < 1e-4 for x in checks.values()):
        raise ValueError(f"{dataset}: refit differs materially, inspect refit_check.json")


def ddi():
    run("03_run_cv.py", "ddi")
    compare_refit("ddi")
    # No change to the observations or fitted model. Use original OOF scores
    # for paired comparisons so only the threshold rule can change.
    pred = CACHE / "ddi" / "predictions"
    for name in ("oof_probabilities.csv", "inner_oof_probs.csv", "inclusion_manifest.csv"):
        shutil.copyfile(OLD / "ddi" / "predictions" / name, pred / name)
    tables = run("14_threshold_alignment_scan.py", "ddi")
    run("15_key_points_inference.py", "ddi")
    publish(tables, ["Table6_Threshold_Alignment_Scan.csv", "Table7_Key_Operating_Points.csv",
                     "Table8_Key_Point_Inference.csv", "key_point_inference.json", "threshold_scan.json"])


def pad():
    tables = run("pad/02_pad_run_cv.py", "pad")
    compare_refit("pad")
    pred = CACHE / "pad" / "predictions"
    shutil.copyfile(OLD / "pad" / "predictions" / "pad_per_image_runtime.csv", pred / "pad_per_image_runtime.csv")
    run("pad/03_pad_stats_analysis.py", "pad")
    publish(tables, ["PAD_Table_Key_Operating_Points.csv", "PAD_Table_Key_Operating_Points.md",
                     "PAD_Table_Fold_Thresholds.csv"])


def extras():
    """Replay the cached P0–P3 analysis and recalibrate in isolated directories."""
    table = run("44_preprocess_inference.py", "ddi")
    for f in table.glob("Table1[01]_*csv"):
        pd.testing.assert_frame_equal(pd.read_csv(f), pd.read_csv(OLD / "ddi" / "tables" / f.name))
    table = run("fairness/07_error_case_analysis.py", "fairness")
    publish(table, ["ext_error_analysis.json", *[p.name for p in table.glob("Ext_Table[89]_*")]])
    post = load("fairness/11_posthoc_calibration.py")
    temp, temp_df = post.run_temperature_scaling()
    fc, fc_df = post.run_faircal(oof_dir=CACHE / "fairness/predictions")
    for number, actual in ((13, temp_df), (14, fc_df)):
        ref = pd.read_csv(next((OLD / "fairness/tables").glob(f"Ext_Table{number}_*.csv")))
        from io import StringIO
        pd.testing.assert_frame_equal(pd.read_csv(StringIO(actual.to_csv(index=False))), ref)
    write_json(NEW / "fairness" / "posthoc_replay.json", {
        "tables_equal_at_reported_precision": [13, 14],
        "temperature_prediction_flips": sum(v["decision_checks"]["calibrated_vs_raw"] for v in temp.values()),
        "temperature_decisions": {key: v["decision_checks"] for key, v in temp.items()},
        "temperature_max_prob_drift": {key: v["reconstruction_diff"] for key, v in temp.items()},
        "auto_fst": fc["ddi"]["auto_fst"], "auto_age": fc["pad"]["auto_age"]})


def training():
    """Recover corrected auxiliary classifications. Keep primary estimates frozen."""
    table = run("fairness/02_fairness_aware_training.py", "fairness")
    pred = table.parent / "predictions"
    summary = {}
    for dataset, file, key in [("ddi", "ddi_fair_training_oof.csv", "DDI_ID"),
                                ("pad", "pad_fair_training_lesion_oof.csv", "lesion_key")]:
        def get(folder):
            return pd.read_csv(folder / file).set_index(["key", key], verify_integrity=True).sort_index()
        a, b = get(OLD / "fairness" / "predictions"), get(pred)
        if not a.index.equals(b.index):
            raise ValueError("fairness training OOF keys changed")
        summary[dataset] = {col: int(a[col].ne(b[col]).sum())
                            for col in ["pred_spec80", "pred_sens80", "pred_acc"]}
        summary[dataset]["max_abs_probability_drift"] = float(abs(a.prob - b.prob).max())
    write_json(NEW / "fairness" / "training_replay.json", summary)
    if any(s["pred_spec80"] for s in summary.values()):
        raise ValueError("primary fairness training decisions changed")


def thresholds():
    # This step reads only the two replay folders and the fixed DDI OOF.
    load("fairness/05_multithreshold_dual_error.py").main()


def main():
    stages = {"ddi": ddi, "pad": pad, "thresholds": thresholds, "demo": demo, "training": training, "extras": extras}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=[*stages, "all"], default="all")
    stage = parser.parse_args().stage
    for dataset in ("ddi", "pad", "fairness"):
        for folder in (CACHE / dataset / "tables", CACHE / dataset / "predictions", NEW / dataset):
            folder.mkdir(parents=True, exist_ok=True)
    # Every stage writes to the same replay tree. Never mix two refits.
    try:
        with FileLock(CACHE / "rebuild.lock", timeout=0):
            for name, task in stages.items():
                if stage in ("all", name):
                    task()
                    print(f"Completed {name}", flush=True)
    except Timeout as exc:
        raise SystemExit("Another replay is using cache/reviewed. Let it finish first.") from exc


if __name__ == "__main__":
    main()
