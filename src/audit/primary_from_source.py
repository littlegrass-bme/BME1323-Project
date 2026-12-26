"""Rebuild the locked six-model DDI and PAD analyses from authorized source data.

Use --check for a read-only prerequisite check. Use --run to create a new
private tree under cache/source_trial and run both cohorts. Raw image names
and row-level artifacts are kept out of the replay summary.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

ROOT = Path(__file__).resolve().parents[2]
TRIAL = ROOT / "cache" / "source_trial"
DDI = ("12_duplicate_adjudication.py", "13_build_inclusion_manifest.py",
       "02_extract_features.py", "03_run_cv.py", "04_stats_analysis.py",
       "14_threshold_alignment_scan.py", "15_key_points_inference.py")
PAD = ("35_padufes_images.py", "36_padufes_dedup.py", "39_padufes_acceptance.py",
       "pad/01_pad_extract_features.py", "pad/02_pad_run_cv.py", "pad/03_pad_stats_analysis.py")
SCRIPT_FILES = (*DDI, *PAD, "thresholds.py")
MODELS = ("M1", "M2", "M3a", "M3b", "M4a", "M4b")
PACKAGES = ("torch", "torchvision", "numpy", "pandas", "scikit-learn", "scipy",
            "statsmodels", "matplotlib", "seaborn", "Pillow", "tabulate")
ARCHIVES = tuple(f"PAD-UFES-20/images/imgs_part_{n}.zip" for n in range(1, 4))

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def read(path):
    return pd.read_csv(path, keep_default_na=False, float_precision="round_trip")


def sha256(path):
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def image_names(meta, key, expected):
    names = meta[key].tolist()
    if (len(names) != expected or len({n.casefold() for n in names}) != expected
            or any(not n or n in (".", "..") or PureWindowsPath(n).name != n
                   or PurePosixPath(n).name != n for n in names)):
        raise ValueError(f"Expected {expected} distinct plain image filenames in {key}")
    return set(names)


def list_archive_images(data, expected_names):
    seen, total_bytes = set(), 0
    for relpath in ARCHIVES:
        with zipfile.ZipFile(data / relpath) as archive:
            for member in archive.infolist():
                if member.is_dir():
                    continue
                name = PurePosixPath(member.filename).name
                if name not in expected_names or name in seen:
                    raise ValueError("PAD archives have an unexpected or duplicate image name")
                seen.add(name)
                total_bytes += member.file_size
    if seen != expected_names:
        raise ValueError("PAD archive image set differs from the metadata")
    return total_bytes


def check(data, compare):
    import torch
    from torchvision.models import ResNet50_Weights, ViT_B_16_Weights

    ddi_meta = read(data / "ddi_data" / "ddi_metadata.csv")
    pad_meta = read(data / "PAD-UFES-20" / "metadata.csv")
    ddi_names = image_names(ddi_meta, "DDI_file", 656)
    pad_names = image_names(pad_meta, "img_id", 2298)
    photos = data / "ddi_data" / "Files_files"
    if not ddi_meta["DDI_ID"].is_unique or any(not (photos / n).is_file() for n in ddi_names):
        raise ValueError("DDI metadata does not map one-to-one to its images")
    pad_bytes = list_archive_images(data, pad_names)
    for name in SCRIPT_FILES:
        if not (ROOT / "src" / name).is_file():
            raise FileNotFoundError(f"Missing study stage src/{name}")
    if compare:
        for name in (
            "outputs/ddi/predictions/inclusion_manifest.csv", "outputs/ddi/predictions/oof_probabilities.csv",
            "outputs/ddi/predictions/inner_oof_probs.csv", "cache/padufes/final_locked_analysis.csv",
            "cache/padufes/final_locked_lesions.csv", "outputs/pad/predictions/pad_oof_lesion_probs.csv",
            "outputs/pad/predictions/pad_oof_image_probs.csv",
        ):
            if not (ROOT / name).is_file():
                raise FileNotFoundError(f"Missing frozen comparison {name}")

    weights_home = Path(torch.hub.get_dir()) / "checkpoints"
    weights = {}
    for estimator in (ResNet50_Weights.DEFAULT, ViT_B_16_Weights.DEFAULT):
        name = estimator.url.rsplit("/", 1)[-1]
        path = weights_home / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing local weight {name}; acquire it before starting the replay")
        weight_hash = sha256(path)
        if not weight_hash.startswith(name.rsplit("-", 1)[-1].split(".", 1)[0]):
            raise ValueError(f"Local weight checksum prefix differs from the published filename: {name}")
        weights[name] = weight_hash

    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    free = shutil.disk_usage(ROOT).free
    info = {
        "versions": {"python": sys.version.split()[0],
                     **{p: importlib.metadata.version(p) for p in PACKAGES}},
        "feature_device": device, "cuda_version": torch.version.cuda,
        "weight_sha256": weights,
        "input_images": {"ddi": len(ddi_names), "pad": len(pad_names)},
        "pad_extract_bytes": pad_bytes, "free_at_check_bytes": free,
    }
    print(json.dumps(info, indent=2), flush=True)
    return info, ddi_names, pad_names


def input_hashes(data, ddi_names):
    paths = ("ddi_data/ddi_metadata.csv", "PAD-UFES-20/metadata.csv", *ARCHIVES)
    hashes = {name: sha256(data / name) for name in paths}
    image_root = data / "ddi_data" / "Files_files"
    image_manifest = hashlib.sha256()
    for name in sorted(ddi_names):
        image_manifest.update(f"{name}\t{sha256(image_root / name)}\n".encode("utf-8"))
    hashes["ddi_data/Files_files"] = image_manifest.hexdigest()
    return hashes


def verify_inputs(data, weights, ddi_names, expected=None):
    """Check all image, metadata and weight digests when a study manifest is available."""
    hashes = input_hashes(data, ddi_names)
    references = []
    if (ROOT / "study.json").is_file():
        references.append(("study.json", json.loads((ROOT / "study.json").read_text(encoding="utf-8"))))
    if expected is not None:
        references.append(("the primary run", expected))
    for label, reference in references:
        for field, current in (("source_sha256", hashes), ("weight_sha256", weights)):
            recorded = reference[field]
            changed = sorted(k for k in set(recorded) | set(current) if recorded.get(k) != current.get(k))
            if changed:
                raise ValueError(f"Digest mismatch against {label} in {field}: {changed}")
        print(f"Source and weight SHA-256 digests match {label}.", flush=True)
    return hashes


def stage_sources(tree, data, names):
    """Bind DDI reads to the authorized folder. Keep all output roots local to the trial."""
    original_hashes = {}
    for name in names:
        target = tree / "src" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        source_bytes = (ROOT / "src" / name).read_bytes()
        original_hashes[f"src/{name}"] = hashlib.sha256(source_bytes).hexdigest()
        source = source_bytes.decode("utf-8-sig")
        # Bind only the DDI input root. The staged scripts' own roots own every output.
        source = source.replace('ROOT / "ddi_data"', f"Path({str(data / 'ddi_data')!r})")
        with target.open("w", encoding="utf-8", newline="") as staged:
            staged.write(source)

    return original_hashes


def prepare(tree, data, pad_names):
    original_hashes = stage_sources(tree, data, SCRIPT_FILES)
    for cohort in ("ddi", "pad"):
        for out in ("tables", "predictions", "figures"):
            (tree / "outputs" / cohort / out).mkdir(parents=True, exist_ok=True)
    (tree / "logs").mkdir()
    images = tree / "cache" / "padufes" / "images"
    images.mkdir(parents=True)
    shutil.copyfile(data / "PAD-UFES-20" / "metadata.csv", images.parent / "metadata.csv")
    seen = set()
    for relpath in ARCHIVES:
        with zipfile.ZipFile(data / relpath) as archive:
            for member in archive.infolist():
                name = PurePosixPath(member.filename).name
                if name in pad_names and not member.is_dir():
                    with archive.open(member) as src, (images / name).open("xb") as dst:
                        shutil.copyfileobj(src, dst)
                    seen.add(name)
    if seen != pad_names:
        raise ValueError("Not all PAD images were extracted into the isolated run")
    return original_hashes


def verify_equal(a, b, name, keys, cols):
    # Preserve row order where it defines folds or feature indexing.
    left = a.set_index(keys, verify_integrity=True)[cols]
    right = b.set_index(keys, verify_integrity=True)[cols]
    pd.testing.assert_frame_equal(left, right, check_dtype=False, check_exact=True, obj=name)
    return len(left)


def overall(labels, scores, pred):
    y = labels.to_numpy(dtype=int)
    positive = y == 1
    d = pred.to_numpy(dtype=int)
    return {"auc": float(roc_auc_score(y, scores)), "accuracy": float((d == y).mean()),
            "sensitivity": float(d[positive].mean()),
            "specificity": float((d[~positive] == 0).mean())}


def subgroup_metrics(rows, label, decision):
    if label == "malignant":
        frame, column, low, high = rows, "skin_tone", 12, 56
    else:
        frame = rows.loc[rows["in_age_analysis"]]
        column, low, high = "age_group", "<50", ">=65"
    group_metrics = {
        group: overall(part[label], part["prob"], part[decision])
        for group, part in frame.groupby(column)
    }
    return {
        "extreme_sensitivity_gap": group_metrics[high]["sensitivity"] - group_metrics[low]["sensitivity"],
        "extreme_specificity_gap": group_metrics[high]["specificity"] - group_metrics[low]["specificity"],
        "worst_group_sensitivity": min(m["sensitivity"] for m in group_metrics.values()),
        "worst_group_specificity": min(m["specificity"] for m in group_metrics.values()),
    }


def prediction_comparison(old, new, key, cols, label, decision, cut):
    old = old.set_index(["model", key], verify_integrity=True).sort_index()
    new = new.set_index(["model", key], verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(old[cols], new[cols], check_dtype=False, check_exact=True)
    if set(old.index.get_level_values("model")) != set(MODELS):
        raise ValueError("Unexpected frozen and replayed model roster")
    result = {}
    for model in MODELS:
        a, b = old.loc[model], new.loc[model]
        prob = b["prob"].sub(a["prob"]).abs()
        base = overall(a[label], a["prob"], a[decision])
        replay = overall(b[label], b["prob"], b[decision])
        base.update(subgroup_metrics(a, label, decision))
        replay.update(subgroup_metrics(b, label, decision))
        result[model] = {
            "rows": len(b), "malignant": int(b[label].sum()), "benign": int(b[label].eq(0).sum()),
            "max_abs_probability_drift": float(prob.max()), "mean_abs_probability_drift": float(prob.mean()),
            "primary_classification_flips": int(b[decision].ne(a[decision]).sum()),
            "max_abs_primary_cut_drift": float(b[cut].sub(a[cut]).abs().max()),
            "frozen_metrics": base, "replay_metrics": replay,
            "metrics_replay_minus_frozen": {k: replay[k] - base[k] for k in base},
        }
    return result


def feature_comparison(tree):
    result = {}
    arrays = ("m1_features.npy", "m2_features.npy", "resnet50_features.npy", "vit_b16_features.npy")
    for cohort, folder, key in (("ddi", "cache", "feature_ids.csv"),
                                ("pad", "cache/padufes/features", "feature_index.csv")):
        old, new = ROOT / folder, tree / folder
        if not all((old / f).is_file() for f in (*arrays, key)):
            continue
        pd.testing.assert_frame_equal(read(old / key), read(new / key), check_exact=True)
        result[cohort] = {}
        for name in arrays:
            a, b = np.load(old / name, mmap_mode="r"), np.load(new / name, mmap_mode="r")
            if a.shape != b.shape:
                raise ValueError(f"{cohort} {name} feature matrix shape differs from frozen")
            result[cohort][name] = {"shape": list(b.shape), "max_abs_feature_drift": float(np.max(np.abs(b - a)))}
    return result


def compare_reviewed_tables(tree):
    candidates = {
        "ddi": ("Table7_Key_Operating_Points.csv", "Table8_Key_Point_Inference.csv"),
        "pad": ("PAD_Table_Key_Operating_Points.csv",),
    }
    result = {}
    for cohort, tables in candidates.items():
        for name in tables:
            reference = ROOT / "outputs" / "reviewed" / cohort / name
            if not reference.is_file():
                continue
            old, new = read(reference), read(tree / "outputs" / cohort / "tables" / name)
            same_layout = old.shape == new.shape and old.columns.equals(new.columns)
            result[name] = {
                "reference_rows": len(old), "replay_rows": len(new),
                "exact_cell_match": bool(same_layout and old.equals(new)),
                "columns_with_differences": ([c for c in old.columns if not old[c].equals(new[c])]
                                             if same_layout else None),
            }
    return result


def compare_pad_image_audit(tree):
    result = {}
    for filename, key in (("image_manifest.csv", "img_id"), ("duplicate_pairs.csv", ["img_a", "img_b"])):
        before = ROOT / "cache" / "padufes" / filename
        if not before.is_file():
            continue
        old = read(before).set_index(key, verify_integrity=True).sort_index()
        new = read(tree / "cache" / "padufes" / filename).set_index(key, verify_integrity=True).sort_index()
        shared = old.index.intersection(new.index)
        diffs = {}
        for col in old.columns.intersection(new.columns):
            a, b = old.loc[shared, col], new.loc[shared, col]
            n = int(a.ne(b).sum())
            if n:
                diffs[col] = {"different_cells": n}
                if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
                    diffs[col]["max_abs_difference"] = float((a.astype(float) - b.astype(float)).abs().max())
        result[filename] = {"frozen_rows": len(old), "replay_rows": len(new), "shared_keys": len(shared),
                            "columns_equal": bool(old.columns.equals(new.columns)), "changed_columns": diffs}
    return result


def reconcile(tree):
    def paired(path):
        return read(ROOT / path), read(tree / path)

    ddi = "outputs/ddi/predictions"
    pad = "outputs/pad/predictions"
    manifest_old, manifest = paired(f"{ddi}/inclusion_manifest.csv")
    manifest_rows = verify_equal(manifest_old, manifest, "DDI inclusion manifest", "DDI_ID",
                                 [c for c in manifest_old.columns if c != "DDI_ID"])
    ddi_in, new_in = paired(f"{ddi}/inner_oof_probs.csv")
    ddi_key = ["model", "outer_fold", "DDI_ID"]
    ddi_inner_rows = verify_equal(
        ddi_in, new_in, "DDI inner split assignments", ddi_key, ["inner_fold", "row_index", "skin_tone", "malignant"]
    )
    a_in = ddi_in.set_index(ddi_key, verify_integrity=True)["p_inner"]
    b_in = new_in.set_index(ddi_key, verify_integrity=True)["p_inner"]

    locked = {}
    for filename, key in (("final_locked_analysis.csv", "img_id"), ("final_locked_lesions.csv", "lesion_key")):
        left, right = paired(f"cache/padufes/{filename}")
        locked[filename] = verify_equal(left, right, f"PAD {filename}", key,
                                        [c for c in left.columns if c != key])
    _, les = paired("cache/padufes/final_locked_lesions.csv")
    age = les.loc[les["in_age_analysis"]]
    inc = manifest.loc[manifest["included"]]
    return {
        "feature_reference_comparison": feature_comparison(tree),
        "reviewed_tables": compare_reviewed_tables(tree),
        "pad_image_audit": compare_pad_image_audit(tree),
        "cohorts": {
            "ddi": {"raw_images": manifest_rows, "analysis_images": len(inc),
                    "malignant_images": int(inc["malignant"].sum()), "benign_images": int((~inc["malignant"]).sum())},
            "pad": {"analysis_images": locked["final_locked_analysis.csv"], "analysis_lesions": len(les),
                    "patients": int(les["patient_id"].nunique()), "malignant_lesions": int(les["label"].sum()),
                    "benign_lesions": int(les["label"].eq(0).sum()), "age_analysis_lesions": len(age),
                    "age_analysis_patients": int(age["patient_id"].nunique())},
            "ddi_by_fst": {
                int(group): {"images": len(part), "benign": int((~part["malignant"]).sum()),
                             "malignant": int(part["malignant"].sum())}
                for group, part in inc.groupby("skin_tone")
            },
            "pad_by_age": {
                group: {"lesions": len(part), "patients": int(part["patient_id"].nunique()),
                        "benign": int(part["label"].eq(0).sum()), "malignant": int(part["label"].sum())}
                for group, part in age.groupby("age_group")
            },
        },
        "exact_inclusion_and_fold_membership": {
            "ddi_manifest_rows": manifest_rows, "ddi_inner_oof_rows": ddi_inner_rows,
            "ddi_max_abs_inner_oof_probability_drift": float((b_in - a_in).abs().max()),
            "pad_locked_rows": locked,
        },
        "ddi_image_oof": prediction_comparison(
            *paired(f"{ddi}/oof_probabilities.csv"), "DDI_ID",
            ["row_index", "skin_tone", "malignant", "outer_fold"], "malignant", "pred_tau80", "tau_fold"
        ),
        "pad_image_oof": prediction_comparison(
            *paired(f"{pad}/pad_oof_image_probs.csv"), "img_id",
            ["patient_id", "lesion_key", "age_group", "in_age_analysis", "label", "outer_fold"],
            "label", "pred_spec80", "tau_spec80"
        ),
        "pad_lesion_oof": prediction_comparison(
            *paired(f"{pad}/pad_oof_lesion_probs.csv"), "lesion_key",
            ["patient_id", "age_group", "in_age_analysis", "n_images", "label", "outer_fold"],
            "label", "pred_spec80", "tau_spec80"
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Validate inputs, packages and local backbone weights.")
    mode.add_argument("--run", action="store_true", help="Run the clean isolated rebuild and frozen comparison.")
    parser.add_argument("--data-root", type=Path, default=ROOT, help="Parent of authorized ddi_data and PAD-UFES-20.")
    parser.add_argument("--rebuild-only", action="store_true",
                        help="Skip comparison when the frozen benchmark files are unavailable.")
    args = parser.parse_args()
    data = args.data_root.resolve()
    info, ddi_names, pad_names = check(data, compare=not args.rebuild_only)
    started = time.perf_counter()
    hashes = verify_inputs(data, info["weight_sha256"], ddi_names)
    times = {"source_sha256": round(time.perf_counter() - started, 3)}
    if args.check:
        return
    if info["free_at_check_bytes"] < info["pad_extract_bytes"] + 512 * 1024 * 1024:
        raise OSError("Not enough free space for PAD image extraction and local analysis outputs")
    TRIAL.mkdir(parents=True, exist_ok=True)
    tree = Path(tempfile.mkdtemp(prefix="primary_", dir=TRIAL))
    print(f"Private run tree {tree.relative_to(ROOT)}", flush=True)

    start = time.perf_counter()
    script_hashes = prepare(tree, data, pad_names)
    times["stage_sources_and_extract_PAD"] = round(time.perf_counter() - start, 3)
    env = os.environ.copy()
    env.update(MPLBACKEND="Agg", MPLCONFIGDIR=str(tree / "mpl"), PYTHONUTF8="1")
    for stage in (*DDI, *PAD):
        start = time.perf_counter()
        log = tree / "logs" / (stage.replace("/", "_") + ".log")
        print(f"Running {stage}", flush=True)
        with log.open("w", encoding="utf-8") as fh:
            proc = subprocess.run([sys.executable, "-X", "utf8", "-B", "-u", str(tree / "src" / stage)],
                                  cwd=tree, env=env, stdout=fh, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(f"{stage} exited {proc.returncode}, see {log.relative_to(ROOT)}")
        times[stage] = round(time.perf_counter() - start, 3)
        print(f"Completed {stage} in {times[stage]} s", flush=True)

    start = time.perf_counter()
    results = {}
    if not args.rebuild_only:
        results = reconcile(tree)
        times["compare_with_frozen"] = round(time.perf_counter() - start, 3)
    evidence = {
        "run_tree": tree.relative_to(ROOT).as_posix(),
        "stage_logs": (tree / "logs").relative_to(ROOT).as_posix(),
        "ddi_main_stats": (tree / "outputs/ddi/tables/stats_results.json").relative_to(ROOT).as_posix(),
        "ddi_key_point_stats": (tree / "outputs/ddi/tables/key_point_inference.json").relative_to(ROOT).as_posix(),
        "pad_main_stats": (tree / "outputs/pad/tables/pad_stats_results.json").relative_to(ROOT).as_posix(),
    }
    summary = {
        **info, "source_sha256": hashes,
        "ddi_image_digest_definition": "SHA-256 of sorted filename, tab, per-image SHA-256, newline records (UTF-8).",
        "source_script_sha256": script_hashes,
        "staged_script_sha256": {f"src/{name}": sha256(tree / "src" / name) for name in SCRIPT_FILES},
        "comparison_scope": "Locked cohorts, main outer out-of-fold predictions, point metrics and "
                            "available reviewed operating-point tables. Per-image timings are remeasured.",
        "step_seconds": times, "total_seconds": round(time.perf_counter() - started, 3),
        "evidence": evidence, **results,
    }
    out = TRIAL / "primary_replay_summary.json"
    out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(out.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
