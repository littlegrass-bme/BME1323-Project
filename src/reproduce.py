"""Run the BME1323 analyses in a new directory, with authorized inputs supplied at runtime."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath, PureWindowsPath

from pad_images import ARCHIVES, image_index

ROOT = Path(__file__).resolve().parents[1]
DDI = ("12_duplicate_adjudication.py", "13_build_inclusion_manifest.py",
       "02_extract_features.py", "03_run_cv.py")
PAD = ("35_padufes_images.py", "36_padufes_dedup.py", "39_padufes_acceptance.py",
       "pad/01_pad_extract_features.py", "pad/02_pad_run_cv.py")
EXTENSIONS = (
    "audit/check_core.py", "42_preprocess_experiment.py", "44_preprocess_inference.py",
    "audit/preprocess_replay.py", "audit/matched_controls.py", "fairness/11_posthoc_calibration.py",
    "audit/pad_grouped_calibration.py", "audit/pad_age_sensitivity.py",
    "audit/precision.py", "audit/repeated_splits.py", "audit/public_results.py",
)
STAGES = (*DDI, *PAD, *EXTENSIONS)
SCRIPT_FILES = (
    "reproduce.py", "thresholds.py", "pad_folds.py", "pad_images.py", "models.py", "inference.py",
    "image_features.py", "ddi_preprocess.py", "fairness/common.py", "audit/discrete.py", "audit/diagnostics.py",
    "fairness/02_fairness_aware_training.py", "fairness/03_demographic_and_feature_fusion.py", *STAGES,
)
PACKAGES = ("torch", "torchvision", "numpy", "pandas", "scikit-learn", "scipy",
            "Pillow", "opencv-python", "scikit-image")


def read(path):
    import pandas as pd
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


def photo_digest(folder, names):
    digest = hashlib.sha256()
    for name in sorted(names):
        digest.update(f"{name}\t{sha256(folder / name)}\n".encode("utf-8"))
    return digest.hexdigest()


def validate(data):
    import torch
    from torchvision.models import ResNet50_Weights, ViT_B_16_Weights

    study = json.loads((ROOT / "study.json").read_text(encoding="utf-8"))
    paths = ("ddi_data/ddi_metadata.csv", "PAD-UFES-20/metadata.csv", *ARCHIVES)
    source = {k: sha256(data / k) for k in paths}
    ddi_meta = read(data / "ddi_data" / "ddi_metadata.csv")
    pad_meta = read(data / "PAD-UFES-20" / "metadata.csv")
    ddi_names = image_names(ddi_meta, "DDI_file", 656)
    pad_names = image_names(pad_meta, "img_id", 2298)
    photos = data / "ddi_data" / "Files_files"
    if not ddi_meta["DDI_ID"].is_unique or any(not (photos / n).is_file() for n in ddi_names):
        raise ValueError("DDI metadata does not map one-to-one to its images")
    source["ddi_data/Files_files"] = photo_digest(photos, ddi_names)
    if source != study["source_sha256"]:
        raise ValueError("Source data differ from study.json. Check release versions and original file bytes.")
    if study["input_images"] != {"ddi": len(ddi_names), "pad": len(pad_names)}:
        raise ValueError("Image inventory disagrees with study.json")
    if set(image_index(data, os.getpid())) != pad_names:
        raise ValueError("PAD archive members and metadata do not match")
    weights_home = Path(torch.hub.get_dir()) / "checkpoints"
    weights = {}
    for estimator in (ResNet50_Weights.IMAGENET1K_V2, ViT_B_16_Weights.IMAGENET1K_V1):
        name = estimator.url.rsplit("/", 1)[-1]
        path = weights_home / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing local weight {name}; acquire it before starting the replay")
        weights[name] = sha256(path)
    if weights != study["weight_sha256"]:
        raise ValueError("Backbone weights differ from study.json")
    scripts = {"src/" + name: sha256(ROOT / "src" / name) for name in SCRIPT_FILES}
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    info = {
        "versions": {"python": sys.version.split()[0],
                     **{p: importlib.metadata.version(p) for p in PACKAGES}},
        "feature_device": device, "cuda_version": torch.version.cuda,
        "weight_sha256": weights, "study_sha256": sha256(ROOT / "study.json"),
        "input_images": {"ddi": len(ddi_names), "pad": len(pad_names)},
        "source_sha256": source, "scripts": scripts, "seed": 42,
        "pad_images": "streamed from three source archives",
    }
    print("Verified both datasets and both weights.", device, info["versions"], flush=True)
    return info


def prepare(tree, data, scripts):
    # One fresh tree per invocation. No global "most recent run" or rewritten paths.
    tree.mkdir(parents=True, exist_ok=False)
    for name, expected in scripts.items():
        target = tree / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
        if sha256(target) != expected:
            raise ValueError(f"Code changed during staging: {name}")
    shutil.copyfile(ROOT / "study.json", tree / "study.json")
    for cohort in ("ddi", "pad", "fairness"):
        for out in ("tables", "predictions"):
            (tree / "outputs" / cohort / out).mkdir(parents=True)
    (tree / "outputs/audit").mkdir()
    (tree / "logs").mkdir()
    pad = tree / "cache/padufes"
    pad.mkdir(parents=True)
    shutil.copyfile(data / "PAD-UFES-20/metadata.csv", pad / "metadata.csv")


def run(args, info):
    tree = args.run_dir.resolve()
    prepare(tree, args.data_root, info["scripts"])
    env = dict(os.environ, PYTHONUTF8="1", PYTHONHASHSEED="42", BME_DATA_ROOT=str(args.data_root))
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
        env[key] = "1"
    info["seconds"] = {}
    print("Run directory:", tree, flush=True)
    for name in STAGES:
        print("Running", name, flush=True)
        start = time.perf_counter()
        log = tree / "logs" / (name.replace("/", "_") + ".log")
        with log.open("x", encoding="utf-8") as fh:
            result = subprocess.run([sys.executable, "-X", "utf8", "-B", "-u", str(tree / "src" / name)],
                                    cwd=tree, env=env, stdout=fh, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"{name} exited {result.returncode}. See {log}")
        info["seconds"][name] = round(time.perf_counter() - start, 3)
        print("Completed", name, info["seconds"][name], "s", flush=True)
    if any(sha256(tree / name) != expected for name, expected in info["scripts"].items()):
        raise ValueError("Staged source changed during execution")
    if sha256(tree / "study.json") != info["study_sha256"]:
        raise ValueError("Staged study metadata changed during the run")
    info["cohort_sha256"] = {name: sha256(tree / "cache/padufes" / name) for name in (
        "inner_assignments.csv", "final_locked_analysis.csv", "final_locked_lesions.csv")}
    info["output_sha256"] = {p.relative_to(tree).as_posix(): sha256(p)
                             for p in sorted((tree / "outputs").rglob("*")) if p.is_file()}
    (tree / "run.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("All steps passed. Aggregate results:", tree / "outputs/summary/results.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run"))
    parser.add_argument("--data-root", type=Path, required=True, help="Directory containing ddi_data and PAD-UFES-20")
    parser.add_argument("--torch-home", type=Path, help="Torch cache root, with weights in hub/checkpoints")
    parser.add_argument("--run-dir", type=Path, help="New private working directory (required with run)")
    args = parser.parse_args()
    if args.action == "run" and (not args.run_dir or args.run_dir.exists()):
        parser.error("run requires a new --run-dir. Existing runs are never overwritten.")
    if not __debug__:
        parser.error("Study checks require Python assertions. Disable -O and PYTHONOPTIMIZE.")
    args.data_root = args.data_root.resolve()
    if args.torch_home:
        os.environ["TORCH_HOME"] = str(args.torch_home.resolve())
    info = validate(args.data_root)
    if args.action == "run":
        run(args, info)


if __name__ == "__main__":
    main()
