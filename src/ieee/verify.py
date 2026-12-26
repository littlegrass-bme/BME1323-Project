"""Verify the extracted release and, optionally, a completed private replay."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_files(base, hashes):
    for name, signature in hashes.items():
        path = (base / name).resolve()
        if base.resolve() not in path.parents or digest(path) != signature:
            raise ValueError(f"File or checksum mismatch: {name}")
    return len(hashes)


def verify_run(folder, files):
    info = json.loads((folder / "run.json").read_bytes())
    study = json.loads(files["study.json"].read_bytes())
    for key in ("source_sha256", "weight_sha256", "input_images"):
        if info[key] != study[key]:
            raise ValueError(f"Unexpected inputs: {key}")
    if info["seed"] != 42 or digest(files["study.json"]) != info["study_sha256"]:
        raise ValueError("Seed or study.json mismatch")
    scripts = info["scripts"]
    expected_scripts = {name for name in files if name.startswith("src/") and name.endswith(".py")
                        and not name.startswith("src/ieee/") and name != "src/fairness/palette.py"}
    if not scripts or set(scripts) != expected_scripts:
        raise ValueError("Analysis script manifest differs from the release")
    if any(digest(files[name]) != sha for name, sha in scripts.items()):
        raise ValueError("Replay script version differs from release")
    cohorts = {"inner_assignments.csv", "final_locked_analysis.csv", "final_locked_lesions.csv"}
    if set(info["cohort_sha256"]) != cohorts:
        raise ValueError("Unexpected or missing cohort files")
    runfiles = info["output_sha256"]
    found = {p.relative_to(folder).as_posix() for p in (folder / "outputs").rglob("*") if p.is_file()}
    if found != set(runfiles):
        raise ValueError("Actual replay output inventory differs from run.json")
    result = "outputs/summary/results.json"
    required = {result, "outputs/audit/precision.json", "outputs/audit/core_checks.json",
                "outputs/audit/ddi_cutoffs.csv", "outputs/audit/pad_cutoffs.csv",
                "outputs/audit/repeated_splits.csv"}
    if not required.issubset(runfiles):
        raise ValueError("Missing results or analysis evidence in run manifest")
    verify_files(folder, {**scripts, "study.json": info["study_sha256"], **runfiles})
    verify_files(folder / "cache/padufes", info["cohort_sha256"])
    print(f"Replay validated: {len(scripts)} analysis files, {len(info['cohort_sha256'])} cohort files, "
          f"{len(runfiles)} outputs. Device: {info['feature_device']}.")
    return folder / result


def differences(a, b, path=""):
    if type(a) is not type(b):
        yield path + " (type)"
    elif isinstance(a, dict):
        for key in sorted(a.keys() | b.keys()):
            if key not in a or key not in b:
                yield f"{path}/{key} (missing)"
            else:
                yield from differences(a[key], b[key], f"{path}/{key}")
    elif isinstance(a, list):
        if len(a) != len(b):
            yield f"{path} (length)"
        for i, (left, right) in enumerate(zip(a, b)):
            yield from differences(left, right, f"{path}/{i}")
    elif a != b:
        yield f"{path}: {a!r} vs {b!r}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="Private folder containing run.json")
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    hashes = json.loads((base / "checksums.json").read_bytes())
    if not {"study.json", "src/reproduce.py", "verify.py", "results/results.json"}.issubset(hashes):
        raise ValueError("Incomplete release manifest")
    print("Verified", verify_files(base, hashes), "release files.")
    if args.run_dir:
        files = {name: base / name for name in hashes}
        current = verify_run(args.run_dir, files)
        expected = files["results/results.json"]
        if digest(expected) == digest(current):
            print("Aggregate results are byte-identical.")
        else:
            changed = list(differences(json.loads(expected.read_bytes()), json.loads(current.read_bytes())))
            if changed:
                print(*changed[:12], sep="\n")
                raise SystemExit(f"{len(changed)} differing entries (reference vs replay). Check environment and data.")
            print("All JSON values agree. Serialization differs.")


if __name__ == "__main__":
    main()
