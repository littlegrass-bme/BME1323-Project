"""Check protected output hashes and record-identifier release exposure locally."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "归档/audit_20261216/before/baseline_sha256.csv"
PROTECTED = ("outputs/ddi", "outputs/pad", "outputs/fairness", "deliverables/proposal")
REVIEW = ("outputs/reviewed", "outputs/audit")
TEXT_SUFFIXES = {".csv", ".tsv", ".json", ".jsonl", ".md", ".txt", ".html", ".py"}
IDENTIFIER_FIELDS = {"patient_id", "subject_id", "lesion_key", "img_id"}
PATTERNS = {
    "pad_patient_token": re.compile(r"\bPAT[_-]?\d+(?:[|_-][a-z0-9][a-z0-9_.-]*)*\b", re.I),
    "dermacon_subject_token": re.compile(r"\bSUB\d{4,}(?:[|_-][a-z0-9][a-z0-9_.-]*)*\b", re.I),
}
KEY_DEFINITION = re.compile(r"patient_id\s*(?:\+|\|)\s*lesion_id", re.I)
DERMACON_IMAGES = re.compile(r'"[^"\r\n/\\]+\.(?:jpg|jpeg|png)"', re.I)
PRIVATE_REVIEW = re.compile(r"^outputs/reviewed/(?:[^/]+/)*predictions/", re.I)


def git(*args, data=None, optional=False):
    result = subprocess.run(
        ["git", *args], cwd=ROOT, input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
        env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
    )
    if result.returncode and not optional:
        raise RuntimeError(f"git {args[0]} failed with exit {result.returncode}")
    return result.stdout if result.returncode == 0 else None


def matches_root(path, roots):
    return any(path.startswith(root + "/") for root in roots)


def compare_snapshot(root, baseline):
    live = {p.relative_to(root).as_posix(): p for folder in PROTECTED
            for p in (root / folder).rglob("*") if p.is_file()}
    snapshot = {"baseline": baseline.relative_to(root).as_posix(), "directories": list(PROTECTED),
                "report_figures_excluded": True, "current_file_count": len(live)}
    if not baseline.is_file():
        return {**snapshot, "status": "unavailable", "reason": "Local baseline manifest missing",
                "matched_count": None}
    with baseline.open(encoding="utf-8-sig", newline="") as stream:
        before = {}
        for row in csv.DictReader(stream):
            path = PurePosixPath(row["relative_path"].replace("\\", "/")).as_posix()
            if matches_root(path, PROTECTED):
                if path in before:
                    raise ValueError("Duplicate protected path in the baseline manifest")
                before[path] = {"bytes": int(row["bytes"]), "sha256": row["sha256"].lower()}
    changed, read_errors = [], []
    common = sorted(live.keys() & before.keys())
    for path in common:
        try:
            contents = live[path].read_bytes()
        except OSError:
            read_errors.append(path)
            continue
        now = {"bytes": len(contents), "sha256": hashlib.sha256(contents).hexdigest()}
        if before[path] != now:
            changed.append({"path": path, "baseline": before[path], "current": now})
    new = sorted(live.keys() - before.keys())
    missing = sorted(before.keys() - live.keys())
    matched = len(common) - len(changed) - len(read_errors)
    return {**snapshot, "status": "unavailable" if not before else
            ("differences" if changed or read_errors or new or missing else "match"),
            "baseline_file_count": len(before), "matched_count": matched,
            "changed": changed, "missing": missing, "new": new, "unreadable": read_errors}


def staged_paths():
    entries = git("ls-files", "--stage", "-z").decode("utf-8").split("\0")
    staged = {}
    for entry in filter(None, entries):
        description, path = entry.split("\t", 1)
        mode, oid, stage = description.split()
        if stage == "0" and mode != "160000":
            staged[path] = oid
    return staged


def index_text(index):
    sources = {path: oid for path, oid in index.items() if Path(path).suffix.lower() in TEXT_SUFFIXES}
    oids = list(dict.fromkeys(sources.values()))
    if not oids:
        return
    result = git("cat-file", "--batch", data=("\n".join(oids) + "\n").encode("ascii"))
    pos = 0
    blobs = {}
    for oid in oids:
        end = result.index(b"\n", pos)
        header = result[pos:end].split()
        if len(header) != 3 or header[0].decode("ascii") != oid or header[1] != b"blob":
            raise RuntimeError("Could not read the expected index blob")
        n = int(header[2])
        blobs[oid] = result[end + 1:end + 1 + n].decode("utf-8-sig", errors="replace")
        pos = end + n + 2
    for path, oid in sorted(sources.items()):
        yield path, blobs[oid]


def structured_keys(value):
    if isinstance(value, list):
        return sum(structured_keys(record) for record in value)
    if not isinstance(value, dict):
        return 0
    count = 0
    for name, cell in value.items():
        if name == "official_field_diffs":
            # Known DermaCon artifact containing aggregate differences by field.
            continue
        if name.lower() in IDENTIFIER_FIELDS:
            if isinstance(cell, int) and not isinstance(cell, bool):
                count += 1
            elif isinstance(cell, str) and cell.strip() and not KEY_DEFINITION.fullmatch(cell):
                count += 1
        count += structured_keys(cell)
    return count


def identifier_counts(path, text):
    counts = {kind: len(pattern.findall(text)) for kind, pattern in PATTERNS.items()}
    suffix = Path(path).suffix.lower()
    if suffix in {".csv", ".tsv"}:
        rows = csv.reader(io.StringIO(text), delimiter="\t" if suffix == ".tsv" else ",")
        headers = next(rows, [])
        columns = [i for i, key in enumerate(headers) if key.strip().lower() in IDENTIFIER_FIELDS]
        if columns:
            counts["identifier_column_records"] = sum(
                any(i < len(row) and row[i].strip() for i in columns) for row in rows
            )
    if suffix in {".json", ".jsonl"}:
        documents = [text] if suffix == ".json" else list(filter(str.strip, text.splitlines()))
        for document in documents:
            try:
                count = structured_keys(json.loads(document))
            except json.JSONDecodeError:
                counts["unparseable_json"] = counts.get("unparseable_json", 0) + 1
                continue
            counts["structured_identifier_field"] = counts.get("structured_identifier_field", 0) + count
    if path.startswith("outputs/archive/dermacon/"):
        counts["dermacon_image_names"] = len(DERMACON_IMAGES.findall(text))
    return {kind: count for kind, count in counts.items() if count}


def safe_path(path):
    for key in ("pad_patient_token", "dermacon_subject_token"):
        path = PATTERNS[key].sub("[record identifier]", path)
    return path


def scan_release(index):
    historical = [{"path": safe_path(path), "match_counts": counts}
                  for path, text in index_text(index)
                  if (counts := identifier_counts(path, text))]
    paths = set(git("ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *REVIEW)
                .decode("utf-8").split("\0")) - {""}
    risks, unavailable = [], []
    inspected = 0
    for path in sorted(paths):
        if PRIVATE_REVIEW.search(path):
            risks.append({"path": safe_path(path), "match_counts": {"private_prediction_path": 1}})
            continue
        if Path(path).suffix.lower() not in TEXT_SUFFIXES:
            unavailable.append({"path": safe_path(path), "reason": "Outside supported text file types"})
            continue
        try:
            text = (ROOT / path).read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            unavailable.append({"path": safe_path(path), "reason": "Worktree file unreadable or missing"})
            continue
        inspected += 1
        if counts := identifier_counts(path, text):
            risks.append({"path": safe_path(path), "match_counts": counts})
    ignored = set(git("ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--", *REVIEW)
                  .decode("utf-8").split("\0")) - {""}
    return {
        "scope": "Index text scan for tracked artifacts. Worktree text scan for tracked and committable reviewed/audit artifacts.",
        "historical_index_risks": historical,
        "historical_risk_file_count": len(historical),
        "reviewed_audit_candidates": len(paths),
        "reviewed_audit_ignored_files": len(ignored),
        "reviewed_audit_ignored_prediction_files": sum(bool(PRIVATE_REVIEW.search(path)) for path in ignored),
        "reviewed_audit_text_files_checked": inspected,
        "reviewed_audit_risks": risks,
        "reviewed_audit_unchecked": unavailable,
        "limitation": "Pattern/header scan for known and structured identifiers; not a de-identification certification. Binary artifacts, deleted history and external repositories are outside scope.",
    }


def hook_state():
    setting = git("config", "--path", "--get", "core.hooksPath", optional=True)
    resolved = git("rev-parse", "--git-path", "hooks/pre-commit").decode("utf-8").strip()
    path = Path(resolved)
    if not path.is_absolute():
        path = ROOT / path
    try:
        safe_location = path.relative_to(ROOT).as_posix()
    except ValueError:
        safe_location = "configured path outside repository"
    return {"custom_hooks_path_configured": bool(setting and setting.strip()),
            "pre_commit_path": safe_location, "pre_commit_exists": path.is_file(),
            "policy_script_exists": (ROOT / "scripts/precommit_size_check.ps1").is_file()}


def main():
    index = staged_paths()
    snapshot = compare_snapshot(ROOT, BASELINE)
    release = scan_release(index)
    check = {"protected_snapshot": snapshot, "release_exposure": release, "git_hook": hook_state()}
    destination = ROOT / "outputs/audit/release_checks.json"
    destination.write_text(json.dumps(check, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Protected snapshot: {snapshot['status']}; matched {snapshot['matched_count']} / "
          f"{snapshot.get('baseline_file_count', 'unavailable')} baseline files")
    print(f"Identifier risks: {release['historical_risk_file_count']} tracked files; "
          f"{len(release['reviewed_audit_risks'])} in reviewed/audit candidates")
    return int(snapshot["status"] != "match" or bool(release["reviewed_audit_risks"]
                                                    or release["reviewed_audit_unchecked"]))


if __name__ == "__main__":
    sys.exit(main())

