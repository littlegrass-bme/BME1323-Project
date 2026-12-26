"""Create a deterministic analysis archive or a paper release from an explicit file list."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from reproduce import SCRIPT_FILES, sha256
from verify import verify_run

PROJECT = "bme1323"
FIG = ROOT / "outputs/ieee/figures"
FINAL = ROOT / "deliverables/ieee"


def computation():
    items = ("study.json", "requirements.txt", "requirements-figures.txt", *("src/"+n for n in SCRIPT_FILES))
    return {f: ROOT/f for f in items}


def check_text(name, body):
    text = body.decode("utf-8-sig")
    patterns = (r"(?i)(?<![a-z0-9])[a-z]:[\\/](?:[\w.\\/~-]+)",
                r"/(?:home|Users|mnt|Volumes|opt|var/tmp)/", r"file:///", r"PAT_[0-9]+_[0-9]+", r"(?i)\bDDI[_-]?\d+\.png")
    for pattern in patterns:
        hit = re.search(pattern, text)
        if hit:
            raise ValueError(f"Private identifier or machine path in {name}: {hit[0][:48]}")


def write_zip(target, entries):
    bodies = {}
    for name, src in sorted(entries.items()):
        if name.startswith(("/", "."+"/")) or ".." in Path(name).parts or "\\" in name:
            raise ValueError(name)
        body = src.read_bytes()
        if src.suffix.lower() not in (".pdf", ".cls"):
            check_text(name, body)
        bodies[name] = body
    manifest = {k: hashlib.sha256(v).hexdigest() for k, v in bodies.items()}
    bodies["checksums.json"] = (json.dumps(manifest, indent=2, sort_keys=True)+"\n").encode("utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as z:
        for name, body in bodies.items():
            entry = ZipInfo(PROJECT + "/" + name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, body, compress_type=ZIP_DEFLATED, compresslevel=8)
    with ZipFile(target) as z:
        assert len(z.infolist()) == len(bodies) and z.testzip() is None
        for name, value in manifest.items():
            assert hashlib.sha256(z.read(PROJECT + "/" + name)).hexdigest() == value
    print(len(bodies), "entries,", target.stat().st_size, "bytes, SHA-256", sha256(target))


def release(run):
    entries = computation()
    entries["requirements-windows-cu128.lock"] = ROOT / "requirements-windows-cu128.lock"
    entries["verify.py"] = ROOT / "src/ieee/verify.py"
    entries["README.md"] = ROOT / "src/ieee/README_release.md"
    entries[".gitignore"] = ROOT / "src/ieee/release.gitignore"
    for name in ("ieee/figures.py", "ieee/sheet.py", "ieee/tables.py", "fairness/palette.py"):
        entries["src/" + name] = ROOT / "src" / name
    result = verify_run(run, entries)
    if sha256(result) != sha256(ROOT / "outputs/ieee/results.json"):
        raise ValueError("The displayed aggregate differs from the verified run")
    entries["results/results.json"] = result
    entries["results/figure_atlas.tex"] = ROOT / "outputs/ieee/figure_atlas.tex"
    for table in ("calibration", "empirical_check", "endpoint_counts", "group_calibration",
                  "models", "paired", "planning", "preprocessing", "refits", "threshold_secondary", "thresholds"):
        name = "tables/" + table + ".csv"
        entries["results/" + name] = ROOT / "outputs/ieee" / name
    paper = FINAL / "paper"
    for name in ("main.tex", "IEEEtran.cls", "BME1323_Final_Report_EN.pdf"):
        entries["paper/" + name] = paper / name
    figures = re.findall(r"\\includegraphics\[[^]]*\]\{(figures/[a-z0-9_]+\.pdf)\}",
                         (paper / "main.tex").read_text(encoding="utf-8"))
    if len(figures) != len(set(figures)) or not figures:
        raise ValueError("Check the manuscript figure references")
    for name in figures:
        if sha256(paper / name) != sha256(FIG / Path(name).name):
            raise ValueError(f"Embedded manuscript source is stale: {name}")
        entries["paper/" + name] = paper / name
    return entries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("--run-dir", type=Path, help="Completed run. Omit for an analysis-only test bundle.")
    args = parser.parse_args()
    write_zip(args.target, release(args.run_dir) if args.run_dir else computation())
