"""Inventory current source and output trees. Do not move or replace study data.

The flat-directory migration is complete. The historical map output_layout.json
uses pre-migration paths and remains available for interpreting old logs.
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
BEFORE = ROOT / "归档/audit_20261216/before"
AUDIT = OUT / "audit"


def role(path):
    folder, name = path.parent.name, path.name
    no = name[:2] if name[:2].isdigit() else ""
    if folder == "audit":
        return "reproduction and verification"
    if folder == "pad":
        return "PAD feature extraction, CV and inference"
    if folder == "fairness":
        if no in {"04","08"}:
            return "compatibility entry for the conference figures"
        if no == "09":
            return "current project audit entry"
        if no == "01":
            return "baseline contrasts and descriptive spectrum"
        return "supplementary analyses and shared utilities"
    if folder in {"report","talk"}:
        if "proposal" in name:
            return "proposal only, keep read-only"
        return "final report, figures and slides"
    if name.startswith(("30_report","33_check","45_")):
        return "readout and inventory"
    if "20" <= no <= "29":
        return "archived DermaCon, outside both study cohorts"
    if ("30" <= no <= "34") or no in {"37","38"}:
        return "PAD preparation or earlier design"
    if no in {"35","36","39"}:
        return "PAD source audit and locked cohorts"
    if no in {"01","09","10","11"}:
        return "DDI source or project audit"
    if no in {"06","07","08","41","43"}:
        return "earlier DDI display or pilot checks"
    if no in {"40","42","44"} or name=="ddi_preprocess.py":
        return "DDI preprocessing analysis"
    return "DDI primary analysis and shared thresholds"


def source_inventory():
    rows, signatures = [], defaultdict(list)
    for path in sorted((ROOT / "src").rglob("*")):
        if not path.is_file() or path.suffix not in (".py",".mjs",".html"):
            continue
        rel = path.relative_to(ROOT)
        prior = BEFORE / rel
        body = path.read_bytes()
        changed = "new" if not prior.is_file() else "same" if prior.read_bytes()==body else "updated"
        rows.append(dict(source=rel.as_posix(), purpose=role(path), snapshot=changed, lines=len(body.splitlines()),
                         previous_lines=len(prior.read_bytes().splitlines()) if prior.is_file() else "",
                         sha256=hashlib.sha256(body).hexdigest()))
        if path.suffix != ".py":
            continue
        for f in ast.parse(body).body:
            if not isinstance(f, ast.FunctionDef) or f.end_lineno - f.lineno < 7:
                continue
            label = rel.as_posix()+"#"+f.name
            f.name = "fn"
            if ast.get_docstring(f):
                f.body = f.body[1:]
            signatures[ast.dump(f)].append(label)
    with (AUDIT/"source_inventory.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return {"files_by_role":dict(Counter(row["purpose"] for row in rows)),
            "files_by_suffix":dict(Counter(Path(row["source"]).suffix for row in rows)),
            "files_against_snapshot":dict(Counter(row["snapshot"] for row in rows)),
            "method":"Top-level Python functions at least 8 lines long. Ignore function name and docstring.",
            "identical_functions":[v for v in signatures.values() if len(v)>1]}


def main():
    AUDIT.mkdir(parents=True, exist_ok=True)
    counts, sizes, hashes = Counter(), Counter(), defaultdict(list)
    for path in sorted(OUT.rglob("*")):
        if not path.is_file() or AUDIT in path.parents:
            continue
        folder = path.relative_to(OUT).parts[0] if path.parent != OUT else "(root)"
        counts[folder] += 1
        sizes[folder] += path.stat().st_size
        hashes[hashlib.sha256(path.read_bytes()).digest()].append(path)
    records = {"scope":"outputs except the audit folder itself. Byte duplicates only, no deletion.",
               "files":dict(counts), "bytes":dict(sizes),
               "identical_file_sets":sum(len(v)>1 for v in hashes.values()),
               "redundant_bytes":sum((len(v)-1)*v[0].stat().st_size for v in hashes.values()),
               "sources":source_inventory()}
    (AUDIT/"repository_inventory.json").write_text(json.dumps(records, indent=2)+"\n",encoding="utf-8")
    print("Source inventory:", records["sources"]["files_by_suffix"])
    print("Output comparison:", sum(counts.values()), "files,", records["identical_file_sets"], "duplicate sets")


if __name__ == "__main__":
    main()
