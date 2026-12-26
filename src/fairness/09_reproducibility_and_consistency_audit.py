"""Run the current audit suite without overwriting the historical audit.

Run after src/audit/rebuild_reviewed.py and the figure builders. Each task
runs in a clean interpreter, avoiding collisions between numbered modules.
"""
from __future__ import annotations
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import fitz
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
OUT = ROOT / "outputs"
LOG = OUT / "audit"


def check_source():
    """Check syntax and direct seed settings. Record helper arguments separately."""
    files = sorted(SRC.rglob("*.py"))
    pins, rng_calls = {}, {}
    for f in files:
        name = f.relative_to(SRC).as_posix()
        tree = ast.parse(f.read_bytes(), filename=name)
        compile(tree, name, "exec")
        # The archived DermaCon branch is out of the study. Only test its syntax.
        if re.match(r"^2\d_", name):
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                operands = node.targets if isinstance(node, ast.Assign) else [node.target]
                if any(isinstance(x, ast.Name) and x.id == "SEED" for x in operands):
                    pins[name] = ast.unparse(node.value)
            if isinstance(node, ast.Call):
                expressions = [x.value for x in node.keywords if x.arg == "random_state"]
                if ast.unparse(node.func).split(".")[-1] in ("manual_seed", "seed", "RandomState", "default_rng"):
                    if not node.args:
                        raise ValueError(f"Check the random stream at {name}:{node.lineno}")
                    expressions.append(node.args[0])
                for expr in expressions:
                    key = ast.unparse(expr)
                    rng_calls[key] = rng_calls.get(key, 0) + 1
    invalid = {k: v for k, v in pins.items() if v not in ("42", "cm.SEED")}
    unverified = set(rng_calls) - {"42", "SEED", "cm.SEED", "seed", "SEED + 1", "SEED + k"}
    if invalid or unverified or not pins:
        raise ValueError(f"Unexpected seed definitions or calls: {invalid}, {unverified}")
    return {"syntax_files": len(files), "seed_constants": pins, "random_call_expressions": rng_calls,
            "scope": "Static checks of explicit seeds outside the historical DermaCon branch. "
                     "Calls using seed take a function argument. Replay tests check realized outputs."}


def read_json(path):
    def invalid(v):
        raise ValueError(f"Nonstandard JSON token {v} in {path}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=invalid)


def check_graphics():
    figs = OUT / "report_figures"
    book = figs / "BME1323_Conference_Figures_EN.pdf"
    checks = read_json(LOG / "figure_checks.json")
    flows = read_json(LOG / "workflow_checks.json")
    if len(checks) != 18 or len(flows) != 6:
        raise ValueError("Rebuild the complete figure and workflow collections first")
    digests = {}
    with fitz.open(book) as pdf:
        if len(pdf) != 18:
            raise ValueError("Expected 18 pages")
        for i, (stem, row) in enumerate(sorted(checks.items()), 1):
            imfile, plate = figs / (stem+".png"), figs / "pdf" / (stem+".pdf")
            text = pdf[i-1].get_text()
            if row["issues"] or f"FIG. {i:02d}" not in text or re.search(r"[\u3400-\u9fff\ufffd]", text):
                raise ValueError(f"Check {stem}")
            with Image.open(imfile) as im, fitz.open(plate) as src:
                if im.size != (3840,2160) or abs(im.info["dpi"][0]-300)>.02 or src[0].get_text() != text:
                    raise ValueError(f"Check the dimensions or the PDF for {stem}")
            for p in [imfile, plate]:
                digests[p.relative_to(OUT).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    for stem, row in flows.items():
        for fmt in ["png","pdf","svg"]:
            p = OUT / "workflows" / stem[-2:] / f"{stem}.{fmt}"
            digests[p.relative_to(OUT).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return {"english_plates": len(checks), "workflow_pairs": len(flows)//2, "sha256": digests}


def main():
    if not __debug__:
        raise RuntimeError("Do not use -O for the audit")
    source = check_source()
    for script in ["33_check_threshold_consistency.py", "audit/check_core.py", "audit/check_extended.py",
                   "audit/check_aggregates.py", "45_settle_output_layout.py"]:
        subprocess.run([sys.executable, "-X", "utf8", "-B", str(SRC / script)], cwd=ROOT, check=True)
    graphics = check_graphics()
    for folder in [OUT / "reviewed", LOG]:
        for path in folder.rglob("*.json"):
            read_json(path)
    (LOG / "suite_checks.json").write_text(json.dumps({"source": source, "graphics": graphics},
                                                        indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    subprocess.run([sys.executable, "-X", "utf8", "-B", str(SRC / "audit/check_release.py")], cwd=ROOT, check=True)
    print("Current checks passed. Review tracked-file exposure separately in outputs/audit/release_checks.json.")


if __name__ == "__main__":
    main()
