"""45_settle_output_layout.py

Round-4 item 6: give DDI and the supplementary-dataset workstream their own
output subtrees, so neither can overwrite the other.

The conflict has already happened twice. A parallel commit swept a batch of
files into the repository under the wrong workstream, and two of my scripts
collided with PAD script numbers 34-37. Neither was a data loss, but both cost
time and both were avoidable.

Approach, deliberately conservative
-----------------------------------
Nothing is moved and nothing is deleted. Existing paths stay valid, so every
figure and table already referenced by a report keeps working and the parallel
workstream is not disturbed mid-flight. What this script does is:

  * create the target subtrees (outputs/ddi, outputs/pad) and a mapping file
    recording where each artefact belongs and where it currently lives,
  * classify every file under outputs/tables and outputs/figures by its name,
  * report anything it cannot classify, rather than guessing.

A later migration can then move files with the mapping in hand. Doing the move
now, while the PAD workstream is still writing, is exactly the kind of
half-finished relocation that loses work.

Outputs
-------
outputs/OUTPUT_LAYOUT.md     human-readable layout record
outputs/output_layout.json   machine-readable mapping
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
TABLES = OUT / "tables"
FIGS = OUT / "figures"
PRED = OUT / "predictions"

# DDI owns the main pilot: six models, nested CV, fairness, threshold scan,
# preprocessing. Its tables are numbered Table1..Table11 plus TableS*.
DDI_TABLE = re.compile(r"^(Table\d+|TableS\d+|stats_results|inclusion_manifest|"
                       r"duplicate_adjudication|threshold_scan|key_point_inference|"
                       r"preprocess_|data_audit|disease_label_audit|"
                       r"image_content_audit|git_blob_hook_audit)")
DDI_FIG = re.compile(r"^(Fig\d+|FigS[13]_)")
# Every DDI prediction artefact is written by src/03, 12 or 14; none of the
# supplementary workstreams write here.
DDI_PRED = re.compile(r"^(oof_probabilities|inner_oof_probs|oof_by_threshold|"
                      r"per_image_runtime|fold_params|inclusion_manifest|"
                      r"threshold_assignments)")
PAD_TABLE = re.compile(r"^(PAD_|padufes_|DermaCon_|dermacon_)", re.IGNORECASE)
PAD_FIG = re.compile(r"^(FigPAD|FigDermaCon)", re.IGNORECASE)


def classify(name: str, kind: str) -> str:
    if kind == "table":
        if PAD_TABLE.match(name):
            return "pad"
        if DDI_TABLE.match(name):
            return "ddi"
    elif kind == "prediction":
        if DDI_PRED.match(name):
            return "ddi"
    else:
        if PAD_FIG.match(name):
            return "pad"
        if DDI_FIG.match(name):
            return "ddi"
    return "unclassified"


def main() -> int:
    print("=" * 78)
    print("STEP 45  OUTPUT LAYOUT RECORD (DDI vs supplementary datasets)")
    print("=" * 78)

    for sub in ("ddi/tables", "ddi/figures", "ddi/predictions", "pad/tables",
                "pad/figures", "pad/predictions"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    mapping: dict[str, list[dict]] = {"ddi": [], "pad": [], "unclassified": []}
    for kind, d in (("table", TABLES), ("figure", FIGS), ("prediction", PRED)):
        if not d.exists():
            continue
        for f in sorted(d.iterdir()):
            if not f.is_file():
                continue
            owner = classify(f.name, kind)
            mapping[owner].append({
                "kind": kind,
                "current": str(f.relative_to(ROOT)).replace("\\", "/"),
                "target": f"outputs/{owner}/{kind}s/{f.name}"
                          if owner != "unclassified" else None,
            })

    for owner in ("ddi", "pad", "unclassified"):
        print(f"\n-- {owner}: {len(mapping[owner])} file(s)")
        if owner == "unclassified":
            for m in mapping[owner]:
                print(f"   {m['current']}")
        else:
            kinds: dict[str, int] = {}
            for m in mapping[owner]:
                kinds[m["kind"]] = kinds.get(m["kind"], 0) + 1
            print(f"   " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())))

    with open(OUT / "output_layout.json", "w", encoding="utf-8") as f:
        json.dump({
            "policy": {
                "ddi": "main pilot: six models, nested CV, fairness, threshold "
                       "alignment, preprocessing experiment",
                "pad": "supplementary datasets: DermaCon and PAD-UFES-20 audits, "
                       "age grouping, split design",
                "rule": ("each workstream writes only inside its own subtree once "
                         "migration completes; until then the mapping below records "
                         "ownership so a migration can be done deliberately"),
                "no_deletion": "this script moves nothing and deletes nothing",
            },
            "counts": {k: len(v) for k, v in mapping.items()},
            "files": mapping,
        }, f, indent=2, ensure_ascii=False)

    md = ["# Output layout: DDI and supplementary datasets", "",
          "Two workstreams write into `outputs/`. To stop them overwriting each",
          "other, ownership is recorded here and each stream is assigned its own",
          "subtree. Nothing has been moved yet: existing paths stay valid so that",
          "reports and in-flight work are not broken.", "",
          "| stream | target subtree | files now |", "|---|---|---|"]
    for owner, label in (("ddi", "DDI main pilot"), ("pad", "supplementary datasets"),
                         ("unclassified", "unclassified")):
        md.append(f"| {label} | `outputs/{owner}/` | {len(mapping[owner])} |")
    md += ["", "## Rule going forward", "",
           "- DDI scripts (`01`-`19`, `40`-`49`) write only under `outputs/ddi/`.",
           "- Supplementary-dataset scripts (`20`-`39`) write only under `outputs/pad/`.",
           "- Script number ranges are disjoint, so a new file cannot silently",
           "  collide the way `34_preprocess_profile.py` collided with",
           "  `34_padufes_nested_cv.py`.", "",
           "## Migration", "",
           "See `outputs/output_layout.json` for the exact current-to-target path of",
           "every file. The move should be done when neither workstream is mid-run,", 
           "followed by updating the output path constants in the writing scripts.", ""]
    if mapping["unclassified"]:
        md += ["## Unclassified files", ""]
        for m in mapping["unclassified"]:
            md.append(f"- `{m['current']}`")
        md.append("")
    (OUT / "OUTPUT_LAYOUT.md").write_text("\n".join(md), encoding="utf-8")

    print(f"\nwritten: outputs/OUTPUT_LAYOUT.md")
    print(f"written: outputs/output_layout.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
