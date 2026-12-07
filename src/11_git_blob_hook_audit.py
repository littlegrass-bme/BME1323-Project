"""11_git_blob_hook_audit.py

Read-only git hygiene audit for the BME1323 repo.

Checks
------
1. Every tracked file: working-tree byte size vs the blob size recorded in HEAD.
2. The 12 largest tracked files, and any file >= 5 MB or on a forbidden
   data / weights / cache path.
3. Whether working-tree and HEAD blob sizes disagree, and whether each
   disagreement is pure CRLF expansion or a real content change.
4. Hook posture: non-sample hooks in .git/hooks, core.hooksPath (local and
   global), and whether any pre-commit hook is installed.
5. The staged set and its total / maximum blob size against the 5 MB rule.
6. Sizes of the per-image prediction artefacts, with an ignore policy that
   keeps the 656-row core OOF file tracked.

This script only issues read-only git commands: ls-files, cat-file, rev-parse,
hash-object, config --get, diff --cached --name-only, status. It never stages,
commits, removes, or rewrites anything.

Outputs
-------
outputs/ddi/tables/git_blob_hook_audit.json
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "ddi" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_BYTES = 5 * 1024 * 1024
FORBIDDEN_PREFIXES = ("ddi_data/", "DermaCon_data/", "cache/", "weights/",
                      "checkpoints/", "data/", "归档/")
FORBIDDEN_EXT = (".npy", ".npz", ".pth", ".pt", ".bin", ".ckpt", ".safetensors",
                 ".onnx", ".pkl", ".joblib", ".h5", ".hdf5", ".zip", ".tar",
                 ".gz", ".7z", ".rar")

PREDICTION_FILES = [
    ("oof_probabilities.csv", "core deliverable, 656x6 OOF probabilities", True),
    ("inner_oof_probs.csv", "regenerable inner-fold OOF probabilities", False),
    ("oof_by_threshold.csv", "regenerable threshold sweep predictions", False),
    ("per_image_runtime.csv", "per-image latency instrumentation", False),
    ("fold_params.json", "regenerable per-fold hyper-parameters", False),
]


def git(*args: str) -> str:
    """Run a read-only git command and return stripped stdout."""
    out = subprocess.run(
        ["git", *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if out.returncode != 0:
        return ""
    return out.stdout.strip()


def git_ok(*args: str) -> tuple[bool, str]:
    out = subprocess.run(
        ["git", *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return out.returncode == 0, out.stdout.strip()


def count_lf(path: Path) -> int:
    return path.read_bytes().count(b"\n") if path.is_file() else 0


def main() -> int:
    started = datetime.now(timezone.utc)
    print("=" * 78)
    print("STEP 11  GIT BLOB AND HOOK AUDIT (read-only)")
    print("=" * 78)

    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    head = git("rev-parse", "HEAD")
    head_subject = git("log", "-1", "--pretty=%s")
    print(f"branch            : {branch}")
    print(f"HEAD              : {head[:12]}  {head_subject}")

    tracked = [p for p in git("ls-files").splitlines() if p]
    print(f"tracked files     : {len(tracked)}")

    # --- 1 / 2. per-file sizes ----------------------------------------------
    rows = []
    for rel in tracked:
        full = ROOT / rel
        on_disk = full.is_file()
        wt = full.stat().st_size if on_disk else -1
        ok, blob_s = git_ok("cat-file", "-s", f"HEAD:{rel}")
        blob = int(blob_s) if ok and blob_s.isdigit() else -1
        _, head_oid = git_ok("rev-parse", f"HEAD:{rel}")
        _, wt_oid = git_ok("hash-object", "--path", rel, "--", rel) if on_disk else (False, "")
        delta = wt - blob
        lf = count_lf(full) if on_disk else 0
        rows.append(
            {
                "path": rel,
                "worktree_bytes": wt,
                "head_blob_bytes": blob,
                "delta_bytes": delta,
                "lf_count": lf,
                "delta_is_pure_crlf": bool(delta > 0 and delta == lf),
                "content_matches_head": bool(head_oid and wt_oid and head_oid == wt_oid),
                "forbidden_path": rel.replace("\\", "/").startswith(FORBIDDEN_PREFIXES),
                "forbidden_ext": rel.lower().endswith(FORBIDDEN_EXT),
                "over_5mb": wt >= MAX_BYTES,
            }
        )
    df = pd.DataFrame(rows).sort_values("worktree_bytes", ascending=False).reset_index(drop=True)

    print("\n-- 12 largest tracked files (working-tree bytes) --")
    for _, r in df.head(12).iterrows():
        print(f"  {r['worktree_bytes']:>9,}  blob {r['head_blob_bytes']:>9,}  "
              f"delta {r['delta_bytes']:>7,}  {r['path']}")
    print(f"  tracked total     : {int(df['worktree_bytes'].sum()):,} bytes")
    print(f"  HEAD blob total   : {int(df['head_blob_bytes'].sum()):,} bytes")
    print(f"  largest worktree  : {int(df['worktree_bytes'].max()):,} bytes")
    print(f"  largest HEAD blob : {int(df['head_blob_bytes'].max()):,} bytes")

    over = df[df["over_5mb"] | df["forbidden_path"] | df["forbidden_ext"]]
    print(f"  >=5 MB or forbidden: {len(over)}  {over['path'].tolist()}")

    # --- 3. size disagreement -------------------------------------------------
    mism = df[df["delta_bytes"] != 0]
    pure_crlf = mism[mism["delta_is_pure_crlf"]]
    content_changed = df[~df["content_matches_head"]]
    print("\n-- Working tree vs HEAD blob --")
    print(f"  size disagreement      : {len(mism)} / {len(df)}")
    print(f"    pure CRLF expansion  : {len(pure_crlf)}")
    print(f"    real content change  : {len(content_changed)}")
    for _, r in content_changed.sort_values("worktree_bytes", ascending=False).iterrows():
        print(f"    {r['path']:<52} worktree {r['worktree_bytes']:>8,}  "
              f"blob {r['head_blob_bytes']:>8,}  delta {r['delta_bytes']:>+8,}")
    crlf_cfg = {
        "core.autocrlf": git("config", "--get", "core.autocrlf") or "(unset)",
        "core.eol": git("config", "--get", "core.eol") or "(unset)",
    }
    print(f"  line-ending config     : {crlf_cfg}")

    # --- 4. hooks -------------------------------------------------------------
    hooks_dir = ROOT / ".git" / "hooks"
    all_hooks = sorted(p.name for p in hooks_dir.iterdir() if p.is_file()) if hooks_dir.is_dir() else []
    non_sample = [h for h in all_hooks if not h.endswith(".sample")]
    hooks_path_local = git("config", "--get", "core.hooksPath")
    hooks_path_global = git("config", "--global", "--get", "core.hooksPath")
    pre_commit_installed = "pre-commit" in non_sample
    print("\n-- Git hooks --")
    print(f"  .git/hooks entries     : {len(all_hooks)} ({len(all_hooks) - len(non_sample)} .sample)")
    print(f"  non-sample hooks       : {len(non_sample)}  {non_sample}")
    print(f"  core.hooksPath local   : {hooks_path_local or '(unset)'}")
    print(f"  core.hooksPath global  : {hooks_path_global or '(unset)'}")
    print(f"  pre-commit installed   : {pre_commit_installed}")
    gate = ROOT / "scripts" / "precommit_size_check.ps1"
    print(f"  manual gate script     : {gate.is_file()}  "
          f"({gate.stat().st_size if gate.is_file() else 0} bytes)")
    print(f"  CI config present      : {(ROOT / '.github').is_dir()}")

    # --- 5. staged set --------------------------------------------------------
    staged = [p for p in git("diff", "--cached", "--name-only").splitlines() if p]
    staged_rows = []
    for rel in staged:
        full = ROOT / rel
        wt = full.stat().st_size if full.is_file() else -1
        ok, blob_s = git_ok("cat-file", "-s", f":{rel}")
        blob = int(blob_s) if ok and blob_s.isdigit() else -1
        staged_rows.append(
            {
                "path": rel,
                "staged_blob_bytes": blob,
                "worktree_bytes": wt,
                "forbidden_path": rel.replace("\\", "/").startswith(FORBIDDEN_PREFIXES),
                "forbidden_ext": rel.lower().endswith(FORBIDDEN_EXT),
                "over_5mb": max(blob, wt) >= MAX_BYTES,
            }
        )
    staged_total = sum(r["staged_blob_bytes"] for r in staged_rows if r["staged_blob_bytes"] > 0)
    staged_max = max((r["staged_blob_bytes"] for r in staged_rows), default=0)
    staged_violations = [r["path"] for r in staged_rows
                         if r["over_5mb"] or r["forbidden_path"] or r["forbidden_ext"]]
    print("\n-- Staged set --")
    print(f"  staged files           : {len(staged)}")
    print(f"  staged total bytes     : {staged_total:,}")
    print(f"  staged max blob bytes  : {staged_max:,}")
    print(f"  rule violations        : {len(staged_violations)}  {staged_violations}")

    # --- 6. prediction artefact policy ---------------------------------------
    print("\n-- Per-image prediction artefacts --")
    pred = []
    for name, role, keep in PREDICTION_FILES:
        p = ROOT / "outputs" / "ddi" / "predictions" / name
        size = p.stat().st_size if p.is_file() else -1
        tracked_flag = f"outputs/ddi/predictions/{name}" in tracked
        if name.endswith(".json"):
            rows_n = None
        else:
            try:
                rows_n = int(sum(1 for _ in p.open("r", encoding="utf-8", errors="replace")) - 1)
            except OSError:
                rows_n = None
        pred.append(
            {
                "file": name,
                "bytes": size,
                "rows": rows_n,
                "tracked": tracked_flag,
                "recommend_track": keep,
                "role": role,
            }
        )
        print(f"  {name:<24} {size:>9,} B  rows={rows_n if rows_n is not None else 'dict'}  "
              f"tracked={tracked_flag}  keep={keep}")
    bulky = [p for p in pred if not p["recommend_track"]]
    bulky_sum = sum(p["bytes"] for p in bulky if p["bytes"] > 0)
    print(f"  bulky/regenerable sum  : {bulky_sum:,} bytes "
          f"({bulky_sum / 1048576:.2f} MiB) across {len(bulky)} files")

    policy = [
        "# keep the 656-row core deliverable",
        "!outputs/ddi/predictions/oof_probabilities.csv",
        "# keep bulky regenerable intermediates local",
        "outputs/ddi/predictions/inner_oof_probs.csv",
        "outputs/ddi/predictions/oof_by_threshold.csv",
        "outputs/ddi/predictions/per_image_runtime.csv",
        "outputs/ddi/predictions/fold_params.json",
    ]
    print("\n  proposed .gitignore block for outputs/ddi/predictions/:")
    for line in policy:
        print(f"    {line}")

    # --- write ---------------------------------------------------------------
    audit = {
        "generated_utc": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "snapshot_local": started.astimezone().strftime("%Y-%m-%dT%H:%M:%S%z"),
        "script": "src/11_git_blob_hook_audit.py",
        "read_only_commands_only": True,
        "branch": branch,
        "head": head,
        "head_subject": head_subject,
        "max_bytes_rule": MAX_BYTES,
        "forbidden_prefixes": list(FORBIDDEN_PREFIXES),
        "forbidden_extensions": list(FORBIDDEN_EXT),
        "tracked_files": int(len(df)),
        "tracked_total_worktree_bytes": int(df["worktree_bytes"].sum()),
        "tracked_total_head_blob_bytes": int(df["head_blob_bytes"].sum()),
        "largest_worktree_bytes": int(df["worktree_bytes"].max()),
        "largest_head_blob_bytes": int(df["head_blob_bytes"].max()),
        "top12_by_worktree_bytes": df.head(12)[
            ["path", "worktree_bytes", "head_blob_bytes", "delta_bytes"]
        ].to_dict("records"),
        "all_tracked": df[
            ["path", "worktree_bytes", "head_blob_bytes", "delta_bytes",
             "delta_is_pure_crlf", "content_matches_head"]
        ].to_dict("records"),
        "over_5mb_or_forbidden": over["path"].tolist(),
        "size_disagreements": {
            "n": int(len(mism)),
            "n_pure_crlf": int(len(pure_crlf)),
            "n_real_content_change": int(len(content_changed)),
            "files_real_content_change": content_changed.sort_values(
                "worktree_bytes", ascending=False
            )[["path", "worktree_bytes", "head_blob_bytes", "delta_bytes"]].to_dict("records"),
            "line_ending_config": crlf_cfg,
        },
        "hooks": {
            "hooks_dir_entries": all_hooks,
            "non_sample_hooks": non_sample,
            "core_hooksPath_local": hooks_path_local or None,
            "core_hooksPath_global": hooks_path_global or None,
            "pre_commit_installed": pre_commit_installed,
            "manual_gate_script": "scripts/precommit_size_check.ps1",
            "manual_gate_present": gate.is_file(),
            "ci_config_present": (ROOT / ".github").is_dir(),
            "relies_on_manual_gate_only": not pre_commit_installed,
        },
        "staged": {
            "n_files": len(staged),
            "total_bytes": staged_total,
            "max_blob_bytes": staged_max,
            "violations": staged_violations,
            "rows": staged_rows,
        },
        "prediction_artefacts": pred,
        "bulky_regenerable_total_bytes": bulky_sum,
        "proposed_gitignore_block": policy,
    }
    json_path = OUT_DIR / "git_blob_hook_audit.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    print(f"\nwritten: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
