"""Rebuild every graphic and table from the supplied aggregate data. No image data are required."""
from pathlib import Path
import argparse
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "rebuilt", help="New directory to create")
    parser.add_argument("--font", default="Times New Roman")
    parser.add_argument("--zh-font", default="Microsoft YaHei")
    parser.add_argument("--font-dir", type=Path)
    parser.add_argument("--books", action="store_true", help="Also typeset both books with Tectonic")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run Python with assertions enabled")
    out = args.out.resolve()
    if out.exists():
        parser.error("Choose a new --out directory. Previous versions are preserved.")
    out.mkdir(parents=True)
    raw = ROOT / "results/results.json"
    for task in ("tables", "figures"):
        cmd = [sys.executable, "-X", "utf8", "-B", str(ROOT / "src/ieee" / (task + ".py")),
               "--results", str(raw), "--out", str(out / task)]
        if task == "figures":
            cmd.extend(["--font", args.font, "--chinese-font", args.zh_font])
            if args.font_dir:
                cmd.extend(["--font-dir", str(args.font_dir.resolve())])
        subprocess.run(cmd, check=True)
    for name in ("figure_atlas.tex", "paired_workflows.tex"):
        shutil.copyfile(ROOT / "results" / name, out / name)
        if args.books:
            subprocess.run(["tectonic", "--keep-logs", name], cwd=out, check=True)
    print("Rebuilt files:", out)


if __name__ == "__main__":
    main()
