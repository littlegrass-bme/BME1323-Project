"""Compatibility entry point for figures 13-15. The shared renderer owns the style."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "report"))
from build_report_figures import main

if __name__ == "__main__":
    main(["--figures", "13-15"])
