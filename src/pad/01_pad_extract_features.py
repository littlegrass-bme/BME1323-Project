"""Extract all PAD image views in the order of the eligible cohort."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from image_features import extract_images
from pad_images import open_image


def main():
    folder = ROOT / "cache/padufes"
    data = pd.read_csv(folder / "final_locked_analysis.csv", keep_default_na=False)
    assert len(data) == 1546 and data.img_id.is_unique
    index = ["img_id", "patient_id", "lesion_key", "label", "age_group", "in_age_analysis", "outer_fold"]
    extract_images(open_image, data.img_id.tolist(), folder / "features")
    data[index].to_csv(folder / "features/feature_index.csv", index=False)


if __name__ == "__main__":
    main()
