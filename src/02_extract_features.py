"""Extract DDI features in raw metadata order. Inclusion is applied by key in 03."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from image_features import extract_images


def main():
    root = Path(__file__).resolve().parents[1]
    data = Path(os.environ["BME_DATA_ROOT"]) / "ddi_data"
    meta = pd.read_csv(data / "ddi_metadata.csv")
    ids = meta[["DDI_ID", "DDI_file", "skin_tone", "malignant"]].copy()
    ids["malignant"] = ids.malignant.astype(str).str.lower().isin(["true", "1", "yes"])
    images = data / "Files_files"
    extract_images(lambda name: (images / name).open("rb"), ids.DDI_file.tolist(), root / "cache")
    ids.to_csv(root / "cache/feature_ids.csv", index=False)


if __name__ == "__main__":
    main()
