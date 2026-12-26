"""Read the three PAD image archives in place, without extracting a second dataset."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ARCHIVES = tuple(f"PAD-UFES-20/images/imgs_part_{n}.zip" for n in range(1, 4))


@lru_cache(maxsize=1)
def image_index(root: Path, pid: int):
    """Each process owns its seekable archive handles (including after fork)."""
    entries = {}
    for path in ARCHIVES:
        archive = ZipFile(root / path)
        for info in archive.infolist():
            if info.is_dir():
                continue
            name = PurePosixPath(info.filename).name
            if name in entries:
                raise ValueError(f"Duplicate filename in PAD archives: {name}")
            entries[name] = (archive, info)
    return entries


def open_image(name: str):
    archive, info = image_index(Path(os.environ["BME_DATA_ROOT"]), os.getpid())[name]
    return archive.open(info)
