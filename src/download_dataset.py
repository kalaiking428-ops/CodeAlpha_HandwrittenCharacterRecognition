"""Dataset loader and cache builder for EMNIST Balanced handwritten characters."""

from __future__ import annotations

import gzip
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from src.config import (
    EMNIST_BALANCED_LABELS,
    EMNIST_OPENML_URL,
    IMAGE_SIZE,
    LOCAL_OPENML_CACHE,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
)


def _download_arff_gz(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = Request(EMNIST_OPENML_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=180) as response, open(dest, "wb") as out:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    return dest


def prepare_emnist_npz(force: bool = False) -> Path:
    """Parse EMNIST Balanced ARFF.gz into an upright (N, 28, 28) uint8 .npz archive."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = PROCESSED_DATA_DIR / "emnist_balanced.npz"
    if npz_path.exists() and not force:
        return npz_path

    raw_arff = RAW_DATA_DIR / "EMNIST_Balanced.arff.gz"
    source_path = LOCAL_OPENML_CACHE if LOCAL_OPENML_CACHE.exists() else raw_arff
    if not source_path.exists():
        print(f"Downloading EMNIST Balanced dataset from {EMNIST_OPENML_URL} ...")
        source_path = _download_arff_gz(raw_arff)

    print(f"Parsing EMNIST Balanced data from {source_path} ...")
    rows: list[list[str]] = []
    try:
        with gzip.open(source_path, "rt", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("@") or s.startswith("%"):
                    continue
                parts = s.split(",")
                if len(parts) == IMAGE_SIZE * IMAGE_SIZE + 1:
                    rows.append(parts)
    except EOFError:
        # Handle partially compressed OpenML stream gracefully if valid rows were already parsed
        pass

    if not rows:
        raise RuntimeError(f"No valid EMNIST rows found in {source_path}")

    arr = np.asarray(rows, dtype=np.float32)
    images = arr[:, :-1].reshape(-1, IMAGE_SIZE, IMAGE_SIZE)
    # EMNIST MATLAB storage is column-major; transpose each 28x28 frame to upright orientation
    images = np.transpose(images, (0, 2, 1)).clip(0, 255).astype(np.uint8)
    labels = arr[:, -1].astype(np.int64)

    np.savez_compressed(
        npz_path,
        images=images,
        labels=labels,
        class_names=np.asarray(EMNIST_BALANCED_LABELS),
    )
    print(f"Saved {len(images)} upright EMNIST images ({len(EMNIST_BALANCED_LABELS)} classes) to {npz_path}")
    return npz_path


if __name__ == "__main__":
    prepare_emnist_npz()
