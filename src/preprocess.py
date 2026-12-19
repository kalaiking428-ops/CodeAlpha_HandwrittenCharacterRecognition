"""Image preprocessing and character segmentation for handwritten character & word recognition."""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image
from scipy import ndimage

from src.config import IMAGE_SIZE


def load_grayscale_array(source: str | Path | bytes | BinaryIO | Image.Image | np.ndarray) -> np.ndarray:
    """Load an image source as a 2D uint8 grayscale array with white ink on dark background."""
    if isinstance(source, np.ndarray):
        arr = source.astype(np.float32)
        if arr.ndim == 3:
            if arr.shape[2] == 4:
                # Composite RGBA onto white background before converting to grayscale
                alpha = arr[:, :, 3:4] / 255.0
                rgb = arr[:, :, :3] * alpha + 255.0 * (1.0 - alpha)
                arr = np.mean(rgb, axis=2)
            else:
                arr = np.mean(arr[:, :, :3], axis=2)
    else:
        if isinstance(source, Image.Image):
            img = source
        elif isinstance(source, (bytes, bytearray)):
            img = Image.open(io.BytesIO(source))
        else:
            img = Image.open(source)

        if img.mode == "RGBA":
            bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(bg, img)
        arr = np.asarray(img.convert("L"), dtype=np.float32)

    # Auto-invert when background is light (paper / canvas style) so ink is bright (> 0)
    border_pixels = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    if float(np.median(border_pixels)) > 127.0:
        arr = 255.0 - arr

    arr = np.clip(arr, 0.0, 255.0)
    # Remove faint background noise
    arr[arr < 20.0] = 0.0
    return arr.astype(np.uint8)


def normalize_character_crop(crop: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Resize a tight character crop into an EMNIST-style centered 28x28 float32 [0, 1] array."""
    if crop.size == 0 or np.max(crop) == 0:
        return np.zeros((size, size), dtype=np.float32)

    ys, xs = np.where(crop > 15)
    if ys.size == 0 or xs.size == 0:
        return np.zeros((size, size), dtype=np.float32)

    tight = crop[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    h, w = tight.shape

    inner = size - 8  # Fit longest dimension into 20x20 box inside 28x28 frame
    scale = inner / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = Image.fromarray(tight.astype(np.uint8)).resize(
        (new_w, new_h),
        resample=Image.Resampling.LANCZOS,
    )
    resized_arr = np.asarray(resized, dtype=np.float32)

    canvas = np.zeros((size, size), dtype=np.float32)
    top = (size - new_h) // 2
    left = (size - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized_arr

    # Shift center of mass to exact image center (13.5, 13.5)
    mass = float(np.sum(canvas))
    if mass > 0:
        cy, cx = ndimage.center_of_mass(canvas)
        shift_y = (size - 1) / 2.0 - float(cy)
        shift_x = (size - 1) / 2.0 - float(cx)
        canvas = ndimage.shift(canvas, shift=(shift_y, shift_x), order=1, mode="constant", cval=0.0)

    max_val = float(np.max(canvas))
    if max_val > 0:
        canvas = canvas / max_val
    return np.clip(canvas, 0.0, 1.0).astype(np.float32)


def preprocess_character_image(source: str | Path | bytes | BinaryIO | Image.Image | np.ndarray) -> np.ndarray:
    """Load and preprocess a single handwritten character image to shape (28, 28) float32 [0, 1]."""
    gray = load_grayscale_array(source)
    return normalize_character_crop(gray, size=IMAGE_SIZE)


def segment_word_characters(
    source: str | Path | bytes | BinaryIO | Image.Image | np.ndarray,
    min_area: int = 16,
) -> list[tuple[tuple[int, int, int, int], np.ndarray]]:
    """Segment a multi-character word/string image left-to-right into (bbox, 28x28_array) pairs."""
    gray = load_grayscale_array(source)
    binary = gray > 25
    if not np.any(binary):
        return []

    labeled, num_features = ndimage.label(binary, structure=np.ones((3, 3), dtype=int))
    raw_boxes: list[tuple[int, int, int, int]] = []

    for comp_id in range(1, num_features + 1):
        ys, xs = np.where(labeled == comp_id)
        if ys.size < min_area:
            continue
        raw_boxes.append((int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)))

    if not raw_boxes:
        return []

    # Sort left-to-right and merge horizontally overlapping boxes (e.g., dotted 'i' or broken strokes)
    raw_boxes.sort(key=lambda b: b[0])
    merged: list[list[int]] = [list(raw_boxes[0])]
    for x1, y1, x2, y2 in raw_boxes[1:]:
        px1, py1, px2, py2 = merged[-1]
        overlap = min(px2, x2) - max(px1, x1)
        min_w = max(1, min(px2 - px1, x2 - x1))
        if overlap > 0.25 * min_w:
            merged[-1] = [min(px1, x1), min(py1, y1), max(px2, x2), max(py2, y2)]
        else:
            merged.append([x1, y1, x2, y2])

    results: list[tuple[tuple[int, int, int, int], np.ndarray]] = []
    for x1, y1, x2, y2 in merged:
        crop = gray[y1:y2, x1:x2]
        norm = normalize_character_crop(crop, size=IMAGE_SIZE)
        results.append(((x1, y1, x2, y2), norm))
    return results
