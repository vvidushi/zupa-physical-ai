"""Small helpers shared by the source adapters."""
from __future__ import annotations

import gzip
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

IMG = 224


def cached_json(path: Path, build: Callable[[], Any]) -> Any:
    """Load ``path`` (gzip JSON) or build, save and return it. Listings are cached so a
    rerun doesn't re-read every remote archive's directory."""
    if path.is_file():
        with gzip.open(path, "rt") as f:
            return json.load(f)
    data = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(data, f)
    tmp.replace(path)
    return data


def decode_rgb(png: bytes) -> np.ndarray | None:
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    return cv2.resize(img[:, :, ::-1], (IMG, IMG), interpolation=cv2.INTER_AREA).astype(np.uint8)


def decode_depth(png: bytes) -> np.ndarray | None:
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3:
        img = img[:, :, 0]
    img = cv2.resize(img, (IMG, IMG), interpolation=cv2.INTER_NEAREST)
    return img if img.dtype == np.uint16 else np.clip(img, 0, 65535).astype(np.uint16)


def resize_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.resize(img, (IMG, IMG), interpolation=cv2.INTER_AREA).astype(np.uint8)
