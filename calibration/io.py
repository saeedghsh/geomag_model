"""I/O helpers for calibration data."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import yaml

IMAGE_EXTENSIONS = frozenset({".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"})


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML mapping from disk."""
    with path.open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream)

    if not isinstance(data, dict) or not all(isinstance(key, str) for key in data):
        raise ValueError(f"Expected a string-keyed YAML mapping in {path}")

    return cast(dict[str, Any], data)


def save_yaml(path: Path, data: Mapping[str, Any]) -> None:
    """Write a YAML mapping to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(dict(data), stream, sort_keys=False)


def list_images(directory: Path) -> list[Path]:
    """Return supported image files in deterministic filename order."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Image directory not found: {directory}")

    images = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise FileNotFoundError(f"No calibration images found in {directory}")

    return images
