"""Load and match observations from a custom ArUco board definition."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from calibration.io import load_yaml

MARKER_CORNER_COUNT = 4
POINT_DIMENSIONS = 3


@dataclass(frozen=True)
class CustomBoard:
    """Known marker geometry expressed in the board coordinate frame."""

    dictionary: str
    size_mm: tuple[float, float]
    marker_corners: dict[int, np.ndarray]

    @classmethod
    def load(cls, path: Path) -> "CustomBoard":
        """Load and validate a custom board YAML file."""
        data = load_yaml(path)
        board_size = _pair(data, "board_size_mm")
        markers = data.get("markers")
        if not isinstance(markers, list) or not markers:
            raise ValueError(f"Board file contains no marker definitions: {path}")

        marker_corners: dict[int, np.ndarray] = {}
        for marker in markers:
            if not isinstance(marker, dict):
                raise ValueError(f"Invalid marker entry in {path}")
            marker_id = int(marker["id"])
            corners = np.asarray(marker["corners_mm"], dtype=np.float32)
            if corners.shape != (MARKER_CORNER_COUNT, POINT_DIMENSIONS):
                raise ValueError(f"Marker {marker_id} must have four 3D corners")
            if marker_id in marker_corners:
                raise ValueError(f"Duplicate marker ID {marker_id} in {path}")
            marker_corners[marker_id] = corners

        return cls(
            dictionary=str(data["dictionary"]),
            size_mm=board_size,
            marker_corners=marker_corners,
        )

    def match_detections(
        self,
        detected_corners: list[np.ndarray],
        detected_ids: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """Match detected canonical marker corners to known board-space corners."""
        object_points: list[np.ndarray] = []
        image_points: list[np.ndarray] = []
        used_ids: list[int] = []

        for marker_corners, marker_id_value in zip(
            detected_corners, detected_ids, strict=True
        ):
            marker_id = int(marker_id_value)
            board_corners = self.marker_corners.get(marker_id)
            if board_corners is None:
                continue
            object_points.append(board_corners)
            image_points.append(marker_corners.astype(np.float32))
            used_ids.append(marker_id)

        if not object_points:
            return (
                np.empty((0, POINT_DIMENSIONS), dtype=np.float32),
                np.empty((0, 2), dtype=np.float32),
                [],
            )

        return np.concatenate(object_points), np.concatenate(image_points), used_ids


def _pair(data: dict[str, Any], key: str) -> tuple[float, float]:
    """Read a two-element numeric field from a mapping."""
    values = data.get(key)
    if not isinstance(values, list) or len(values) != 2:
        raise ValueError(f"{key} must contain exactly two values")
    return float(values[0]), float(values[1])
