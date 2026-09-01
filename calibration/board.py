"""Canonical ordered ArUco board geometry in the project coordinate frame."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from calibration.aruco import dictionary_from_name
from calibration.io import load_yaml

METADATA_FILENAME = "metadata.yaml"
PAIR_SIZE = 2
MARKER_CORNER_COUNT = 4
POINT_DIMENSIONS = 3


@dataclass(frozen=True)
class BoardMetadata:
    """Fundamental dictionary and ordered marker-grid parameters."""

    dictionary: str
    rows: int
    columns: int
    marker_size_mm: float
    marker_spacing_mm: float

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "BoardMetadata":
        """Parse and validate canonical board metadata."""
        rows, columns = _int_pair(data, "grid_shape")
        metadata = cls(
            dictionary=str(data["dictionary"]),
            rows=rows,
            columns=columns,
            marker_size_mm=float(data["marker_size_mm"]),
            marker_spacing_mm=float(data["marker_spacing_mm"]),
        )
        metadata.validate()
        return metadata

    def to_mapping(self) -> dict[str, Any]:
        """Serialize only the fundamental board parameters."""
        return {
            "dictionary": self.dictionary,
            "grid_shape": [self.rows, self.columns],
            "marker_size_mm": self.marker_size_mm,
            "marker_spacing_mm": self.marker_spacing_mm,
        }

    @property
    def marker_count(self) -> int:
        """Return the number of cells in the complete marker grid."""
        return self.rows * self.columns

    @property
    def marker_pitch_mm(self) -> float:
        """Return the distance between adjacent marker origins."""
        return self.marker_size_mm + self.marker_spacing_mm

    @property
    def width_mm(self) -> float:
        """Return the logical marker-grid width without blank backing margin."""
        return self.columns * self.marker_size_mm + (self.columns - 1) * self.marker_spacing_mm

    @property
    def height_mm(self) -> float:
        """Return the logical marker-grid height without blank backing margin."""
        return self.rows * self.marker_size_mm + (self.rows - 1) * self.marker_spacing_mm

    @property
    def size_mm(self) -> tuple[float, float]:
        """Return the derived logical marker-grid width and height."""
        return self.width_mm, self.height_mm

    def validate(self) -> None:
        """Validate fundamental marker-grid parameters."""
        if not self.dictionary:
            raise ValueError("dictionary must not be empty")
        if self.rows <= 0 or self.columns <= 0:
            raise ValueError("grid_shape values must be positive")
        if self.marker_size_mm <= 0 or self.marker_spacing_mm < 0:
            raise ValueError("Marker size must be positive and spacing non-negative")


@dataclass(frozen=True)
class OrderedArucoBoard:
    """Standard GridBoard geometry centered in the project board frame."""

    metadata: BoardMetadata
    opencv_board: Any
    marker_corners: dict[int, np.ndarray]

    @classmethod
    def load(cls, path: Path) -> "OrderedArucoBoard":
        """Load canonical metadata and construct the ordered board."""
        return cls.from_mapping(load_yaml(path))

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "OrderedArucoBoard":
        """Construct the ordered board from an inline metadata mapping."""
        return cls.from_metadata(BoardMetadata.from_mapping(data))

    @classmethod
    def from_metadata(cls, metadata: BoardMetadata) -> "OrderedArucoBoard":
        """Construct OpenCV geometry and transform it into the centered project frame."""
        dictionary = dictionary_from_name(metadata.dictionary)
        opencv_board = cv2.aruco.GridBoard(
            (metadata.columns, metadata.rows),
            metadata.marker_size_mm,
            metadata.marker_spacing_mm,
            dictionary,
        )
        marker_ids = np.asarray(opencv_board.getIds(), dtype=np.int32).reshape(-1)
        expected_ids = np.arange(metadata.marker_count, dtype=np.int32)
        if not np.array_equal(marker_ids, expected_ids):
            raise RuntimeError("OpenCV GridBoard did not produce row-major marker IDs")

        object_points: list[Any] = list(opencv_board.getObjPoints())
        if len(object_points) != metadata.marker_count:
            raise RuntimeError("OpenCV GridBoard produced an unexpected marker count")
        marker_corners = {
            int(marker_id): _center_opencv_corners(
                np.asarray(corners, dtype=np.float32).reshape(
                    MARKER_CORNER_COUNT,
                    POINT_DIMENSIONS,
                ),
                metadata.size_mm,
            )
            for marker_id, corners in zip(marker_ids, object_points, strict=True)
        }
        return cls(
            metadata=metadata,
            opencv_board=opencv_board,
            marker_corners=marker_corners,
        )

    @property
    def dictionary(self) -> str:
        """Return the predefined OpenCV dictionary name."""
        return self.metadata.dictionary

    @property
    def size_mm(self) -> tuple[float, float]:
        """Return the logical marker-grid dimensions."""
        return self.metadata.size_mm

    @property
    def marker_ids(self) -> tuple[int, ...]:
        """Return IDs in canonical row-major order."""
        return tuple(self.marker_corners)

    def match_detections(
        self,
        detected_corners: list[np.ndarray],
        detected_ids: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """Match detected canonical marker corners to board-space corners."""
        object_points: list[np.ndarray] = []
        image_points: list[np.ndarray] = []
        used_ids: list[int] = []

        for marker_corners, marker_id_value in zip(
            detected_corners,
            detected_ids,
            strict=True,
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


def _center_opencv_corners(
    corners: np.ndarray,
    size_mm: tuple[float, float],
) -> np.ndarray:
    """Map OpenCV's top-left, y-down GridBoard frame to centered x-right/y-up."""
    width_mm, height_mm = size_mm
    centered = corners.copy()
    centered[:, 0] -= width_mm / 2.0
    centered[:, 1] = height_mm / 2.0 - centered[:, 1]
    return centered


def _int_pair(data: Mapping[str, Any], key: str) -> tuple[int, int]:
    values = data[key]
    if not isinstance(values, list) or len(values) != PAIR_SIZE:
        raise ValueError(f"{key} must contain exactly two values")
    return int(values[0]), int(values[1])
