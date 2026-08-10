"""Build a custom ArUco board definition from a frontal reference image."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from calibration.aruco import create_detector, detect_markers
from calibration.io import list_images, load_yaml, save_yaml

METADATA_FILENAME = "metadata.yaml"
BOARD_FILENAME = "custom_aruco_board.yaml"


@dataclass(frozen=True)
class BoardMetadata:
    """Physical description of the printed marker grid."""

    dictionary: str
    rows: int
    columns: int
    marker_size_mm: float
    marker_spacing_mm: float
    board_width_mm: float
    board_height_mm: float
    margin_x_mm: float
    margin_y_mm: float

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "BoardMetadata":
        """Parse and validate board metadata."""
        rows, columns = _int_pair(data, "grid_shape")
        board_width_mm, board_height_mm = _float_pair(data, "board_size_mm")
        margin_x_mm, margin_y_mm = _float_pair(data, "margin_mm")
        metadata = cls(
            dictionary=str(data["dictionary"]),
            rows=rows,
            columns=columns,
            marker_size_mm=float(data["marker_size_mm"]),
            marker_spacing_mm=float(data["marker_spacing_mm"]),
            board_width_mm=board_width_mm,
            board_height_mm=board_height_mm,
            margin_x_mm=margin_x_mm,
            margin_y_mm=margin_y_mm,
        )
        metadata.validate()
        return metadata

    def validate(self) -> None:
        """Validate physical dimensions and grid geometry."""
        if self.rows <= 0 or self.columns <= 0:
            raise ValueError("grid_shape values must be positive")
        if self.marker_size_mm <= 0 or self.marker_spacing_mm < 0:
            raise ValueError("Marker size must be positive and spacing non-negative")

        grid_width = (
            self.columns * self.marker_size_mm
            + (self.columns - 1) * self.marker_spacing_mm
        )
        grid_height = self.rows * self.marker_size_mm + (self.rows - 1) * self.marker_spacing_mm
        expected_width = grid_width + 2 * self.margin_x_mm
        expected_height = grid_height + 2 * self.margin_y_mm
        if not np.isclose(expected_width, self.board_width_mm) or not np.isclose(
            expected_height, self.board_height_mm
        ):
            raise ValueError(
                "board_size_mm is inconsistent with grid, marker, spacing, and margin values"
            )


def build_custom_board(base_path: Path) -> Path:
    """Infer marker placement/orientation and save a custom board definition."""
    metadata = BoardMetadata.from_mapping(load_yaml(base_path / METADATA_FILENAME))
    reference_image_path = list_images(base_path / "images")[0]
    image = cv2.imread(str(reference_image_path))
    if image is None:
        raise RuntimeError(f"Failed to read reference image: {reference_image_path}")

    detector = create_detector(metadata.dictionary)
    corners, ids = detect_markers(image, detector)
    if len(ids) == 0:
        raise RuntimeError(f"No ArUco markers detected in {reference_image_path}")
    if len(set(ids.tolist())) != len(ids):
        raise RuntimeError("Duplicate ArUco IDs detected in the reference image")

    centers = np.asarray([marker_corners.mean(axis=0) for marker_corners in corners])
    column_indices = _cluster_axis(centers[:, 0], metadata.columns)
    row_indices = _cluster_axis(centers[:, 1], metadata.rows)
    cells = list(zip(row_indices.tolist(), column_indices.tolist(), strict=True))
    if len(set(cells)) != len(cells):
        raise RuntimeError("Multiple markers were assigned to the same grid cell")

    markers = [
        _marker_entry(marker_id, marker_corners, row, column, metadata)
        for marker_id, marker_corners, (row, column) in zip(ids, corners, cells, strict=True)
    ]
    markers.sort(key=lambda marker: marker["grid_cell"])

    occupied_cells = {tuple(marker["grid_cell"]) for marker in markers}
    missing_cells = [
        [row, column]
        for row in range(metadata.rows)
        for column in range(metadata.columns)
        if (row, column) not in occupied_cells
    ]

    output_path = base_path / BOARD_FILENAME
    save_yaml(
        output_path,
        {
            "format_version": 1,
            "dictionary": metadata.dictionary,
            "units": "mm",
            "coordinate_system": {
                "origin": "center_of_board",
                "x_axis": "right_in_reference_image",
                "y_axis": "up_in_reference_image",
                "z_axis": "above_board",
            },
            "board_size_mm": [metadata.board_width_mm, metadata.board_height_mm],
            "grid_shape": [metadata.rows, metadata.columns],
            "marker_size_mm": metadata.marker_size_mm,
            "marker_spacing_mm": metadata.marker_spacing_mm,
            "margin_mm": [metadata.margin_x_mm, metadata.margin_y_mm],
            "reference_image": reference_image_path.name,
            "detected_marker_count": len(markers),
            "missing_grid_cells": missing_cells,
            "markers": markers,
        },
    )
    return output_path


def _marker_entry(
    marker_id: np.int32,
    image_corners: np.ndarray,
    row: int,
    column: int,
    metadata: BoardMetadata,
) -> dict[str, Any]:
    """Build one marker record in OpenCV's canonical corner order."""
    top_left_index = int(np.argmin(image_corners[:, 0] + image_corners[:, 1]))
    rotation_cw_deg = ((4 - top_left_index) % 4) * 90

    pitch = metadata.marker_size_mm + metadata.marker_spacing_mm
    x0 = -metadata.board_width_mm / 2 + metadata.margin_x_mm + column * pitch
    y0 = metadata.board_height_mm / 2 - metadata.margin_y_mm - row * pitch
    size = metadata.marker_size_mm
    geometric_corners = [
        [x0, y0, 0.0],
        [x0 + size, y0, 0.0],
        [x0 + size, y0 - size, 0.0],
        [x0, y0 - size, 0.0],
    ]
    canonical_corners = [
        geometric_corners[(canonical_index - top_left_index) % 4]
        for canonical_index in range(4)
    ]

    return {
        "id": int(marker_id),
        "grid_cell": [int(row), int(column)],
        "rotation_cw_deg": rotation_cw_deg,
        "corners_mm": canonical_corners,
    }


def _cluster_axis(values: np.ndarray, group_count: int) -> np.ndarray:
    """Cluster near-axis-aligned marker centers into ordered grid groups."""
    if len(values) < group_count:
        raise RuntimeError(f"Cannot infer {group_count} grid groups from {len(values)} detections")

    centers = np.linspace(float(values.min()), float(values.max()), group_count)
    labels = np.zeros(len(values), dtype=np.int32)
    for _ in range(100):
        labels = np.argmin(np.abs(values[:, None] - centers[None, :]), axis=1)
        new_centers = centers.copy()
        for group_index in range(group_count):
            group_values = values[labels == group_index]
            if len(group_values):
                new_centers[group_index] = float(group_values.mean())
        if np.allclose(new_centers, centers):
            centers = new_centers
            break
        centers = new_centers

    if np.any(np.bincount(labels, minlength=group_count) == 0):
        raise RuntimeError("Could not infer every grid row/column from the reference image")

    order = np.argsort(centers)
    remap = np.empty(group_count, dtype=np.int32)
    remap[order] = np.arange(group_count, dtype=np.int32)
    return remap[labels]


def _int_pair(data: Mapping[str, Any], key: str) -> tuple[int, int]:
    values = data[key]
    if not isinstance(values, list) or len(values) != 2:
        raise ValueError(f"{key} must contain exactly two values")
    return int(values[0]), int(values[1])


def _float_pair(data: Mapping[str, Any], key: str) -> tuple[float, float]:
    values = data[key]
    if not isinstance(values, list) or len(values) != 2:
        raise ValueError(f"{key} must contain exactly two values")
    return float(values[0]), float(values[1])
