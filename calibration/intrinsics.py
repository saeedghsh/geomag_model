"""Load camera intrinsics, ordered board geometry, and compatible image scaling."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from calibration.board import OrderedArucoBoard
from calibration.io import load_yaml

CALIBRATION_FORMAT_VERSION = 2
PAIR_SIZE = 2


@dataclass(frozen=True)
class CameraCalibration:
    """Intrinsic camera calibration and its immutable ordered board definition."""

    camera_name: str
    image_size_px: tuple[int, int]
    camera_matrix: np.ndarray
    distortion: np.ndarray
    board: OrderedArucoBoard

    @classmethod
    def load(cls, path: Path) -> "CameraCalibration":
        """Load intrinsic parameters and inline board geometry from calibration YAML."""
        data = load_yaml(path)
        if data.get("format_version") != CALIBRATION_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported camera calibration schema in {path}. "
                "Recalibrate with the ordered-board workflow."
            )

        board_data = data.get("board")
        if not isinstance(board_data, dict):
            raise ValueError(f"Calibration file has no inline board definition: {path}")

        image_size = _image_size(data)
        camera_matrix = np.asarray(data["camera_matrix"], dtype=np.float64)
        if camera_matrix.shape != (3, 3):
            raise ValueError(f"camera_matrix must be 3x3 in {path}")

        distortion = np.asarray(data["distortion_coefficients"], dtype=np.float64).reshape(-1, 1)
        return cls(
            camera_name=str(data.get("camera_name", "camera")),
            image_size_px=image_size,
            camera_matrix=camera_matrix,
            distortion=distortion,
            board=OrderedArucoBoard.from_mapping(board_data),
        )

    def project(
        self,
        points_mm: np.ndarray,
        transform_board_from_camera: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the pixel positions and camera depths (mm) of points in board coordinates."""
        camera_from_board = np.linalg.inv(transform_board_from_camera)
        points = points_mm @ camera_from_board[:3, :3].T + camera_from_board[:3, 3]
        pixels, _ = cv2.projectPoints(
            points,
            np.zeros(3),
            np.zeros(3),
            self.camera_matrix,
            self.distortion,
        )
        return pixels.reshape(-1, 2), points[:, 2]

    def for_image_size(self, image_size_px: tuple[int, int]) -> "CameraCalibration":
        """Scale intrinsics when resolution changes without changing aspect ratio."""
        if image_size_px == self.image_size_px:
            return self

        source_width, source_height = self.image_size_px
        target_width, target_height = image_size_px
        scale_x = target_width / source_width
        scale_y = target_height / source_height
        if not np.isclose(scale_x, scale_y, rtol=0.01):
            raise ValueError(
                "Video and calibration image aspect ratios differ. Calibrate the camera "
                "using the same camera mode/aspect ratio as the reconstruction video."
            )

        camera_matrix = self.camera_matrix.copy()
        camera_matrix[0, :] *= scale_x
        camera_matrix[1, :] *= scale_y
        camera_matrix[2, 2] = 1.0
        return CameraCalibration(
            camera_name=self.camera_name,
            image_size_px=image_size_px,
            camera_matrix=camera_matrix,
            distortion=self.distortion.copy(),
            board=self.board,
        )


def _image_size(data: dict[str, Any]) -> tuple[int, int]:
    """Read the image width and height from calibration metadata."""
    values = data.get("image_size_px")
    if not isinstance(values, list) or len(values) != PAIR_SIZE:
        raise ValueError("image_size_px must contain [width, height]")
    width, height = int(values[0]), int(values[1])
    if width <= 0 or height <= 0:
        raise ValueError("image_size_px values must be positive")
    return width, height
