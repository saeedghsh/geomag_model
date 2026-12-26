"""Rectify video images onto the physical board plane."""

import cv2
import numpy as np

from calibration.intrinsics import CameraCalibration

DEFAULT_MAX_IMAGE_SIDE_PX = 256
BGR_IMAGE_DIMENSIONS = 3
BGR_CHANNEL_COUNT = 3


class BoardImageProjector:
    """Project a calibrated camera frame onto a top-down image of the board."""

    def __init__(
        self,
        board_size_mm: tuple[float, float],
        calibration: CameraCalibration,
        max_image_side_px: int = DEFAULT_MAX_IMAGE_SIDE_PX,
    ) -> None:
        if max_image_side_px <= 1:
            raise ValueError("max_image_side_px must be greater than one")

        self._calibration = calibration
        self._image_size_px = _rectified_image_size(board_size_mm, max_image_side_px)
        self._board_corners = _board_corners(board_size_mm)
        self._destination_corners = _destination_corners(self._image_size_px)
        self._undistort_maps = cv2.initUndistortRectifyMap(
            calibration.camera_matrix,
            calibration.distortion,
            None,
            calibration.camera_matrix,
            calibration.image_size_px,
            cv2.CV_32FC1,
        )

    @property
    def image_size_px(self) -> tuple[int, int]:
        """Return the width and height of the rectified board image."""
        return self._image_size_px

    def project(
        self,
        image: np.ndarray,
        transform_board_from_camera: np.ndarray,
    ) -> np.ndarray:
        """Rectify one source frame so the board fills its physical rectangle."""
        _validate_source_image(image, self._calibration.image_size_px)
        undistorted = cv2.remap(
            image,
            self._undistort_maps[0],
            self._undistort_maps[1],
            cv2.INTER_LINEAR,
        )
        source_corners = _project_board_corners(
            self._board_corners,
            transform_board_from_camera,
            self._calibration.camera_matrix,
        )
        homography = cv2.getPerspectiveTransform(
            source_corners.astype(np.float32),
            self._destination_corners,
        )
        rectified = cv2.warpPerspective(
            undistorted,
            homography,
            self._image_size_px,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(230, 230, 230),
        )
        return rectified


def _rectified_image_size(
    board_size_mm: tuple[float, float],
    max_image_side_px: int,
) -> tuple[int, int]:
    width_mm, height_mm = board_size_mm
    if width_mm <= 0 or height_mm <= 0:
        raise ValueError("Board dimensions must be positive")

    scale = max_image_side_px / max(width_mm, height_mm)
    width_px = max(2, round(width_mm * scale))
    height_px = max(2, round(height_mm * scale))
    return width_px, height_px


def _board_corners(size_mm: tuple[float, float]) -> np.ndarray:
    """Return board corners as top-left, top-right, bottom-right, bottom-left."""
    width, height = size_mm
    return np.asarray(
        [
            [-width / 2.0, height / 2.0, 0.0],
            [width / 2.0, height / 2.0, 0.0],
            [width / 2.0, -height / 2.0, 0.0],
            [-width / 2.0, -height / 2.0, 0.0],
        ],
        dtype=np.float64,
    )


def _destination_corners(image_size_px: tuple[int, int]) -> np.ndarray:
    width, height = image_size_px
    return np.asarray(
        [
            [0.0, 0.0],
            [float(width - 1), 0.0],
            [float(width - 1), float(height - 1)],
            [0.0, float(height - 1)],
        ],
        dtype=np.float32,
    )


def _project_board_corners(
    board_corners: np.ndarray,
    transform_board_from_camera: np.ndarray,
    camera_matrix: np.ndarray,
) -> np.ndarray:
    transform_camera_from_board = np.linalg.inv(transform_board_from_camera)
    rotation = transform_camera_from_board[:3, :3]
    translation = transform_camera_from_board[:3, 3]
    rotation_vector, _ = cv2.Rodrigues(rotation)
    projected, _ = cv2.projectPoints(
        board_corners,
        rotation_vector,
        translation,
        camera_matrix,
        None,
    )
    return projected.reshape(-1, 2)


def _validate_source_image(image: np.ndarray, image_size_px: tuple[int, int]) -> None:
    expected_width, expected_height = image_size_px
    if image.ndim != BGR_IMAGE_DIMENSIONS or image.shape[2] != BGR_CHANNEL_COUNT:
        raise ValueError(f"Expected a BGR image, got shape {image.shape}")
    if image.shape[1] != expected_width or image.shape[0] != expected_height:
        raise ValueError(
            "Source frame size does not match the camera calibration: "
            f"expected {(expected_width, expected_height)}, "
            f"got {(image.shape[1], image.shape[0])}"
        )
