"""ArUco detection helpers."""

from typing import Any

import cv2
import numpy as np

MAX_CORNER_WINDOW_HALF_SIZE_PX = 5
CORNER_MAX_ITERATIONS = 30
CORNER_MIN_SHIFT_PX = 0.01
SRGB_LINEAR_SEGMENT_END = 0.04045


def dictionary_from_name(name: str) -> Any:
    """Return an OpenCV predefined ArUco dictionary by symbolic name."""
    dictionary_id = getattr(cv2.aruco, name, None)
    if not isinstance(dictionary_id, int):
        raise ValueError(f"Unknown OpenCV ArUco dictionary: {name}")

    return cv2.aruco.getPredefinedDictionary(dictionary_id)


def create_detector(dictionary_name: str) -> Any:
    """Create a detector whose corners `detect_markers` refines to subpixel accuracy."""
    return cv2.aruco.ArucoDetector(dictionary_from_name(dictionary_name))


def detect_markers(image: np.ndarray, detector: Any) -> tuple[list[np.ndarray], np.ndarray]:
    """Detect markers in a BGR image and return their subpixel corners and IDs."""
    corners, ids, _ = detector.detectMarkers(image)
    if ids is None:
        return [], np.empty(0, dtype=np.int32)

    intensity = _linear_intensity(image)
    modules_per_side = detector.getDictionary().markerSize + 2
    refined_corners = [
        _refine_corners(
            intensity,
            np.asarray(marker_corners, dtype=np.float32).reshape(4, 2),
            modules_per_side,
        )
        for marker_corners in corners
    ]
    return refined_corners, np.asarray(ids, dtype=np.int32).reshape(-1)


def _refine_corners(
    intensity: np.ndarray,
    corners: np.ndarray,
    modules_per_side: int,
) -> np.ndarray:
    """Refine one marker's corners without looking past its one-module black border."""
    shortest_side_px = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1).min()
    half_size = int(np.clip(shortest_side_px / modules_per_side, 1, MAX_CORNER_WINDOW_HALF_SIZE_PX))
    refined = cv2.cornerSubPix(
        intensity,
        corners.reshape(-1, 1, 2).copy(),
        (half_size, half_size),
        (-1, -1),
        (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT,
            CORNER_MAX_ITERATIONS,
            CORNER_MIN_SHIFT_PX,
        ),
    )
    return np.asarray(refined).reshape(4, 2)


def _linear_intensity(image: np.ndarray) -> np.ndarray:
    """Undo the sRGB encoding of a BGR image and return gray values proportional to light.

    Blur mixes light, but the camera stores gamma-encoded values. In those, a blurred edge between
    white paper and a black marker appears shifted into the black, which shrinks every marker.
    """
    encoded = np.arange(256, dtype=np.float32) / 255.0
    linear = np.where(
        encoded <= SRGB_LINEAR_SEGMENT_END,
        encoded / 12.92,
        ((encoded + 0.055) / 1.055) ** 2.4,
    )
    return np.asarray(cv2.LUT(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), linear.astype(np.float32)))
