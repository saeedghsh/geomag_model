"""ArUco detection helpers."""

from typing import Any

import cv2
import numpy as np


def dictionary_from_name(name: str) -> Any:
    """Return an OpenCV predefined ArUco dictionary by symbolic name."""
    dictionary_id = getattr(cv2.aruco, name, None)
    if not isinstance(dictionary_id, int):
        raise ValueError(f"Unknown OpenCV ArUco dictionary: {name}")

    return cv2.aruco.getPredefinedDictionary(dictionary_id)


def create_detector(dictionary_name: str) -> Any:
    """Create a detector with subpixel corner refinement enabled."""
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(dictionary_from_name(dictionary_name), parameters)


def detect_markers(image: np.ndarray, detector: Any) -> tuple[list[np.ndarray], np.ndarray]:
    """Detect markers and normalize returned corner/id shapes."""
    corners, ids, _ = detector.detectMarkers(image)
    if ids is None:
        return [], np.empty(0, dtype=np.int32)

    normalized_corners = [
        np.asarray(marker_corners, dtype=np.float32).reshape(4, 2)
        for marker_corners in corners
    ]
    return normalized_corners, np.asarray(ids, dtype=np.int32).reshape(-1)
