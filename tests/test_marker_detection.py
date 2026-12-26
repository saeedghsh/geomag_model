"""Tests for subpixel marker corner detection."""

import unittest

import cv2
import numpy as np

from calibration.aruco import create_detector, detect_markers, dictionary_from_name

DICTIONARY = "DICT_5X5_100"
IMAGE_SIDE_PX = 200
MARKER_TOP_LEFT_PX = 70
MARKER_SIDE_PX = 60
SUPERSAMPLING = 10
BLUR_SIGMA_PX = 1.2
PAPER_REFLECTANCE = 0.6
INK_REFLECTANCE = 0.03


class MarkerDetectionTest(unittest.TestCase):
    """Validate that blur does not make detected markers look too small."""

    def test_blurred_marker_keeps_its_size(self) -> None:
        corners, ids = detect_markers(_blurred_marker_photo(), create_detector(DICTIONARY))

        self.assertEqual(ids.tolist(), [7])
        sides_px = np.linalg.norm(corners[0] - np.roll(corners[0], 1, axis=0), axis=1)
        # Refining on the gamma-encoded image instead makes this marker 1.5 px too small.
        np.testing.assert_allclose(sides_px, MARKER_SIDE_PX, atol=0.5)

    def test_image_without_markers(self) -> None:
        blank = np.full((IMAGE_SIDE_PX, IMAGE_SIDE_PX, 3), 200, dtype=np.uint8)

        corners, ids = detect_markers(blank, create_detector(DICTIONARY))

        self.assertEqual(corners, [])
        self.assertEqual(ids.tolist(), [])


def _blurred_marker_photo() -> np.ndarray:
    """Render a marker, blur it as light, then encode it as an sRGB camera image."""
    marker_side = MARKER_SIDE_PX * SUPERSAMPLING
    marker = cv2.aruco.generateImageMarker(dictionary_from_name(DICTIONARY), 7, marker_side)
    side = IMAGE_SIDE_PX * SUPERSAMPLING
    light = np.full((side, side), PAPER_REFLECTANCE, dtype=np.float32)
    start = MARKER_TOP_LEFT_PX * SUPERSAMPLING
    light[start : start + marker_side, start : start + marker_side] = np.where(
        marker > 0, PAPER_REFLECTANCE, INK_REFLECTANCE
    )
    blurred = cv2.GaussianBlur(light, (0, 0), BLUR_SIGMA_PX * SUPERSAMPLING)
    pixels = cv2.resize(blurred, (IMAGE_SIDE_PX, IMAGE_SIDE_PX), interpolation=cv2.INTER_AREA)
    encoded = 1.055 * pixels ** (1.0 / 2.4) - 0.055
    gray = np.round(255.0 * encoded).astype(np.uint8)
    return np.repeat(gray[:, :, np.newaxis], 3, axis=2)


if __name__ == "__main__":
    unittest.main()
