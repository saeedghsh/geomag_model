"""Tests for camera pose estimation from detected board corners."""

import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import cv2
import numpy as np

from calibration.board import OrderedArucoBoard
from calibration.intrinsics import CameraCalibration
from calibration.io import load_yaml
from reconstruction.pose import BoardPoseEstimator, PoseEstimate, SkipReason

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "pose_regression_corners.yaml"
BOARD = OrderedArucoBoard.from_mapping(
    {
        "dictionary": "DICT_5X5_100",
        "grid_shape": [9, 9],
        "marker_size_mm": 50.0,
        "marker_spacing_mm": 10.0,
    }
)
CENTER_TOLERANCE_MM = 10.0
IMAGE = np.zeros((1920, 1080, 3), dtype=np.uint8)
MarkerCorners = dict[int, np.ndarray]


class BoardPoseEstimatorTest(unittest.TestCase):
    """Validate solved poses and the checks that reject unreliable ones."""

    fixture: dict[str, Any]
    calibration: CameraCalibration

    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture = load_yaml(FIXTURE_PATH)
        width, height = cls.fixture["image_size_px"]
        cls.calibration = CameraCalibration(
            camera_name="fixture",
            image_size_px=(width, height),
            camera_matrix=np.asarray(cls.fixture["camera_matrix"], dtype=np.float64),
            distortion=np.asarray(cls.fixture["distortion_coefficients"], dtype=np.float64),
            board=BOARD,
        )

    def test_recovers_camera_center_from_real_detections(self) -> None:
        for frame_index, frame in self.fixture["frames"].items():
            with self.subTest(frame_index=frame_index):
                estimate = self._estimate(self._fixture_markers(frame_index))

                assert isinstance(estimate, PoseEstimate)
                center = estimate.transform_board_from_camera[:3, 3]
                offset_mm = np.linalg.norm(center - frame["expected_camera_center_mm"])
                self.assertLess(offset_mm, CENTER_TOLERANCE_MM)

    def test_rejects_too_few_markers(self) -> None:
        markers = dict(list(self._fixture_markers(144).items())[:3])

        self.assertEqual(self._estimate(markers), SkipReason.TOO_FEW_MARKERS)

    def test_rejects_low_inlier_ratio(self) -> None:
        markers = self._fixture_markers(144)
        rng = np.random.default_rng(0)
        for marker_id in list(markers)[: int(0.7 * len(markers))]:
            markers[marker_id] = rng.uniform((0, 0), (1080, 1920), (4, 2)).astype(np.float32)

        self.assertEqual(self._estimate(markers), SkipReason.LOW_INLIER_RATIO)

    def test_rejects_camera_below_board(self) -> None:
        # Looking up at the board from z = -700 mm, as if it were transparent.
        markers = self._project_board(rvec=np.zeros(3), tvec=np.asarray([0.0, 0.0, 700.0]))

        self.assertEqual(self._estimate(markers), SkipReason.CAMERA_BELOW_BOARD)

    def test_rejects_high_reprojection_error(self) -> None:
        def diverged_refinement(*args: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            rvec, tvec = args[4], args[5]
            return rvec, tvec + np.asarray([[20.0], [0.0], [0.0]])

        with patch("reconstruction.pose.cv2.solvePnPRefineLM", side_effect=diverged_refinement):
            result = self._estimate(self._fixture_markers(144))

        self.assertEqual(result, SkipReason.HIGH_REPROJECTION_ERROR)

    def _fixture_markers(self, frame_index: int) -> MarkerCorners:
        markers = self.fixture["frames"][frame_index]["markers"]
        return {
            marker_id: np.asarray(values, dtype=np.float32).reshape(4, 2)
            for marker_id, values in markers.items()
        }

    def _project_board(self, rvec: np.ndarray, tvec: np.ndarray) -> MarkerCorners:
        return {
            marker_id: cv2.projectPoints(
                corners,
                rvec,
                tvec,
                self.calibration.camera_matrix,
                self.calibration.distortion,
            )[0]
            .reshape(4, 2)
            .astype(np.float32)
            for marker_id, corners in BOARD.marker_corners.items()
        }

    def _estimate(self, markers: MarkerCorners) -> PoseEstimate | SkipReason:
        detections = list(markers.values()), np.asarray(list(markers), dtype=np.int32)
        with patch("reconstruction.pose.detect_markers", return_value=detections):
            return BoardPoseEstimator(BOARD, self.calibration).estimate(IMAGE)


if __name__ == "__main__":
    unittest.main()
