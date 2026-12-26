"""Tests for camera pose estimation from detected board corners."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

import cv2
import numpy as np

from calibration.board import OrderedArucoBoard
from calibration.intrinsics import CALIBRATION_FORMAT_VERSION, CameraCalibration
from calibration.io import load_yaml, save_yaml
from reconstruction.pose import (
    METADATA_FILENAME,
    BoardPoseEstimator,
    PoseEstimate,
    PoseFrame,
    PoseSequence,
    SkipReason,
    load_poses,
    save_pose_sequence,
)
from reconstruction.video import VideoInfo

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

    def test_loads_saved_poses(self) -> None:
        with TemporaryDirectory() as directory:
            estimate = self._save_poses(Path(directory), self.calibration)

            poses = load_poses(Path(directory))

        self.assertEqual(poses.video_path.name, "video.mp4")
        self.assertEqual(poses.frame_indices, (144,))
        np.testing.assert_allclose(
            poses.transforms_board_from_camera[0],
            estimate.transform_board_from_camera,
        )
        self.assertEqual(poses.calibration.image_size_px, self.calibration.image_size_px)
        self.assertEqual(poses.calibration.board.metadata, BOARD.metadata)
        self.assertEqual(poses.without_frames({144}).frame_indices, ())
        self.assertEqual(poses.without_frames({150}).frame_indices, (144,))

    def test_loaded_calibration_ignores_later_changes_of_its_file(self) -> None:
        with TemporaryDirectory() as directory:
            calibration_path = Path(directory) / "calibration.yaml"
            self._write_calibration(calibration_path, focal_length_scale=1.0)
            self._save_poses(Path(directory), CameraCalibration.load(calibration_path))
            self._write_calibration(calibration_path, focal_length_scale=1.1)

            calibration = load_poses(Path(directory)).calibration

        np.testing.assert_array_equal(calibration.camera_matrix, self.calibration.camera_matrix)
        np.testing.assert_array_equal(
            calibration.distortion.ravel(), self.calibration.distortion.ravel()
        )

    def test_rejects_poses_saved_without_intrinsics(self) -> None:
        with TemporaryDirectory() as directory:
            self._write_calibration(Path(directory) / "calibration.yaml", focal_length_scale=1.0)
            self._save_poses(Path(directory), self.calibration)
            metadata_path = Path(directory) / METADATA_FILENAME
            save_yaml(metadata_path, load_yaml(metadata_path) | {"format_version": 2})

            with self.assertRaisesRegex(ValueError, "version 2.*Estimate the poses again"):
                load_poses(Path(directory))

    def _save_poses(self, directory: Path, calibration: CameraCalibration) -> PoseEstimate:
        """Save the pose of one fixture frame and return its estimate."""
        estimate = self._estimate(self._fixture_markers(144))
        assert isinstance(estimate, PoseEstimate)
        sequence = PoseSequence(
            poses=(PoseFrame(frame_index=144, timestamp_s=4.8, estimate=estimate),),
            sampled_frame_count=1,
            skipped_frames=(),
            video_info=VideoInfo(30.0, 200, calibration.image_size_px),
            calibration=calibration,
            board=BOARD,
            video_path=directory / "video.mp4",
            sample_fps=5.0,
        )
        save_pose_sequence(sequence, directory)
        return estimate

    def _write_calibration(self, path: Path, focal_length_scale: float) -> None:
        camera_matrix = self.calibration.camera_matrix.copy()
        camera_matrix[0, 0] *= focal_length_scale
        save_yaml(
            path,
            {
                "format_version": CALIBRATION_FORMAT_VERSION,
                "image_size_px": list(self.calibration.image_size_px),
                "board": BOARD.metadata.to_mapping(),
                "camera_matrix": camera_matrix.tolist(),
                "distortion_coefficients": self.calibration.distortion.ravel().tolist(),
            },
        )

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
