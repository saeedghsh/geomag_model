"""Tests for calibration and pose setup without a custom-board sidecar."""

import inspect
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from calibration.camera import (
    CalibrationDataset,
    CalibrationParameters,
    calibrate_camera,
)
from calibration.intrinsics import CALIBRATION_FORMAT_VERSION, CameraCalibration
from calibration.io import load_yaml, save_yaml
from reconstruction.pose import BoardPoseEstimator, estimate_video_poses

CANONICAL_BOARD = {
    "dictionary": "DICT_5X5_100",
    "grid_shape": [9, 9],
    "marker_size_mm": 50.0,
    "marker_spacing_mm": 10.0,
}


class OrderedBoardPipelineTest(unittest.TestCase):
    """Validate inline board schemas shared by calibration and pose estimation."""

    def test_calibration_writes_inline_board_without_sidecar(self) -> None:
        view_count = 5
        dataset = CalibrationDataset(
            object_points=[np.zeros((16, 3), dtype=np.float32) for _ in range(view_count)],
            image_points=[np.zeros((16, 2), dtype=np.float32) for _ in range(view_count)],
            view_records=[
                {"image": f"view_{index}.png", "marker_count": 4, "marker_ids": [0, 1, 2, 3]}
                for index in range(view_count)
            ],
            skipped_images=[],
            image_size=(640, 480),
        )
        parameters = CalibrationParameters(
            camera_matrix=np.eye(3, dtype=np.float64),
            distortion=np.zeros((5, 1), dtype=np.float64),
            rotation_vectors=tuple(np.zeros((3, 1), dtype=np.float64) for _ in range(view_count)),
            translation_vectors=tuple(
                np.zeros((3, 1), dtype=np.float64) for _ in range(view_count)
            ),
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            base_path = Path(temporary_directory)
            save_yaml(base_path / "metadata.yaml", CANONICAL_BOARD)
            with (
                patch("calibration.camera._collect_views", return_value=dataset),
                patch(
                    "calibration.camera._estimate_parameters",
                    return_value=(0.25, parameters),
                ),
                patch("calibration.camera._add_view_errors"),
            ):
                summary = calibrate_camera(base_path, "test camera")

            calibration_data = load_yaml(summary.output_path)

        self.assertEqual(calibration_data["format_version"], CALIBRATION_FORMAT_VERSION)
        self.assertEqual(calibration_data["board"], CANONICAL_BOARD)
        self.assertNotIn("board_file", calibration_data)
        self.assertNotIn("dictionary", calibration_data)

    def test_pose_setup_uses_board_embedded_in_calibration(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            calibration_path = Path(temporary_directory) / "calibration.yaml"
            save_yaml(
                calibration_path,
                {
                    "format_version": CALIBRATION_FORMAT_VERSION,
                    "camera_name": "test camera",
                    "image_size_px": [640, 480],
                    "camera_matrix": [
                        [500.0, 0.0, 320.0],
                        [0.0, 500.0, 240.0],
                        [0.0, 0.0, 1.0],
                    ],
                    "distortion_coefficients": [0.0, 0.0, 0.0, 0.0, 0.0],
                    "board": CANONICAL_BOARD,
                },
            )
            calibration = CameraCalibration.load(calibration_path)

        estimator = BoardPoseEstimator(calibration.board, calibration)
        self.assertIsNotNone(estimator)
        self.assertEqual(calibration.board.size_mm, (530.0, 530.0))
        self.assertEqual(calibration.board.marker_ids, tuple(range(81)))
        self.assertEqual(
            list(inspect.signature(estimate_video_poses).parameters),
            ["video_path", "sample_fps", "calibration_path"],
        )

    def test_obsolete_custom_board_calibration_schema_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            calibration_path = Path(temporary_directory) / "old_calibration.yaml"
            save_yaml(
                calibration_path,
                {
                    "format_version": 1,
                    "image_size_px": [640, 480],
                    "camera_matrix": np.eye(3).tolist(),
                    "distortion_coefficients": [0.0, 0.0, 0.0, 0.0, 0.0],
                    "board_file": "custom_aruco_board.yaml",
                },
            )

            with self.assertRaisesRegex(ValueError, "Recalibrate with the ordered-board workflow"):
                CameraCalibration.load(calibration_path)


if __name__ == "__main__":
    unittest.main()
