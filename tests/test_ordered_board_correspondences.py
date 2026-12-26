"""Tests for ordered-board correspondences and saved pose metadata."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from calibration.board import OrderedArucoBoard
from calibration.camera import _collect_views
from calibration.intrinsics import CameraCalibration
from calibration.io import load_yaml
from reconstruction.pose import (
    POSE_METADATA_FORMAT_VERSION,
    PoseEstimate,
    PoseFrame,
    PoseSequence,
    save_pose_sequence,
)
from reconstruction.video import VideoInfo

CANONICAL_BOARD = {
    "dictionary": "DICT_5X5_100",
    "grid_shape": [9, 9],
    "marker_size_mm": 50.0,
    "marker_spacing_mm": 10.0,
}


class OrderedBoardCorrespondenceTest(unittest.TestCase):
    """Validate shared board matching in calibration and pose outputs."""

    def test_calibration_collects_correspondences_from_ordered_board(self) -> None:
        board = OrderedArucoBoard.from_mapping(CANONICAL_BOARD)
        image_paths = [Path(f"view_{index}.png") for index in range(5)]
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        detected_corners = [
            np.full((4, 2), float(marker_id), dtype=np.float32) for marker_id in range(4)
        ]
        detected_ids = np.arange(4, dtype=np.int32)

        with (
            patch("calibration.camera.list_images", return_value=image_paths),
            patch("calibration.camera.cv2.imread", return_value=image),
            patch(
                "calibration.camera.detect_markers",
                return_value=(detected_corners, detected_ids),
            ),
        ):
            dataset = _collect_views(Path("images"), object(), board)

        self.assertEqual(len(dataset.object_points), len(image_paths))
        self.assertEqual(len(dataset.image_points), len(image_paths))
        self.assertEqual(dataset.view_records[0]["marker_ids"], [0, 1, 2, 3])
        np.testing.assert_allclose(dataset.object_points[0][:4], board.marker_corners[0])

    def test_pose_metadata_embeds_ordered_board_and_intrinsics(self) -> None:
        board = OrderedArucoBoard.from_mapping(CANONICAL_BOARD)
        calibration = CameraCalibration(
            camera_name="test camera",
            image_size_px=(640, 480),
            camera_matrix=np.asarray([[500.1, 0.0, 320.2], [0.0, 499.9, 240.3], [0.0, 0.0, 1.0]]),
            distortion=np.asarray([[0.1], [-0.2], [0.001], [-0.002], [0.3]]),
            board=board,
        )
        estimate = PoseEstimate(
            transform_board_from_camera=np.eye(4, dtype=np.float64),
            marker_ids=(0, 1, 2, 3),
            image_corners_px=np.zeros((4, 4, 2), dtype=np.float32),
            inlier_corner_mask=np.ones((4, 4), dtype=np.bool_),
            inlier_corner_count=16,
            reprojection_rmse_px=0.1,
        )
        sequence = PoseSequence(
            poses=(PoseFrame(frame_index=0, timestamp_s=0.0, estimate=estimate),),
            sampled_frame_count=1,
            skipped_frames=(),
            video_info=VideoInfo(fps=30.0, frame_count=1, image_size_px=(640, 480)),
            calibration=calibration,
            board=board,
            video_path=Path("video.mp4"),
            sample_fps=5.0,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            _, metadata_path = save_pose_sequence(sequence, Path(temporary_directory))
            metadata = load_yaml(metadata_path)

        self.assertEqual(metadata["format_version"], POSE_METADATA_FORMAT_VERSION)
        self.assertEqual(metadata["board"], CANONICAL_BOARD)
        self.assertEqual(metadata["camera_name"], "test camera")
        self.assertEqual(metadata["image_size_px"], [640, 480])
        self.assertEqual(metadata["camera_matrix"], calibration.camera_matrix.tolist())
        self.assertEqual(metadata["distortion_coefficients"], [0.1, -0.2, 0.001, -0.002, 0.3])
        self.assertNotIn("custom_board_file", metadata)


if __name__ == "__main__":
    unittest.main()
