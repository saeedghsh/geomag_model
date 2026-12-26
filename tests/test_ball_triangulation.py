"""Tests for locating balls from detections in many views."""

import unittest
from pathlib import Path

import cv2
import numpy as np

from calibration.board import OrderedArucoBoard
from calibration.intrinsics import CameraCalibration
from reconstruction.ball_triangulation import (
    BallView,
    align_balls,
    create_ball_view,
    locate_balls,
)
from reconstruction.pose import SavedPoses
from reconstruction.structure import VideoReconstruction, align_videos

CALIBRATION = CameraCalibration(
    camera_name="synthetic",
    image_size_px=(1080, 1920),
    camera_matrix=np.array([[1400.0, 0.0, 540.0], [0.0, 1400.0, 960.0], [0.0, 0.0, 1.0]]),
    distortion=np.array([0.1, -0.2, 0.0, 0.0, 0.1]),
    board=OrderedArucoBoard.from_mapping(
        {
            "dictionary": "DICT_5X5_100",
            "grid_shape": [9, 9],
            "marker_size_mm": 50.0,
            "marker_spacing_mm": 10.0,
        }
    ),
)
BALLS_MM = np.array(
    [
        [0.0, 0.0, 6.0],
        [70.0, 0.0, 6.0],
        [35.0, 60.0, 6.0],
        [35.0, 20.0, 63.0],
        [-80.0, 50.0, 120.0],
        [60.0, -90.0, 200.0],
    ]
)
VIEW_COUNT = 60
CAMERA_DISTANCE_MM = 700.0
CAMERA_HEIGHT_MM = 450.0
NOISE_PX = 1.5
VISIBLE_FRACTION = 0.5
VIDEO_OFFSET_MM = np.array([1.0, -2.0, 0.5])
TOLERANCE_MM = 1.0


def camera_poses() -> list[np.ndarray]:
    """Return poses on a circle around the board, all looking at the structure."""
    poses = []
    for angle in np.linspace(0.0, 2 * np.pi, VIEW_COUNT, endpoint=False):
        center = np.array(
            [
                CAMERA_DISTANCE_MM * np.cos(angle),
                CAMERA_DISTANCE_MM * np.sin(angle),
                CAMERA_HEIGHT_MM,
            ]
        )
        forward = np.array([0.0, 0.0, 100.0]) - center
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack([right, np.cross(forward, right), forward])
        pose[:3, 3] = center
        poses.append(pose)
    return poses


def project(points_mm: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Project board points into a distorted image."""
    camera_from_board = np.linalg.inv(pose)
    rotation, _ = cv2.Rodrigues(camera_from_board[:3, :3])
    pixels, _ = cv2.projectPoints(
        points_mm,
        rotation,
        camera_from_board[:3, 3],
        CALIBRATION.camera_matrix,
        CALIBRATION.distortion,
    )
    return np.asarray(pixels.reshape(-1, 2))


def observe(balls_mm: np.ndarray, seed: int = 0) -> list[BallView]:
    """Return noisy views in which every ball is missed half of the time."""
    rng = np.random.default_rng(seed)
    views = []
    for pose in camera_poses():
        seen = balls_mm[rng.random(len(balls_mm)) < VISIBLE_FRACTION]
        pixels = project(seen, pose) if len(seen) else np.empty((0, 2))
        noise = rng.normal(0.0, NOISE_PX, pixels.shape)
        clutter = rng.uniform((300, 600), (780, 1300), (5, 2))
        views.append(create_ball_view(np.vstack([pixels + noise, clutter]), pose, CALIBRATION))
    return views


def reconstruct(name: str, balls_mm: np.ndarray, seed: int) -> VideoReconstruction:
    """Reconstruct one simulated video."""
    views = observe(balls_mm, seed)
    poses = SavedPoses(
        video_path=Path(name),
        source_fps=30.0,
        sample_fps=5.0,
        calibration=CALIBRATION,
        frame_indices=tuple(range(VIEW_COUNT)),
        transforms_board_from_camera=np.stack(camera_poses()),
    )
    return VideoReconstruction(poses, tuple(views), locate_balls(views, CALIBRATION))


class LocateBallsTest(unittest.TestCase):
    """Validate positions, support and rejection of false points."""

    def test_finds_every_ball_and_nothing_else(self) -> None:
        balls = locate_balls(observe(BALLS_MM), CALIBRATION)

        self.assertEqual(len(balls.positions_mm), len(BALLS_MM))
        for expected in BALLS_MM:
            offsets = np.linalg.norm(balls.positions_mm - expected, axis=1)
            self.assertLess(offsets.min(), TOLERANCE_MM)
        self.assertTrue((balls.frame_counts > 0.3 * VIEW_COUNT).all())
        self.assertTrue((balls.standard_errors_mm < TOLERANCE_MM).all())

    def test_ignores_background_that_does_not_turn_with_the_board(self) -> None:
        fixed_px = np.array([[500.0, 900.0], [600.0, 1000.0], [450.0, 1100.0]])
        views = [create_ball_view(fixed_px, pose, CALIBRATION) for pose in camera_poses()]

        balls = locate_balls(views, CALIBRATION)

        # Points on the turning axis stay in place, so only detections off that axis are tested.
        self.assertEqual(len(balls.positions_mm), 0)

    def test_accepts_views_without_detections(self) -> None:
        views = [create_ball_view(np.empty((0, 2)), pose, CALIBRATION) for pose in camera_poses()]

        self.assertEqual(len(locate_balls(views, CALIBRATION).positions_mm), 0)


class AlignVideosTest(unittest.TestCase):
    """Validate the check that several videos show one structure at the same place."""

    def test_corrects_a_small_offset(self) -> None:
        first = reconstruct("first.mp4", BALLS_MM, seed=1)
        second = reconstruct("second.mp4", BALLS_MM + VIDEO_OFFSET_MM, seed=2)

        _, alignment = align_videos([first, second])

        transform = alignment.transform_reference_from_video
        aligned = second.balls.positions_mm @ transform[:3, :3].T + transform[:3, 3]
        for expected in BALLS_MM:
            offsets = np.linalg.norm(aligned - expected, axis=1)
            self.assertLess(offsets.min(), TOLERANCE_MM)

    def test_refuses_videos_that_do_not_line_up(self) -> None:
        first = reconstruct("first.mp4", BALLS_MM, seed=1)
        moved = BALLS_MM * np.array([1.0, -1.0, 1.0]) + np.array([25.0, 0.0, 0.0])
        second = reconstruct("second.mp4", moved, seed=2)

        with self.assertRaises(ValueError):
            align_videos([first, second])

    def test_alignment_recovers_a_rotation(self) -> None:
        angle = np.radians(0.8)
        rotation = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0.0],
                [np.sin(angle), np.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )

        alignment = align_balls(BALLS_MM @ rotation.T, BALLS_MM)

        self.assertAlmostEqual(alignment.rotation_deg, 0.8, places=3)
        self.assertAlmostEqual(alignment.median_residual_mm, 0.0, places=6)
        self.assertTrue(alignment.is_consistent)


if __name__ == "__main__":
    unittest.main()
