"""Tests for detecting balls and scoring detections against labels."""

import unittest

import cv2
import numpy as np

from calibration.board import OrderedArucoBoard
from calibration.intrinsics import CameraCalibration
from reconstruction.ball_detection import BALL_DIAMETER_MM, detect_balls
from reconstruction.evaluation import LabelledFrame, match_detections

IMAGE_SIZE_PX = (1080, 1920)
FOCAL_PX = 1400.0
CAMERA_DISTANCE_MM = 800.0
CENTER_TOLERANCE_PX = 3.0
BACKDROP_BGR = (170, 170, 170)
ROD_BGR = (180, 170, 160)
BALL_BGR = (45, 65, 95)
HIGHLIGHT_BGR = (110, 140, 180)
CALIBRATION = CameraCalibration(
    camera_name="synthetic",
    image_size_px=IMAGE_SIZE_PX,
    camera_matrix=np.array([[FOCAL_PX, 0.0, 540.0], [0.0, FOCAL_PX, 960.0], [0.0, 0.0, 1.0]]),
    distortion=np.zeros((5, 1)),
    board=OrderedArucoBoard.from_mapping(
        {
            "dictionary": "DICT_5X5_100",
            "grid_shape": [9, 9],
            "marker_size_mm": 50.0,
            "marker_spacing_mm": 10.0,
        }
    ),
)
# The camera looks horizontally across the board from its front edge, 200 mm above it.
BOARD_FROM_CAMERA = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, -CAMERA_DISTANCE_MM],
        [0.0, -1.0, 0.0, 200.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


def project(point_mm: tuple[float, float, float]) -> tuple[np.ndarray, float]:
    """Return the image position and depth of a board point."""
    camera_from_board = np.linalg.inv(BOARD_FROM_CAMERA)
    point = camera_from_board[:3, :3] @ point_mm + camera_from_board[:3, 3]
    projected = CALIBRATION.camera_matrix @ point
    return projected[:2] / projected[2], point[2]


def draw_ball(image: np.ndarray, center_px: np.ndarray, radius_px: float) -> None:
    """Draw a dark bronze ball with a lighter reflection."""
    center = (round(center_px[0]), round(center_px[1]))
    cv2.circle(image, center, round(radius_px), BALL_BGR, cv2.FILLED, cv2.LINE_AA)
    cv2.circle(image, center, round(radius_px / 2), HIGHLIGHT_BGR, 2, cv2.LINE_AA)


class DetectBallsTest(unittest.TestCase):
    """Validate detections on simple drawings of balls and rods."""

    def setUp(self) -> None:
        width, height = IMAGE_SIZE_PX
        self.image = np.full((height, width, 3), BACKDROP_BGR, dtype=np.uint8)

    def test_finds_balls_at_different_distances_but_not_the_rod(self) -> None:
        points = [(-60.0, -150.0, 100.0), (60.0, 150.0, 100.0)]
        (near_px, near_mm), (far_px, far_mm) = project(points[0]), project(points[1])
        cv2.line(
            self.image,
            np.rint(near_px).astype(int).tolist(),
            np.rint(far_px).astype(int).tolist(),
            ROD_BGR,
            14,
            cv2.LINE_AA,
        )
        for center_px, depth_mm in ((near_px, near_mm), (far_px, far_mm)):
            draw_ball(self.image, center_px, FOCAL_PX * BALL_DIAMETER_MM / 2 / depth_mm)

        detections = detect_balls(self.image, BOARD_FROM_CAMERA, CALIBRATION)

        self.assertEqual(len(detections.centers_px), len(points))
        for center_px in (near_px, far_px):
            offsets = np.linalg.norm(detections.centers_px - center_px, axis=1)
            self.assertLess(offsets.min(), CENTER_TOLERANCE_PX)

    def test_ignores_balls_outside_the_space_above_the_board(self) -> None:
        below_board_px, depth_mm = project((0.0, -200.0, -100.0))
        draw_ball(self.image, below_board_px, FOCAL_PX * BALL_DIAMETER_MM / 2 / depth_mm)

        detections = detect_balls(self.image, BOARD_FROM_CAMERA, CALIBRATION)

        self.assertEqual(len(detections.centers_px), 0)


class MatchDetectionsTest(unittest.TestCase):
    """Validate how detections are counted against labels."""

    def test_counts_duplicates_as_false_and_ignores_partly_hidden_balls(self) -> None:
        labels = LabelledFrame(
            structure="001",
            video="video",
            frame_index=0,
            split="development",
            centers_px=np.array([[100.0, 100.0], [200.0, 200.0], [300.0, 300.0]]),
            visible=np.array([True, True, False]),
        )
        centers_px = np.array([[104.0, 103.0], [100.0, 109.0], [300.0, 301.0], [500.0, 500.0]])

        match = match_detections(centers_px, labels)

        self.assertEqual(match.visible_count, 2)
        self.assertEqual(match.true_positive_count, 1)
        self.assertEqual(match.false_positive_count, 2)
        np.testing.assert_allclose(match.errors_px, [5.0])

    def test_accepts_a_frame_without_detections(self) -> None:
        labels = LabelledFrame(
            structure="001",
            video="video",
            frame_index=0,
            split="development",
            centers_px=np.array([[100.0, 100.0]]),
            visible=np.array([True]),
        )

        match = match_detections(np.empty((0, 2)), labels)

        self.assertEqual(match.true_positive_count, 0)
        self.assertEqual(match.false_positive_count, 0)


if __name__ == "__main__":
    unittest.main()
