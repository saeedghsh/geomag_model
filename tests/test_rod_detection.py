"""Tests for proposing and confirming rods and for pruning unsupported balls."""

import unittest

import cv2
import numpy as np

from calibration.board import OrderedArucoBoard
from calibration.intrinsics import CameraCalibration
from reconstruction.ball_triangulation import LocatedBalls
from reconstruction.rod_detection import confirm_rods, propose_rods, score_rods
from reconstruction.structure import Structure, remove_unsupported_balls

FOCAL_PX = 1400.0
CAMERA_HEIGHT_MM = 700.0
CENTER_PX = np.array([540.0, 960.0])
ROD_DIAMETER_MM = 7.6
CHECKER_SIZE_PX = 40
CALIBRATION = CameraCalibration(
    camera_name="synthetic",
    image_size_px=(1080, 1920),
    camera_matrix=np.array(
        [[FOCAL_PX, 0.0, CENTER_PX[0]], [0.0, FOCAL_PX, CENTER_PX[1]], [0.0, 0.0, 1.0]]
    ),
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
# The camera looks straight down at the board.
BOARD_FROM_CAMERA = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, CAMERA_HEIGHT_MM],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
# Two parallel pairs of balls; the test image shows a rod between the first pair only.
POSITIONS_MM = np.array(
    [[0.0, 0.0, 6.0], [60.55, 34.95, 6.0], [0.0, 80.0, 6.0], [60.55, 114.95, 6.0]]
)
RODS = np.array([[0, 1], [2, 3]])


def draw_rod_over_checkerboard() -> np.ndarray:
    """Draw a gray rod between the first two balls over a black and white pattern."""
    rows, columns = np.indices((1920, 1080)) // CHECKER_SIZE_PX
    pattern = np.where((rows + columns) % 2 == 0, 20, 235).astype(np.uint8)
    image = cv2.cvtColor(pattern, cv2.COLOR_GRAY2BGR)
    pixels_per_mm = FOCAL_PX / (CAMERA_HEIGHT_MM - POSITIONS_MM[0, 2])
    start, end = CENTER_PX + POSITIONS_MM[:2, :2] * [1.0, -1.0] * pixels_per_mm
    direction = (end - start) / np.linalg.norm(end - start)
    half_width = np.array([-direction[1], direction[0]]) * ROD_DIAMETER_MM / 2 * pixels_per_mm
    outline = np.array([start - half_width, start + half_width, end + half_width, end - half_width])
    cv2.fillConvexPoly(image, np.rint(outline).astype(np.int32), (150, 145, 140), cv2.LINE_AA)
    return image


class RodDetectionTest(unittest.TestCase):
    """Validate that distance proposes rods and the image decides."""

    def test_proposes_only_pairs_one_rod_apart(self) -> None:
        positions = np.array(
            [[0.0, 0.0, 0.0], [70.5, 0.0, 0.0], [0.0, 98.9, 0.0], [0.0, 0.0, 60.0]]
        )

        np.testing.assert_array_equal(propose_rods(positions), [[0, 1]])

    def test_image_confirms_the_rod_but_not_the_gap(self) -> None:
        scores = score_rods(
            draw_rod_over_checkerboard(), BOARD_FROM_CAMERA, CALIBRATION, POSITIONS_MM, RODS
        )

        np.testing.assert_array_equal(confirm_rods(scores[np.newaxis]), [True, False])

    def test_rod_seen_end_on_is_not_scored(self) -> None:
        positions = np.array([[0.0, 0.0, 6.0], [0.0, 0.0, 75.9]])

        scores = score_rods(
            draw_rod_over_checkerboard(),
            BOARD_FROM_CAMERA,
            CALIBRATION,
            positions,
            np.array([[0, 1]]),
        )

        self.assertTrue(np.isnan(scores).all())
        self.assertFalse(confirm_rods(scores[np.newaxis]).any())


class RemoveUnsupportedBallsTest(unittest.TestCase):
    """Validate that rods decide which balls belong to the structure."""

    def test_keeps_hidden_balls_only_with_enough_rods(self) -> None:
        # Balls 0-3 are joined to hidden ball 4. Hidden ball 5 has one rod and ball 6 has none.
        rods = np.array([[0, 1], [0, 4], [1, 4], [2, 4], [3, 4], [3, 5]])
        heights = np.array([50.0, 40.0, 30.0, 20.0, 10.0, 5.0, 0.0])
        balls = LocatedBalls(
            positions_mm=np.column_stack([np.zeros((7, 2)), heights]),
            frame_counts=np.arange(7),
            reprojection_rmse_px=np.ones(7),
            standard_errors_mm=np.ones(7),
        )
        is_hidden = np.array([False, False, False, False, True, True, False])

        structure = remove_unsupported_balls(Structure(balls, rods), is_hidden)

        # The remaining balls are numbered from the bottom, so old balls 4, 3, 2, 1, 0 become 0-4.
        np.testing.assert_array_equal(structure.balls.frame_counts, [4, 3, 2, 1, 0])
        np.testing.assert_array_equal(structure.rods, [[0, 1], [0, 2], [0, 3], [0, 4], [3, 4]])


if __name__ == "__main__":
    unittest.main()
