"""Tests for saving and drawing reconstructed structures."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from calibration.board import OrderedArucoBoard
from calibration.intrinsics import CameraCalibration
from reconstruction.ball_triangulation import LocatedBalls
from reconstruction.structure import SourceVideo, Structure, load_structure, save_structure
from reconstruction.structure_overlay import BALL_COLOR_BGR, ROD_COLOR_BGR, draw_structure

CALIBRATION = CameraCalibration(
    camera_name="synthetic",
    image_size_px=(1080, 1920),
    camera_matrix=np.array([[1400.0, 0.0, 540.0], [0.0, 1400.0, 960.0], [0.0, 0.0, 1.0]]),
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
# The camera looks straight down at the board from 706 mm, 700 mm above the lowest balls.
BOARD_FROM_CAMERA = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 706.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
TETRAHEDRON_MM = np.array(
    [[0.0, 0.0, 6.0], [70.0, 0.0, 6.0], [35.0, 60.6, 6.0], [35.0, 20.2, 63.2]]
)
TETRAHEDRON_RODS = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])


def make_structure(positions_mm: np.ndarray, rods: np.ndarray) -> Structure:
    """Build a structure with made-up support."""
    count = len(positions_mm)
    balls = LocatedBalls(
        positions_mm=positions_mm,
        frame_counts=np.arange(10, 10 + count),
        reprojection_rmse_px=np.full(count, 2.5),
        standard_errors_mm=np.full(count, 0.4),
    )
    return Structure(balls, rods)


class StructureFileTest(unittest.TestCase):
    """Validate that a saved structure can be used again."""

    def test_loads_what_was_saved(self) -> None:
        structure = make_structure(TETRAHEDRON_MM, TETRAHEDRON_RODS)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "structure.yaml"
            save_structure(structure, [SourceVideo(Path(directory), BOARD_FROM_CAMERA)], path)

            loaded, sources = load_structure(path)

            self.assertEqual(sources[0].poses_dir, Path(directory).resolve())
        np.testing.assert_array_equal(sources[0].transform_structure_from_board, BOARD_FROM_CAMERA)
        np.testing.assert_allclose(loaded.balls.positions_mm, TETRAHEDRON_MM)
        np.testing.assert_array_equal(loaded.balls.frame_counts, structure.balls.frame_counts)
        np.testing.assert_array_equal(loaded.rods, TETRAHEDRON_RODS)


class DrawStructureTest(unittest.TestCase):
    """Validate where balls and rods are drawn."""

    def test_draws_balls_at_true_size_and_rods_between_them(self) -> None:
        image = np.zeros((1920, 1080, 3), dtype=np.uint8)
        structure = make_structure(TETRAHEDRON_MM[:2], np.array([[0, 1]]))

        draw_structure(image, structure, BOARD_FROM_CAMERA, CALIBRATION)

        # At 700 mm the scale is 2 px/mm: a ball has a 12.7 px radius and the rod spans 140 px.
        np.testing.assert_array_equal(image[960 - 13, 540], BALL_COLOR_BGR)
        np.testing.assert_array_equal(image[960 - 13, 680], BALL_COLOR_BGR)
        np.testing.assert_array_equal(image[960, 610], ROD_COLOR_BGR)
        self.assertFalse(image[960 - 40 :: 80, 610].any())


if __name__ == "__main__":
    unittest.main()
