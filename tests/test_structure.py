"""Tests for saving, drawing and evaluating reconstructed structures."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from calibration.board import OrderedArucoBoard
from calibration.intrinsics import CameraCalibration
from reconstruction.ball_triangulation import LocatedBalls
from reconstruction.evaluation import ReferenceStructure, compare_structures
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


class CompareStructuresTest(unittest.TestCase):
    """Validate the counts against a reference in slightly different coordinates."""

    def test_counts_found_and_false_balls_and_rods(self) -> None:
        # Lay out two layers so that a rigid fit is well defined.
        reference_mm = np.vstack([TETRAHEDRON_MM, TETRAHEDRON_MM + np.array([100.0, 0.0, 40.0])])
        reference_rods = np.vstack([TETRAHEDRON_RODS, TETRAHEDRON_RODS + 4])
        false_ball = np.array([[-100.0, -100.0, 50.0]])
        # The last ball and its three rods are missing. One rod ends at the false ball.
        missing = len(reference_mm) - 1
        found_mm = np.vstack([reference_mm[:missing], false_ball]) + np.array([2.0, -1.0, 0.5])
        found_rods = np.vstack([reference_rods[~(reference_rods == missing).any(axis=1)], [[0, 7]]])

        comparison = compare_structures(
            make_structure(found_mm, found_rods),
            ReferenceStructure(reference_mm, reference_rods),
        )

        self.assertEqual(comparison.reference_ball_count, 8)
        self.assertEqual(len(comparison.ball_offsets_mm), 7)
        self.assertEqual(comparison.false_ball_count, 1)
        self.assertEqual(comparison.reference_rod_count, 12)
        self.assertEqual(comparison.true_rod_count, 9)
        self.assertEqual(comparison.false_rod_count, 1)
        np.testing.assert_allclose(comparison.ball_offsets_mm, 0.0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
