"""Tests for canonical ordered ArUco board geometry."""

import unittest

import numpy as np

from calibration.board import BoardMetadata, OrderedArucoBoard

CANONICAL_METADATA = {
    "dictionary": "DICT_5X5_100",
    "grid_shape": [9, 9],
    "marker_size_mm": 50.0,
    "marker_spacing_mm": 10.0,
}


class BoardMetadataTest(unittest.TestCase):
    """Validate metadata and centered row-major OpenCV geometry."""

    def test_canonical_grid_geometry(self) -> None:
        metadata = BoardMetadata.from_mapping(CANONICAL_METADATA)

        self.assertEqual(metadata.rows, 9)
        self.assertEqual(metadata.columns, 9)
        self.assertEqual(metadata.marker_size_mm, 50.0)
        self.assertEqual(metadata.marker_spacing_mm, 10.0)
        self.assertEqual(metadata.marker_pitch_mm, 60.0)
        self.assertEqual(metadata.marker_count, 81)
        self.assertEqual(metadata.size_mm, (530.0, 530.0))
        self.assertEqual(metadata.to_mapping(), CANONICAL_METADATA)

    def test_ordered_board_ids_and_centered_corners(self) -> None:
        board = OrderedArucoBoard.from_mapping(CANONICAL_METADATA)

        self.assertEqual(board.marker_ids, tuple(range(81)))
        self.assertEqual(board.size_mm, (530.0, 530.0))
        self.assertEqual(
            np.asarray(board.opencv_board.getIds()).reshape(-1).tolist(),
            list(range(81)),
        )
        np.testing.assert_allclose(
            board.marker_corners[0],
            [
                [-265.0, 265.0, 0.0],
                [-215.0, 265.0, 0.0],
                [-215.0, 215.0, 0.0],
                [-265.0, 215.0, 0.0],
            ],
        )
        np.testing.assert_allclose(
            board.marker_corners[80],
            [
                [215.0, -215.0, 0.0],
                [265.0, -215.0, 0.0],
                [265.0, -265.0, 0.0],
                [215.0, -265.0, 0.0],
            ],
        )

        all_corners = np.concatenate(list(board.marker_corners.values()))
        np.testing.assert_allclose(all_corners[:, :2].min(axis=0), [-265.0, -265.0])
        np.testing.assert_allclose(all_corners[:, :2].max(axis=0), [265.0, 265.0])
        np.testing.assert_allclose(
            all_corners[:, :2].min(axis=0) + all_corners[:, :2].max(axis=0),
            [0.0, 0.0],
        )

    def test_marker_ids_follow_row_major_layout(self) -> None:
        board = OrderedArucoBoard.from_mapping(CANONICAL_METADATA)
        marker_centers = {
            marker_id: corners.mean(axis=0) for marker_id, corners in board.marker_corners.items()
        }

        np.testing.assert_allclose(marker_centers[1] - marker_centers[0], [60.0, 0.0, 0.0])
        np.testing.assert_allclose(marker_centers[9] - marker_centers[0], [0.0, -60.0, 0.0])

    def test_detection_matching_uses_the_same_ordered_geometry(self) -> None:
        board = OrderedArucoBoard.from_mapping(CANONICAL_METADATA)
        detected_corners = [
            np.arange(8, dtype=np.float32).reshape(4, 2),
            np.arange(8, 16, dtype=np.float32).reshape(4, 2),
            np.arange(16, 24, dtype=np.float32).reshape(4, 2),
        ]
        detected_ids = np.asarray([80, 0, 99], dtype=np.int32)

        object_points, image_points, used_ids = board.match_detections(
            detected_corners,
            detected_ids,
        )

        self.assertEqual(used_ids, [80, 0])
        np.testing.assert_allclose(object_points[:4], board.marker_corners[80])
        np.testing.assert_allclose(object_points[4:], board.marker_corners[0])
        np.testing.assert_allclose(image_points[:4], detected_corners[0])
        np.testing.assert_allclose(image_points[4:], detected_corners[1])


if __name__ == "__main__":
    unittest.main()
