"""Tests for canonical calibration-board metadata geometry."""

import unittest

from calibration.board import BoardMetadata

CANONICAL_METADATA = {
    "dictionary": "DICT_5X5_100",
    "grid_shape": [9, 9],
    "marker_size_mm": 50.0,
    "marker_spacing_mm": 10.0,
}


class BoardMetadataTest(unittest.TestCase):
    """Validate dimensions derived from fundamental marker-grid parameters."""

    def test_canonical_grid_geometry(self) -> None:
        metadata = BoardMetadata.from_mapping(CANONICAL_METADATA)

        self.assertEqual(metadata.rows, 9)
        self.assertEqual(metadata.columns, 9)
        self.assertEqual(metadata.marker_size_mm, 50.0)
        self.assertEqual(metadata.marker_spacing_mm, 10.0)
        self.assertEqual(metadata.marker_pitch_mm, 60.0)
        self.assertEqual(metadata.marker_count, 81)
        self.assertEqual(metadata.size_mm, (530.0, 530.0))

    def test_grid_contains_exactly_one_cell_per_marker(self) -> None:
        metadata = BoardMetadata.from_mapping(CANONICAL_METADATA)
        cells = {
            (row, column) for row in range(metadata.rows) for column in range(metadata.columns)
        }

        self.assertEqual(len(cells), metadata.marker_count)
        self.assertEqual(
            metadata.marker_size_mm + (metadata.columns - 1) * metadata.marker_pitch_mm,
            metadata.width_mm,
        )
        self.assertEqual(
            metadata.marker_size_mm + (metadata.rows - 1) * metadata.marker_pitch_mm,
            metadata.height_mm,
        )


if __name__ == "__main__":
    unittest.main()
