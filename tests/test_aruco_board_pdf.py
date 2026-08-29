"""Tests for canonical ArUco board tile layout and PDF generation."""

import tempfile
import unittest
from pathlib import Path

from calibration.aruco_board_pdf import (
    BOARD_MARGIN_MM,
    BOARD_SIZE_MM,
    GRID_SIZE,
    MARKER_PITCH_MM,
    MARKER_SIZE_MM,
    MARKER_SPACING_MM,
    MARKERS_PER_TILE_SIDE,
    TILE_GRID_SIZE,
    TILE_SIZE_MM,
    build_tile_layouts,
    generate_board_pdfs,
)


class ArucoBoardPdfTest(unittest.TestCase):
    """Validate marker assignment and physical board geometry."""

    def test_complete_layout(self) -> None:
        tiles = build_tile_layouts()
        markers = [marker for tile in tiles for marker in tile.markers]

        self.assertEqual(len(tiles), TILE_GRID_SIZE**2)
        self.assertTrue(all(len(tile.markers) == MARKERS_PER_TILE_SIDE**2 for tile in tiles))
        self.assertEqual(len(markers), GRID_SIZE**2)
        markers_in_board_order = sorted(
            markers,
            key=lambda marker: (marker.global_row, marker.global_column),
        )
        self.assertEqual(
            [marker.marker_id for marker in markers_in_board_order],
            list(range(GRID_SIZE**2)),
        )
        self.assertEqual(len({marker.marker_id for marker in markers}), GRID_SIZE**2)

    def test_physical_geometry(self) -> None:
        tiles = build_tile_layouts()
        markers = {
            (marker.global_row, marker.global_column): marker
            for tile in tiles
            for marker in tile.markers
        }

        self.assertEqual(TILE_SIZE_MM, 180.0)
        self.assertEqual(MARKER_SIZE_MM, 50.0)
        self.assertEqual(markers[(0, 0)].global_x_mm, BOARD_MARGIN_MM)
        self.assertEqual(markers[(0, 0)].global_y_mm, BOARD_MARGIN_MM)
        self.assertEqual(
            markers[(GRID_SIZE - 1, GRID_SIZE - 1)].global_x_mm + MARKER_SIZE_MM,
            540.0,
        )
        self.assertEqual(
            markers[(GRID_SIZE - 1, GRID_SIZE - 1)].global_y_mm + MARKER_SIZE_MM,
            540.0,
        )
        self.assertEqual(540.0 + BOARD_MARGIN_MM, BOARD_SIZE_MM)

        for row in range(GRID_SIZE):
            for column in range(GRID_SIZE - 1):
                self.assertEqual(
                    markers[(row, column + 1)].global_x_mm - markers[(row, column)].global_x_mm,
                    MARKER_PITCH_MM,
                )
        for row in range(GRID_SIZE - 1):
            for column in range(GRID_SIZE):
                self.assertEqual(
                    markers[(row + 1, column)].global_y_mm - markers[(row, column)].global_y_mm,
                    MARKER_PITCH_MM,
                )

    def test_cross_tile_marker_gap(self) -> None:
        tiles = build_tile_layouts()
        markers = {
            (marker.global_row, marker.global_column): marker
            for tile in tiles
            for marker in tile.markers
        }

        for boundary in range(1, TILE_GRID_SIZE):
            before = boundary * MARKERS_PER_TILE_SIDE - 1
            after = before + 1
            self.assertEqual(
                markers[(0, after)].global_x_mm
                - (markers[(0, before)].global_x_mm + MARKER_SIZE_MM),
                MARKER_SPACING_MM,
            )
            self.assertEqual(
                markers[(after, 0)].global_y_mm
                - (markers[(before, 0)].global_y_mm + MARKER_SIZE_MM),
                MARKER_SPACING_MM,
            )

    def test_generates_exactly_nine_a4_tile_pdfs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            result = generate_board_pdfs(Path(temporary_directory))

            self.assertEqual(len(result.tile_pdf_paths), TILE_GRID_SIZE**2)
            self.assertEqual(len(set(result.tile_pdf_paths)), TILE_GRID_SIZE**2)
            self.assertTrue(all(path.is_file() for path in result.tile_pdf_paths))
            self.assertTrue(result.preview_pdf_path.is_file())
            self.assertEqual(
                {path.name for path in result.tile_pdf_paths},
                {
                    f"aruco_board_R{row}C{column}.pdf"
                    for row in range(1, TILE_GRID_SIZE + 1)
                    for column in range(1, TILE_GRID_SIZE + 1)
                },
            )


if __name__ == "__main__":
    unittest.main()
