"""Generate print-ready PDF tiles for the canonical ArUco calibration board."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from reportlab.lib import colors
from reportlab.pdfgen import canvas

MM_TO_POINTS = 72.0 / 25.4

A4_WIDTH_MM = 210.0
A4_HEIGHT_MM = 297.0
TILE_SIZE_MM = 180.0
TILE_GRID_SIZE = 3
MARKERS_PER_TILE_SIDE = 3
GRID_SIZE = TILE_GRID_SIZE * MARKERS_PER_TILE_SIDE
MARKER_SIZE_MM = 50.0
MARKER_SPACING_MM = 10.0
MARKER_PITCH_MM = MARKER_SIZE_MM + MARKER_SPACING_MM
BOARD_MARGIN_MM = 10.0
BOARD_SIZE_MM = 550.0
TILED_AREA_SIZE_MM = TILE_GRID_SIZE * TILE_SIZE_MM

TILE_LEFT_MM = (A4_WIDTH_MM - TILE_SIZE_MM) / 2
TILE_TOP_MM = (A4_HEIGHT_MM - TILE_SIZE_MM) / 2
DICTIONARY_NAME = "DICT_5X5_100"
MARKER_MODULE_COUNT = 7
MARKER_MODULE_SIZE_PX = 100
MARKER_IMAGE_SIZE_PX = MARKER_MODULE_COUNT * MARKER_MODULE_SIZE_PX
BORDER_BITS = 1
WHITE_PIXEL_VALUE = 255

CROP_MARK_LENGTH_MM = 5.0
CROP_MARK_GAP_MM = 1.0
SCALE_REFERENCE_LENGTH_MM = 100.0
PDF_SUFFIX = ".pdf"


@dataclass(frozen=True)
class MarkerPlacement:
    """One marker's tile-local and complete-board placement in millimeters."""

    marker_id: int
    tile_row: int
    tile_column: int
    local_row: int
    local_column: int
    global_row: int
    global_column: int
    local_x_mm: float
    local_y_mm: float
    global_x_mm: float
    global_y_mm: float


@dataclass(frozen=True)
class TileLayout:
    """The nine marker placements assigned to one physical paper tile."""

    row: int
    column: int
    number: int
    markers: tuple[MarkerPlacement, ...]

    @property
    def label(self) -> str:
        """Return the one-based assembly position label."""
        return f"R{self.row + 1}C{self.column + 1}"

    @property
    def filename(self) -> str:
        """Return the unambiguous output PDF filename."""
        return f"aruco_board_{self.label}{PDF_SUFFIX}"


@dataclass(frozen=True)
class GenerationResult:
    """Paths produced by one board PDF generation run."""

    tile_pdf_paths: tuple[Path, ...]
    preview_pdf_path: Path


def build_tile_layouts() -> tuple[TileLayout, ...]:
    """Build the canonical row-major marker placement for all nine tiles."""
    tiles: list[TileLayout] = []
    for tile_row in range(TILE_GRID_SIZE):
        for tile_column in range(TILE_GRID_SIZE):
            markers: list[MarkerPlacement] = []
            for local_row in range(MARKERS_PER_TILE_SIDE):
                for local_column in range(MARKERS_PER_TILE_SIDE):
                    global_row = tile_row * MARKERS_PER_TILE_SIDE + local_row
                    global_column = tile_column * MARKERS_PER_TILE_SIDE + local_column
                    marker_id = global_row * GRID_SIZE + global_column
                    local_x_mm = BOARD_MARGIN_MM + local_column * MARKER_PITCH_MM
                    local_y_mm = BOARD_MARGIN_MM + local_row * MARKER_PITCH_MM
                    markers.append(
                        MarkerPlacement(
                            marker_id=marker_id,
                            tile_row=tile_row,
                            tile_column=tile_column,
                            local_row=local_row,
                            local_column=local_column,
                            global_row=global_row,
                            global_column=global_column,
                            local_x_mm=local_x_mm,
                            local_y_mm=local_y_mm,
                            global_x_mm=tile_column * TILE_SIZE_MM + local_x_mm,
                            global_y_mm=tile_row * TILE_SIZE_MM + local_y_mm,
                        )
                    )
            tiles.append(
                TileLayout(
                    row=tile_row,
                    column=tile_column,
                    number=tile_row * TILE_GRID_SIZE + tile_column + 1,
                    markers=tuple(markers),
                )
            )

    layouts = tuple(tiles)
    validate_tile_layouts(layouts)
    return layouts


def validate_tile_layouts(tiles: Sequence[TileLayout]) -> None:
    """Assert the complete physical board and cross-tile geometry."""
    expected_tile_count = TILE_GRID_SIZE**2
    expected_marker_count = GRID_SIZE**2
    assert len(tiles) == expected_tile_count, "The board must contain exactly nine tiles"
    _assert_close(TILE_SIZE_MM, 180.0, "Trimmed tile size")
    _assert_close(MARKER_SIZE_MM, 50.0, "Marker size")
    _assert_close(TILED_AREA_SIZE_MM, 540.0, "Tiled mosaic size")

    markers = [marker for tile in tiles for marker in tile.markers]
    marker_ids = [marker.marker_id for marker in markers]
    assert len(markers) == expected_marker_count, "The board must assign exactly 81 markers"
    assert sorted(marker_ids) == list(range(expected_marker_count)), "Marker IDs must be 0..80"
    assert len(set(marker_ids)) == expected_marker_count, "Every marker ID must occur once"

    expected_markers_per_tile = MARKERS_PER_TILE_SIDE**2
    assert all(len(tile.markers) == expected_markers_per_tile for tile in tiles), (
        "Each tile must contain exactly nine markers"
    )

    markers_by_cell = {(marker.global_row, marker.global_column): marker for marker in markers}
    first_marker = markers_by_cell[(0, 0)]
    last_marker = markers_by_cell[(GRID_SIZE - 1, GRID_SIZE - 1)]
    _assert_close(first_marker.global_x_mm, BOARD_MARGIN_MM, "First marker x origin")
    _assert_close(first_marker.global_y_mm, BOARD_MARGIN_MM, "First marker y origin")
    _assert_close(last_marker.global_x_mm + MARKER_SIZE_MM, 540.0, "Last marker right edge")
    _assert_close(last_marker.global_y_mm + MARKER_SIZE_MM, 540.0, "Last marker bottom edge")
    _assert_close(
        last_marker.global_x_mm + MARKER_SIZE_MM + BOARD_MARGIN_MM,
        BOARD_SIZE_MM,
        "Reconstructed board width",
    )
    _assert_close(
        last_marker.global_y_mm + MARKER_SIZE_MM + BOARD_MARGIN_MM,
        BOARD_SIZE_MM,
        "Reconstructed board height",
    )

    for row in range(GRID_SIZE):
        for column in range(GRID_SIZE - 1):
            current = markers_by_cell[(row, column)]
            following = markers_by_cell[(row, column + 1)]
            _assert_close(
                following.global_x_mm - current.global_x_mm,
                MARKER_PITCH_MM,
                "Adjacent horizontal marker-origin pitch",
            )
    for row in range(GRID_SIZE - 1):
        for column in range(GRID_SIZE):
            current = markers_by_cell[(row, column)]
            following = markers_by_cell[(row + 1, column)]
            _assert_close(
                following.global_y_mm - current.global_y_mm,
                MARKER_PITCH_MM,
                "Adjacent vertical marker-origin pitch",
            )

    for boundary in range(1, TILE_GRID_SIZE):
        before_column = boundary * MARKERS_PER_TILE_SIDE - 1
        after_column = before_column + 1
        horizontal_gap = (
            markers_by_cell[(0, after_column)].global_x_mm
            - markers_by_cell[(0, before_column)].global_x_mm
            - MARKER_SIZE_MM
        )
        _assert_close(horizontal_gap, MARKER_SPACING_MM, "Horizontal cross-tile gap")

        before_row = boundary * MARKERS_PER_TILE_SIDE - 1
        after_row = before_row + 1
        vertical_gap = (
            markers_by_cell[(after_row, 0)].global_y_mm
            - markers_by_cell[(before_row, 0)].global_y_mm
            - MARKER_SIZE_MM
        )
        _assert_close(vertical_gap, MARKER_SPACING_MM, "Vertical cross-tile gap")


def generate_board_pdfs(output_dir: Path) -> GenerationResult:
    """Generate nine printable A4 tile PDFs and one scaled assembly preview."""
    layouts = build_tile_layouts()
    output_dir.mkdir(parents=True, exist_ok=True)
    dictionary = _aruco_dictionary()
    module_cache = {
        marker.marker_id: _marker_modules(dictionary, marker.marker_id)
        for tile in layouts
        for marker in tile.markers
    }

    tile_pdf_paths: list[Path] = []
    for tile in layouts:
        output_path = output_dir / tile.filename
        _render_tile_pdf(output_path, tile, module_cache)
        tile_pdf_paths.append(output_path)

    expected_tile_count = TILE_GRID_SIZE**2
    assert len(tile_pdf_paths) == expected_tile_count, "Exactly nine tile PDFs must be generated"
    assert all(path.is_file() for path in tile_pdf_paths), "Every tile PDF must exist"

    preview_path = output_dir / "aruco_board_assembly_preview.pdf"
    _render_assembly_preview(preview_path, layouts, module_cache)
    return GenerationResult(tuple(tile_pdf_paths), preview_path)


def _aruco_dictionary() -> Any:
    dictionary_id = getattr(cv2.aruco, DICTIONARY_NAME, None)
    if not isinstance(dictionary_id, int):
        raise RuntimeError(f"OpenCV does not provide {DICTIONARY_NAME}")
    return cv2.aruco.getPredefinedDictionary(dictionary_id)


def _marker_modules(dictionary: Any, marker_id: int) -> np.ndarray:
    generate_marker = getattr(cv2.aruco, "generateImageMarker", None)
    if not callable(generate_marker):
        raise RuntimeError("OpenCV with cv2.aruco.generateImageMarker(...) is required")

    image = np.asarray(
        generate_marker(
            dictionary,
            marker_id,
            MARKER_IMAGE_SIZE_PX,
            borderBits=BORDER_BITS,
        ),
        dtype=np.uint8,
    )
    expected_shape = (MARKER_IMAGE_SIZE_PX, MARKER_IMAGE_SIZE_PX)
    if image.shape != expected_shape:
        raise RuntimeError(f"Marker {marker_id} has unexpected image shape {image.shape}")

    modules = np.empty((MARKER_MODULE_COUNT, MARKER_MODULE_COUNT), dtype=np.bool_)
    for module_row in range(MARKER_MODULE_COUNT):
        for module_column in range(MARKER_MODULE_COUNT):
            y0 = module_row * MARKER_MODULE_SIZE_PX
            x0 = module_column * MARKER_MODULE_SIZE_PX
            block = image[
                y0 : y0 + MARKER_MODULE_SIZE_PX,
                x0 : x0 + MARKER_MODULE_SIZE_PX,
            ]
            if np.all(block == 0):
                modules[module_row, module_column] = True
            elif np.all(block == WHITE_PIXEL_VALUE):
                modules[module_row, module_column] = False
            else:
                raise RuntimeError(f"Marker {marker_id} contains a non-binary module")
    return modules


def _render_tile_pdf(
    output_path: Path,
    tile: TileLayout,
    module_cache: dict[int, np.ndarray],
) -> None:
    pdf = canvas.Canvas(
        str(output_path),
        pagesize=(_mm(A4_WIDTH_MM), _mm(A4_HEIGHT_MM)),
        pageCompression=1,
        invariant=1,
    )
    pdf.setTitle(f"Canonical ArUco board tile {tile.label}")
    pdf.setAuthor("geomag_model")

    pdf.setFillColor(colors.black)
    for marker in tile.markers:
        _draw_marker(
            pdf,
            module_cache[marker.marker_id],
            TILE_LEFT_MM + marker.local_x_mm,
            TILE_TOP_MM + marker.local_y_mm,
            MARKER_SIZE_MM,
        )

    _draw_inside_tile_label(pdf, tile)
    _draw_crop_marks(pdf)
    _draw_outside_page_guides(pdf, tile)
    pdf.showPage()
    pdf.save()


def _draw_marker(
    pdf: canvas.Canvas,
    modules: np.ndarray,
    left_mm: float,
    top_mm: float,
    size_mm: float,
) -> None:
    module_size_mm = size_mm / MARKER_MODULE_COUNT
    pdf.setFillColor(colors.black)
    for module_row, module_column in np.argwhere(modules):
        _draw_rect_from_top(
            pdf,
            left_mm + float(module_column) * module_size_mm,
            top_mm + float(module_row) * module_size_mm,
            module_size_mm,
            module_size_mm,
        )


def _draw_inside_tile_label(pdf: canvas.Canvas, tile: TileLayout) -> None:
    label = f"{tile.label}  {tile.number}/9  TOP"
    pdf.setFillColor(colors.Color(0.62, 0.62, 0.62))
    pdf.setFont("Helvetica", 5)
    baseline_from_top_mm = TILE_TOP_MM + 6.4
    pdf.drawString(
        _mm(TILE_LEFT_MM + 1.5),
        _mm(A4_HEIGHT_MM - baseline_from_top_mm),
        label,
    )
    _draw_up_arrow(pdf, TILE_LEFT_MM + 31.0, TILE_TOP_MM + 5.0, 2.5)


def _draw_crop_marks(pdf: canvas.Canvas) -> None:
    left = TILE_LEFT_MM
    right = TILE_LEFT_MM + TILE_SIZE_MM
    top = TILE_TOP_MM
    bottom = TILE_TOP_MM + TILE_SIZE_MM
    pdf.setStrokeColor(colors.Color(0.25, 0.25, 0.25))
    pdf.setLineWidth(_mm(0.2))

    for x, direction in ((left, -1.0), (right, 1.0)):
        start_x = x + direction * CROP_MARK_GAP_MM
        end_x = x + direction * (CROP_MARK_GAP_MM + CROP_MARK_LENGTH_MM)
        _draw_line_from_top(pdf, start_x, top, end_x, top)
        _draw_line_from_top(pdf, start_x, bottom, end_x, bottom)
    for y, direction in ((top, -1.0), (bottom, 1.0)):
        start_y = y + direction * CROP_MARK_GAP_MM
        end_y = y + direction * (CROP_MARK_GAP_MM + CROP_MARK_LENGTH_MM)
        _draw_line_from_top(pdf, left, start_y, left, end_y)
        _draw_line_from_top(pdf, right, start_y, right, end_y)


def _draw_outside_page_guides(pdf: canvas.Canvas, tile: TileLayout) -> None:
    pdf.setFillColor(colors.black)
    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawCentredString(
        _mm(A4_WIDTH_MM / 2),
        _mm(A4_HEIGHT_MM - 24.0),
        f"Tile {tile.label} - {tile.number}/9 - TOP",
    )
    _draw_up_arrow(pdf, A4_WIDTH_MM / 2, 14.0, 6.0)

    pdf.setFont("Helvetica-Bold", 7)
    pdf.drawCentredString(
        _mm(A4_WIDTH_MM / 2),
        _mm(A4_HEIGHT_MM - 34.0),
        "PRINT AT 100% / ACTUAL SIZE - DISABLE FIT OR SHRINK",
    )

    ruler_left = (A4_WIDTH_MM - SCALE_REFERENCE_LENGTH_MM) / 2
    ruler_y = TILE_TOP_MM + TILE_SIZE_MM + 25.0
    pdf.setStrokeColor(colors.black)
    pdf.setLineWidth(_mm(0.25))
    _draw_line_from_top(
        pdf,
        ruler_left,
        ruler_y,
        ruler_left + SCALE_REFERENCE_LENGTH_MM,
        ruler_y,
    )
    for x in (ruler_left, ruler_left + SCALE_REFERENCE_LENGTH_MM):
        _draw_line_from_top(pdf, x, ruler_y - 2.0, x, ruler_y + 2.0)
    pdf.setFont("Helvetica", 7)
    pdf.drawCentredString(
        _mm(A4_WIDTH_MM / 2),
        _mm(A4_HEIGHT_MM - ruler_y - 5.0),
        "100 mm - verify after printing",
    )


def _draw_up_arrow(
    pdf: canvas.Canvas, center_x_mm: float, tip_y_mm: float, height_mm: float
) -> None:
    pdf.setStrokeColor(colors.Color(0.45, 0.45, 0.45))
    pdf.setLineWidth(_mm(0.25))
    shaft_bottom = tip_y_mm + height_mm
    _draw_line_from_top(pdf, center_x_mm, shaft_bottom, center_x_mm, tip_y_mm)
    _draw_line_from_top(
        pdf,
        center_x_mm,
        tip_y_mm,
        center_x_mm - height_mm * 0.35,
        tip_y_mm + height_mm * 0.35,
    )
    _draw_line_from_top(
        pdf,
        center_x_mm,
        tip_y_mm,
        center_x_mm + height_mm * 0.35,
        tip_y_mm + height_mm * 0.35,
    )


def _render_assembly_preview(
    output_path: Path,
    layouts: Sequence[TileLayout],
    module_cache: dict[int, np.ndarray],
) -> None:
    pdf = canvas.Canvas(
        str(output_path),
        pagesize=(_mm(A4_WIDTH_MM), _mm(A4_HEIGHT_MM)),
        pageCompression=1,
        invariant=1,
    )
    pdf.setTitle("Canonical ArUco board assembly preview")
    pdf.setAuthor("geomag_model")

    preview_size_mm = 176.0
    preview_scale = preview_size_mm / BOARD_SIZE_MM
    preview_left_mm = (A4_WIDTH_MM - preview_size_mm) / 2
    preview_top_mm = 47.0

    pdf.setFillColor(colors.black)
    pdf.setFont("Helvetica-Bold", 13)
    pdf.drawCentredString(
        _mm(A4_WIDTH_MM / 2),
        _mm(A4_HEIGHT_MM - 20.0),
        "Canonical 9 x 9 ArUco board assembly preview",
    )
    pdf.setFont("Helvetica", 8)
    pdf.drawCentredString(
        _mm(A4_WIDTH_MM / 2),
        _mm(A4_HEIGHT_MM - 29.0),
        "DICT_5X5_100 - IDs 0..80 row-major - final board 550 x 550 mm",
    )

    for tile in layouts:
        for marker in tile.markers:
            _draw_marker(
                pdf,
                module_cache[marker.marker_id],
                preview_left_mm + marker.global_x_mm * preview_scale,
                preview_top_mm + marker.global_y_mm * preview_scale,
                MARKER_SIZE_MM * preview_scale,
            )

    pdf.setStrokeColor(colors.Color(0.35, 0.55, 0.75))
    pdf.setLineWidth(_mm(0.25))
    pdf.setDash(_mm(1.2), _mm(0.8))
    for boundary_index in range(1, TILE_GRID_SIZE):
        boundary = boundary_index * TILE_SIZE_MM * preview_scale
        _draw_line_from_top(
            pdf,
            preview_left_mm + boundary,
            preview_top_mm,
            preview_left_mm + boundary,
            preview_top_mm + TILED_AREA_SIZE_MM * preview_scale,
        )
        _draw_line_from_top(
            pdf,
            preview_left_mm,
            preview_top_mm + boundary,
            preview_left_mm + TILED_AREA_SIZE_MM * preview_scale,
            preview_top_mm + boundary,
        )
    pdf.setDash()
    pdf.setStrokeColor(colors.Color(0.72, 0.72, 0.72))
    pdf.setLineWidth(_mm(0.2))
    _draw_rect_outline_from_top(
        pdf,
        preview_left_mm,
        preview_top_mm,
        preview_size_mm,
        preview_size_mm,
    )

    pdf.setFillColor(colors.Color(0.30, 0.48, 0.68))
    pdf.setFont("Helvetica-Bold", 4.5)
    for tile in layouts:
        label_x = preview_left_mm + tile.column * TILE_SIZE_MM * preview_scale + 1.0
        label_y = preview_top_mm + tile.row * TILE_SIZE_MM * preview_scale + 2.5
        pdf.drawString(_mm(label_x), _mm(A4_HEIGHT_MM - label_y), tile.label)

    pdf.setFillColor(colors.Color(0.38, 0.38, 0.38))
    pdf.setFont("Helvetica", 3.5)
    for tile in layouts:
        for marker in tile.markers:
            center_x = preview_left_mm + (marker.global_x_mm + MARKER_SIZE_MM / 2) * preview_scale
            baseline_y = preview_top_mm + (marker.global_y_mm - 2.5) * preview_scale
            pdf.drawCentredString(
                _mm(center_x),
                _mm(A4_HEIGHT_MM - baseline_y),
                str(marker.marker_id),
            )

    note_y = preview_top_mm + preview_size_mm + 12.0
    pdf.setFillColor(colors.black)
    pdf.setFont("Helvetica", 7)
    pdf.drawCentredString(
        _mm(A4_WIDTH_MM / 2),
        _mm(A4_HEIGHT_MM - note_y),
        "Blue dashed lines are tile seams and appear only in this preview.",
    )
    pdf.drawCentredString(
        _mm(A4_WIDTH_MM / 2),
        _mm(A4_HEIGHT_MM - note_y - 5.0),
        "The trimmed 540 x 540 mm mosaic leaves 10 mm at right and bottom on a 550 mm backing.",
    )
    pdf.setFont("Helvetica-Bold", 8)
    pdf.drawCentredString(
        _mm(A4_WIDTH_MM / 2),
        _mm(A4_HEIGHT_MM - note_y - 14.0),
        "PRINT TILE PDFs AT 100% / ACTUAL SIZE - NEVER PRINT THIS PREVIEW AS THE BOARD",
    )
    pdf.showPage()
    pdf.save()


def _draw_rect_from_top(
    pdf: canvas.Canvas,
    left_mm: float,
    top_mm: float,
    width_mm: float,
    height_mm: float,
) -> None:
    pdf.rect(
        _mm(left_mm),
        _mm(A4_HEIGHT_MM - top_mm - height_mm),
        _mm(width_mm),
        _mm(height_mm),
        stroke=0,
        fill=1,
    )


def _draw_rect_outline_from_top(
    pdf: canvas.Canvas,
    left_mm: float,
    top_mm: float,
    width_mm: float,
    height_mm: float,
) -> None:
    pdf.rect(
        _mm(left_mm),
        _mm(A4_HEIGHT_MM - top_mm - height_mm),
        _mm(width_mm),
        _mm(height_mm),
        stroke=1,
        fill=0,
    )


def _draw_line_from_top(
    pdf: canvas.Canvas,
    x1_mm: float,
    y1_mm: float,
    x2_mm: float,
    y2_mm: float,
) -> None:
    pdf.line(
        _mm(x1_mm),
        _mm(A4_HEIGHT_MM - y1_mm),
        _mm(x2_mm),
        _mm(A4_HEIGHT_MM - y2_mm),
    )


def _assert_close(actual: float, expected: float, description: str) -> None:
    assert np.isclose(actual, expected), f"{description}: expected {expected}, got {actual}"


def _mm(value_mm: float) -> float:
    return value_mm * MM_TO_POINTS
