#!/usr/bin/env python3
"""Generate printable A4 PDF tiles for the canonical 9 x 9 ArUco board."""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from calibration.aruco_board_pdf import generate_board_pdfs  # noqa: E402

DEFAULT_OUTPUT_DIR = REPO_ROOT / "assets" / "aruco_board_a4"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    """Generate all tile PDFs and print physical assembly guidance."""
    result = generate_board_pdfs(parse_args().output_dir)
    print(f"Generated {len(result.tile_pdf_paths)} A4 board tiles")
    print("Grid: 9 x 9")
    print("Marker size: 50 mm")
    print("Spacing: 10 mm")
    print("Tile trim size: 180 x 180 mm")
    print("Final board size: 550 x 550 mm")
    print(f"Assembly preview: {result.preview_pdf_path}")
    print()
    print("PRINT AT 100% / ACTUAL SIZE.")
    print('Disable "Fit to page", "Shrink oversized pages", etc.')


if __name__ == "__main__":
    main()
