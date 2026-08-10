#!/usr/bin/env python3
"""Build a custom ArUco calibration board definition."""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from calibration.board import build_custom_board  # noqa: E402

DEFAULT_PATH = REPO_ROOT / "data/calibration/aruco_5x5__grid_9x9__50_mm"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH)
    return parser.parse_args()


def main() -> None:
    """Generate the board definition."""
    output_path = build_custom_board(parse_args().path)
    print(f"Saved custom ArUco board to {output_path}")


if __name__ == "__main__":
    main()
