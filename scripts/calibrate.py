#!/usr/bin/env python3
"""Calibrate a camera from images of the canonical ordered ArUco board."""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from calibration.camera import calibrate_camera  # noqa: E402

DEFAULT_PATH = REPO_ROOT / "data/calibration/aruco_5x5__grid_9x9__50_mm_ordered"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("camera_name")
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH)
    return parser.parse_args()


def main() -> None:
    """Run camera calibration and report the saved result."""
    args = parse_args()
    summary = calibrate_camera(args.path, args.camera_name)
    print(f"Views used: {summary.views_used}")
    print(f"RMS reprojection error: {summary.rms_reprojection_error_px:.4f} px")
    print(f"Saved calibration to {summary.output_path}")


if __name__ == "__main__":
    main()
