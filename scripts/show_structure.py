#!/usr/bin/env python3
"""Draw a reconstructed structure over its source videos and in the interactive viewer."""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from reconstruction.pose import estimate_video_poses, load_poses  # noqa: E402
from reconstruction.structure import SourceVideo, Structure, load_structure  # noqa: E402
from reconstruction.structure_overlay import render_overlay_video  # noqa: E402
from reconstruction.visualization import show_pose_sequence  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structure", type=Path, help="structure.yaml of the reconstruction")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Open the pose viewer with the structure on the first video instead of drawing videos",
    )
    return parser.parse_args()


def show_in_viewer(structure: Structure, source: SourceVideo) -> None:
    """Open the pose viewer with the structure in the board coordinates of one video."""
    board_from_structure = np.linalg.inv(source.transform_structure_from_board)
    positions_mm = structure.balls.positions_mm @ board_from_structure[:3, :3].T
    balls = replace(structure.balls, positions_mm=positions_mm + board_from_structure[:3, 3])
    # Saved poses lack the marker corners that the viewer shows, so the poses are estimated again.
    poses = load_poses(source.poses_dir)
    sequence = estimate_video_poses(poses.video_path, poses.sample_fps, poses.calibration)
    show_pose_sequence(sequence, replace(structure, balls=balls))


def main() -> None:
    """Write one overlay video per source video, or open the viewer."""
    args = parse_args()
    structure, sources = load_structure(args.structure)
    if args.interactive:
        show_in_viewer(structure, sources[0])
        return

    for source in sources:
        poses = load_poses(source.poses_dir)
        output_path = args.structure.parent / f"{poses.video_path.stem}_overlay.mp4"
        render_overlay_video(structure, poses, source.transform_structure_from_board, output_path)
        print(f"Saved overlay to {output_path}")


if __name__ == "__main__":
    main()
