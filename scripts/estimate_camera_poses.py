#!/usr/bin/env python3
"""Estimate board-relative camera poses from a sampled video."""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from reconstruction.pose import (  # noqa: E402
    VISUALIZATION_FILENAME,
    estimate_video_poses,
    save_pose_sequence,
)
from reconstruction.visualization import render_pose_video, show_pose_sequence  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--fps", type=float, required=True, help="Video sampling rate")
    parser.add_argument("--calibration", type=Path, required=True, help="Camera calibration YAML")
    parser.add_argument(
        "--board",
        type=Path,
        help="Custom board YAML; defaults to board_file from camera calibration",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory; defaults to <video-stem>_poses next to the video",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Open an interactive Open3D viewer after saving the visualization video",
    )
    return parser.parse_args()


def main() -> None:
    """Estimate, save, and visualize sampled camera poses."""
    args = parse_args()
    output_dir = args.output_dir or args.video.parent / f"{args.video.stem}_poses"
    sequence = estimate_video_poses(
        video_path=args.video,
        sample_fps=args.fps,
        calibration_path=args.calibration,
        board_path=args.board,
    )
    poses_path, metadata_path = save_pose_sequence(sequence, output_dir)
    visualization_path = output_dir / VISUALIZATION_FILENAME
    render_pose_video(sequence, visualization_path, args.fps)
    if args.interactive:
        show_pose_sequence(sequence)

    print(f"Sampled frames: {sequence.sampled_frame_count}")
    print(f"Valid poses: {len(sequence.poses)}")
    print(f"Saved poses to {poses_path}")
    print(f"Saved metadata to {metadata_path}")
    print(f"Saved visualization to {visualization_path}")


if __name__ == "__main__":
    main()
