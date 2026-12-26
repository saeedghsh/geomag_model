#!/usr/bin/env python3
"""Reconstruct the structure on the board from the poses of one or more of its videos."""

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from reconstruction.ball_triangulation import LocatedBalls  # noqa: E402
from reconstruction.pose import load_poses  # noqa: E402
from reconstruction.structure import (  # noqa: E402
    SourceVideo,
    align_videos,
    describe_alignment,
    reconstruct_structure,
    reconstruct_video,
    save_structure,
)

STRUCTURE_FILENAME = "structure.yaml"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "poses_dirs",
        type=Path,
        nargs="+",
        help="Pose directories of videos that show the same structure",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory; defaults to reconstruction next to the first pose directory",
    )
    return parser.parse_args()


def describe_balls(balls: LocatedBalls) -> str:
    """Summarize how many balls were located and how well."""
    if not len(balls.positions_mm):
        return "no balls"
    return (
        f"{len(balls.positions_mm)} balls, "
        f"median reprojection RMSE {np.median(balls.reprojection_rmse_px):.1f} px, "
        f"median standard error {np.median(balls.standard_errors_mm):.2f} mm"
    )


def main() -> None:
    """Locate the balls in each video separately, then reconstruct the structure from all."""
    args = parse_args()
    output_dir = args.output_dir or args.poses_dirs[0].resolve().parent / "reconstruction"
    videos = []
    for poses_dir in args.poses_dirs:
        video = reconstruct_video(load_poses(poses_dir))
        print(f"{video.poses.video_path.stem}: {describe_balls(video.balls)}")
        videos.append(video)

    try:
        alignments = align_videos(videos)
    except ValueError as error:
        sys.exit(f"No structure saved: {error}")
    for video, alignment in list(zip(videos, alignments, strict=True))[1:]:
        print(f"{video.poses.video_path.stem} lines up: {describe_alignment(alignment)}")

    structure = reconstruct_structure(videos, alignments)
    output_path = output_dir / STRUCTURE_FILENAME
    sources = [
        SourceVideo(poses_dir, alignment.transform_reference_from_video)
        for poses_dir, alignment in zip(args.poses_dirs, alignments, strict=True)
    ]
    save_structure(structure, sources, output_path)
    print(f"Structure: {describe_balls(structure.balls)}, {len(structure.rods)} rods")
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
