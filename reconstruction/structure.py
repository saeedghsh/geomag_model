"""Reconstruct the structure standing on the board from one or more posed videos."""

import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import batched
from pathlib import Path

import numpy as np

from calibration.io import save_yaml
from reconstruction.ball_detection import detect_balls
from reconstruction.ball_triangulation import (
    Alignment,
    BallView,
    LocatedBalls,
    align_balls,
    create_ball_view,
    locate_balls,
)
from reconstruction.pose import SavedPoses
from reconstruction.video import read_video_frames

STRUCTURE_FORMAT_VERSION = 1
FRAMES_PER_BATCH = 16


@dataclass(frozen=True)
class VideoReconstruction:
    """Balls located from a single video, in the board coordinates of that video."""

    poses: SavedPoses
    views: tuple[BallView, ...]
    balls: LocatedBalls


def reconstruct_video(poses: SavedPoses) -> VideoReconstruction:
    """Detect and locate the balls in every posed frame of one video."""

    def detect(image: np.ndarray, transform_board_from_camera: np.ndarray) -> BallView:
        detections = detect_balls(image, transform_board_from_camera, poses.calibration)
        return create_ball_view(
            detections.centers_px, transform_board_from_camera, poses.calibration
        )

    views = _map_frames(detect, poses)
    return VideoReconstruction(poses, tuple(views), locate_balls(views, poses.calibration))


def align_videos(videos: Sequence[VideoReconstruction]) -> tuple[Alignment, ...]:
    """Line up the balls of every video with the first video, or fail if they do not match."""
    reference = videos[0]
    alignments = []
    for video in videos:
        alignment = align_balls(video.balls.positions_mm, reference.balls.positions_mm)
        if not alignment.is_consistent:
            raise ValueError(
                f"{video.poses.video_path.name} does not line up with "
                f"{reference.poses.video_path.name}: {describe_alignment(alignment)}"
            )
        alignments.append(alignment)
    return tuple(alignments)


def locate_structure_balls(
    videos: Sequence[VideoReconstruction],
    alignments: Sequence[Alignment],
) -> LocatedBalls:
    """Locate the balls again from all aligned videos together."""
    views = [
        BallView(
            alignment.transform_reference_from_video @ view.transform_board_from_camera,
            view.centers_px,
        )
        for video, alignment in zip(videos, alignments, strict=True)
        for view in video.views
    ]
    return locate_balls(views, videos[0].poses.calibration)


def describe_alignment(alignment: Alignment) -> str:
    """Summarize how well two videos line up."""
    return (
        f"{alignment.matched_count} of {alignment.reference_count} balls matched, "
        f"rotation {alignment.rotation_deg:.2f} deg, shift {alignment.shift_mm:.1f} mm, "
        f"median residual {alignment.median_residual_mm:.1f} mm"
    )


def save_structure(balls: LocatedBalls, video_paths: Sequence[Path], path: Path) -> None:
    """Save balls from bottom to top, in millimeters and board coordinates of the first video."""
    save_yaml(
        path,
        {
            "format_version": STRUCTURE_FORMAT_VERSION,
            "video_files": [str(video_path.resolve()) for video_path in video_paths],
            "balls": [
                {
                    "position_mm": [round(float(value), 2) for value in balls.positions_mm[index]],
                    "supporting_frames": int(balls.frame_counts[index]),
                    "reprojection_rmse_px": round(float(balls.reprojection_rmse_px[index]), 2),
                    "standard_error_mm": round(float(balls.standard_errors_mm[index]), 2),
                }
                for index in np.argsort(balls.positions_mm[:, 2])
            ],
        },
    )


def _map_frames[Result](
    function: Callable[[np.ndarray, np.ndarray], Result],
    poses: SavedPoses,
) -> list[Result]:
    """Apply a function to the image and pose of every posed frame, in parallel."""
    frames = read_video_frames(poses.video_path, poses.frame_indices, poses.source_fps)
    posed_images = (
        (frame.image, transform)
        for frame, transform in zip(frames, poses.transforms_board_from_camera, strict=True)
    )
    results: list[Result] = []
    with ThreadPoolExecutor(os.cpu_count()) as executor:
        # Batches keep only a few decoded frames in memory.
        for batch in batched(posed_images, FRAMES_PER_BATCH):
            results.extend(executor.map(function, *zip(*batch, strict=True)))
    return results
