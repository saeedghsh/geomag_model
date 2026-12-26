"""Reconstruct the structure standing on the board from one or more posed videos."""

import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import batched
from pathlib import Path

import numpy as np

from calibration.io import load_yaml, save_yaml
from reconstruction.ball_detection import detect_balls
from reconstruction.ball_triangulation import (
    MIN_FRAME_FRACTION,
    Alignment,
    BallView,
    LocatedBalls,
    align_balls,
    create_ball_view,
    locate_balls,
)
from reconstruction.pose import SavedPoses
from reconstruction.rod_detection import confirm_rods, propose_rods, score_rods
from reconstruction.video import read_video_frames

STRUCTURE_FORMAT_VERSION = 2
FRAMES_PER_BATCH = 16

# Balls deep inside a structure are seen in few frames. Rods confirm them instead.
MIN_HIDDEN_BALL_FRAME_FRACTION = 0.05
MIN_HIDDEN_BALL_RODS = 4


@dataclass(frozen=True)
class VideoReconstruction:
    """Balls located from a single video, in the board coordinates of that video."""

    poses: SavedPoses
    views: tuple[BallView, ...]
    balls: LocatedBalls


@dataclass(frozen=True)
class Structure:
    """Balls and the rods between them, in board coordinates of the first video.

    Each rod is a pair of ball indices.
    """

    balls: LocatedBalls
    rods: np.ndarray


@dataclass(frozen=True)
class SourceVideo:
    """Where the poses of a source video are, and how its board coordinates map to a structure."""

    poses_dir: Path
    transform_structure_from_board: np.ndarray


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


def reconstruct_structure(
    videos: Sequence[VideoReconstruction],
    alignments: Sequence[Alignment],
) -> Structure:
    """Locate the balls again from all aligned videos together and find the rods."""
    calibration = videos[0].poses.calibration
    aligned_poses = [
        replace(
            video.poses,
            transforms_board_from_camera=alignment.transform_reference_from_video
            @ video.poses.transforms_board_from_camera,
        )
        for video, alignment in zip(videos, alignments, strict=True)
    ]
    views = [
        BallView(transform, view.centers_px)
        for video, poses in zip(videos, aligned_poses, strict=True)
        for view, transform in zip(video.views, poses.transforms_board_from_camera, strict=True)
    ]
    balls = locate_balls(views, calibration, MIN_HIDDEN_BALL_FRAME_FRACTION)
    proposals = propose_rods(balls.positions_mm)

    def score(image: np.ndarray, transform_board_from_camera: np.ndarray) -> np.ndarray:
        return score_rods(
            image, transform_board_from_camera, calibration, balls.positions_mm, proposals
        )

    frame_scores = [scores for poses in aligned_poses for scores in _map_frames(score, poses)]
    rods = proposals[confirm_rods(np.stack(frame_scores))]
    is_hidden = balls.frame_counts < MIN_FRAME_FRACTION * len(views)
    return remove_unsupported_balls(Structure(balls, rods), is_hidden)


def remove_unsupported_balls(structure: Structure, is_hidden: np.ndarray) -> Structure:
    """Drop balls without rods, and rarely seen balls with only a few, and order the rest by height.

    Dropping a ball also drops its rods, so this repeats until nothing changes.
    """
    min_rods = np.where(is_hidden, MIN_HIDDEN_BALL_RODS, 1)
    kept = np.ones(len(is_hidden), dtype=np.bool_)
    rods = structure.rods
    while True:
        rods = rods[kept[rods].all(axis=1)]
        supported = np.bincount(rods.ravel(), minlength=len(kept)) >= min_rods
        if (kept == (kept & supported)).all():
            break
        kept &= supported

    balls = structure.balls
    order = np.flatnonzero(kept)[np.argsort(balls.positions_mm[kept, 2])]
    new_index = np.full(len(kept), -1)
    new_index[order] = np.arange(len(order))
    rods = np.sort(new_index[rods], axis=1)
    return Structure(
        balls=LocatedBalls(
            positions_mm=balls.positions_mm[order],
            frame_counts=balls.frame_counts[order],
            reprojection_rmse_px=balls.reprojection_rmse_px[order],
            standard_errors_mm=balls.standard_errors_mm[order],
        ),
        rods=rods[np.lexsort((rods[:, 1], rods[:, 0]))],
    )


def describe_alignment(alignment: Alignment) -> str:
    """Summarize how well two videos line up."""
    return (
        f"{alignment.matched_count} of {alignment.reference_count} balls matched, "
        f"rotation {alignment.rotation_deg:.2f} deg, shift {alignment.shift_mm:.1f} mm, "
        f"median residual {alignment.median_residual_mm:.1f} mm"
    )


def save_structure(structure: Structure, sources: Sequence[SourceVideo], path: Path) -> None:
    """Save the structure as a graph with balls as nodes and rods as edges."""
    balls = structure.balls
    starts, ends = balls.positions_mm[structure.rods.T]
    save_yaml(
        path,
        {
            "format_version": STRUCTURE_FORMAT_VERSION,
            "videos": [
                {
                    "poses_dir": str(source.poses_dir.resolve()),
                    "transform_structure_from_board": (
                        source.transform_structure_from_board.tolist()
                    ),
                }
                for source in sources
            ],
            "balls": [
                {
                    "position_mm": [round(float(value), 2) for value in position],
                    "supporting_frames": int(frame_count),
                    "reprojection_rmse_px": round(float(rmse_px), 2),
                    "standard_error_mm": round(float(error_mm), 2),
                }
                for position, frame_count, rmse_px, error_mm in zip(
                    balls.positions_mm,
                    balls.frame_counts,
                    balls.reprojection_rmse_px,
                    balls.standard_errors_mm,
                    strict=True,
                )
            ],
            "rods": [
                {"balls": [int(start), int(end)], "length_mm": round(float(length_mm), 2)}
                for (start, end), length_mm in zip(
                    structure.rods, np.linalg.norm(ends - starts, axis=1), strict=True
                )
            ],
        },
    )


def load_structure(path: Path) -> tuple[Structure, tuple[SourceVideo, ...]]:
    """Load a structure and its source videos written by `save_structure`."""
    data = load_yaml(path)
    if data.get("format_version") != STRUCTURE_FORMAT_VERSION:
        raise ValueError(f"Unsupported structure schema in {path}. Reconstruct it again.")

    balls = data["balls"]
    structure = Structure(
        balls=LocatedBalls(
            positions_mm=np.array([ball["position_mm"] for ball in balls]).reshape(-1, 3),
            frame_counts=np.array([ball["supporting_frames"] for ball in balls], dtype=np.int64),
            reprojection_rmse_px=np.array([ball["reprojection_rmse_px"] for ball in balls]),
            standard_errors_mm=np.array([ball["standard_error_mm"] for ball in balls]),
        ),
        rods=np.array([rod["balls"] for rod in data["rods"]], dtype=np.int64).reshape(-1, 2),
    )
    sources = tuple(
        SourceVideo(
            Path(video["poses_dir"]),
            np.array(video["transform_structure_from_board"]),
        )
        for video in data["videos"]
    )
    return structure, sources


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
