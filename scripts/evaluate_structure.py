#!/usr/bin/env python3
"""Validate the reconstruction of one structure against the hand-made ground truth.

The structure is reconstructed without the held-out labelled frames, so that these frames can show
how well it fits images that it has never used.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from reconstruction.evaluation import (  # noqa: E402
    HELD_OUT_SPLIT,
    LabelledFrame,
    compare_structures,
    load_ball_labels,
    load_reference_structure,
    match_detections,
)
from reconstruction.pose import SavedPoses, load_poses  # noqa: E402
from reconstruction.rod_detection import JOINED_BALL_DISTANCE_MM  # noqa: E402
from reconstruction.structure import (  # noqa: E402
    Structure,
    align_videos,
    reconstruct_structure,
    reconstruct_video,
)

GROUND_TRUTH_DIR = REPO_ROOT / "data" / "ground_truth"
LENGTH_TOLERANCE_MM = 3.0


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "poses_dirs",
        type=Path,
        nargs="+",
        help="Pose directories of videos that show the same structure",
    )
    return parser.parse_args()


def print_comparison(structure: Structure, name: str) -> None:
    """Print ball and rod counts against the reference structure."""
    reference = load_reference_structure(GROUND_TRUTH_DIR / f"{name}.yaml")
    comparison = compare_structures(structure, reference)
    offsets_mm = comparison.ball_offsets_mm
    print(
        f"Balls: {len(offsets_mm)} of {comparison.reference_ball_count} found, "
        f"{comparison.false_ball_count} false, offset from the reference "
        f"median {np.median(offsets_mm):.2f} mm, largest {offsets_mm.max():.1f} mm"
    )
    print(
        f"Rods: {comparison.true_rod_count} of {comparison.reference_rod_count} found, "
        f"{comparison.false_rod_count} false"
    )


def print_rod_lengths(structure: Structure) -> None:
    """Print how far joined ball centres are from the known distance."""
    starts, ends = structure.balls.positions_mm[structure.rods.T]
    lengths_mm = np.linalg.norm(ends - starts, axis=1)
    deviations_mm = np.abs(lengths_mm - JOINED_BALL_DISTANCE_MM)
    print(
        f"Joined ball centres: mean distance {lengths_mm.mean():.2f} mm instead of "
        f"{JOINED_BALL_DISTANCE_MM} mm, standard deviation {lengths_mm.std():.2f} mm, deviation "
        f"median {np.median(deviations_mm):.2f} mm, largest {deviations_mm.max():.1f} mm, "
        f"{(deviations_mm <= LENGTH_TOLERANCE_MM).mean():.1%} within {LENGTH_TOLERANCE_MM:g} mm"
    )


def print_held_out_errors(
    structure: Structure,
    frames: list[tuple[SavedPoses, np.ndarray, LabelledFrame]],
) -> None:
    """Print how well the projected balls match the labels of frames that were not used."""
    visible_count = 0
    errors_px = []
    for poses, structure_from_board, labels in frames:
        pose = poses.transforms_board_from_camera[poses.frame_indices.index(labels.frame_index)]
        centers_px, _ = poses.calibration.project(
            structure.balls.positions_mm, structure_from_board @ pose
        )
        match = match_detections(centers_px, labels)
        visible_count += match.visible_count
        errors_px.append(match.errors_px)
    errors = np.concatenate(errors_px)
    print(
        f"Held-out frames: {len(frames)}, {len(errors)} of {visible_count} visible labels matched "
        f"by a projected ball, error median {np.median(errors):.1f} px, "
        f"90th percentile {np.percentile(errors, 90):.1f} px"
    )


def main() -> None:
    """Reconstruct without the held-out frames and print all validation results."""
    args = parse_args()
    all_poses = [load_poses(poses_dir) for poses_dir in args.poses_dirs]
    videos = {poses.video_path.stem for poses in all_poses}
    labelled_frames = [
        labels
        for labels in load_ball_labels(GROUND_TRUTH_DIR / "ball_labels.csv")
        if labels.video in videos and labels.split == HELD_OUT_SPLIT
    ]
    structure_names = {labels.structure for labels in labelled_frames}
    if len(structure_names) != 1:
        sys.exit("The videos must show one structure that has held-out labels")

    reconstructions = [
        reconstruct_video(
            poses.without_frames(
                {
                    labels.frame_index
                    for labels in labelled_frames
                    if labels.video == poses.video_path.stem
                }
            )
        )
        for poses in all_poses
    ]
    alignments = align_videos(reconstructions)
    structure = reconstruct_structure(reconstructions, alignments)

    print_comparison(structure, structure_names.pop())
    print_rod_lengths(structure)
    print_held_out_errors(
        structure,
        [
            (poses, alignment.transform_reference_from_video, labels)
            for poses, alignment in zip(all_poses, alignments, strict=True)
            for labels in labelled_frames
            if labels.video == poses.video_path.stem
        ],
    )


if __name__ == "__main__":
    main()
