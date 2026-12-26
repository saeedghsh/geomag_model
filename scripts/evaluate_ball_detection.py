#!/usr/bin/env python3
"""Measure the recall and precision of ball detection on the hand-labelled frames."""

import argparse
import sys
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from reconstruction.ball_detection import MIN_SCORE, detect_balls  # noqa: E402
from reconstruction.evaluation import (  # noqa: E402
    DEVELOPMENT_SPLIT,
    HELD_OUT_SPLIT,
    DetectionMatch,
    load_ball_labels,
    match_detections,
)
from reconstruction.pose import load_poses  # noqa: E402
from reconstruction.video import IndexedVideoReader  # noqa: E402

LABELS_PATH = REPO_ROOT / "data" / "ground_truth" / "ball_labels.csv"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("poses_dirs", type=Path, nargs="+", help="Pose directories of the videos")
    parser.add_argument(
        "--split",
        choices=(DEVELOPMENT_SPLIT, HELD_OUT_SPLIT),
        default=DEVELOPMENT_SPLIT,
        help="Labelled frames to use; keep held_out for a final evaluation",
    )
    parser.add_argument("--min-score", type=float, default=MIN_SCORE, help="Detection threshold")
    return parser.parse_args()


def evaluate_video(
    poses_dir: Path,
    split: str,
    min_score: float,
) -> list[tuple[str, DetectionMatch]]:
    """Return the structure name and detection outcome of each labelled frame of one video."""
    poses = load_poses(poses_dir)
    reader = IndexedVideoReader(poses.video_path, poses.source_fps)
    matches = []
    for labels in load_ball_labels(LABELS_PATH):
        if labels.video != poses.video_path.stem or labels.split != split:
            continue
        pose = poses.transforms_board_from_camera[poses.frame_indices.index(labels.frame_index)]
        image = reader.read(labels.frame_index).image
        detections = detect_balls(image, pose, poses.calibration, min_score)
        matches.append((labels.structure, match_detections(detections.centers_px, labels)))
    reader.close()
    return matches


def print_summary(name: str, matches: Sequence[DetectionMatch]) -> None:
    """Print the pooled result of several frames."""
    visible = sum(match.visible_count for match in matches)
    correct = sum(match.true_positive_count for match in matches)
    false = sum(match.false_positive_count for match in matches)
    error_px = np.median(np.concatenate([match.errors_px for match in matches]))
    print(
        f"{name}: {len(matches)} frames, recall {correct / visible:.3f} ({correct}/{visible}), "
        f"precision {correct / (correct + false):.3f} ({correct}/{correct + false}), "
        f"median error {error_px:.1f} px"
    )


def main() -> None:
    """Evaluate all given videos and print results per structure and overall."""
    args = parse_args()
    evaluate = partial(evaluate_video, split=args.split, min_score=args.min_score)
    matches_by_structure: dict[str, list[DetectionMatch]] = defaultdict(list)
    with ProcessPoolExecutor() as executor:
        for video_matches in executor.map(evaluate, args.poses_dirs):
            for structure, match in video_matches:
                matches_by_structure[structure].append(match)
    if not matches_by_structure:
        sys.exit("The given videos have no labelled frames in this split")

    for structure, matches in sorted(matches_by_structure.items()):
        print_summary(structure, matches)
    print_summary("all", [match for matches in matches_by_structure.values() for match in matches])


if __name__ == "__main__":
    main()
