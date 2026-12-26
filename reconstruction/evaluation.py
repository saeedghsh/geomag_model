"""Compare detections with the hand-made ground truth."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEVELOPMENT_SPLIT = "development"
HELD_OUT_SPLIT = "held_out"
VISIBLE = "visible"
# About the radius of a ball at the usual camera distance.
MATCH_TOLERANCE_PX = 12.0


@dataclass(frozen=True)
class LabelledFrame:
    """Hand-labelled ball centres in one video frame."""

    structure: str
    video: str
    frame_index: int
    split: str
    centers_px: np.ndarray
    visible: np.ndarray


@dataclass(frozen=True)
class DetectionMatch:
    """Outcome of comparing the detections in one frame with its labels."""

    visible_count: int
    true_positive_count: int
    false_positive_count: int
    errors_px: np.ndarray


def load_ball_labels(path: Path) -> tuple[LabelledFrame, ...]:
    """Load ball labels grouped by video frame."""
    rows_by_frame: dict[tuple[str, str, int, str], list[dict[str, str]]] = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["structure"], row["video"], int(row["source_frame_index"]), row["split"])
            rows_by_frame.setdefault(key, []).append(row)
    return tuple(
        LabelledFrame(
            *key,
            centers_px=np.array([(float(row["x_px"]), float(row["y_px"])) for row in rows]),
            visible=np.array([row["visibility"] == VISIBLE for row in rows]),
        )
        for key, rows in rows_by_frame.items()
    )


def match_detections(centers_px: np.ndarray, labels: LabelledFrame) -> DetectionMatch:
    """Pair detected ball centres with labels one to one, nearest first.

    A detection on a partly hidden ball counts neither as correct nor as false.
    """
    offsets = centers_px[:, np.newaxis] - labels.centers_px[np.newaxis]
    distances = np.linalg.norm(offsets, axis=2)
    errors_px = []
    ignored_count = 0
    while distances.size and distances.min() <= MATCH_TOLERANCE_PX:
        detection, label = np.unravel_index(distances.argmin(), distances.shape)
        if labels.visible[label]:
            errors_px.append(distances[detection, label])
        else:
            ignored_count += 1
        distances[detection, :] = np.inf
        distances[:, label] = np.inf
    return DetectionMatch(
        visible_count=int(labels.visible.sum()),
        true_positive_count=len(errors_px),
        false_positive_count=len(distances) - len(errors_px) - ignored_count,
        errors_px=np.array(errors_px),
    )
