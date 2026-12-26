"""Compare detections and reconstructions with the hand-made ground truth."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from calibration.io import load_yaml
from reconstruction.ball_triangulation import align_balls
from reconstruction.structure import Structure

DEVELOPMENT_SPLIT = "development"
HELD_OUT_SPLIT = "held_out"
VISIBLE = "visible"
# About the radius of a ball at the usual camera distance.
MATCH_TOLERANCE_PX = 12.0
# Less than a ball diameter, so that a point cannot match a neighbouring ball.
MAX_BALL_OFFSET_MM = 8.0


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


@dataclass(frozen=True)
class ReferenceStructure:
    """Hand-made ball positions and rods of one structure."""

    positions_mm: np.ndarray
    rods: np.ndarray


@dataclass(frozen=True)
class StructureComparison:
    """Outcome of comparing a reconstruction with its reference."""

    reference_ball_count: int
    reference_rod_count: int
    ball_offsets_mm: np.ndarray
    false_ball_count: int
    true_rod_count: int
    false_rod_count: int


def load_reference_structure(path: Path) -> ReferenceStructure:
    """Load a reference structure from the ground truth."""
    data = load_yaml(path)
    return ReferenceStructure(np.array(data["balls"], dtype=np.float64), np.array(data["rods"]))


def compare_structures(structure: Structure, reference: ReferenceStructure) -> StructureComparison:
    """Match balls after a rigid fit, then compare the rods between matched balls."""
    positions_mm = structure.balls.positions_mm
    transform = align_balls(positions_mm, reference.positions_mm).transform_reference_from_video
    aligned = positions_mm @ transform[:3, :3].T + transform[:3, 3]
    distances = np.linalg.norm(aligned[:, np.newaxis] - reference.positions_mm, axis=2)
    offsets_mm = []
    reference_index = np.full(len(positions_mm), -1)
    while distances.min() <= MAX_BALL_OFFSET_MM:
        ball, match = np.unravel_index(distances.argmin(), distances.shape)
        offsets_mm.append(distances[ball, match])
        reference_index[ball] = match
        distances[ball, :] = np.inf
        distances[:, match] = np.inf

    reference_rods = {frozenset(rod) for rod in reference.rods.tolist()}
    rods = {frozenset(rod) for rod in reference_index[structure.rods].tolist()}
    true_rod_count = len(rods & reference_rods)
    return StructureComparison(
        reference_ball_count=len(reference.positions_mm),
        reference_rod_count=len(reference_rods),
        ball_offsets_mm=np.array(offsets_mm),
        false_ball_count=len(positions_mm) - len(offsets_mm),
        true_rod_count=true_rod_count,
        false_rod_count=len(structure.rods) - true_rod_count,
    )
