"""Find rods between located balls and confirm each one in the images."""

import cv2
import numpy as np

from calibration.intrinsics import CameraCalibration

ROD_DIAMETER_MM = 7.6
JOINED_BALL_DISTANCE_MM = 69.9
# Located balls lie up to about 1 mm too far outwards, so 3 mm would miss about 15% of the rods. The
# images decide about every proposed rod, so a wider limit does not add wrong ones by itself.
DISTANCE_TOLERANCE_MM = 6.0

# Brightness is sampled in a strip along the middle of the rod, clear of its dark ends.
AXIS_SAMPLES_MM = np.linspace(14.0, 56.0, 22)
LATERAL_STEP_MM = 0.5
LATERAL_SAMPLES_MM = np.arange(-7.0, 7.0 + LATERAL_STEP_MM, LATERAL_STEP_MM)
MIN_PROJECTED_LENGTH_PX = 35.0
IMAGE_SMOOTHING_SIGMA_PX = 1.0

# A rod has two parallel edges and an even brightness between them.
EDGE_OFFSET_STEPS = round(ROD_DIAMETER_MM / 2 / LATERAL_STEP_MM)
MAX_EDGE_SHIFT_STEPS = 3
MIN_EDGE_CONTRAST = 6.0
CORE_HALF_WIDTH_STEPS = 4
UNEVENNESS_SCALE = 60.0
MIN_MEDIAN_SCORE = 0.27


def propose_rods(positions_mm: np.ndarray) -> np.ndarray:
    """Return index pairs of balls that are about one rod apart."""
    distances = np.linalg.norm(positions_mm[:, np.newaxis] - positions_mm[np.newaxis], axis=2)
    close = np.abs(distances - JOINED_BALL_DISTANCE_MM) <= DISTANCE_TOLERANCE_MM
    return np.argwhere(np.triu(close, k=1))


def score_rods(
    image: np.ndarray,
    transform_board_from_camera: np.ndarray,
    calibration: CameraCalibration,
    positions_mm: np.ndarray,
    rods: np.ndarray,
) -> np.ndarray:
    """Score how much one image looks like a rod between each pair of balls.

    The score is the share of the rod's length with an edge on both sides, less a penalty for uneven
    brightness along the rod. It is NaN where a rod is out of the image or seen almost end-on.
    """
    centers_px, ball_depths_mm = calibration.project(positions_mm, transform_board_from_camera)
    starts, ends = centers_px[rods.T]
    depths_mm = ball_depths_mm[rods]
    axes = ends - starts
    lengths_px = np.linalg.norm(axes, axis=1)
    normals = np.column_stack([-axes[:, 1], axes[:, 0]]) / np.maximum(lengths_px, 1e-9)[:, None]
    pixels_per_mm = calibration.camera_matrix[0, 0] / depths_mm.mean(axis=1)

    along = axes[:, np.newaxis] * (AXIS_SAMPLES_MM / JOINED_BALL_DISTANCE_MM)[:, np.newaxis]
    across = (normals * pixels_per_mm[:, np.newaxis])[:, np.newaxis] * LATERAL_SAMPLES_MM[:, None]
    samples = starts[:, None, None] + along[:, :, np.newaxis] + across[:, np.newaxis]
    height, width = image.shape[:2]
    usable = (
        (depths_mm > 0).all(axis=1)
        & (lengths_px >= MIN_PROJECTED_LENGTH_PX)
        & ((samples >= 0) & (samples < (width, height))).all(axis=(1, 2, 3))
    )
    scores = np.full(len(rods), np.nan)
    if usable.any():
        gray = cv2.GaussianBlur(
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32),
            (0, 0),
            IMAGE_SMOOTHING_SIGMA_PX,
        )
        maps = samples[usable].astype(np.float32).reshape(-1, len(LATERAL_SAMPLES_MM), 2)
        strips = cv2.remap(gray, maps[..., 0], maps[..., 1], cv2.INTER_LINEAR)
        shape = (-1, len(AXIS_SAMPLES_MM), len(LATERAL_SAMPLES_MM))
        scores[usable] = _score_strips(strips.reshape(shape))
    return scores


def confirm_rods(frame_scores: np.ndarray) -> np.ndarray:
    """Accept rods, given one row of scores per frame, by their median over the usable frames."""
    confirmed = np.zeros(frame_scores.shape[1], dtype=np.bool_)
    usable = ~np.isnan(frame_scores).all(axis=0)
    confirmed[usable] = np.nanmedian(frame_scores[:, usable], axis=0) >= MIN_MEDIAN_SCORE
    return confirmed


def _score_strips(strips: np.ndarray) -> np.ndarray:
    """Score brightness strips with axes rod, position along the rod and lateral position."""
    smoothed = (strips[:, :-2] + strips[:, 1:-1] + strips[:, 2:]) / 3
    contrast = np.abs(smoothed[:, :, 2:] - smoothed[:, :, :-2])
    # Accept an edge one step to either side of its expected place.
    contrast = cv2.dilate(contrast.reshape(-1, contrast.shape[2]), np.ones((1, 3), np.uint8))
    is_edge = contrast.reshape(len(strips), smoothed.shape[1], -1) > MIN_EDGE_CONTRAST
    center = is_edge.shape[2] // 2
    two_sided_shares = [
        (
            is_edge[:, :, center + shift - EDGE_OFFSET_STEPS]
            & is_edge[:, :, center + shift + EDGE_OFFSET_STEPS]
        ).mean(axis=1)
        for shift in range(-MAX_EDGE_SHIFT_STEPS, MAX_EDGE_SHIFT_STEPS + 1)
    ]

    middle = strips.shape[2] // 2
    core = strips[:, :, middle - CORE_HALF_WIDTH_STEPS : middle + CORE_HALF_WIDTH_STEPS + 1]
    unevenness = core.mean(axis=2).std(axis=1)
    return np.asarray(np.max(two_sided_shares, axis=0) - unevenness / UNEVENNESS_SCALE)
