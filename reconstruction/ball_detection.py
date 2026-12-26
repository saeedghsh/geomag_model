"""Detect steel balls in single frames from their colour, contrast and expected size."""

from dataclasses import dataclass

import cv2
import numpy as np

from calibration.intrinsics import CameraCalibration

BALL_DIAMETER_MM = 12.7
MAX_STRUCTURE_HEIGHT_MM = 500.0

# Each search scale resizes the image so that a ball has this radius. Window sizes then stay fixed.
SEARCH_RADIUS_PX = 8.0
SCALE_STEP = 1.25
BALL_WINDOW_PX = 11
RING_INNER_WINDOW_PX = 17
RING_OUTER_WINDOW_PX = 33
SMOOTHING_SIGMA_PX = 1.5

# Units below are CIELAB. Balls look bronze and mirror their surroundings, so they are warmer than
# the bluish rods around them, strongly textured and rarely brighter than the rods.
MAX_CONTRAST = 12.0
MAX_BRIGHTNESS_EXCESS = 6.0
MAX_DARKNESS_WEIGHT = 10.0
MAX_RING_CHROMA = 7.0
MIN_SCORE = 700.0

VOLUME_SAMPLES_PER_AXIS = 12
MIN_DEPTH_MM = 100.0


@dataclass(frozen=True)
class BallDetections:
    """Ball candidates in one image, strongest first."""

    centers_px: np.ndarray
    radii_px: np.ndarray
    scores: np.ndarray


def detect_balls(
    image: np.ndarray,
    transform_board_from_camera: np.ndarray,
    calibration: CameraCalibration,
    min_score: float = MIN_SCORE,
) -> BallDetections:
    """Find balls in the part of a BGR image that shows the space above the board."""
    region, radii_px = _search_region(
        image.shape[:2],
        np.linalg.inv(transform_board_from_camera),
        calibration,
    )
    candidates = np.vstack([_candidates(image, radius_px, min_score) for radius_px in radii_px])
    columns, rows = np.rint(candidates[:, :2]).astype(int).T
    candidates = candidates[region[rows, columns] > 0]
    kept = _suppress_overlaps(candidates[np.argsort(-candidates[:, 3])])
    return BallDetections(centers_px=kept[:, :2], radii_px=kept[:, 2], scores=kept[:, 3])


def _search_region(
    image_shape: tuple[int, int],
    transform_camera_from_board: np.ndarray,
    calibration: CameraCalibration,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a mask of the space above the board and the ball radii that can appear in it."""
    width_mm, height_mm = calibration.board.size_mm
    axes = [
        np.linspace(-width_mm / 2, width_mm / 2, VOLUME_SAMPLES_PER_AXIS),
        np.linspace(-height_mm / 2, height_mm / 2, VOLUME_SAMPLES_PER_AXIS),
        np.linspace(0.0, MAX_STRUCTURE_HEIGHT_MM, VOLUME_SAMPLES_PER_AXIS),
    ]
    volume = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 3)
    points = volume @ transform_camera_from_board[:3, :3].T + transform_camera_from_board[:3, 3]
    points = points[points[:, 2] > MIN_DEPTH_MM]
    # Lens distortion is only a few pixels here and is not valid far outside the image.
    projected = points @ calibration.camera_matrix.T
    pixels = projected[:, :2] / projected[:, 2:]

    rows, columns = image_shape
    region = np.zeros(image_shape, dtype=np.uint8)
    hull = cv2.convexHull(np.rint(pixels).astype(np.int32))
    cv2.fillConvexPoly(region, hull, 255)

    in_image = np.all((pixels >= 0) & (pixels < (columns, rows)), axis=1)
    if not in_image.any():
        raise ValueError("The space above the board is outside the image")
    depths_mm = points[in_image, 2]
    focal_px = calibration.camera_matrix[0, 0]
    smallest, largest = focal_px * BALL_DIAMETER_MM / 2 / np.array([max(depths_mm), min(depths_mm)])
    scale_count = 1 + int(np.ceil(np.log(largest / smallest) / np.log(SCALE_STEP)))
    return region, np.geomspace(smallest, largest, scale_count)


def _candidates(image: np.ndarray, radius_px: float, min_score: float) -> np.ndarray:
    """Return rows of x, y, radius and score for local score maxima at one ball size."""
    scale = SEARCH_RADIUS_PX / radius_px
    resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    score = _score_map(resized)
    window = np.ones((BALL_WINDOW_PX, BALL_WINDOW_PX), dtype=np.uint8)
    rows, columns = np.nonzero((score == cv2.dilate(score, window)) & (score >= min_score))
    # Pixel centres are at integer coordinates in both images.
    x_px = np.clip((columns + 0.5) / scale - 0.5, 0, image.shape[1] - 1)
    y_px = np.clip((rows + 0.5) / scale - 0.5, 0, image.shape[0] - 1)
    return np.column_stack([x_px, y_px, np.full(len(rows), radius_px), score[rows, columns]])


def _score_map(image: np.ndarray) -> np.ndarray:
    """Score every pixel as the centre of a ball with the search radius."""
    lab = cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    lightness, green_red, blue_yellow = cv2.split(lab)
    warmth = green_red + blue_yellow
    mean_lightness = _window_mean(lightness, BALL_WINDOW_PX)
    variance = _window_mean(lightness**2, BALL_WINDOW_PX) - mean_lightness**2

    warmth_excess = _window_mean(warmth, BALL_WINDOW_PX) - _ring_mean(warmth)
    contrast = np.sqrt(np.maximum(variance, 0.0))
    brightness_excess = mean_lightness - _ring_mean(lightness)
    ring_chroma = _ring_mean(np.hypot(green_red, blue_yellow))

    score = (
        np.maximum(warmth_excess, 0.0)
        * np.minimum(contrast, MAX_CONTRAST)
        * np.clip(MAX_BRIGHTNESS_EXCESS - brightness_excess, 0.0, MAX_DARKNESS_WEIGHT)
        * (ring_chroma < MAX_RING_CHROMA)
    )
    return np.asarray(cv2.GaussianBlur(score, (0, 0), SMOOTHING_SIGMA_PX))


def _window_mean(channel: np.ndarray, size: int) -> np.ndarray:
    return np.asarray(cv2.blur(channel, (size, size)))


def _ring_mean(channel: np.ndarray) -> np.ndarray:
    """Average a channel between the inner and outer ring windows."""
    outer_area, inner_area = RING_OUTER_WINDOW_PX**2, RING_INNER_WINDOW_PX**2
    outer_sum = _window_mean(channel, RING_OUTER_WINDOW_PX) * outer_area
    inner_sum = _window_mean(channel, RING_INNER_WINDOW_PX) * inner_area
    return np.asarray((outer_sum - inner_sum) / (outer_area - inner_area))


def _suppress_overlaps(candidates: np.ndarray) -> np.ndarray:
    """Keep the strongest of any candidates closer together than the larger of their radii."""
    remaining = candidates
    kept = []
    while len(remaining):
        best = remaining[0]
        kept.append(best)
        distances = np.linalg.norm(remaining[:, :2] - best[:2], axis=1)
        remaining = remaining[distances >= np.maximum(remaining[:, 2], best[2])]
    return np.array(kept).reshape(-1, candidates.shape[1])
