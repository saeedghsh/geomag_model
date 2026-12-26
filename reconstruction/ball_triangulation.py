"""Locate balls in board coordinates from their detections in many posed frames."""

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from calibration.intrinsics import CameraCalibration
from reconstruction.ball_detection import BALL_DIAMETER_MM, MAX_STRUCTURE_HEIGHT_MM

# Two rays propose a ball where they nearly cross at a useful angle.
MIN_CROSSING_ANGLE_DEG = 10.0
MAX_CROSSING_ANGLE_DEG = 45.0
PARTNERS_PER_FRAME = 4
MAX_RAY_GAP_MM = 2.0
VOXEL_SIZE_MM = 3.0
MAX_PROPOSALS = 20000

MATCH_TOLERANCE_PX = 8.0
HUBER_LIMIT_PX = 2.0
FIT_ROUNDS = 4
SOLVER_ITERATIONS = 6
MAX_FIT_MOVE_MM = 15.0

# A random point meets some detection in about 3-5% of the frames. Background that moves relative to
# the board only lines up over a short part of the camera path.
MIN_FRAME_FRACTION = 0.08
MIN_VIEW_SPREAD_FRACTION = 0.5

ALIGNMENT_ITERATIONS = 30
POINTS_PER_RIGID_FIT = 3
MAX_ALIGNMENT_DISTANCE_MM = 6.0
MIN_ALIGNED_FRACTION = 0.5
MAX_ALIGNMENT_ROTATION_DEG = 1.0
MAX_ALIGNMENT_SHIFT_MM = 5.0
MAX_ALIGNMENT_RESIDUAL_MM = 3.0


@dataclass(frozen=True)
class BallView:
    """Undistorted ball detections in one posed frame."""

    transform_board_from_camera: np.ndarray
    centers_px: np.ndarray


@dataclass(frozen=True)
class LocatedBalls:
    """Ball centres in board coordinates with their support and uncertainty."""

    positions_mm: np.ndarray
    frame_counts: np.ndarray
    reprojection_rmse_px: np.ndarray
    standard_errors_mm: np.ndarray


@dataclass(frozen=True)
class Alignment:
    """How the balls of one video line up with those of a reference video."""

    transform_reference_from_video: np.ndarray
    reference_count: int
    matched_count: int
    rotation_deg: float
    shift_mm: float
    median_residual_mm: float

    @property
    def is_consistent(self) -> bool:
        """Whether both videos show one rigid structure at the same place on the board."""
        return (
            self.matched_count >= MIN_ALIGNED_FRACTION * self.reference_count
            and self.rotation_deg <= MAX_ALIGNMENT_ROTATION_DEG
            and self.shift_mm <= MAX_ALIGNMENT_SHIFT_MM
            and self.median_residual_mm <= MAX_ALIGNMENT_RESIDUAL_MM
        )


def create_ball_view(
    centers_px: np.ndarray,
    transform_board_from_camera: np.ndarray,
    calibration: CameraCalibration,
) -> BallView:
    """Remove lens distortion from detected ball centres."""
    camera_matrix = calibration.camera_matrix
    if not len(centers_px):
        return BallView(transform_board_from_camera, np.empty((0, 2)))
    undistorted = cv2.undistortPoints(
        centers_px.reshape(-1, 1, 2),
        camera_matrix,
        calibration.distortion,
        P=camera_matrix,
    )
    return BallView(transform_board_from_camera, undistorted.reshape(-1, 2))


def locate_balls(
    views: Sequence[BallView],
    calibration: CameraCalibration,
    min_frame_fraction: float = MIN_FRAME_FRACTION,
) -> LocatedBalls:
    """Find the points that many views agree on, best supported first.

    Each detection supports at most one ball, so that false crossings of rays to real balls lose
    their support once those balls are found.
    """
    projections = np.stack(
        [
            calibration.camera_matrix @ np.linalg.inv(view.transform_board_from_camera)[:3]
            for view in views
        ]
    )
    camera_centers = np.stack([view.transform_board_from_camera[:3, 3] for view in views])
    proposals = _propose_points(views, camera_centers, calibration)
    supports = _nearest_detections(proposals, views, projections)
    # A trailing entry that is always used stands for "no detection".
    used = np.zeros((len(views), max(len(view.centers_px) for view in views) + 1), dtype=np.bool_)
    used[:, -1] = True
    frame_range = np.arange(len(views))
    min_frames = min_frame_fraction * len(views)

    balls: list[tuple[np.ndarray, int, float, float]] = []
    pending = np.ones(len(proposals), dtype=np.bool_)
    while pending.any():
        frame_counts = np.where(pending, (~used[frame_range, supports]).sum(axis=1), 0)
        best = int(frame_counts.argmax())
        if frame_counts[best] < min_frames:
            break
        pending[best] = False

        position = proposals[best]
        for _ in range(FIT_ROUNDS):
            support = _nearest_detections(position[np.newaxis], views, projections)[0]
            support[used[frame_range, support]] = -1
            frames = np.flatnonzero(support >= 0)
            if len(frames) < min_frames:
                break
            observed = np.stack([views[int(frame)].centers_px[support[frame]] for frame in frames])
            position, rmse_px, error_mm = _fit_point(position, projections[frames], observed)
        if (
            len(frames) < min_frames
            or np.linalg.norm(position - proposals[best]) > MAX_FIT_MOVE_MM
            or _view_spread_deg(position, camera_centers[frames])
            < MIN_VIEW_SPREAD_FRACTION * _view_spread_deg(position, camera_centers)
        ):
            continue

        used[frames, support[frames]] = True
        if all(np.linalg.norm(position - ball[0]) >= BALL_DIAMETER_MM for ball in balls):
            balls.append((position, len(frames), rmse_px, error_mm))

    return LocatedBalls(
        positions_mm=np.array([ball[0] for ball in balls]).reshape(-1, 3),
        frame_counts=np.array([ball[1] for ball in balls], dtype=np.int64),
        reprojection_rmse_px=np.array([ball[2] for ball in balls]),
        standard_errors_mm=np.array([ball[3] for ball in balls]),
    )


def align_balls(positions_mm: np.ndarray, reference_mm: np.ndarray) -> Alignment:
    """Fit the small rigid motion that takes balls onto a reference set of the same structure."""
    transform = np.eye(4)
    for _ in range(ALIGNMENT_ITERATIONS):
        moved = positions_mm @ transform[:3, :3].T + transform[:3, 3]
        distances = np.linalg.norm(moved[:, np.newaxis] - reference_mm[np.newaxis], axis=2)
        nearest = distances.argmin(axis=1)
        indices = np.arange(len(positions_mm))
        matched = (distances[indices, nearest] <= MAX_ALIGNMENT_DISTANCE_MM) & (
            distances.argmin(axis=0)[nearest] == indices
        )
        if matched.sum() < POINTS_PER_RIGID_FIT:
            raise ValueError("Too few balls match between the videos")
        transform = _rigid_transform(positions_mm[matched], reference_mm[nearest[matched]])

    moved = positions_mm[matched] @ transform[:3, :3].T + transform[:3, 3]
    center = reference_mm.mean(axis=0)
    cos_angle = (np.trace(transform[:3, :3]) - 1.0) / 2.0
    return Alignment(
        transform_reference_from_video=transform,
        reference_count=len(reference_mm),
        matched_count=int(matched.sum()),
        rotation_deg=float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))),
        shift_mm=float(np.linalg.norm(transform[:3, :3] @ center + transform[:3, 3] - center)),
        median_residual_mm=float(
            np.median(np.linalg.norm(moved - reference_mm[nearest[matched]], axis=1))
        ),
    )


def _propose_points(
    views: Sequence[BallView],
    camera_centers: np.ndarray,
    calibration: CameraCalibration,
) -> np.ndarray:
    """Return places above the board where rays from different frames cross most often."""
    inverse_camera_matrix = np.linalg.inv(calibration.camera_matrix)
    rays = []
    for view in views:
        homogeneous = np.column_stack([view.centers_px, np.ones(len(view.centers_px))])
        rotation = view.transform_board_from_camera[:3, :3]
        directions = homogeneous @ inverse_camera_matrix.T @ rotation.T
        rays.append(directions / np.linalg.norm(directions, axis=1, keepdims=True))

    toward_cameras = camera_centers / np.linalg.norm(camera_centers, axis=1, keepdims=True)
    angles_deg = np.degrees(np.arccos(np.clip(toward_cameras @ toward_cameras.T, -1.0, 1.0)))
    width_mm, height_mm = calibration.board.size_mm
    lower = np.array([-width_mm / 2, -height_mm / 2, 0.0])
    upper = np.array([width_mm / 2, height_mm / 2, MAX_STRUCTURE_HEIGHT_MM])

    crossings = [np.empty((0, 3))]
    for frame, frame_angles in enumerate(angles_deg):
        useful = (frame_angles > MIN_CROSSING_ANGLE_DEG) & (frame_angles < MAX_CROSSING_ANGLE_DEG)
        partners = np.flatnonzero(useful[frame + 1 :]) + frame + 1
        picks = np.linspace(0, len(partners) - 1, min(PARTNERS_PER_FRAME, len(partners)))
        for partner in partners[picks.astype(int)]:
            points = _ray_crossings(
                camera_centers[frame], rays[frame], camera_centers[partner], rays[partner]
            )
            crossings.append(points[np.all((points >= lower) & (points <= upper), axis=1)])

    points = np.concatenate(crossings)
    _, voxel_of_point, votes = np.unique(
        np.floor(points / VOXEL_SIZE_MM).astype(int),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    sums = np.zeros((len(votes), 3))
    np.add.at(sums, voxel_of_point.reshape(-1), points)
    strongest = np.argsort(-votes, kind="stable")[:MAX_PROPOSALS]
    return np.asarray(sums[strongest] / votes[strongest, np.newaxis])


def _ray_crossings(
    center_a: np.ndarray,
    rays_a: np.ndarray,
    center_b: np.ndarray,
    rays_b: np.ndarray,
) -> np.ndarray:
    """Return the midpoints of all ray pairs that nearly meet in front of both cameras."""
    baseline = center_a - center_b
    cosines = rays_a @ rays_b.T
    along_a = (rays_a @ baseline)[:, np.newaxis]
    along_b = (rays_b @ baseline)[np.newaxis]
    denominator = np.maximum(1.0 - cosines**2, 1e-12)
    depths_a = (cosines * along_b - along_a) / denominator
    depths_b = (along_b - cosines * along_a) / denominator
    points_a = center_a + depths_a[..., np.newaxis] * rays_a[:, np.newaxis]
    points_b = center_b + depths_b[..., np.newaxis] * rays_b[np.newaxis]
    gaps_mm = np.linalg.norm(points_a - points_b, axis=2)
    crossing = (gaps_mm < MAX_RAY_GAP_MM) & (depths_a > 0) & (depths_b > 0)
    return np.asarray((points_a + points_b)[crossing] / 2)


def _nearest_detections(
    points: np.ndarray,
    views: Sequence[BallView],
    projections: np.ndarray,
) -> np.ndarray:
    """Return, per point and view, the detection it projects onto, or -1."""
    homogeneous = np.column_stack([points, np.ones(len(points))])
    nearest = np.full((len(points), len(views)), -1)
    for index, (view, projection) in enumerate(zip(views, projections, strict=True)):
        if not len(view.centers_px):
            continue
        projected = homogeneous @ projection.T
        pixels = projected[:, :2] / projected[:, 2:]
        distances = np.linalg.norm(pixels[:, np.newaxis] - view.centers_px[np.newaxis], axis=2)
        detections = distances.argmin(axis=1)
        close = distances[np.arange(len(points)), detections] <= MATCH_TOLERANCE_PX
        accepted = close & (projected[:, 2] > 0)
        nearest[accepted, index] = detections[accepted]
    return nearest


def _fit_point(
    position: np.ndarray,
    projections: np.ndarray,
    observed_px: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Minimize the Huber reprojection error; return position, RMSE (px) and standard error (mm)."""
    for _ in range(SOLVER_ITERATIONS):
        projected = projections @ np.append(position, 1.0)
        pixels = projected[:, :2] / projected[:, 2:]
        residuals = observed_px - pixels
        jacobians = (
            projections[:, :2, :3] - pixels[..., np.newaxis] * projections[:, 2:, :3]
        ) / projected[:, 2, np.newaxis, np.newaxis]
        weights = 1.0 / np.maximum(1.0, np.linalg.norm(residuals, axis=1) / HUBER_LIMIT_PX)
        information = np.einsum("f,fij,fik->jk", weights, jacobians, jacobians)
        gradient = np.einsum("f,fij,fi->j", weights, jacobians, residuals)
        position = position + np.linalg.solve(information, gradient)

    rmse_px = float(np.sqrt(np.mean(np.sum(residuals**2, axis=1))))
    standard_error_mm = rmse_px * float(np.sqrt(np.trace(np.linalg.inv(information))))
    return position, rmse_px, standard_error_mm


def _view_spread_deg(position: np.ndarray, camera_centers: np.ndarray) -> float:
    """Return the largest angle between two cameras as seen from a point."""
    directions = camera_centers - position
    directions = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    return float(np.degrees(np.arccos(np.clip((directions @ directions.T).min(), -1.0, 1.0))))


def _rigid_transform(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return the least-squares rotation and translation from source to target points."""
    source_center, target_center = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - source_center).T @ (target - target_center))
    handedness = np.sign(np.linalg.det(vt.T @ u.T))
    transform = np.eye(4)
    transform[:3, :3] = vt.T @ np.diag([1.0, 1.0, handedness]) @ u.T
    transform[:3, 3] = target_center - transform[:3, :3] @ source_center
    return transform
