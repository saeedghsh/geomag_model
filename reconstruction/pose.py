"""Estimate camera poses relative to the canonical ordered ArUco board."""

from collections.abc import Collection
from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import compress
from pathlib import Path

import cv2
import numpy as np

from calibration.aruco import create_detector, detect_markers
from calibration.board import MARKER_CORNER_COUNT, OrderedArucoBoard
from calibration.intrinsics import CameraCalibration
from calibration.io import load_yaml, save_yaml
from reconstruction.video import VideoInfo, inspect_video, sample_video

MIN_MARKERS_PER_POSE = 4
RANSAC_REPROJECTION_ERROR_PX = 3.0
RANSAC_CONFIDENCE = 0.999
RANSAC_ITERATIONS = 100
MIN_PNP_INLIER_CORNERS = 4
MAX_REPROJECTION_RMSE_PX = 3.0
MIN_INLIER_RATIO = 0.4

POSES_FILENAME = "camera_poses.npy"
METADATA_FILENAME = "camera_poses_metadata.yaml"
VISUALIZATION_FILENAME = "camera_poses_visualization.mp4"
POSE_METADATA_FORMAT_VERSION = 3


class SkipReason(StrEnum):
    """Why a sampled frame has no reliable camera pose."""

    TOO_FEW_MARKERS = "too_few_markers"
    NO_CONSISTENT_POSE = "no_consistent_pose"
    HIGH_REPROJECTION_ERROR = "high_reprojection_error"
    LOW_INLIER_RATIO = "low_inlier_ratio"
    CAMERA_BELOW_BOARD = "camera_below_board"


@dataclass(frozen=True)
class PoseEstimate:
    """Estimated camera-to-board transform and diagnostics for one frame."""

    transform_board_from_camera: np.ndarray
    marker_ids: tuple[int, ...]
    image_corners_px: np.ndarray
    inlier_corner_mask: np.ndarray
    inlier_corner_count: int
    reprojection_rmse_px: float

    @property
    def corner_count(self) -> int:
        """Number of matched marker corners submitted to PnP."""
        return int(self.image_corners_px.shape[0] * self.image_corners_px.shape[1])

    @property
    def inlier_ratio(self) -> float:
        """Fraction of matched corners retained by PnP RANSAC."""
        if self.corner_count == 0:
            return 0.0
        return self.inlier_corner_count / self.corner_count


@dataclass(frozen=True)
class PoseFrame:
    """A successful pose estimate tied to its source video frame."""

    frame_index: int
    timestamp_s: float
    estimate: PoseEstimate


@dataclass(frozen=True)
class SkippedPoseFrame:
    """A sampled frame for which no reliable camera pose was available."""

    frame_index: int
    timestamp_s: float
    reason: SkipReason


@dataclass(frozen=True)
class PoseSequence:
    """Estimated poses and metadata for one sampled video."""

    poses: tuple[PoseFrame, ...]
    sampled_frame_count: int
    skipped_frames: tuple[SkippedPoseFrame, ...]
    video_info: VideoInfo
    calibration: CameraCalibration
    board: OrderedArucoBoard
    video_path: Path
    sample_fps: float


@dataclass(frozen=True)
class SavedPoses:
    """Camera poses read back from disk, with what is needed to use their video."""

    video_path: Path
    source_fps: float
    sample_fps: float
    calibration: CameraCalibration
    frame_indices: tuple[int, ...]
    transforms_board_from_camera: np.ndarray

    def without_frames(self, frame_indices: Collection[int]) -> "SavedPoses":
        """Return the poses of all other frames."""
        kept = [index not in frame_indices for index in self.frame_indices]
        return replace(
            self,
            frame_indices=tuple(compress(self.frame_indices, kept)),
            transforms_board_from_camera=self.transforms_board_from_camera[kept],
        )


class BoardPoseEstimator:
    """Estimate the camera pose from observed board markers."""

    def __init__(self, board: OrderedArucoBoard, calibration: CameraCalibration) -> None:
        self._board = board
        self._calibration = calibration
        self._detector = create_detector(board.dictionary)

    def estimate(self, image: np.ndarray) -> PoseEstimate | SkipReason:
        """Estimate T_board_camera for one image, or say why it is unreliable."""
        corners, ids = detect_markers(image, self._detector)
        object_points, image_points, marker_ids = self._board.match_detections(corners, ids)
        if len(marker_ids) < MIN_MARKERS_PER_POSE:
            return SkipReason.TOO_FEW_MARKERS

        # On this flat board, the pose returned by RANSAC can miss its own inliers by hundreds of
        # pixels, so RANSAC only selects the inliers and the pose is solved again from them.
        success, _, _, inliers = cv2.solvePnPRansac(
            object_points,
            image_points,
            self._calibration.camera_matrix,
            self._calibration.distortion,
            iterationsCount=RANSAC_ITERATIONS,
            reprojectionError=RANSAC_REPROJECTION_ERROR_PX,
            confidence=RANSAC_CONFIDENCE,
            flags=cv2.SOLVEPNP_P3P,
        )
        if not success or inliers is None or len(inliers) < MIN_PNP_INLIER_CORNERS:
            return SkipReason.NO_CONSISTENT_POSE

        inlier_indices = np.asarray(inliers, dtype=np.int32).reshape(-1)
        image_corners_px = image_points.reshape(
            len(marker_ids),
            MARKER_CORNER_COUNT,
            2,
        ).copy()
        inlier_corner_mask_flat = np.zeros(len(image_points), dtype=np.bool_)
        inlier_corner_mask_flat[inlier_indices] = True
        inlier_corner_mask = inlier_corner_mask_flat.reshape(len(marker_ids), MARKER_CORNER_COUNT)
        inlier_object_points = object_points[inlier_indices]
        inlier_image_points = image_points[inlier_indices]
        success, rvec, tvec = cv2.solvePnP(
            inlier_object_points,
            inlier_image_points,
            self._calibration.camera_matrix,
            self._calibration.distortion,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            return SkipReason.NO_CONSISTENT_POSE
        rvec, tvec = cv2.solvePnPRefineLM(
            inlier_object_points,
            inlier_image_points,
            self._calibration.camera_matrix,
            self._calibration.distortion,
            rvec,
            tvec,
        )
        reprojection_rmse = _reprojection_rmse(
            inlier_object_points,
            inlier_image_points,
            self._calibration,
            rvec,
            tvec,
        )
        transform_camera_from_board = _transform_from_rvec_tvec(rvec, tvec)
        transform_board_from_camera = np.linalg.inv(transform_camera_from_board)
        estimate = PoseEstimate(
            transform_board_from_camera=transform_board_from_camera,
            marker_ids=tuple(marker_ids),
            image_corners_px=image_corners_px,
            inlier_corner_mask=inlier_corner_mask,
            inlier_corner_count=len(inlier_indices),
            reprojection_rmse_px=reprojection_rmse,
        )
        return _rejection_reason(estimate) or estimate


def estimate_video_poses(
    video_path: Path,
    sample_fps: float,
    calibration: CameraCalibration,
) -> PoseSequence:
    """Sample a video and estimate a board-relative camera pose for each usable frame."""
    video_info = inspect_video(video_path)
    calibration = calibration.for_image_size(video_info.image_size_px)
    board = calibration.board
    estimator = BoardPoseEstimator(board, calibration)

    poses: list[PoseFrame] = []
    skipped_frames: list[SkippedPoseFrame] = []
    sampled_frame_count = 0
    for frame in sample_video(video_path, sample_fps, video_info.fps):
        sampled_frame_count += 1
        estimate = estimator.estimate(frame.image)
        if isinstance(estimate, SkipReason):
            skipped_frames.append(
                SkippedPoseFrame(
                    frame_index=frame.frame_index,
                    timestamp_s=frame.timestamp_s,
                    reason=estimate,
                )
            )
            continue
        poses.append(
            PoseFrame(
                frame_index=frame.frame_index,
                timestamp_s=frame.timestamp_s,
                estimate=estimate,
            )
        )

    if not poses:
        raise RuntimeError("No camera poses could be estimated from the sampled video frames")
    return PoseSequence(
        poses=tuple(poses),
        sampled_frame_count=sampled_frame_count,
        skipped_frames=tuple(skipped_frames),
        video_info=video_info,
        calibration=calibration,
        board=board,
        video_path=video_path,
        sample_fps=sample_fps,
    )


def save_pose_sequence(sequence: PoseSequence, output_dir: Path) -> tuple[Path, Path]:
    """Save transforms to NPY and frame correspondence/diagnostics to YAML."""
    output_dir.mkdir(parents=True, exist_ok=True)
    poses_path = output_dir / POSES_FILENAME
    metadata_path = output_dir / METADATA_FILENAME
    transforms = np.stack(
        [pose.estimate.transform_board_from_camera for pose in sequence.poses],
        axis=0,
    )
    np.save(poses_path, transforms)

    frame_records = [
        {
            "pose_index": pose_index,
            "source_frame_index": pose.frame_index,
            "timestamp_s": pose.timestamp_s,
            "marker_count": len(pose.estimate.marker_ids),
            "marker_ids": list(pose.estimate.marker_ids),
            "corner_count": pose.estimate.corner_count,
            "inlier_corner_count": pose.estimate.inlier_corner_count,
            "inlier_ratio": pose.estimate.inlier_ratio,
            "reprojection_rmse_px": pose.estimate.reprojection_rmse_px,
        }
        for pose_index, pose in enumerate(sequence.poses)
    ]
    save_yaml(
        metadata_path,
        {
            "format_version": POSE_METADATA_FORMAT_VERSION,
            "video_file": str(sequence.video_path.resolve()),
            "board": sequence.board.metadata.to_mapping(),
            "camera_name": sequence.calibration.camera_name,
            "camera_matrix": sequence.calibration.camera_matrix.tolist(),
            "distortion_coefficients": sequence.calibration.distortion.reshape(-1).tolist(),
            "sampling_fps": sequence.sample_fps,
            "source_fps": sequence.video_info.fps,
            "source_frame_count": sequence.video_info.frame_count,
            "image_size_px": list(sequence.video_info.image_size_px),
            "poses_file": poses_path.name,
            "visualization_file": VISUALIZATION_FILENAME,
            "transform_convention": {
                "name": "T_board_camera",
                "maps": "camera_coordinates_to_board_coordinates",
                "equation": "p_board = T_board_camera @ p_camera",
                "translation_units": "mm",
            },
            "sampled_frame_count": sequence.sampled_frame_count,
            "valid_pose_count": len(sequence.poses),
            "frames": frame_records,
            "skipped_frames": [
                {
                    "source_frame_index": frame.frame_index,
                    "timestamp_s": frame.timestamp_s,
                    "reason": frame.reason.value,
                }
                for frame in sequence.skipped_frames
            ],
        },
    )
    return poses_path, metadata_path


def load_poses(poses_dir: Path) -> SavedPoses:
    """Load poses written by `save_pose_sequence`."""
    metadata = load_yaml(poses_dir / METADATA_FILENAME)
    version = metadata.get("format_version")
    if version != POSE_METADATA_FORMAT_VERSION:
        raise ValueError(
            f"Pose metadata in {poses_dir} has format version {version}, but version "
            f"{POSE_METADATA_FORMAT_VERSION} is required. Estimate the poses again."
        )

    width, height = metadata["image_size_px"]
    return SavedPoses(
        video_path=Path(metadata["video_file"]),
        source_fps=float(metadata["source_fps"]),
        sample_fps=float(metadata["sampling_fps"]),
        calibration=CameraCalibration(
            camera_name=metadata["camera_name"],
            image_size_px=(width, height),
            camera_matrix=np.array(metadata["camera_matrix"]),
            distortion=np.array(metadata["distortion_coefficients"]).reshape(-1, 1),
            board=OrderedArucoBoard.from_mapping(metadata["board"]),
        ),
        frame_indices=tuple(frame["source_frame_index"] for frame in metadata["frames"]),
        transforms_board_from_camera=np.load(poses_dir / metadata["poses_file"]),
    )


def _rejection_reason(estimate: PoseEstimate) -> SkipReason | None:
    """Return the first quality check that a solved pose fails, if any."""
    if estimate.reprojection_rmse_px > MAX_REPROJECTION_RMSE_PX:
        return SkipReason.HIGH_REPROJECTION_ERROR
    if estimate.inlier_ratio < MIN_INLIER_RATIO:
        return SkipReason.LOW_INLIER_RATIO
    if estimate.transform_board_from_camera[2, 3] <= 0.0:
        return SkipReason.CAMERA_BELOW_BOARD
    return None


def _transform_from_rvec_tvec(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    """Build T_camera_board from OpenCV's PnP rotation and translation."""
    rotation, _ = cv2.Rodrigues(rvec)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = np.asarray(tvec, dtype=np.float64).reshape(3)
    return transform


def _reprojection_rmse(
    object_points: np.ndarray,
    image_points: np.ndarray,
    calibration: CameraCalibration,
    rvec: np.ndarray,
    tvec: np.ndarray,
) -> float:
    """Compute pixel RMSE for a solved pose."""
    projected, _ = cv2.projectPoints(
        object_points,
        rvec,
        tvec,
        calibration.camera_matrix,
        calibration.distortion,
    )
    residuals = image_points - projected.reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum(residuals**2, axis=1))))
