"""Draw a reconstructed structure over the frames of its source videos."""

from pathlib import Path

import cv2
import numpy as np

from calibration.intrinsics import CameraCalibration
from reconstruction.ball_detection import BALL_DIAMETER_MM
from reconstruction.pose import SavedPoses
from reconstruction.structure import Structure
from reconstruction.video import read_video_frames

ROD_COLOR_BGR = (0, 200, 255)
BALL_COLOR_BGR = (60, 60, 255)
LINE_THICKNESS_PX = 2


def render_overlay_video(
    structure: Structure,
    poses: SavedPoses,
    transform_structure_from_board: np.ndarray,
    output_path: Path,
) -> None:
    """Write the posed frames of one video with the structure drawn on them."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter.fourcc(*"mp4v"),
        poses.sample_fps,
        poses.calibration.image_size_px,
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create overlay video: {output_path}")
    frames = read_video_frames(poses.video_path, poses.frame_indices, poses.source_fps)
    try:
        for frame, transform in zip(frames, poses.transforms_board_from_camera, strict=True):
            draw_structure(
                frame.image,
                structure,
                transform_structure_from_board @ transform,
                poses.calibration,
            )
            writer.write(frame.image)
    finally:
        writer.release()


def draw_structure(
    image: np.ndarray,
    structure: Structure,
    transform_structure_from_camera: np.ndarray,
    calibration: CameraCalibration,
) -> None:
    """Draw rods as lines and balls as circles of their true size, without hiding any."""
    centers_px, depths_mm = calibration.project(
        structure.balls.positions_mm, transform_structure_from_camera
    )
    centers = [(round(float(x)), round(float(y))) for x, y in centers_px]
    in_front = depths_mm > 0
    for start, end in structure.rods:
        if in_front[start] and in_front[end]:
            cv2.line(
                image, centers[start], centers[end], ROD_COLOR_BGR, LINE_THICKNESS_PX, cv2.LINE_AA
            )
    for index in np.flatnonzero(in_front):
        radius_px = calibration.camera_matrix[0, 0] * BALL_DIAMETER_MM / 2 / depths_mm[index]
        cv2.circle(
            image,
            centers[index],
            round(float(radius_px)),
            BALL_COLOR_BGR,
            LINE_THICKNESS_PX,
            cv2.LINE_AA,
        )
