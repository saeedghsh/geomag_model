"""Camera calibration using the canonical ordered ArUco board."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from calibration.aruco import create_detector, detect_markers
from calibration.board import METADATA_FILENAME, OrderedArucoBoard
from calibration.intrinsics import CALIBRATION_FORMAT_VERSION
from calibration.io import list_images, save_yaml

MIN_MARKERS_PER_VIEW = 4
MIN_CALIBRATION_VIEWS = 5


@dataclass(frozen=True)
class CalibrationSummary:
    """Small summary returned after camera calibration."""

    output_path: Path
    rms_reprojection_error_px: float
    views_used: int


@dataclass(frozen=True)
class CalibrationParameters:
    """Estimated intrinsic and per-view extrinsic parameters."""

    camera_matrix: np.ndarray
    distortion: np.ndarray
    rotation_vectors: tuple[np.ndarray, ...]
    translation_vectors: tuple[np.ndarray, ...]


@dataclass
class CalibrationDataset:
    """Matched calibration observations collected from input images."""

    object_points: list[np.ndarray]
    image_points: list[np.ndarray]
    view_records: list[dict[str, Any]]
    skipped_images: list[str]
    image_size: tuple[int, int]


def calibrate_camera(base_path: Path, camera_name: str) -> CalibrationSummary:
    """Calibrate a camera directly from ordered-board metadata and images."""
    board = OrderedArucoBoard.load(base_path / METADATA_FILENAME)
    detector = create_detector(board.dictionary)
    dataset = _collect_views(base_path / "images", detector, board)
    rms_error, parameters = _estimate_parameters(dataset)
    _add_view_errors(dataset, parameters)

    output_path = base_path / f"calibration_{_slugify(camera_name)}.yaml"
    save_yaml(
        output_path,
        {
            "format_version": CALIBRATION_FORMAT_VERSION,
            "camera_name": camera_name,
            "camera_model": "opencv_pinhole",
            "image_size_px": [dataset.image_size[0], dataset.image_size[1]],
            "board": board.metadata.to_mapping(),
            "views_used": len(dataset.view_records),
            "rms_reprojection_error_px": rms_error,
            "camera_matrix": parameters.camera_matrix.tolist(),
            "distortion_coefficients": parameters.distortion.reshape(-1).tolist(),
            "views": dataset.view_records,
            "skipped_images": dataset.skipped_images,
        },
    )
    return CalibrationSummary(output_path, rms_error, len(dataset.view_records))


def _collect_views(
    images_path: Path,
    detector: Any,
    board: OrderedArucoBoard,
) -> CalibrationDataset:
    """Collect matched board/image points from usable calibration images."""
    object_points: list[np.ndarray] = []
    image_points: list[np.ndarray] = []
    view_records: list[dict[str, Any]] = []
    skipped_images: list[str] = []
    image_size: tuple[int, int] | None = None

    for image_path in list_images(images_path):
        image = cv2.imread(str(image_path))
        if image is None:
            skipped_images.append(image_path.name)
            continue

        current_size = (image.shape[1], image.shape[0])
        image_size = _validate_image_size(image_path, current_size, image_size)
        corners, ids = detect_markers(image, detector)
        view_object_points, view_image_points, used_ids = board.match_detections(corners, ids)
        if len(used_ids) < MIN_MARKERS_PER_VIEW:
            skipped_images.append(image_path.name)
            continue

        object_points.append(view_object_points)
        image_points.append(view_image_points)
        view_records.append(
            {
                "image": image_path.name,
                "marker_count": len(used_ids),
                "marker_ids": used_ids,
            }
        )

    if image_size is None:
        raise RuntimeError("No readable calibration images found")
    if len(object_points) < MIN_CALIBRATION_VIEWS:
        raise RuntimeError(
            f"Need at least {MIN_CALIBRATION_VIEWS} usable calibration views; "
            f"found {len(object_points)}"
        )

    return CalibrationDataset(
        object_points=object_points,
        image_points=image_points,
        view_records=view_records,
        skipped_images=skipped_images,
        image_size=image_size,
    )


def _validate_image_size(
    image_path: Path,
    current_size: tuple[int, int],
    expected_size: tuple[int, int] | None,
) -> tuple[int, int]:
    """Ensure that every calibration image has one common resolution."""
    if expected_size is None:
        return current_size
    if current_size != expected_size:
        raise ValueError(
            f"All calibration images must have the same resolution; "
            f"{image_path.name} has {current_size}, expected {expected_size}"
        )
    return expected_size


def _estimate_parameters(dataset: CalibrationDataset) -> tuple[float, CalibrationParameters]:
    """Estimate camera intrinsics and per-view extrinsics."""
    rms_error, camera_matrix, distortion, rvecs, tvecs = cv2.calibrateCamera(
        dataset.object_points,
        dataset.image_points,
        dataset.image_size,
        None,
        None,
    )
    parameters = CalibrationParameters(
        camera_matrix=camera_matrix,
        distortion=distortion,
        rotation_vectors=tuple(rvecs),
        translation_vectors=tuple(tvecs),
    )
    return float(rms_error), parameters


def _add_view_errors(dataset: CalibrationDataset, parameters: CalibrationParameters) -> None:
    """Add per-view reprojection RMSE and extrinsics to output records."""
    for record, points_3d, points_2d, rvec, tvec in zip(
        dataset.view_records,
        dataset.object_points,
        dataset.image_points,
        parameters.rotation_vectors,
        parameters.translation_vectors,
        strict=True,
    ):
        projected, _ = cv2.projectPoints(
            points_3d,
            rvec,
            tvec,
            parameters.camera_matrix,
            parameters.distortion,
        )
        residuals = points_2d - projected.reshape(-1, 2)
        rmse = np.sqrt(np.mean(np.sum(residuals**2, axis=1)))
        record["reprojection_rmse_px"] = float(rmse)
        record["rotation_vector"] = np.asarray(rvec).reshape(-1).tolist()
        record["translation_vector_mm"] = np.asarray(tvec).reshape(-1).tolist()


def _slugify(value: str) -> str:
    """Convert a camera name to a safe filename component."""
    slug = "".join(
        character if character.isalnum() or character in "._-" else "_" for character in value
    )
    return slug.strip("._-") or "camera"
