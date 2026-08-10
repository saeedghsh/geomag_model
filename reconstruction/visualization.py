"""Open3D visualization for board-relative camera pose sequences."""

from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from reconstruction.board_projection import BoardImageProjector
from reconstruction.pose import PoseEstimate, PoseSequence
from reconstruction.video import SampledFrame, read_video_frames

RENDER_WIDTH = 1280
RENDER_HEIGHT = 720
VIEW_FOV_DEG = 45.0
VIDEO_INSET_WIDTH_FRACTION = 0.20
VIDEO_INSET_MARGIN_PX = 18
VIDEO_INSET_BORDER_PX = 2
BOARD_POINT_SIZE_PX = 2.0


class PoseVideoRenderer:
    """Render a fixed overview of the board, camera frustum, and trajectory."""

    def __init__(self, sequence: PoseSequence) -> None:
        self._sequence = sequence
        self._board_projector = BoardImageProjector(
            sequence.board.size_mm,
            sequence.calibration,
        )
        self._visualizer = o3d.visualization.Visualizer()
        created = self._visualizer.create_window(
            window_name="Camera pose visualization",
            width=RENDER_WIDTH,
            height=RENDER_HEIGHT,
            visible=False,
        )
        if not created:
            raise RuntimeError("Open3D could not create a visualization context")

        self._board_geometry = _board_image_geometry(
            sequence.board.size_mm,
            self._board_projector.image_size_px,
        )
        self._camera_geometry: o3d.geometry.LineSet | None = None
        self._trajectory_geometry: o3d.geometry.LineSet | None = None
        self._configure_scene()

    def render(self, output_path: Path, fps: float) -> None:
        """Render all valid poses and encode them as an MP4 video."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (RENDER_WIDTH, RENDER_HEIGHT),
        )
        if not writer.isOpened():
            self._visualizer.destroy_window()
            raise RuntimeError(f"Could not create visualization video: {output_path}")

        source_frames = read_video_frames(
            self._sequence.video_path,
            (pose.frame_index for pose in self._sequence.poses),
            self._sequence.video_info.fps,
        )
        trajectory: list[np.ndarray] = []
        try:
            for pose_index, (pose, source_frame) in enumerate(
                zip(self._sequence.poses, source_frames, strict=True)
            ):
                transform = pose.estimate.transform_board_from_camera
                trajectory.append(transform[:3, 3].copy())
                self._update_board_image(source_frame, transform)
                self._update_camera_frustum(transform)
                self._update_trajectory(trajectory)
                frame = self._capture_frame()
                if pose_index == 0:
                    _validate_render(frame)
                _draw_video_inset(frame, source_frame.image)
                _draw_overlay(frame, pose.frame_index, pose.timestamp_s, pose.estimate)
                writer.write(frame)
        finally:
            writer.release()
            self._visualizer.destroy_window()

    def _configure_scene(self) -> None:
        self._visualizer.add_geometry(self._board_geometry)

        border = _board_border(self._sequence.board.size_mm)
        border.paint_uniform_color([0.1, 0.1, 0.1])
        self._visualizer.add_geometry(border)

        axis_size = 0.18 * max(self._sequence.board.size_mm)
        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=axis_size)
        self._visualizer.add_geometry(axes)

        render_options = self._visualizer.get_render_option()
        render_options.background_color = np.asarray([0.95, 0.95, 0.95])
        render_options.line_width = 2.0
        render_options.point_size = BOARD_POINT_SIZE_PX
        render_options.mesh_show_back_face = True

        radius = _scene_radius(self._sequence)
        _set_overview_camera(self._visualizer, radius)
        self._visualizer.poll_events()
        self._visualizer.update_renderer()

    def _update_board_image(
        self,
        source_frame: SampledFrame,
        transform_board_from_camera: np.ndarray,
    ) -> None:
        board_image = self._board_projector.project(
            source_frame.image,
            transform_board_from_camera,
        )
        rgb = cv2.cvtColor(board_image, cv2.COLOR_BGR2RGB)
        colors = rgb.reshape(-1, 3).astype(np.float64) / 255.0
        self._board_geometry.colors = o3d.utility.Vector3dVector(colors)
        self._visualizer.update_geometry(self._board_geometry)

    def _update_camera_frustum(self, transform_board_from_camera: np.ndarray) -> None:
        if self._camera_geometry is not None:
            self._visualizer.remove_geometry(
                self._camera_geometry,
                reset_bounding_box=False,
            )

        frustum_depth = 0.18 * max(self._sequence.board.size_mm)
        self._camera_geometry = _camera_frustum(
            transform_board_from_camera,
            self._sequence.calibration.camera_matrix,
            self._sequence.calibration.image_size_px,
            frustum_depth,
        )
        self._camera_geometry.paint_uniform_color([0.05, 0.25, 0.85])
        self._visualizer.add_geometry(
            self._camera_geometry,
            reset_bounding_box=False,
        )

    def _update_trajectory(self, camera_centers: list[np.ndarray]) -> None:
        if self._trajectory_geometry is not None:
            self._visualizer.remove_geometry(
                self._trajectory_geometry,
                reset_bounding_box=False,
            )
            self._trajectory_geometry = None

        if len(camera_centers) < 2:
            return

        self._trajectory_geometry = _trajectory(camera_centers)
        self._trajectory_geometry.paint_uniform_color([0.8, 0.15, 0.05])
        self._visualizer.add_geometry(
            self._trajectory_geometry,
            reset_bounding_box=False,
        )

    def _capture_frame(self) -> np.ndarray:
        self._visualizer.poll_events()
        self._visualizer.update_renderer()
        rendered = np.asarray(
            self._visualizer.capture_screen_float_buffer(do_render=True),
            dtype=np.float32,
        )
        rgb = np.clip(rendered * 255.0, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def render_pose_video(sequence: PoseSequence, output_path: Path, fps: float) -> None:
    """Render a pose sequence using Open3D and OpenCV video encoding."""
    PoseVideoRenderer(sequence).render(output_path, fps)


def _board_image_geometry(
    size_mm: tuple[float, float],
    image_size_px: tuple[int, int],
) -> o3d.geometry.PointCloud:
    """Create a dense XY raster whose colors can be replaced by a rectified board image."""
    board_width, board_height = size_mm
    image_width, image_height = image_size_px
    x_values = np.linspace(-board_width / 2.0, board_width / 2.0, image_width)
    y_values = np.linspace(board_height / 2.0, -board_height / 2.0, image_height)
    x_grid, y_grid = np.meshgrid(x_values, y_values)
    points = np.column_stack(
        [
            x_grid.reshape(-1),
            y_grid.reshape(-1),
            np.zeros(image_width * image_height, dtype=np.float64),
        ]
    )
    colors = np.full_like(points, 0.75, dtype=np.float64)
    point_cloud = o3d.geometry.PointCloud(
        o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    )
    point_cloud.colors = o3d.utility.Vector3dVector(
        np.asarray(colors, dtype=np.float64)
    )
    return point_cloud


def _board_border(size_mm: tuple[float, float]) -> o3d.geometry.LineSet:
    """Create a rectangular border around the board plane."""
    width, height = size_mm
    points = np.asarray(
        [
            [-width / 2, -height / 2, 0.5],
            [width / 2, -height / 2, 0.5],
            [width / 2, height / 2, 0.5],
            [-width / 2, height / 2, 0.5],
        ],
        dtype=np.float64,
    )
    lines = np.asarray([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=np.int32)
    return o3d.geometry.LineSet(
        o3d.utility.Vector3dVector(points),
        o3d.utility.Vector2iVector(lines),
    )


def _camera_frustum(
    transform_board_from_camera: np.ndarray,
    camera_matrix: np.ndarray,
    image_size_px: tuple[int, int],
    depth_mm: float,
) -> o3d.geometry.LineSet:
    """Build a camera frustum directly in the board coordinate frame."""
    width, height = image_size_px
    image_corners = np.asarray(
        [
            [0.0, 0.0, 1.0],
            [float(width), 0.0, 1.0],
            [float(width), float(height), 1.0],
            [0.0, float(height), 1.0],
            [float(width) / 2.0, float(height) / 2.0, 1.0],
        ],
        dtype=np.float64,
    )
    rays = (np.linalg.inv(camera_matrix) @ image_corners.T).T
    camera_points = rays * (depth_mm / rays[:, 2:3])
    camera_points = np.vstack([np.zeros((1, 3), dtype=np.float64), camera_points])
    board_points = _transform_points(camera_points, transform_board_from_camera)

    lines = np.asarray(
        [
            [0, 1],
            [0, 2],
            [0, 3],
            [0, 4],
            [1, 2],
            [2, 3],
            [3, 4],
            [4, 1],
            [0, 5],
        ],
        dtype=np.int32,
    )
    return o3d.geometry.LineSet(
        o3d.utility.Vector3dVector(board_points),
        o3d.utility.Vector2iVector(lines),
    )


def _trajectory(camera_centers: list[np.ndarray]) -> o3d.geometry.LineSet:
    points = np.asarray(camera_centers, dtype=np.float64)
    lines = np.column_stack(
        [
            np.arange(len(points) - 1, dtype=np.int32),
            np.arange(1, len(points), dtype=np.int32),
        ]
    )
    return o3d.geometry.LineSet(
        o3d.utility.Vector3dVector(points),
        o3d.utility.Vector2iVector(lines),
    )


def _transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    homogeneous = np.column_stack([points, np.ones(len(points), dtype=np.float64)])
    return (transform @ homogeneous.T).T[:, :3]


def _set_overview_camera(visualizer: o3d.visualization.Visualizer, radius: float) -> None:
    center = np.asarray([0.0, 0.0, 0.12 * radius], dtype=np.float64)
    eye = np.asarray([1.35 * radius, -1.35 * radius, 1.15 * radius], dtype=np.float64)
    up = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)

    parameters = o3d.camera.PinholeCameraParameters()
    focal = 0.5 * RENDER_HEIGHT / np.tan(np.deg2rad(VIEW_FOV_DEG) / 2.0)
    parameters.intrinsic = o3d.camera.PinholeCameraIntrinsic(
        RENDER_WIDTH,
        RENDER_HEIGHT,
        focal,
        focal,
        (RENDER_WIDTH - 1) / 2.0,
        (RENDER_HEIGHT - 1) / 2.0,
    )
    parameters.extrinsic = _look_at_extrinsic(eye, center, up)

    view_control = visualizer.get_view_control()
    converted = view_control.convert_from_pinhole_camera_parameters(
        parameters,
        allow_arbitrary=True,
    )
    if not converted:
        raise RuntimeError("Open3D rejected the fixed overview camera parameters")
    view_control.set_constant_z_near(max(0.01 * radius, 1.0))
    view_control.set_constant_z_far(6.0 * radius)


def _look_at_extrinsic(eye: np.ndarray, center: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Build a world-to-camera transform with OpenCV/Open3D camera axes."""
    forward = _normalized(center - eye)
    right = _normalized(np.cross(forward, up))
    down = np.cross(forward, right)

    rotation = np.stack([right, down, forward])
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = -rotation @ eye
    return transform


def _normalized(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise ValueError("Cannot normalize a zero-length vector")
    return vector / norm


def _scene_radius(sequence: PoseSequence) -> float:
    """Choose a stable overview scale that contains the board and all cameras."""
    board_radius = 0.75 * max(sequence.board.size_mm)
    camera_radius = max(
        float(np.linalg.norm(pose.estimate.transform_board_from_camera[:3, 3]))
        for pose in sequence.poses
    )
    return max(board_radius, camera_radius, 1.0)


def _draw_video_inset(image: np.ndarray, source_frame: np.ndarray) -> None:
    """Overlay the current source-video frame in a square at the top right."""
    side = int(round(RENDER_WIDTH * VIDEO_INSET_WIDTH_FRACTION))
    inset = np.full((side, side, 3), 245, dtype=np.uint8)
    source_height, source_width = source_frame.shape[:2]
    scale = min(side / source_width, side / source_height)
    resized_width = max(1, int(round(source_width * scale)))
    resized_height = max(1, int(round(source_height * scale)))
    resized = cv2.resize(
        source_frame,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA,
    )

    inset_x = (side - resized_width) // 2
    inset_y = (side - resized_height) // 2
    inset[inset_y : inset_y + resized_height, inset_x : inset_x + resized_width] = resized

    top = VIDEO_INSET_MARGIN_PX
    left = RENDER_WIDTH - VIDEO_INSET_MARGIN_PX - side
    image[top : top + side, left : left + side] = inset
    cv2.rectangle(
        image,
        (left, top),
        (left + side - 1, top + side - 1),
        (40, 40, 40),
        VIDEO_INSET_BORDER_PX,
    )


def _validate_render(image: np.ndarray) -> None:
    """Fail explicitly instead of writing a completely blank visualization."""
    if image.shape != (RENDER_HEIGHT, RENDER_WIDTH, 3):
        raise RuntimeError(f"Unexpected rendered image shape: {image.shape}")
    if float(np.std(image)) < 1.0:
        raise RuntimeError(
            "Open3D produced a near-uniform frame; the visualization context is not rendering"
        )


def _draw_overlay(
    image: np.ndarray,
    frame_index: int,
    timestamp_s: float,
    estimate: PoseEstimate,
) -> None:
    text = (
        f"frame={frame_index}  t={timestamp_s:.2f}s  markers={len(estimate.marker_ids)}  "
        f"reproj={estimate.reprojection_rmse_px:.2f}px"
    )
    cv2.putText(
        image,
        text,
        (24, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
