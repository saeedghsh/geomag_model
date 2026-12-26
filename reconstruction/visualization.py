"""Open3D visualization for board-relative camera pose sequences."""

from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from open3d.visualization import gui, rendering

from reconstruction.ball_detection import BALL_DIAMETER_MM
from reconstruction.board_projection import BoardImageProjector
from reconstruction.pose import PoseFrame, PoseSequence
from reconstruction.rod_detection import ROD_DIAMETER_MM
from reconstruction.structure import Structure
from reconstruction.video import IndexedVideoReader, SampledFrame, read_video_frames

RENDER_WIDTH = 1280
RENDER_HEIGHT = 720
VIEW_FOV_DEG = 45.0
VIDEO_INSET_WIDTH_FRACTION = 0.20
VIDEO_INSET_MARGIN_PX = 18
VIDEO_INSET_BORDER_PX = 2
BOARD_POINT_SIZE_PX = 2.0
VIDEO_PAIR_GAP_PX = 8
MATCH_LINE_THICKNESS_PX = 1
MATCH_POINT_RADIUS_PX = 2
MIN_TRAJECTORY_POINTS = 2
BALL_COLOR_RGB = (0.72, 0.45, 0.20)
ROD_COLOR_RGB = (0.45, 0.60, 0.70)


@dataclass(frozen=True)
class _PosedImage:
    """A source image and the pose estimated from it."""

    image: np.ndarray
    pose: PoseFrame


@dataclass(frozen=True)
class _Letterbox:
    """Scale and offset that place a source frame inside a larger image."""

    scale: float
    left_px: int
    top_px: int

    def place(self, point: np.ndarray) -> tuple[int, int]:
        """Map a source-frame point to integer pixel coordinates in the larger image."""
        return (
            round(float(point[0]) * self.scale) + self.left_px,
            round(float(point[1]) * self.scale) + self.top_px,
        )


class _PoseScene:
    """Mutable Open3D scene shared by video and interactive visualization."""

    def __init__(
        self,
        sequence: PoseSequence,
        visualizer: o3d.visualization.Visualizer,
    ) -> None:
        self._sequence = sequence
        self._visualizer = visualizer
        self._board_projector = BoardImageProjector(
            sequence.board.size_mm,
            sequence.calibration,
        )
        self._board_geometry = _board_image_geometry(
            sequence.board.size_mm,
            self._board_projector.image_size_px,
        )
        self._camera_geometry: o3d.geometry.LineSet | None = None
        self._trajectory_geometry: o3d.geometry.LineSet | None = None
        self._configure_scene()

    def show(self, pose_index: int, source_frame: SampledFrame) -> None:
        """Display one pose while preserving the user's current 3D viewpoint."""
        pose = self._sequence.poses[pose_index]
        transform = pose.estimate.transform_board_from_camera
        self._update_board_image(source_frame, transform)
        self._update_camera_frustum(transform)
        camera_centers = [
            frame.estimate.transform_board_from_camera[:3, 3].copy()
            for frame in self._sequence.poses[: pose_index + 1]
        ]
        self._update_trajectory(camera_centers)
        self._visualizer.update_renderer()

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

        if len(camera_centers) < MIN_TRAJECTORY_POINTS:
            return

        self._trajectory_geometry = _trajectory(camera_centers)
        self._trajectory_geometry.paint_uniform_color([0.8, 0.15, 0.05])
        self._visualizer.add_geometry(
            self._trajectory_geometry,
            reset_bounding_box=False,
        )


class PoseVideoRenderer:
    """Render a fixed overview of the board, camera frustum, and trajectory."""

    def __init__(self, sequence: PoseSequence) -> None:
        self._sequence = sequence
        self._visualizer = o3d.visualization.Visualizer()
        created = self._visualizer.create_window(
            window_name="Camera pose visualization",
            width=RENDER_WIDTH,
            height=RENDER_HEIGHT,
            visible=False,
        )
        if not created:
            raise RuntimeError("Open3D could not create a visualization context")
        self._scene = _PoseScene(sequence, self._visualizer)

    def render(self, output_path: Path, fps: float) -> None:
        """Render all valid poses and encode them as an MP4 video."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter.fourcc(*"mp4v"),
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
        try:
            for pose_index, (pose, source_frame) in enumerate(
                zip(self._sequence.poses, source_frames, strict=True)
            ):
                self._scene.show(pose_index, source_frame)
                frame = self._capture_frame()
                if pose_index == 0:
                    _validate_render(frame)
                _draw_video_inset(frame, source_frame.image)
                _draw_overlay(
                    frame,
                    pose_index,
                    len(self._sequence.poses),
                    pose,
                )
                writer.write(frame)
        finally:
            writer.release()
            self._visualizer.destroy_window()

    def _capture_frame(self) -> np.ndarray:
        self._visualizer.poll_events()
        self._visualizer.update_renderer()
        rendered = np.asarray(
            self._visualizer.capture_screen_float_buffer(do_render=True),
            dtype=np.float32,
        )
        rgb = np.clip(rendered * 255.0, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


class PoseInteractiveViewer:
    """Interactively inspect poses with a source-video overlay."""

    def __init__(self, sequence: PoseSequence, structure: Structure | None = None) -> None:
        self._sequence = sequence
        self._structure = structure
        self._pose_index: int | None = None
        self._frame_reader = IndexedVideoReader(
            sequence.video_path,
            sequence.video_info.fps,
        )

        app = gui.Application.instance
        self._window = app.create_window(
            "Camera poses - Left/Right to step frames",
            RENDER_WIDTH,
            RENDER_HEIGHT,
        )
        self._scene_widget = gui.SceneWidget()
        self._scene_widget.scene = rendering.Open3DScene(self._window.renderer)
        self._scene_widget.scene.set_background([0.95, 0.95, 0.95, 1.0])
        self._scene_widget.scene.show_skybox(False)
        self._window.add_child(self._scene_widget)

        self._show_corner_matches = True
        self._previous: _PosedImage | None = None
        self._current: _PosedImage | None = None
        inset_side = round(RENDER_WIDTH * VIDEO_INSET_WIDTH_FRACTION)
        initial_inset = np.full(
            (inset_side, 2 * inset_side + VIDEO_PAIR_GAP_PX, 3),
            245,
            dtype=np.uint8,
        )
        self._video_widget = gui.ImageWidget(_open3d_image(initial_inset))
        self._window.add_child(self._video_widget)

        self._matches_checkbox = gui.Checkbox("Show corner matches")
        self._matches_checkbox.checked = True
        self._matches_checkbox.set_on_checked(self._on_matches_checked)
        self._window.add_child(self._matches_checkbox)

        self._status_label = gui.Label("")
        self._status_label.text_color = gui.Color(0.08, 0.08, 0.08)
        self._status_label.background_color = gui.Color(0.96, 0.96, 0.96, 0.90)
        self._window.add_child(self._status_label)

        self._board_projector = BoardImageProjector(
            sequence.board.size_mm,
            sequence.calibration,
        )
        self._board_geometry = _board_image_geometry(
            sequence.board.size_mm,
            self._board_projector.image_size_px,
        )
        self._board_material = _point_material(BOARD_POINT_SIZE_PX)
        self._line_material = _line_material(2.0)
        self._mesh_material = _mesh_material()
        self._configure_scene()
        self._window.set_on_layout(self._on_layout)
        self._window.set_on_key(self._on_key)

    def run(self) -> None:
        """Open the viewer and block until its window is closed."""
        self._show_pose(0)
        _print_interactive_controls()
        try:
            gui.Application.instance.run()
        finally:
            self._frame_reader.close()

    def _configure_scene(self) -> None:
        scene = self._scene_widget.scene
        scene.add_geometry("board", self._board_geometry, self._board_material, False)

        border = _board_border(self._sequence.board.size_mm)
        border.paint_uniform_color([0.1, 0.1, 0.1])
        scene.add_geometry("board_border", border, self._line_material)

        axis_size = 0.18 * max(self._sequence.board.size_mm)
        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=axis_size)
        scene.add_geometry("axes", axes, self._mesh_material)

        if self._structure is not None:
            scene.add_geometry("structure", _structure_mesh(self._structure), _lit_material())

        radius = _scene_radius(self._sequence)
        center = np.asarray([0.0, 0.0, 0.12 * radius], dtype=np.float32)
        eye = np.asarray([1.35 * radius, -1.35 * radius, 1.15 * radius], dtype=np.float32)
        up = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
        self._scene_widget.look_at(center, eye, up)

    def _on_layout(self, _layout_context: gui.LayoutContext) -> None:
        content = self._window.content_rect
        self._scene_widget.frame = content

        side = round(content.width * VIDEO_INSET_WIDTH_FRACTION)
        side = max(1, min(side, content.height - 2 * VIDEO_INSET_MARGIN_PX))
        pair_width = 2 * side + VIDEO_PAIR_GAP_PX
        pair_left = content.x + content.width - VIDEO_INSET_MARGIN_PX - pair_width
        self._video_widget.frame = gui.Rect(
            pair_left,
            content.y + VIDEO_INSET_MARGIN_PX,
            pair_width,
            side,
        )

        self._matches_checkbox.frame = gui.Rect(
            pair_left,
            content.y + VIDEO_INSET_MARGIN_PX + side + 6,
            min(pair_width, 190),
            28,
        )

        status_width = max(
            1,
            content.width - pair_width - 3 * VIDEO_INSET_MARGIN_PX,
        )
        self._status_label.frame = gui.Rect(
            content.x + VIDEO_INSET_MARGIN_PX,
            content.y + VIDEO_INSET_MARGIN_PX,
            status_width,
            34,
        )

    def _on_key(self, event: gui.KeyEvent) -> bool:
        if event.type != gui.KeyEvent.Type.DOWN:
            return False

        key = event.key
        if key in (gui.KeyName.LEFT, gui.KeyName.J):
            self._step_pose(-1)
        elif key in (gui.KeyName.RIGHT, gui.KeyName.L):
            self._step_pose(1)
        elif key == gui.KeyName.HOME:
            self._show_pose(0)
        elif key == gui.KeyName.END:
            self._show_pose(len(self._sequence.poses) - 1)
        elif key in (gui.KeyName.Q, gui.KeyName.ESCAPE):
            self._window.close()
        else:
            return False
        return True

    def _step_pose(self, offset: int) -> None:
        pose_index = 0 if self._pose_index is None else self._pose_index
        self._show_pose(
            min(
                len(self._sequence.poses) - 1,
                max(0, pose_index + offset),
            )
        )

    def _show_pose(self, pose_index: int) -> None:
        if pose_index == self._pose_index:
            return

        self._pose_index = pose_index
        pose = self._sequence.poses[pose_index]
        self._previous = None
        if pose_index > 0:
            previous_pose = self._sequence.poses[pose_index - 1]
            previous_frame = self._frame_reader.read(previous_pose.frame_index)
            self._previous = _PosedImage(previous_frame.image, previous_pose)
        source_frame = self._frame_reader.read(pose.frame_index)
        self._current = _PosedImage(source_frame.image, pose)
        transform = pose.estimate.transform_board_from_camera
        self._update_board(source_frame, transform)
        self._update_camera(transform)
        self._update_trajectory(pose_index)
        self._update_video_overlay()
        status = _pose_status_text(
            pose_index,
            len(self._sequence.poses),
            pose,
        )
        self._status_label.text = status
        print(status)
        self._scene_widget.force_redraw()
        self._window.post_redraw()

    def _update_board(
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

        scene = self._scene_widget.scene
        scene.remove_geometry("board")
        scene.add_geometry("board", self._board_geometry, self._board_material, False)

    def _update_camera(self, transform_board_from_camera: np.ndarray) -> None:
        scene = self._scene_widget.scene
        if scene.has_geometry("camera"):
            scene.remove_geometry("camera")

        frustum_depth = 0.18 * max(self._sequence.board.size_mm)
        camera = _camera_frustum(
            transform_board_from_camera,
            self._sequence.calibration.camera_matrix,
            self._sequence.calibration.image_size_px,
            frustum_depth,
        )
        camera.paint_uniform_color([0.05, 0.25, 0.85])
        scene.add_geometry("camera", camera, self._line_material)

    def _update_trajectory(self, pose_index: int) -> None:
        scene = self._scene_widget.scene
        if scene.has_geometry("trajectory"):
            scene.remove_geometry("trajectory")

        camera_centers = [
            pose.estimate.transform_board_from_camera[:3, 3].copy()
            for pose in self._sequence.poses[: pose_index + 1]
        ]
        if len(camera_centers) < MIN_TRAJECTORY_POINTS:
            return

        trajectory = _trajectory(camera_centers)
        trajectory.paint_uniform_color([0.8, 0.15, 0.05])
        scene.add_geometry("trajectory", trajectory, self._line_material)

    def _on_matches_checked(self, checked: bool) -> None:
        self._show_corner_matches = checked
        self._update_video_overlay()
        self._window.post_redraw()

    def _update_video_overlay(self) -> None:
        if self._current is None:
            return

        side = round(RENDER_WIDTH * VIDEO_INSET_WIDTH_FRACTION)
        inset = _make_video_pair(
            self._previous,
            self._current,
            side,
            self._show_corner_matches,
        )
        self._video_widget.update_image(_open3d_image(inset))


def render_pose_video(sequence: PoseSequence, output_path: Path, fps: float) -> None:
    """Render a pose sequence using Open3D and OpenCV video encoding."""
    PoseVideoRenderer(sequence).render(output_path, fps)


def show_pose_sequence(sequence: PoseSequence, structure: Structure | None = None) -> None:
    """Open an interactive Open3D viewer for a pose sequence.

    A structure is drawn as well if given. It must be in the board coordinates of the sequence.
    """
    gui.Application.instance.initialize()
    PoseInteractiveViewer(sequence, structure).run()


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
    point_cloud.colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=np.float64))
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


def _structure_mesh(structure: Structure) -> o3d.geometry.TriangleMesh:
    """Build balls and rods at their true size."""
    mesh = o3d.geometry.TriangleMesh()
    positions_mm = structure.balls.positions_mm
    for position in positions_mm:
        ball = o3d.geometry.TriangleMesh.create_sphere(BALL_DIAMETER_MM / 2, resolution=12)
        ball.paint_uniform_color(BALL_COLOR_RGB)
        mesh += ball.translate(position)
    for start, end in positions_mm[structure.rods]:
        axis = end - start
        rod = o3d.geometry.TriangleMesh.create_cylinder(
            ROD_DIAMETER_MM / 2, float(np.linalg.norm(axis)), resolution=12, split=1
        )
        rod.paint_uniform_color(ROD_COLOR_RGB)
        rod.rotate(_rotation_from_z(_normalized(axis)), center=np.zeros(3))
        mesh += rod.translate((start + end) / 2)
    mesh.compute_vertex_normals()
    return mesh


def _rotation_from_z(direction: np.ndarray) -> np.ndarray:
    """Return a rotation that takes the z axis onto a unit vector."""
    helper = np.eye(3)[int(np.argmin(np.abs(direction)))]
    side = _normalized(np.cross(helper, direction))
    return np.column_stack([side, np.cross(direction, side), direction])


def _transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    homogeneous = np.column_stack([points, np.ones(len(points), dtype=np.float64)])
    return np.asarray((transform @ homogeneous.T).T[:, :3])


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
    side = round(RENDER_WIDTH * VIDEO_INSET_WIDTH_FRACTION)
    inset = _make_video_inset(source_frame, side)
    top = VIDEO_INSET_MARGIN_PX
    left = RENDER_WIDTH - VIDEO_INSET_MARGIN_PX - side
    image[top : top + side, left : left + side] = inset


def _make_video_inset(source_frame: np.ndarray, side: int) -> np.ndarray:
    """Create the square, letterboxed source-video inset used by both viewers."""
    inset = np.full((side, side, 3), 245, dtype=np.uint8)
    source_height, source_width = source_frame.shape[:2]
    scale = min(side / source_width, side / source_height)
    resized_width = max(1, round(source_width * scale))
    resized_height = max(1, round(source_height * scale))
    resized = cv2.resize(
        source_frame,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA,
    )

    inset_x = (side - resized_width) // 2
    inset_y = (side - resized_height) // 2
    inset[inset_y : inset_y + resized_height, inset_x : inset_x + resized_width] = resized
    cv2.rectangle(
        inset,
        (0, 0),
        (side - 1, side - 1),
        (40, 40, 40),
        VIDEO_INSET_BORDER_PX,
    )
    return inset


def _make_video_pair(
    previous: _PosedImage | None,
    current: _PosedImage,
    side: int,
    draw_matches: bool,
) -> np.ndarray:
    """Place previous/current frames side by side and optionally draw corner matches."""
    current_left = side + VIDEO_PAIR_GAP_PX
    pair = np.full((side, current_left + side, 3), 245, dtype=np.uint8)
    current_inset, current_letterbox = _letterbox_video_frame(current.image, side)
    pair[:, current_left:] = current_inset
    if previous is None:
        previous_inset = np.full((side, side, 3), 245, dtype=np.uint8)
        cv2.putText(
            previous_inset,
            "no previous pose",
            (12, max(24, side // 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (80, 80, 80),
            1,
            cv2.LINE_AA,
        )
        pair[:, :side] = previous_inset
        return pair

    previous_inset, previous_letterbox = _letterbox_video_frame(previous.image, side)
    pair[:, :side] = previous_inset
    if draw_matches:
        _draw_temporal_corner_matches(
            pair,
            previous.pose,
            current.pose,
            previous_letterbox,
            replace(current_letterbox, left_px=current_left + current_letterbox.left_px),
        )
    return pair


def _letterbox_video_frame(
    source_frame: np.ndarray,
    side: int,
) -> tuple[np.ndarray, _Letterbox]:
    """Letterbox a video frame and return the source-to-inset coordinate transform."""
    inset = np.full((side, side, 3), 245, dtype=np.uint8)
    source_height, source_width = source_frame.shape[:2]
    scale = min(side / source_width, side / source_height)
    resized_width = max(1, round(source_width * scale))
    resized_height = max(1, round(source_height * scale))
    resized = cv2.resize(
        source_frame,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA,
    )
    inset_x = (side - resized_width) // 2
    inset_y = (side - resized_height) // 2
    inset[inset_y : inset_y + resized_height, inset_x : inset_x + resized_width] = resized
    cv2.rectangle(
        inset,
        (0, 0),
        (side - 1, side - 1),
        (40, 40, 40),
        VIDEO_INSET_BORDER_PX,
    )
    return inset, _Letterbox(scale=scale, left_px=inset_x, top_px=inset_y)


def _draw_temporal_corner_matches(
    image: np.ndarray,
    previous_pose: PoseFrame,
    current_pose: PoseFrame,
    previous_letterbox: _Letterbox,
    current_letterbox: _Letterbox,
) -> None:
    """Draw common ArUco marker corners between consecutive valid pose frames."""
    previous_corners_by_id = {
        marker_id: corners
        for marker_id, corners in zip(
            previous_pose.estimate.marker_ids,
            previous_pose.estimate.image_corners_px,
            strict=True,
        )
    }

    for marker_id, current_corners, current_inliers in zip(
        current_pose.estimate.marker_ids,
        current_pose.estimate.image_corners_px,
        current_pose.estimate.inlier_corner_mask,
        strict=True,
    ):
        previous_corners = previous_corners_by_id.get(marker_id)
        if previous_corners is None:
            continue

        for previous_corner, current_corner, is_inlier in zip(
            previous_corners,
            current_corners,
            current_inliers,
            strict=True,
        ):
            previous_point = previous_letterbox.place(previous_corner)
            current_point = current_letterbox.place(current_corner)
            color = (40, 170, 40) if bool(is_inlier) else (40, 40, 220)
            cv2.line(
                image,
                previous_point,
                current_point,
                color,
                MATCH_LINE_THICKNESS_PX,
                cv2.LINE_AA,
            )
            cv2.circle(image, previous_point, MATCH_POINT_RADIUS_PX, color, -1, cv2.LINE_AA)
            cv2.circle(image, current_point, MATCH_POINT_RADIUS_PX, color, -1, cv2.LINE_AA)


def _open3d_image(image_bgr: np.ndarray) -> o3d.geometry.Image:
    """Convert an OpenCV BGR image to an Open3D RGB image."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return o3d.geometry.Image(np.ascontiguousarray(rgb))


def _point_material(point_size: float) -> rendering.MaterialRecord:
    material = rendering.MaterialRecord()
    material.shader = "defaultUnlit"
    material.point_size = point_size
    return material


def _line_material(line_width: float) -> rendering.MaterialRecord:
    material = rendering.MaterialRecord()
    material.shader = "unlitLine"
    material.line_width = line_width
    return material


def _mesh_material() -> rendering.MaterialRecord:
    material = rendering.MaterialRecord()
    material.shader = "defaultUnlit"
    return material


def _lit_material() -> rendering.MaterialRecord:
    material = rendering.MaterialRecord()
    material.shader = "defaultLit"
    return material


def _print_interactive_controls() -> None:
    print("Interactive controls:")
    print("  Left / J   previous pose")
    print("  Right / L  next pose")
    print("  Home       first pose")
    print("  End        last pose")
    print("  Mouse      standard Open3D rotate/pan/zoom controls")
    print("  Q / Esc    close viewer")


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
    pose_index: int,
    pose_count: int,
    pose: PoseFrame,
) -> None:
    text = _pose_status_text(pose_index, pose_count, pose)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65
    thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(
        text,
        font,
        font_scale,
        thickness,
    )
    left = 18
    top = 18
    padding_x = 10
    padding_y = 8
    cv2.rectangle(
        image,
        (left, top),
        (
            left + text_width + 2 * padding_x,
            top + text_height + baseline + 2 * padding_y,
        ),
        (245, 245, 245),
        -1,
    )
    cv2.putText(
        image,
        text,
        (left + padding_x, top + padding_y + text_height),
        font,
        font_scale,
        (20, 20, 20),
        thickness,
        cv2.LINE_AA,
    )


def _pose_status_text(pose_index: int, pose_count: int, pose: PoseFrame) -> str:
    estimate = pose.estimate
    return (
        f"Pose {pose_index + 1}/{pose_count} | "
        f"source frame {pose.frame_index} | {pose.timestamp_s:.3f} s | "
        f"markers {len(estimate.marker_ids)} | "
        f"corners {estimate.corner_count} | "
        f"inliers {estimate.inlier_corner_count} | "
        f"ratio {100.0 * estimate.inlier_ratio:.1f}% | "
        f"RMSE {estimate.reprojection_rmse_px:.3f} px"
    )
