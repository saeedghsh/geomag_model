# geomag_model

The goal of this project is to reconstruct Geomag structures, magnetic rods joined by steel balls, in
3D from phone video. The structure stands on an ordered ArUco board that gives the camera pose.

The repository covers printable target generation, intrinsic calibration, per-frame board pose
estimation, diagnostics, Open3D visualization, ball detection, and reconstruction of the balls and
rods in 3D.

## Current functionality

- Generate PNG markers for OpenCV's predefined ArUco dictionaries.
- Generate nine print-ready A4 PDFs for the canonical ordered 9 x 9 `DICT_5X5_100` board,
  including crop marks, orientation labels, scale references, and an assembly preview.
- Construct the calibration board analytically from its four canonical metadata fields.
- Calibrate an OpenCV pinhole camera from multiple board photographs, with per-view reprojection
  diagnostics.
- Sample a video at a requested rate and estimate each usable frame's board-relative camera pose
  with PnP RANSAC and nonlinear refinement.
- Save pose matrices and frame-level diagnostics, and render an MP4 showing the rectified board,
  camera frustum, trajectory, source frame, and pose status.
- Open an interactive pose viewer with previous/current source frames and optional temporal
  marker-corner correspondences.
- Detect balls in a posed frame, and measure recall and precision against hand-labelled frames.
- Reconstruct the balls and rods of a structure in board coordinates from one or more of its videos.
- Draw a reconstruction over its source videos and in the pose viewer, and validate it against the
  hand-made ground truth.

## Environment and setup

The Conda environment is defined in `environment/environment.yaml` and uses `conda-forge` with
Python 3.12, OpenCV, Open3D, NumPy, PyYAML, ReportLab, Mypy, Ruff, and `uv`. Direct dependencies are
pinned to exact versions; their own dependencies are not locked.

```bash
make create-env
conda activate geomag
```

Update an existing environment after dependency changes with:

```bash
make update-env
```

## Ordered calibration board

The calibration target is a standard OpenCV ArUco GridBoard:

- dictionary: `DICT_5X5_100`
- grid: 9 rows x 9 columns
- marker IDs: `0..80` in row-major order (`id = row * 9 + column`)
- marker size: 50 x 50 mm
- marker separation: 10 mm
- marker orientation: canonical ArUco orientation

The logical marker-grid footprint is 530 x 530 mm:

```text
9 * 50 mm + 8 * 10 mm = 530 mm
```

This logical region is centered at the project board origin and is the only board area used by
calibration, pose estimation, projection, and visualization. The paper mosaic or physical backing
may extend to approximately 550 x 550 mm; that blank outer material is not part of the
computer-vision geometry.

`metadata.yaml` stores only the fundamental fields:

```yaml
dictionary: DICT_5X5_100
grid_shape: [9, 9]
marker_size_mm: 50.0
marker_spacing_mm: 10.0
```

Board size, marker count, pitch, IDs, and centered object points are derived from those values. No
reference photograph or `custom_aruco_board.yaml` is needed to define marker geometry.

## ArUco assets and printable board

Generate PNGs for every predefined ArUco dictionary exposed by the installed OpenCV version:

```bash
python scripts/generate_aruco.py
```

The PNGs are written below `assets/aruco/` and are ignored by Git. This script has no CLI options.

Generate the ordered board's nine A4 tile PDFs and assembly preview:

```bash
python scripts/generate_aruco_a4_board_tiles.py
```

The default output directory is `assets/aruco_board_a4/`; override it with `--output-dir`. Print
tile PDFs at **100% / Actual Size**, with fit-to-page and shrink options disabled, and verify the
printed 100 mm reference before trimming.

The PDF generator's page margins, 180 mm crop regions, tile offsets, and 550 mm physical backing
description are print-layout details. They do not change the 530 mm logical calibration geometry.

## Board and calibration data

The ordered board calibration directory has this layout:

```text
data/calibration/aruco_5x5__grid_9x9__50_mm_ordered/
├── metadata.yaml
├── images/
├── calibration_<camera>.yaml
└── videos/
```

- `metadata.yaml` contains the four canonical board fields shown above.
- `images/` contains calibration photographs of the ordered board.
- `calibration_<camera>.yaml` stores intrinsics, distortion, an inline copy of the canonical board
  specification, calibration summary values, per-view extrinsics, and reprojection errors.
- `videos/` is a convenient location for source videos. Captures and generated video products are
  ignored by Git.

Embedding the board specification in each calibration makes it self-contained and prevents later
metadata edits from reinterpreting an existing calibration. The current calibration schema is
format version 2; older custom-board calibrations must be regenerated.

## Calibration workflow

Place at least five calibration photographs in:

```text
data/calibration/aruco_5x5__grid_9x9__50_mm_ordered/images/
```

Then calibrate:

```bash
python scripts/calibrate.py pixel_9 \
    --path data/calibration/aruco_5x5__grid_9x9__50_mm_ordered
```

The `--path` option defaults to that ordered-board directory. Calibration reads `metadata.yaml`
directly, constructs the ordered board, and processes every supported image in `images/`. It
requires at least four known markers per usable image and at least five usable views, and rejects
mixed image resolutions.

The command writes `calibration_<camera-name>.yaml` in the calibration directory and prints the
number of views, overall RMS reprojection error, and output path. There is no board-discovery or
custom-board generation step.

Marker corners are refined on linear light, after undoing the image's sRGB encoding. Refining on the
encoded pixels makes blurred markers look about 2% too small. Calibration and pose estimation share
this detector, so recalibrate and re-run the poses together if it changes.

## Camera pose estimation

Estimate poses from a video with:

```bash
python scripts/estimate_camera_poses.py path/to/video.mp4 \
    --fps 5 \
    --calibration \
    data/calibration/aruco_5x5__grid_9x9__50_mm_ordered/calibration_pixel_9.yaml
```

`--fps` is the source-video sampling rate and cannot exceed the source FPS. Pose estimation gets
the exact ordered-board geometry from the calibration YAML; there is no separate board argument or
sidecar file. `--output-dir` overrides the default `<video-stem>_poses` directory next to the
video.

Every run writes:

- `camera_poses.npy`: one 4 x 4 transform per successful sampled frame.
- `camera_poses_metadata.yaml`: source-frame mapping, sampling/video information, camera
  intrinsics, inline board specification, transform convention, skipped frames, marker/corner
  counts, inlier statistics, and reprojection RMSE.
- `camera_poses_visualization.mp4`: a fixed Open3D overview with the camera trajectory, current
  rectified board image, source-video inset, and diagnostic status.

The metadata holds the intrinsics that the poses were solved with, so calibrating the camera again
cannot reinterpret poses that are already saved. The current pose metadata is format version 3.
Poses in an older version are rejected and must be estimated again.

Add `--interactive` to open the interactive viewer after those files are saved:

```bash
python scripts/estimate_camera_poses.py path/to/video.mp4 \
    --fps 5 \
    --calibration \
    data/calibration/aruco_5x5__grid_9x9__50_mm_ordered/calibration_pixel_9.yaml \
    --interactive
```

The visualization renderer needs a working Open3D graphics context.

## Pose and board coordinate convention

The logical 530 x 530 mm marker grid is centered at the board origin, with bounds from -265 to
+265 mm on both axes. The board plane is `z = 0`; `x` points right, `y` points up, and `z` points
above the board. Object coordinates and saved translations are in millimeters.

OpenCV GridBoard points use a top-left origin with `y` increasing down. The reusable ordered-board
module applies one deterministic transform into the centered project frame before calibration or
pose estimation uses the points.

Each saved pose is `T_board_camera`:

```text
p_board = T_board_camera @ p_camera
```

It maps homogeneous points from OpenCV camera coordinates into the board/world frame. The camera
position shown by the visualization is therefore the translation component of
`T_board_camera`.

## Interactive visualization

The interactive viewer shows the current rectified source image on the board plane, current camera
frustum, and trajectory through all valid poses up to the selected pose. A previous/current source
frame pair appears at the top right. The **Show corner matches** checkbox draws common marker
corners between consecutive valid poses; green marks are current-frame PnP inliers and red marks
are rejected corners.

| Input | Action |
| --- | --- |
| Left arrow or `J` | Previous valid pose |
| Right arrow or `L` | Next valid pose |
| Home | First pose |
| End | Last pose |
| Mouse | Standard Open3D rotate, pan, and zoom |
| `Q` or Escape | Close the viewer |

The viewer also prints the selected pose status to the terminal.

## Pose diagnostics

- **markers**: detected IDs matched to the ordered board.
- **corners**: candidate marker corners submitted to PnP.
- **inliers**: corners retained by PnP RANSAC.
- **ratio**: inlier corners divided by candidate corners.
- **RMSE**: reprojection error over refined inlier corners, in pixels.

RANSAC only selects the inlier corners. The pose is then solved again from them and refined. A frame
is skipped, and the reason saved under `skipped_frames`, when any of these checks fails:

| Reason | Check |
| --- | --- |
| `too_few_markers` | fewer than 4 known markers |
| `no_consistent_pose` | PnP finds no pose with at least 4 inlier corners |
| `high_reprojection_error` | RMSE above 3 px |
| `low_inlier_ratio` | ratio below 0.4 |
| `camera_below_board` | camera centre at or below the board plane (`z <= 0`) |

## Ball detection

`reconstruction/ball_detection.py` finds balls in one frame without a trained model. The camera pose
limits the search to the space above the board, up to 500 mm high, and gives the ball sizes to
expect. A ball is warmer in colour than its surroundings, has a strong texture, is rarely brighter
than the rods, and is surrounded by neutral colours.

Measure it against the labels in `data/ground_truth/` with:

```bash
python scripts/evaluate_ball_detection.py path/to/first_poses path/to/second_poses
```

Each argument is a pose directory written by `estimate_camera_poses.py`. A detection is correct if it
lies within 12 px of a visible label that no other detection has claimed. Detections on partly hidden
balls are not counted. The default is the `development` split. Keep `--split held_out` for a final
evaluation, and do not tune anything on it.

## Structure reconstruction

Reconstruct one structure from the poses of its videos with:

```bash
python scripts/reconstruct_structure.py path/to/first_poses path/to/second_poses
```

Every argument is a pose directory written by `estimate_camera_poses.py`, and all videos must show the
same structure at the same place on the board. The script detects balls in every posed frame, then
finds the points that many frames agree on. A ball must be detected in at least 8% of the frames, over
at least half of the angle range that the camera covers. This rejects the background, which does not
turn with the board.

Each video is reconstructed on its own first. The videos are merged only if their balls line up with
those of the first video: at least half of its balls found again, at most 1 degree of rotation, 5 mm
of shift and 3 mm of median residual. Otherwise the script stops and says why.

A rod is proposed between any two balls whose centres are 69.9 mm apart, within 6 mm. It is kept only
if the images confirm it: over most frames, the line between the balls must have an edge on both sides
at the width of a rod, and even brightness along it. Balls without any rod are dropped.

Balls deep inside a structure are visible in few frames. A ball seen in only 5% to 8% of the frames is
kept if at least 4 confirmed rods meet there.

The result is `structure.yaml` in the output directory, which defaults to `reconstruction` next to the
first pose directory. Each ball has its centre in board coordinates of the first video (mm), the
number of supporting frames, the reprojection RMSE (px) and the standard error of its position (mm).
The standard error covers random scatter only, not systematic errors of the poses or detections. Each
rod has the positions of its two balls in the list, counted from 0, and the distance between them.
Each source video has its pose directory and the transform from its board coordinates to those of the
structure.

Draw the result over every source video with:

```bash
python scripts/show_structure.py path/to/reconstruction/structure.yaml
```

This writes `<video-stem>_overlay.mp4` next to the file. All balls and rods are drawn, including those
that something in front hides. Add `--interactive` to open the pose viewer with the structure on the
first video instead.

## Validation

Compare a reconstruction with the ground truth in `data/ground_truth/` with:

```bash
python scripts/evaluate_structure.py path/to/first_poses path/to/second_poses
```

The script reconstructs the structure again without the held-out labelled frames. It reports the balls
and rods that were found, missed or false, the distance between joined ball centres compared with
69.9 mm, and how well the projected balls match the labels in the held-out frames. It works only for
videos with held-out labels.

## Repository layout

```text
calibration/       ordered-board geometry, ArUco detection, calibration, and calibration I/O
reconstruction/    video sampling, pose estimation, board projection, ball and rod
                   detection, triangulation, evaluation, and visualization
scripts/           thin command-line entry points
tests/             focused board, calibration/pose pipeline, structure reconstruction, and printable-board
                   tests
assets/            generated marker and printable-board assets
data/calibration/  local board metadata, images, calibrations, videos, and pose products
data/ground_truth/ hand-labelled ball centres and reference structures (made by an agent, not reviewed)
environment/       Conda environment definition
```

## Development checks

Run checks from the activated `geomag` environment:

```bash
ruff check .
ruff format --check .
mypy .
python -m unittest discover -s tests -v
python -m compileall -q calibration reconstruction scripts tests
```

GitHub Actions runs the same checks on every pull request and on every push to `master`. See
`.github/workflows/checks.yaml`.

## License

Distributed under the GNU General Public License; see `LICENSE`.

Copyright (C) Saeed Gholami Shahbandi.

Portions of this project were developed with the assistance of ChatGPT, a product of OpenAI.
