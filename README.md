# geomag_model

Tools for calibrating a camera from a physical ArUco board and inspecting the camera's
board-relative motion through sampled video. The repository currently covers marker and board
generation, intrinsic calibration, per-frame board pose estimation, diagnostics, and Open3D
visualization. Dense reconstruction and geomagnetic model fitting are not yet implemented.

## Current functionality

- Generate PNG markers for OpenCV's predefined ArUco dictionaries.
- Generate nine print-ready A4 PDFs for the canonical ordered 9 x 9 `DICT_5X5_100` board,
  including crop marks, orientation labels, scale references, and an assembly preview.
- Infer the positions and rotations of markers on an arbitrary physical board from a frontal
  reference photograph and save them as `custom_aruco_board.yaml`.
- Calibrate an OpenCV pinhole camera from multiple photographs of that custom board, with
  per-view reprojection diagnostics.
- Sample a video at a requested rate and estimate each usable frame's board-relative camera
  pose with PnP RANSAC and nonlinear refinement.
- Save pose matrices and frame-level diagnostics, and render an MP4 showing the rectified board,
  camera frustum, trajectory, source frame, and pose status.
- Open an interactive pose viewer with previous/current source frames and optional temporal
  marker-corner correspondences.

## Environment and setup

The Conda environment is defined in `environment/environment.yaml` and uses `conda-forge` with
Python 3.12, OpenCV, Open3D, NumPy, PyYAML, ReportLab, Mypy, and `uv`.

```bash
make create-env
conda activate geomag
```

Update an existing environment after dependency changes with:

```bash
make update-env
```

## ArUco assets and printable board

Generate PNGs for every predefined ArUco dictionary exposed by the installed OpenCV version:

```bash
python scripts/generate_aruco.py
```

The PNGs are written below `assets/aruco/` and are ignored by Git. This script has no CLI
options.

Generate the ordered board's nine A4 tile PDFs and assembly preview:

```bash
python scripts/generate_aruco_a4_board_tiles.py
```

The default output directory is `assets/aruco_board_a4/`; override it with `--output-dir`.
Print tile PDFs at **100% / Actual Size**, with fit-to-page and shrink options disabled, and
verify the printed 100 mm reference before trimming.

The printing layout and calibration geometry are separate concerns. The 9 x 9 marker grid spans
530 x 530 mm (`9 * 50 + 8 * 10` on each axis). The trimmed paper mosaic and physical backing may
extend beyond that footprint; their blank outer material is not part of the computer-vision board.

## Board and calibration data

A calibration directory currently has this layout:

```text
data/calibration/<board>/
├── metadata.yaml
├── images/
├── custom_aruco_board.yaml
├── calibration_<camera>.yaml
└── videos/
```

- `metadata.yaml` stores only the dictionary, grid shape, marker size, and marker spacing.
  The logical board size is derived from those fundamental values.
- `images/` contains calibration photographs. The first image in filename order is also used as
  the frontal reference when building the custom board definition.
- `custom_aruco_board.yaml` records detected IDs and each marker's canonical corner ordering in a
  centered marker-grid coordinate frame. Its generated `board_size_mm` is the derived logical grid
  size, and it may record missing cells when the reference image does not contain every marker.
- `calibration_<camera>.yaml` stores intrinsics, distortion, the referenced board filename,
  calibration summary values, per-view extrinsics, and reprojection errors.
- `videos/` is a convenient location for source videos. Captures and generated video products are
  ignored by Git.

## Calibration workflow

The current calibration path first discovers the custom board geometry from a reference image,
then calibrates against that generated definition. For the existing arbitrary board dataset:

```bash
python scripts/generate_aruco_custom_calibration_board.py \
    --path data/calibration/aruco_5x5__grid_9x9__50_mm_random

python scripts/calibrate.py pixel_9 \
    --path data/calibration/aruco_5x5__grid_9x9__50_mm_random
```

Calibration reads every supported image in `<path>/images/`, requires at least four known markers
per usable image and at least five usable views, and rejects mixed image resolutions. It writes
`calibration_<camera-name>.yaml` in the same directory and prints the number of views, overall RMS
reprojection error, and output path.

## Camera pose estimation

Estimate poses from a video with:

```bash
python scripts/estimate_camera_poses.py path/to/video.mp4 \
    --fps 5 \
    --calibration \
    data/calibration/aruco_5x5__grid_9x9__50_mm_random/calibration_pixel_9.yaml
```

`--fps` is the source-video sampling rate and cannot exceed the source FPS. The board defaults to
the calibration file's `board_file`; `--board path/to/custom_aruco_board.yaml` overrides it.
`--output-dir` overrides the default `<video-stem>_poses` directory next to the video.

Every run writes:

- `camera_poses.npy`: one 4 x 4 transform per successful sampled frame.
- `camera_poses_metadata.yaml`: source-frame mapping, sampling/video information, input paths,
  transform convention, skipped frames, marker/corner counts, inlier statistics, and reprojection
  RMSE.
- `camera_poses_visualization.mp4`: a fixed Open3D overview with the camera trajectory, current
  rectified board image, source-video inset, and diagnostic status.

Add `--interactive` to open the interactive viewer after those files are saved:

```bash
python scripts/estimate_camera_poses.py path/to/video.mp4 \
    --fps 5 \
    --calibration path/to/calibration_pixel_9.yaml \
    --interactive
```

The visualization renderer needs a working Open3D graphics context.

## Pose and board coordinate convention

The custom board frame is centered on the logical marker grid, with `x` pointing right in the board
reference image, `y` pointing up, `z` pointing above the board, and the board plane at `z = 0`.
For the 9 x 9 board, the marker-grid bounds are -265 to +265 mm on both axes. Blank material
outside that 530 x 530 mm footprint is ignored. Object coordinates and saved translations are in
millimeters.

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

Controls:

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

- **markers**: detected marker IDs that exist in the board definition.
- **corners**: candidate marker corners submitted to PnP.
- **inliers**: corners retained by PnP RANSAC.
- **ratio**: inlier corners divided by candidate corners.
- **RMSE**: reprojection error over refined inlier corners, in pixels.

## Repository layout

```text
calibration/       ArUco detection, custom-board discovery, calibration, and calibration I/O
reconstruction/    video sampling, pose estimation, board projection, and visualization
scripts/           thin command-line entry points
tests/             focused geometry and printable-board tests
assets/            generated marker and printable-board assets
data/calibration/  local board metadata, images, calibrations, videos, and pose products
environment/       Conda environment definition
```

## Development checks

Run checks from the activated `geomag` environment:

```bash
uvx ruff check .
uvx ruff format --check .
mypy .
python -m unittest discover -s tests -v
```

## License

Distributed under the GNU General Public License; see `LICENSE`.

Copyright (C) Saeed Gholami Shahbandi.

Portions of this project were developed with the assistance of ChatGPT, a product of OpenAI.
