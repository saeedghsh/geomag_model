# geomag_model: status, bugs and development plan

Handoff for the next agent. The findings in section 3 describe commit `cf7c505`, checked on 2026-12-26. Sections 4 and 5 record the status and measured results of each step.

## 1. Goal and context
- Goal: reconstruct Geomag structures (magnetic rods joined by steel balls) in 3D from phone video. This is inferred from the videos and from `geomag.org`.
- A structure stands on a 9 x 9 ArUco board. The board seems to turn in front of a fixed camera, so the backdrop does not move with the structure and must not be used for matching.

**Part dimensions (from the owner)**
- Ball: 12.7 mm diameter.
- Rod: 7.6 mm diameter, 58 mm long.
- Each rod end has a small dip that the ball sits in. Ball + rod + ball measures 82.6 mm, not 83.4 mm, so each ball sinks in by 0.4 mm.
- **Distance between the centres of two joined balls: 69.9 mm** (82.6 - 12.7).

## 2. Status
**Works**
- Printable board, calibration, per-frame camera poses, pose video and interactive viewer.
- The `geomag` conda env (Python 3.12, OpenCV 5.0.0, Open3D 0.19, NumPy 2.5.1). All tests pass.
- Balls and rods of each structure in 3D, from one or more videos (steps 6 to 8).
- Drawing a reconstruction over its videos and in the viewer, and validating it against the ground truth (step 9).

**Weak spots** (numbers in step 9)
- About 7% of the rods and 2% of the balls are missed, nearly all deep inside the structures.
- 12 rods in `002` are false.
- Joined balls come out 1.3% to 2.3% too far apart.
- The ground truth has not been reviewed by the owner.

**Data (local only, 1.7 GB, videos and images git-ignored)**
- The owner has backed up `data/`. The videos (about 0.6 GB) still cannot be recreated, so never delete, move or overwrite them.
- `data/designs/001` has 2 videos; `002` and `003` have 3 each. All are 1080 x 1920 at 30 fps, with poses sampled at 5 fps.
- `calibration_pixel_9.yaml`: 362 views, RMS 1.10 px (1.55 px before step 3). Every pose result depends on it. It is the one tracked file here besides `metadata.yaml`.

## 3. Bugs found

### B1. Wrong camera poses saved as valid (high, fixed in step 1)
- Where: `reconstruction/pose.py:95-127`, in `BoardPoseEstimator.estimate`.
- Affected: `001/PXL_20260830_113955266`, `002/PXL_20260902_082854342`, `003/PXL_20260901_121108492`.
- Symptom: median inlier ratio is 0.17, 0.09 and 0.10, against 0.81-0.89 in the other five videos. The camera path jumps by 0.7-1.0 m between samples. 17 usable frames are also dropped.
- The detections are good: a plain `solvePnP` on all corners gives smooth paths at about 2 px error.
- Cause: `solvePnPRansac` with `SOLVEPNP_ITERATIVE` is unreliable on this flat board.
- **Changing the flag to `SOLVEPNP_P3P` is not enough.** It finds good inliers but can return a pose that misses them by 100-300 px, and `solvePnPRefineLM` does not always recover (frames 144 and 330 of the `003` video).

### B2. No quality check on poses (high, fixed in step 1)
- Any pose with 4 inlier corners is accepted.
- Inlier ratio alone is not a sufficient check: those two bad P3P frames had ratios of 0.77 and 0.85, but errors of 270-290 px.

### B3. Systematic calibration error (medium, corrected in step 3)
- Corner offsets on the board repeat between independent halves of the views (correlation 0.99), so this is not random noise.
- Markers appear about 2% too small relative to their 60 mm pitch.
- Recalibrating two separate view sets with 49 mm markers cut RMS from 1.50 to 1.24 px and from 1.49 to 1.22 px. Focal length barely changed.
- Not caused by the PDF: the tile checked (`R2C2`) has 50.00 mm markers at 59.99 mm pitch. Printer scaling would shrink the pitch too, so it cannot explain this either.
- Corner detection explains little: on clean renderings of that PDF at video scale, markers came out only 0.1-0.7% small.
- Cause: the camera image itself. Bright paper bleeds into the black marker edges, as step 3 confirmed.
- Tile misalignment is smaller, at most about 0.5 mm per A4 sheet.

### B4. Housekeeping (low, fixed in step 4 except for `geomag.org`)
- 5 mypy errors, 22 ruff findings (13 are redundant `int()` casts) and 3 unformatted files.
- Dependencies are unpinned, with no lock file.
- `scripts/generate_aruco.py:37` is a fallback for old OpenCV versions and is not used with the installed one.
- The commands in `geomag.org` point to a deleted folder; the current one ends in `_ordered`.

## 4. Fix plan
Work on one branch per step (`step-0-baseline` to `step-9-validation`). Step 0 starts from `docs/handoff` and each later step from the tip of the previous branch. Fold a fix for an earlier step into the commit that introduced the defect. Do not push.

**Step 0. Baseline** (done)
- Commit the current calibration file, so the existing pose results stay traceable. Leave `geomag.org` to the owner.
- Result: committed unchanged. Baseline checks: 13 tests pass, 5 mypy errors, 22 ruff findings, 3 unformatted files.

**Step 1. Fix pose estimation (B1, B2)** (done)
- Use `solvePnPRansac` with `SOLVEPNP_P3P` only to select inliers, and ignore the pose it returns.
- Solve again on those inliers with `solvePnP(SOLVEPNP_ITERATIVE)`, then refine with `solvePnPRefineLM`.
- Reject a pose if its error exceeds 3 px, its inlier ratio is below 0.4, or the camera is below the board (`z <= 0`). Record which check failed as the skip reason.
- Tests: store the detected corners of frames 144 and 330 as a small fixture. Expect camera centres near (-204, 245, 671) and (308, 68, 674) mm, within 10 mm. Confirm the test fails on the old code, and add one test per rejection rule.
- Result: the camera centres of frames 144 and 330 are within 1 mm of the expected values. The old code missed them by 234 mm and 695 mm, so the test fails there as intended.
- The skip reasons are listed in the README. No frame of the 8 videos triggers one.
- The pose metadata (now format version 3) stores the intrinsics that were used. It no longer points to the calibration file, which can change later.

**Step 2. Re-run all 8 videos** (done)
- Write to new folders with `--output-dir`. Ask the owner before replacing the existing results.
- Run videos in parallel with OpenCV threads capped, so the machine is not overloaded.
- Accept if all 927 sampled frames give a pose, no step exceeds 100 mm, median ratio is at least 0.75 and maximum error is below 2 px. A trial of this recipe met all four (largest step 77 mm, maximum error 1.94 px).
- Result: all four criteria pass. The new results are in `<video-stem>_poses_step2` next to each video. The earlier `<video-stem>_poses` folders are unchanged, and the owner decides whether to replace them.

| Video | Poses | Largest step (mm) | Median inlier ratio | Maximum error (px) |
| --- | --- | --- | --- | --- |
| `001/PXL_20260830_113810170` | 118 / 118 | 76.7 | 0.905 | 1.53 |
| `001/PXL_20260830_113955266` | 111 / 111 | 54.8 | 0.800 | 1.94 |
| `002/PXL_20260902_082247742` | 145 / 145 | 53.1 | 0.853 | 1.60 |
| `002/PXL_20260902_082551203` | 103 / 103 | 53.0 | 0.808 | 1.79 |
| `002/PXL_20260902_082854342` | 111 / 111 | 40.9 | 0.775 | 1.71 |
| `003/PXL_20260901_120728725` | 113 / 113 | 61.6 | 0.882 | 1.54 |
| `003/PXL_20260901_120908915` | 116 / 116 | 41.2 | 0.868 | 1.53 |
| `003/PXL_20260901_121108492` | 110 / 110 | 40.1 | 0.804 | 1.66 |

- For comparison, the old results have 910 poses. The three affected videos had steps of 730 to 1048 mm and median ratios of 0.09 to 0.17.

**Step 3. Marker size bias (B3, does not block later steps)** (done)
- Keep `marker_size_mm: 50.0` and `marker_spacing_mm: 10.0`. The owner has chosen the design values and will report if the print measures differently. Do not enter 49 mm just to lower the error.
- Look for the cause in the images: compare the offset between bright and dark frames, and between sharp and blurred ones. Changing OpenCV's corner refinement mode did not help: `NONE` was slightly worse than the current `SUBPIX`, and `CONTOUR` clearly worse.
- Keep a correction only if RMS falls to about 1.25 px and the focal length stays within 1%. Then recalibrate and repeat step 2.
- If the owner reports another marker size, update `metadata.yaml`, the README and affected tests, recalibrate and repeat step 2.
- Finding: the markers are not printed too small. Over 19,802 markers, each edge is shifted inwards by a nearly constant 0.51 to 0.63 px, whatever the marker's size. A print error would be constant in mm instead. The shift grows with blur, from 0.41 px in the sharpest fifth to 0.78 px in the blurriest. Frame brightness has no clear effect.
- Cause: blur mixes light, but corners were refined on gamma-encoded pixels, where a blurred edge moves into the black. A synthetic blurred marker shows the same effect.
- Correction: `detect_markers` now refines corners on linear light, in a window no wider than one marker module on each side. A fixed 5 px window reached into the bit pattern of foreshortened markers.
- Result: RMS falls from 1.55 to 1.10 px with 50 mm markers and the same 362 views. The focal length changes by 0.07% and 0.09%. The remaining inward shift is 0.21 px (0.7%), close to the 0.1 to 0.7% seen on clean renderings.
- The camera was recalibrated and step 2 repeated, into `<video-stem>_poses_v3`. All 927 frames give a pose and every criterion passes. Use these poses for the later steps.

| Video | Largest step (mm) | Median inlier ratio (step 2) | Maximum error, px (step 2) |
| --- | --- | --- | --- |
| `001/PXL_20260830_113810170` | 74.9 | 0.940 (0.905) | 1.30 (1.53) |
| `001/PXL_20260830_113955266` | 61.5 | 0.855 (0.800) | 1.61 (1.94) |
| `002/PXL_20260902_082247742` | 51.3 | 0.896 (0.853) | 1.52 (1.60) |
| `002/PXL_20260902_082551203` | 48.3 | 0.862 (0.808) | 1.55 (1.79) |
| `002/PXL_20260902_082854342` | 31.0 | 0.860 (0.775) | 1.25 (1.71) |
| `003/PXL_20260901_120728725` | 61.4 | 0.927 (0.882) | 1.31 (1.54) |
| `003/PXL_20260901_120908915` | 41.8 | 0.915 (0.868) | 1.28 (1.53) |
| `003/PXL_20260901_121108492` | 32.8 | 0.865 (0.804) | 1.38 (1.66) |

- Older pose folders have metadata version 2, which does not store the intrinsics. `_poses` and `_poses_step2` were computed with the calibration committed in step 0. `_poses_step3` holds the same poses as `_poses_v3`.

**Step 4. Housekeeping (B4)** (done)
- Clear the lint, format and type errors, remove the unused OpenCV fallback, pin the environment and correct the README goal.
- Result: all tests, mypy, ruff check and ruff format are clean. The restructured drawing helpers give pixel-identical output. Direct dependencies are pinned to the installed versions, and their own dependencies are not locked.
- `geomag.org` still points to the deleted folder. It belongs to the owner.

## 5. Extension plan
Start after step 2. Each stage must pass before the next begins.

**Step 5. Ground truth** (done, not reviewed by the owner)
- Hand-label ball centres in about 30 frames across the three structures, and count the balls and rods in each.
- At about 2 px per mm, expect balls about 25 px wide and rods about 15 px wide and up to 115 px long.
- Result: 30 labelled frames with 1245 visible and 966 partly hidden balls, all placed by eye before any detector existed. 10 frames with 430 visible balls are held out for the final evaluation. See `data/ground_truth/README.md` for the rules.

| Structure | Balls | Rods | Shape |
|---|---|---|---|
| `001` | 93 | 297 | Tower of nine triangular layers with three feet and three arms |
| `002` | 93 | 284 | Octahedron of square layers (1, 4, 9, 16, 25, 16, 9, 4) on a base of 9 |
| `003` | 72 | 246 | Six triangular layers (3, 9, 24, 24, 9, 3) |

- An agent made the labels and counts. **The owner still has to confirm the counts and check a few frames.**
- The counts come from triangulating the labels and then viewing every uncertain ball position and every pair of balls about 70 mm apart.
- A second agent checked one held-out frame per structure and found its labels accurate. This does not replace the owner's check.
- All balls and rods of the reference structures are symmetric: 3-fold for `001` and `003`, 4-fold for `002`. A mistake repeated on every side would not show this way.
- The reference rods average 70.6-70.8 mm between ball centres instead of 69.9 mm, about 1% too long. See the scale note in section 6.

**Step 6. Detect balls in 2D** (done)
- Try a classical detector first (circle or blob search, with the expected size computed from the pose and the 12.7 mm diameter).
- Train a small model only if recall on the labelled frames stays below about 80%. Missed balls are tolerable because each is seen in many frames.
- Result: the classical detector passes, so no model was trained and no dependency added. It scores colour, texture and brightness against the surroundings at the ball sizes that the pose allows. See `reconstruction/ball_detection.py`.

| Development frames | Recall | Precision | Median centre error |
|---|---|---|---|
| `001` (6) | 91.1% (255/280) | 86.4% (255/295) | 3.3 px |
| `002` (7) | 87.9% (247/281) | 66.0% (247/374) | 3.6 px |
| `003` (7) | 86.6% (220/254) | 79.1% (220/278) | 2.9 px |
| All (20) | **88.6% (722/815)** | **76.2% (722/947)** | 3.3 px |

- `load_poses` takes the intrinsics from the pose metadata and rejects folders with an older version. Otherwise `_poses` and `_poses_step2` would silently be combined with the newer calibration.
- These numbers are optimistic, because the detector was tuned on the same frames. Step 9 has the result on the held-out frames.
- False detections are mostly gaps between rods where the pinkish backdrop shows, second hits on balls close to the camera, and carpet or floor beside the board.
- The centre error includes the labelling error of about 2 px. Detected centres sit on average 1.3 px to the lower left of the labels, probably because the warm reflections are not centred on the ball.

**Step 7. Locate balls in 3D** (done)
- Match detections across frames using the known poses, triangulate robustly and drop points with little support.
- Output ball centres in board coordinates (mm), with error and number of supporting frames.
- Structures did not change during a video, so treat each one as rigid.
- Process each video separately. Merge videos of one structure only after checking that their separate reconstructions line up in board coordinates.
- Result: `scripts/reconstruct_structure.py` locates the balls in each video, checks that the videos line up, and writes the balls of all videos together to `data/designs/<structure>/reconstruction/structure.yaml` (git-ignored). A run takes 1 to 2 minutes per structure.
- All videos of a structure line up, so all were merged. The largest differences from the first video are 0.43 degrees of rotation, 1.1 mm of shift and 2.2 mm of median residual, all three for `002/PXL_20260902_082854342`.

| Merged result | Real balls found | False points | Median offset from the reference | Median standard error |
|---|---|---|---|---|
| `001` | 89 of 93 | 2 | 1.4 mm | 0.36 mm |
| `002` | 92 of 93 | 2 | 1.3 mm | 0.30 mm |
| `003` | 69 of 72 | 1 | 1.1 mm | 0.31 mm |

- A point counts as real if it lies within 8 mm of a ball of the step 5 reference after a rigid fit. The support limits were chosen while looking at this comparison, so the counts are not an independent test.
- The first video of each structure gives nearly the same result alone. Videos filmed steeply from above are weak alone: `002/PXL_20260902_082854342` finds 60 of 93 balls with 57 false points, and `003/PXL_20260901_121108492` finds 55 of 72 with 21.
- The missed balls are inside the structure, where rods hide them in most frames.
- The standard error covers random scatter only. The larger offsets come from systematic errors: balls lie 0.4 to 0.7 mm too far outwards, probably because rods cover their inner side and shift the visible part.
- Fitting circles to the ball outlines and weighting detections by score were both tried and did not improve the positions.

**Step 8. Find the rods** (done)
- Propose a rod between two balls whose centres are 69.9 mm apart (start with a tolerance of 3 mm), then confirm it against the image along the projected line.
- Save the structure as a simple graph file: balls as nodes, rods as edges.
- Result: `structure.yaml` now holds the balls and rods. A rod counts as real if the step 5 reference has one between the same two balls.

| Structure | Real balls found | False balls | Real rods found | False rods |
|---|---|---|---|---|
| `001` | 91 of 93 | 0 | 278 of 297 | 0 |
| `002` | 92 of 93 | 1 | 275 of 284 | 12 |
| `003` | 69 of 72 | 0 | 217 of 246 | 0 |

- The distance tolerance is 6 mm instead of 3 mm. With 3 mm, 15% of the real rods in `001` would be missed, because balls are located slightly too far outwards. The images reject the extra proposals.
- The image test was set on `001` only. On `002` and `003`, which it had never seen, it confirmed 493 of 494 real rods between located balls and rejected 99 of 108 gaps.
- 53 of the 57 missed rods end at a missed ball.
- 11 of the 12 false rods in `002` are gaps in its middle layer, where rods in front or behind line up with the gap in more than half of the frames. The other one ends at the false ball.
- Balls that are rarely seen are now kept if at least 4 confirmed rods meet there. This limit was set with all three structures in view.

**Step 9. Validate and show** (done)
- Draw the reconstructed model over the source video and in the existing viewer.
- Report ball and rod counts against step 5, error on frames not used for reconstruction, and how far joined ball centres deviate from 69.9 mm. That last figure is also an independent check of the overall scale.
- Result: `scripts/show_structure.py` draws the model over every source video, or opens it in the viewer. `scripts/evaluate_structure.py` reconstructs a structure without the held-out frames and prints the numbers below.

| Structure | Balls found | False balls | Rods found | False rods | Visible balls matched in held-out frames | Median error there |
|---|---|---|---|---|---|---|
| `001` | 91 of 93 | 0 | 278 of 297 | 0 | 173 of 180 | 3.7 px |
| `002` | 92 of 93 | 1 | 275 of 284 | 12 | 145 of 145 | 3.8 px |
| `003` | 69 of 72 | 0 | 217 of 246 | 0 | 103 of 105 | 3.1 px |

| Structure | Mean distance of joined balls | Standard deviation | Largest deviation from 69.9 mm | Within 3 mm |
|---|---|---|---|---|
| `001` | 71.54 mm | 1.29 mm | 5.7 mm | 84.9% |
| `002` | 70.82 mm | 0.95 mm | 5.8 mm | 98.6% |
| `003` | 71.15 mm | 1.31 mm | 5.6 mm | 88.9% |

- In total, 421 of the 430 visible balls in the held-out frames (98%) are within 12 px of a ball of the model. If the model is shifted sideways by 30 to 60 px, only about 4% match, so this is not luck.
- **These frames are close to the ones that were used:** about 3 degrees of viewing direction away, at most 4.4. So the match shows that the model fits these videos, not that the method works on new views or structures.
- **The error differs between videos.** With the saved structures, the median on held-out frames is 2.7 to 3.7 px in six of the eight videos, but 4.9 px in `001/PXL_20260830_113955266` and 5.6 px in `002/PXL_20260902_082854342`. In the first of these, the top of the model is visibly shifted to one side in some frames.
- **The error also changes within a video.** The median sideways offset of the model from the visible labels, per labelled frame in order of time, is -0.9, 2.2, -0.1, 4.7 and -2.0 px in `001/PXL_20260830_113955266`, and 0.1, 2.4 and -2.8 px in `002/PXL_20260902_082854342`.
- A focal length 1% to 2% longer lowers the median error in the first video from 4.0 px to about 3 px, with the poses solved again and the model re-aligned to that video. It does not help in the second. Video stabilisation and unstable poses are possible causes, but neither is proven. All of this rests on 3 to 5 labelled frames per video.
- The detector alone reaches 85.8% recall (369 of 430) and 74.1% precision (369 of 498) on the held-out frames, with a median error of 3.4 px. On the development frames it was 88.6% and 76.2%.
- **Scale:** joined balls are 1.3% to 2.3% too far apart, and the excess is mostly horizontal:

| Structure | Scale along board x | Scale along board y | Vertical scale |
|---|---|---|---|
| `001` | 1.020 | 1.017 | 1.008 |
| `002` | 1.018 | 1.017 | 1.005 |
| `003` | 1.017 | 1.017 | 1.015 |

- Method: move the reference balls until every reference rod is exactly 69.9 mm long, align this ideal structure to the reconstruction, then fit one scale per board axis. Resampling the balls changes the scales by about 0.001 to 0.002.
- A print that is too small would stretch all three directions equally. So it can explain at most the vertical excess of `001` and `002`, about 0.5% to 0.8%. The rest has no known cause.
- **Weak spots:** the missed balls and most missed rods are inside the structures, where few frames show them. `003` loses the most, 12% of its rods. The false rods in `002` pass the image test because other rods cover the gaps (step 8).
- **Limits of this check:** the counts depend on a reference that an agent made and the owner has not reviewed. That reference used all labelled frames, including the held-out ones. Several limits in steps 7 and 8 were chosen with these three structures in view, so expect somewhat worse results on a new structure.

**Not planned now:** particle filter or EKF, phone IMU and multi-frame pose matching. Corrected poses are already smooth, so revisit these only if step 7 shows that pose error is the limit.

## 6. Assumptions and future improvements
- **Fixed camera model.** The videos were recorded on a Pixel 9 with default settings, so autofocus and stabilisation may have changed the camera geometry within or between videos. For now, assume one fixed calibration fits them all.
- **Future improvement:** record with focus and exposure locked and stabilisation off, and calibrate in the same mode. Step 9 found errors that differ between videos and change within a video, so try this first.
- **Marker size:** 50 mm is the design value, not a confirmed measurement of the print (see B3).
- **Scale:** joined balls come out about 1% too far apart in the hand-made reference (step 5) and 1.3% to 2.3% in the reconstruction (step 9). A print smaller than designed can explain at most about 0.5% to 0.8% of that, because the excess is mostly horizontal. The rest has no known cause. Calibration cannot reveal a small print. To check it, measure the full width of the marker grid: 530 mm by design, and no less than about 526 mm if the print is the only cause of the vertical excess.

## 7. Notes for the implementing agent
- Checks: `python -m unittest discover -s tests -v`, `mypy .`, `ruff check .`, `ruff format --check .`. All must be clean.
- Poses are `T_board_camera` in mm, with `z` pointing up from the board.
