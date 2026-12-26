# Ground truth for ball and rod detection

**Made by an AI agent and not reviewed by the owner.** Treat every number as provisional until someone
has checked a few frames and the counts.

A second agent found the labels accurate in one held-out frame per structure. All balls and rods of
the reference structures are symmetric: 3-fold for `001` and `003`, 4-fold for `002`.

| Structure | Balls | Rods | Labelled frames | Visible labels | Partial labels |
|---|---|---|---|---|---|
| `001` | 93 | 297 | 10 | 460 | 342 |
| `002` | 93 | 284 | 10 | 426 | 343 |
| `003` | 72 | 246 | 10 | 359 | 281 |

## `ball_labels.csv`

Ball centres in 30 video frames, in pixels of the original image (origin at the top-left corner).
`source_frame_index` counts frames of the source video.

- The centres were read off enlarged frames by eye, before any ball detector existed. No detector
  output was used.
- `visible`: roughly a quarter or more of the ball shows, so its centre can be judged. Count these for
  recall.
- `partial`: less than that shows, or the image edge cuts the ball off. The centre is a rough guess.
  Count these neither as missed nor as false detections.
- `development` frames (20) are for building a detector. `held_out` frames (10) are for the final
  evaluation only. Do not tune anything on them.

After labelling, the centres were compared with the reference structures below. Labels that disagreed
were looked at again and corrected by eye. For visible labels, the median distance to the projected
reference ball is about 2 px, which includes the error of the camera pose.

## `001.yaml`, `002.yaml`, `003.yaml`

Reference structures: ball centres in board coordinates (mm) and rods as pairs of ball indices.

- Ball positions come from triangulating the labels, not from a detector. Every position that was
  uncertain was checked on close-ups.
- Every pair of balls about 70 mm apart was viewed along its projected line, 990 pairs in total, and
  kept as a rod only if a rod is visible there. The other 163 pairs have no rod.
- Positions were then adjusted so that all rods of a structure have nearly the same length. That
  length was left free, so its average is a measurement, but the small spread around it is not.
- All labelled frames were used, including the held-out ones. Use these files to judge a finished
  reconstruction, not to build one.
