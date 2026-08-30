#

## Camera calibration

Build custom calibration board description from images (find marker IDs, and
placement):

```bash
python scripts/generate_aruco_custom_calibration_board.py
```

Camera calibration:

```bash
python scripts/calibrate.py pixel_9
```

## convert videos to images

```bash

ffmpeg -i PXL_20260810_121051683.mp4 -vf "fps=1" PXL_20260810_121051683_%04d.png


ffmpeg -i PXL_20260830_100959799.mp4 -vf "fps=10" PXL_20260830_100959799_%04d.png
ffmpeg -i PXL_20260830_101022210.mp4 -vf "fps=10" PXL_20260830_101022210_%04d.png
ffmpeg -i PXL_20260830_103730005.mp4 -vf "fps=10" PXL_20260830_103730005_%04d.png
```

## Dev

Code quality

```bash
uvx ruff check . --fix
uvx ruff format .
```

## License

Distributed with a GNU GENERAL PUBLIC LICENSE; see LICENSE.

```
Copyright (C) Saeed Gholami Shahbandi
```

NOTE: Portions of this code/project were developed with the assistance of
ChatGPT, a product of OpenAI.
