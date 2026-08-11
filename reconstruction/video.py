"""Video inspection and deterministic frame sampling."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

FPS_TOLERANCE_FACTOR = 1.001


@dataclass(frozen=True)
class VideoInfo:
    """Basic metadata needed for sampling a video."""

    fps: float
    frame_count: int
    image_size_px: tuple[int, int]


@dataclass(frozen=True)
class SampledFrame:
    """One decoded frame selected from a source video."""

    frame_index: int
    timestamp_s: float
    image: np.ndarray


class IndexedVideoReader:
    """Read individual video frames by source frame index."""

    def __init__(self, path: Path, source_fps: float) -> None:
        if source_fps <= 0:
            raise ValueError("Source FPS must be positive")
        self._source_fps = source_fps
        self._capture = _open_video(path)

    def read(self, frame_index: int) -> SampledFrame:
        """Seek to and decode one source frame."""
        if frame_index < 0:
            raise ValueError("Frame index must be non-negative")
        if not self._capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index):
            raise RuntimeError(f"Could not seek to video frame {frame_index}")

        success, image = self._capture.read()
        if not success:
            raise RuntimeError(f"Could not decode requested video frame {frame_index}")
        return SampledFrame(
            frame_index=frame_index,
            timestamp_s=frame_index / self._source_fps,
            image=image,
        )

    def close(self) -> None:
        """Release the underlying video decoder."""
        self._capture.release()


def inspect_video(path: Path) -> VideoInfo:
    """Read video metadata without decoding the complete video."""
    capture = _open_video(path)
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()

    if fps <= 0:
        raise RuntimeError(f"Could not determine source FPS for {path}")
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Could not determine video resolution for {path}")
    return VideoInfo(fps=fps, frame_count=frame_count, image_size_px=(width, height))


def sample_video(path: Path, sample_fps: float, source_fps: float) -> Iterator[SampledFrame]:
    """Yield source frames nearest to a regular sampling rate."""
    if sample_fps <= 0:
        raise ValueError("Sampling FPS must be positive")
    if sample_fps > source_fps * FPS_TOLERANCE_FACTOR:
        raise ValueError(
            f"Sampling FPS ({sample_fps:g}) cannot exceed source FPS ({source_fps:g})"
        )

    capture = _open_video(path)
    frame_index = 0
    sample_number = 0
    target_index = 0
    try:
        while True:
            success, image = capture.read()
            if not success:
                break

            if frame_index == target_index:
                yield SampledFrame(
                    frame_index=frame_index,
                    timestamp_s=frame_index / source_fps,
                    image=image,
                )
                sample_number += 1
                target_index = int(round(sample_number * source_fps / sample_fps))
                if target_index <= frame_index:
                    target_index = frame_index + 1

            frame_index += 1
    finally:
        capture.release()


def read_video_frames(
    path: Path,
    frame_indices: Iterable[int],
    source_fps: float,
) -> Iterator[SampledFrame]:
    """Yield selected source frames by index while decoding the video only once."""
    indices = tuple(int(index) for index in frame_indices)
    if not indices:
        return
    if source_fps <= 0:
        raise ValueError("Source FPS must be positive")
    if any(index < 0 for index in indices):
        raise ValueError("Frame indices must be non-negative")
    if any(indices[index] <= indices[index - 1] for index in range(1, len(indices))):
        raise ValueError("Frame indices must be strictly increasing")

    capture = _open_video(path)
    requested_index = 0
    frame_index = 0
    try:
        while requested_index < len(indices):
            success, image = capture.read()
            if not success:
                missing_index = indices[requested_index]
                raise RuntimeError(f"Could not decode requested video frame {missing_index}")

            target_index = indices[requested_index]
            if frame_index == target_index:
                yield SampledFrame(
                    frame_index=frame_index,
                    timestamp_s=frame_index / source_fps,
                    image=image,
                )
                requested_index += 1

            frame_index += 1
    finally:
        capture.release()


def _open_video(path: Path) -> cv2.VideoCapture:
    """Open a video and fail early when OpenCV cannot decode it."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise FileNotFoundError(f"Could not open video: {path}")
    return capture
