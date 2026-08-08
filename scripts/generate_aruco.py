#!/usr/bin/env python3
"""Generate all markers from OpenCV's predefined ArUco dictionaries."""

from pathlib import Path

import cv2


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "assets" / "aruco"
MARKER_SIZE_PX = 512
BORDER_BITS = 1


# OpenCV also exposes AprilTag dictionaries through cv2.aruco. This script
# generates the available predefined ArUco dictionaries, excluding AprilTag.
def predefined_dictionaries() -> list[tuple[str, int]]:
    dictionaries = []
    for name in dir(cv2.aruco):
        if not name.startswith("DICT_") or name.startswith("DICT_APRILTAG"):
            continue
        value = getattr(cv2.aruco, name)
        if isinstance(value, int):
            dictionaries.append((name, value))
    return sorted(dictionaries)


def generate_marker(dictionary, marker_id: int):
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(
            dictionary,
            marker_id,
            MARKER_SIZE_PX,
            borderBits=BORDER_BITS,
        )

    # Compatibility with older OpenCV releases.
    image = None
    return cv2.aruco.drawMarker(
        dictionary,
        marker_id,
        MARKER_SIZE_PX,
        image,
        BORDER_BITS,
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total = 0
    for dictionary_name, dictionary_id in predefined_dictionaries():
        dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
        marker_count = dictionary.bytesList.shape[0]
        dictionary_dir = OUTPUT_DIR / dictionary_name
        dictionary_dir.mkdir(parents=True, exist_ok=True)

        print(f"{dictionary_name}: {marker_count} markers")
        for marker_id in range(marker_count):
            marker = generate_marker(dictionary, marker_id)
            output_path = dictionary_dir / f"{marker_id:04d}.png"
            if not cv2.imwrite(str(output_path), marker):
                raise RuntimeError(f"Failed to write {output_path}")
            total += 1

    print(f"Generated {total} markers in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
