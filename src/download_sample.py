"""Fetch the OpenCV demo clip or generate a deterministic offline simulation."""
from argparse import ArgumentParser
from math import sin
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import cv2
import numpy as np
from numpy.typing import NDArray
import supervision as sv

from .config import FALLBACK, SAMPLE

URL = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi"
WIDTH, HEIGHT, FPS, FRAMES = 640, 480, 24, 192


def synthetic_boxes(frame: int) -> list[tuple[int, int, int, int]]:
    """Return ground-truth boxes for the generated clip."""
    centers = ((75 + 2 * frame, 385), (565 - 2 * frame, 315))
    return [(x - 16, y - 89, x + 16, y) for x, y in centers]


def simulated_detections(frame: NDArray[np.uint8], index: int) -> sv.Detections:
    """Feed ground-truth boxes into ByteTrack without a model."""
    return sv.Detections(
        xyxy=np.array(synthetic_boxes(index), dtype=np.float32),
        confidence=np.full(2, 0.99, dtype=np.float32),
        class_id=np.zeros(2, dtype=int),
    )


def readable(path: Path) -> bool:
    """Check that OpenCV can decode at least one frame."""
    if not path.is_file():
        return False
    capture = cv2.VideoCapture(str(path))
    try:
        return bool(capture.read()[0])
    finally:
        capture.release()


def _generate(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"),
                             FPS, (WIDTH, HEIGHT))
    try:
        if not writer.isOpened():
            raise OSError("OpenCV could not initialize MJPEG output.")
        for index in range(FRAMES):
            image = np.full((HEIGHT, WIDTH, 3), (53, 47, 41), dtype=np.uint8)
            cv2.putText(image, "SYNTHETIC TRACKING DEMO", (24, 46),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (220, 220, 220), 2)
            for left, top, right, foot in synthetic_boxes(index):
                x = (left + right) // 2
                stride = round(13 * sin(index / 4))
                color = (225, 220, 190)
                cv2.circle(image, (x, top + 9), 9, color, -1)
                cv2.line(image, (x, top + 20), (x, foot - 30), color, 12)
                cv2.line(image, (x - 13, top + 43), (x + 13, top + 34), color, 5)
                for offset in (stride, -stride):
                    cv2.line(image, (x, foot - 30), (x + offset, foot), color, 5)
            writer.write(image)
    finally:
        writer.release()


def prepare_sample(*, allow_download: bool = True) -> Path:
    """Use cached media, fetch the public clip, or generate the fallback."""
    SAMPLE.parent.mkdir(parents=True, exist_ok=True)
    if readable(SAMPLE):
        return SAMPLE
    if allow_download:
        try:
            with NamedTemporaryFile(dir=SAMPLE.parent, suffix=".avi", delete=False) as file:
                staged = Path(file.name)
            try:
                with urlopen(URL, timeout=8) as response, staged.open("wb") as output:
                    copyfileobj(response, output)
                if not readable(staged):
                    raise OSError("Downloaded sample could not be decoded.")
                staged.replace(SAMPLE)
                return SAMPLE
            finally:
                staged.unlink(missing_ok=True)
        except OSError:
            pass
    if not readable(FALLBACK):
        with NamedTemporaryFile(dir=FALLBACK.parent, suffix=".avi", delete=False) as file:
            staged = Path(file.name)
        try:
            _generate(staged)
            if not readable(staged):
                raise OSError("Generated sample could not be decoded.")
            staged.replace(FALLBACK)
        finally:
            staged.unlink(missing_ok=True)
    return FALLBACK


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    print(prepare_sample(allow_download=not args.offline))
