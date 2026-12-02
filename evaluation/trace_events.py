"""Record the detector and zone tracker's frame-level events from an ONNX export."""
from argparse import ArgumentParser
import csv
from math import isfinite
from pathlib import Path

import cv2

from src.config import Settings
from src.detector import Detector
from src.tracker_zone import ZoneTracker


def trace(source: Path, weights: Path, destination: Path) -> None:
    settings = Settings()
    detector = Detector(weights, settings)
    capture = cv2.VideoCapture(str(source))
    try:
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Cannot decode video: {source}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not isfinite(fps) or fps <= 0:
            fps = 25.0
        height, width = frame.shape[:2]
        tracker = ZoneTracker(settings, width, height, fps)
        previous_in = previous_out = index = 0

        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(("kind", "frame", "track_id"))
            while ok:
                _, state = tracker.update(frame, detector.detect(frame), index)
                for _ in range(state.in_count - previous_in):
                    writer.writerow(("in", index, ""))
                for _ in range(state.out_count - previous_out):
                    writer.writerow(("out", index, ""))
                for track_id in state.entrants:
                    writer.writerow(("zone_entry", index, track_id))
                previous_in, previous_out = state.in_count, state.out_count
                index += 1
                ok, frame = capture.read()
    finally:
        capture.release()


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    trace(args.source, args.weights, args.out)


if __name__ == "__main__":
    main()
