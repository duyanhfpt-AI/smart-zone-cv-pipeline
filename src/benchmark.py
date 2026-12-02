"""Benchmark equivalent CPU detector calls on the same decoded frames."""
from argparse import ArgumentParser
from pathlib import Path
from platform import machine, platform
from time import perf_counter_ns

import cv2
import numpy as np
from numpy.typing import NDArray
import pandas as pd

from .config import FALLBACK, WEIGHTS, Settings
from .detector import Detector, export_onnx
from .download_sample import prepare_sample


def load_frames(source: Path, count: int) -> list[NDArray[np.uint8]]:
    """Predecode up to count frames to exclude decoding from the benchmark."""
    frames: list[NDArray[np.uint8]] = []
    capture = cv2.VideoCapture(str(source))
    try:
        for _ in range(count):
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        capture.release()
    if not frames:
        raise ValueError(f"No decodable frames in {source}")
    return frames


def main() -> None:
    """Print mean latency, p95 latency and detector throughput for both backends."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--pt", type=Path, default=WEIGHTS)
    parser.add_argument("--onnx", type=Path)
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.frames < 1 or args.warmup < 0:
        parser.error("Use positive --frames and nonnegative --warmup.")
    settings = Settings(image_size=args.imgsz)
    source = args.source or prepare_sample(allow_download=not args.offline)
    frames = load_frames(source, args.frames)
    if source == FALLBACK:
        print("Using synthetic frames. Real models run, but accuracy is not measured.")
    torch_detector = Detector(args.pt, settings, allow_download=not args.offline)
    model_path = args.onnx or export_onnx(args.pt, settings.image_size)
    rows: list[dict[str, str | int | float]] = []
    for name, detector in (
        ("PyTorch", torch_detector), ("ONNX Runtime", Detector(model_path, settings)),
    ):
        for index in range(args.warmup):
            detector.detect(frames[index % len(frames)])
        timings = []
        for frame in frames:
            start = perf_counter_ns()
            detector.detect(frame)
            timings.append((perf_counter_ns() - start) / 1e6)
        mean = float(np.mean(timings))
        rows.append({"Backend": name, "Frames": len(timings), "Mean ms": mean,
                     "P95 ms": float(np.percentile(timings, 95)), "FPS": 1000 / mean})
    print(f"{platform()} ({machine()}) | CPU | {settings.image_size}px | {source.name}")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
