"""Decode, infer, track and encode a video with bounded frame memory."""
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import subprocess
from tempfile import TemporaryFile
from time import perf_counter
from typing import Callable
from uuid import uuid4

import cv2
import imageio_ffmpeg
import numpy as np
from numpy.typing import NDArray
import supervision as sv

from .config import Settings
from .event_store import EventStore
from .tracker_zone import ZoneTracker

Frame = NDArray[np.uint8]
Detect = Callable[[Frame, int], sv.Detections]


@dataclass(frozen=True)
class Summary:
    """Cumulative run metrics as of the most recently processed frame."""

    run_id: str
    frames: int
    total_frames: int
    in_count: int
    out_count: int
    occupancy: int
    peak_occupancy: int
    entries: int
    fps: float


def process_video(
    source: Path, output: Path, detect: Detect, settings: Settings, store: EventStore,
    on_frame: Callable[[Frame, Summary], None] | None = None,
) -> Summary:
    """Stream frames to FFmpeg and publish the MP4 only on successful encoding."""
    if source.resolve() == output.resolve() or output.suffix.lower() != ".mp4":
        raise ValueError("Choose an MP4 output path distinct from the input.")
    output.parent.mkdir(parents=True, exist_ok=True)
    run_id = uuid4().hex
    staged = output.with_name(f".{run_id}.mp4")
    capture = cv2.VideoCapture(str(source))
    try:
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Cannot decode video: {source.name}")
        height, width = frame.shape[:2]
        source_fps = capture.get(cv2.CAP_PROP_FPS)
        if not isfinite(source_fps) or source_fps <= 0:
            source_fps = 25.0
        reported_frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        total = max(0, int(reported_frames)) if isfinite(reported_frames) else 0
        tracker = ZoneTracker(settings, width, height, source_fps)
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
            "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
            "-r", str(source_fps), "-i", "pipe:0", "-an", "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset",
            "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(staged),
        ]
        started = perf_counter()
        index = entries = peak = 0
        with TemporaryFile() as errors:
            encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
            try:
                assert encoder.stdin is not None
                while ok:
                    annotated, state = tracker.update(frame, detect(frame, index), index)
                    encoder.stdin.write(annotated.tobytes())
                    for track_id in state.entrants:
                        store.record(run_id, track_id, index, index / source_fps, annotated)
                    entries += len(state.entrants)
                    peak = max(peak, state.occupancy)
                    index += 1
                    summary = Summary(run_id, index, total, state.in_count, state.out_count,
                                      state.occupancy, peak, entries,
                                      index / max(perf_counter() - started, 1e-9))
                    if on_frame is not None:
                        on_frame(annotated, summary)
                    ok, frame = capture.read()
                encoder.stdin.close()
                if encoder.wait() != 0:
                    raise BrokenPipeError("FFmpeg exited unsuccessfully.")
            except BrokenPipeError as exc:
                encoder.wait()
                errors.seek(0)
                detail = errors.read().decode(errors="replace").strip()
                raise OSError(f"H.264 encoding failed: {detail or exc}") from exc
            finally:
                if encoder.poll() is None:
                    encoder.kill()
                    encoder.wait()
                if encoder.stdin is not None and not encoder.stdin.closed:
                    try:
                        encoder.stdin.close()
                    except BrokenPipeError:
                        pass
        staged.replace(output)
        return summary
    finally:
        capture.release()
        staged.unlink(missing_ok=True)
