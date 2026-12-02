"""Common YOLO11 inference path for PyTorch and ONNX Runtime."""
from __future__ import annotations

import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from threading import Lock
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
import supervision as sv

from .config import DATA, Settings, WEIGHTS

if TYPE_CHECKING:
    from ultralytics import YOLO

_MODEL_SETUP_LOCK = Lock()


def _ultralytics() -> type[YOLO]:
    """Disable Ultralytics telemetry and runtime package installation."""
    os.environ.setdefault("YOLO_CONFIG_DIR", str(DATA / "ultralytics"))
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    from ultralytics import YOLO, settings

    if settings["sync"]:
        settings.update({"sync": False})
    return YOLO


def export_onnx(weights: Path = WEIGHTS, image_size: int = 640) -> Path:
    """Export a local checkpoint as fixed-size FP32 ONNX without embedded NMS."""
    if not weights.is_file():
        raise FileNotFoundError(f"Checkpoint missing: {weights}")
    output = weights.with_suffix(".onnx")
    with _MODEL_SETUP_LOCK, TemporaryDirectory(dir=weights.resolve().parent) as scratch:
        staged_weights = Path(scratch) / weights.name
        copyfile(weights, staged_weights)
        model = _ultralytics()(str(staged_weights), task="detect")
        temporary = Path(model.export(format="onnx", imgsz=image_size, dynamic=False,
                                      simplify=False, nms=False, opset=17, device="cpu"))
        temporary.replace(output)
    return output


class Detector:
    """Run COCO person detection on CPU for both supported formats."""

    def __init__(
        self, weights: Path, settings: Settings, *, allow_download: bool = False,
    ) -> None:
        if weights.suffix.lower() not in {".pt", ".onnx"}:
            raise ValueError("Choose a YOLO11 .pt checkpoint or a YOLO11 detection .onnx.")
        self.weights = weights
        self.settings = settings
        with _MODEL_SETUP_LOCK:
            if not weights.is_file():
                if not allow_download or weights.resolve() != WEIGHTS.resolve():
                    raise FileNotFoundError(f"Local model missing: {weights}")
                weights.parent.mkdir(parents=True, exist_ok=True)
            self.model = _ultralytics()(str(weights.resolve()), task="detect")

    def detect(self, frame: NDArray[np.uint8]) -> sv.Detections:
        """Infer on a BGR frame and return person boxes in source pixels."""
        results = self.model.predict(
            source=frame, device="cpu", imgsz=self.settings.image_size,
            conf=self.settings.confidence, iou=self.settings.iou,
            classes=[0], rect=False, verbose=False,
        )
        return sv.Detections.from_ultralytics(results[0])
