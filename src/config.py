"""Paths and validated pipeline settings."""
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SAMPLE = DATA / "sample_pedestrians.avi"
FALLBACK = DATA / "synthetic_pedestrians.avi"
WEIGHTS = DATA / "yolo11n.pt"
DATABASE = DATA / "events.sqlite3"
EVIDENCE = ROOT / "evidence"
UPLOADS = DATA / "uploads"
VIDEOS = DATA / "processed"

Coordinate = Annotated[float, Field(ge=0, le=1)]
Point = tuple[Coordinate, Coordinate]


class Settings(BaseModel):
    """Geometry is expressed as fractions of frame width and height."""

    model_config = ConfigDict(frozen=True)
    confidence: float = Field(0.15, gt=0, lt=1)
    activation: float = Field(0.25, gt=0, lt=1)
    iou: float = Field(0.45, gt=0, lt=1)
    image_size: int = Field(640, ge=32, multiple_of=32)
    polygon: tuple[Point, ...] = Field(
        ((0.42, 0.46), (0.75, 0.46), (0.82, 0.93), (0.37, 0.93)),
        min_length=3,
    )
    line: tuple[Point, Point] = ((0.51, 0.35), (0.51, 0.95))

    @model_validator(mode="after")
    def validate_thresholds_and_line(self) -> "Settings":
        if self.confidence > self.activation:
            raise ValueError("Detection confidence must be at or below tracker activation.")
        if self.line[0] == self.line[1]:
            raise ValueError("The counting line needs two distinct points.")
        return self
