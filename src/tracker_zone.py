"""Track people, count directional crossings, and detect polygon entries."""
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray
import supervision as sv

from .config import Point, Settings


@dataclass(frozen=True)
class ZoneState:
    """Frame-level occupancy and cumulative directional counts."""

    tracked: int
    occupancy: int
    in_count: int
    out_count: int
    entrants: tuple[int, ...]


class ZoneTracker:
    """Keep tracking and zone state isolated to one input stream."""

    def __init__(self, settings: Settings, width: int, height: int, fps: float) -> None:
        def pixel(point: Point) -> tuple[int, int]:
            return round(point[0] * (width - 1)), round(point[1] * (height - 1))

        self.polygon = np.array([pixel(point) for point in settings.polygon], dtype=np.int32)
        self.start, self.end = (pixel(point) for point in settings.line)
        if self.start == self.end or cv2.contourArea(self.polygon) == 0:
            raise ValueError("Zone geometry collapses at this frame resolution.")
        anchors = (sv.Position.BOTTOM_CENTER,)
        self.tracker = sv.ByteTrack(
            frame_rate=max(round(fps), 1),
            track_activation_threshold=settings.activation,
        )
        self.zone = sv.PolygonZone(polygon=self.polygon, triggering_anchors=anchors)
        self.line = sv.LineZone(start=sv.Point(*self.start), end=sv.Point(*self.end),
                                triggering_anchors=anchors)
        self.boxes = sv.BoxAnnotator()
        self.labels = sv.LabelAnnotator()
        self.last_seen: dict[int, tuple[int, bool]] = {}
        self.retention = max(round(fps * 2), 30)

    def update(
        self, image: NDArray[np.uint8], detections: sv.Detections, index: int,
    ) -> tuple[NDArray[np.uint8], ZoneState]:
        """Count crossings and log newly observed or returning zone occupants."""
        tracked = self.tracker.update_with_detections(detections)
        self.line.trigger(tracked)
        inside = self.zone.trigger(tracked)
        ids = tracked.tracker_id if tracked.tracker_id is not None else []
        self.last_seen = {
            key: state for key, state in self.last_seen.items()
            if index - state[0] <= self.retention
        }
        entrants: list[int] = []
        for identifier, present in zip(ids, inside, strict=True):
            key = int(identifier)
            if present and not self.last_seen.get(key, (index, False))[1]:
                entrants.append(key)
            self.last_seen[key] = (index, bool(present))
        state = ZoneState(len(tracked), int(inside.sum()), self.line.in_count,
                          self.line.out_count, tuple(entrants))
        canvas = image.copy()
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [self.polygon], (15, 65, 225))
        cv2.addWeighted(overlay, 0.2, canvas, 0.8, 0, dst=canvas)
        cv2.polylines(canvas, [self.polygon], True, (30, 90, 255), 2)
        cv2.arrowedLine(canvas, self.start, self.end, (235, 220, 20), 2)
        canvas = self.boxes.annotate(canvas, tracked)
        canvas = self.labels.annotate(canvas, tracked, labels=[
            f"#{identifier} {'IN ZONE' if present else 'person'}"
            for identifier, present in zip(ids, inside, strict=True)
        ])
        cv2.rectangle(canvas, (0, 0), (min(canvas.shape[1], 440), 29), (30, 30, 30), -1)
        cv2.putText(canvas, f"In {state.in_count}  Out {state.out_count}  Zone {state.occupancy}",
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1)
        return canvas, state
