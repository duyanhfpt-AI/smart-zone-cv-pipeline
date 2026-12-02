# Counting evaluation pilot

The sample has 795 frames at 10 FPS and a 768 × 576 resolution. A single reviewer labeled two 10-second windows, frames 200–299 and 400–499 inclusive, from raw frames before seeing detector results. The windows were selected for clearer visibility. An initial pass used every fifth frame, with every second frame inspected around candidate events. The full clip ran through YOLO11n ONNX and ByteTrack with default settings so the tracker carried its state into both windows.

| Event | Clear manual labels | Pipeline events | Matched | Missed | Unmatched predictions | Ambiguous |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| In | 1 | 1 | 1 | 0 | 0 | 0 |
| Out | 5 | 5 | 5 | 0 | 0 | 0 |
| Restricted-zone entry | 6 | 8 | 6 | 0 | 1 | 1 |

Matching is one to one within each window, for the same event class and within ±5 frames (0.5 s). A remaining prediction may match the pre-recorded uncertainty flag and is then counted separately. These results describe 20 seconds of one video. Full-clip accuracy requires complete labels and ideally a second reviewer to resolve borderline cases.

- **Direction:** In is left to right across the finite vertical segment from (391, 201) to (391, 546). Out is right to left. Track the approximate bottom-center of each person's visible bounding box.
- **Entry:** A continuous person trajectory moves into the polygon at [(322, 264), (575, 264), (629, 535), (284, 535)], or a person is first seen clearly inside it. The same person can enter again after a genuine exit.
- **Uncertainty:** The prediction at frame 249 coincides with an uncertain touch of the top edge. The unmatched prediction at 462 retriggered track 21, which already registered at frame 453. The track's bottom-center anchor jumped from y=275 at frame 459 to y=249–248 at frames 460–461, above the y=264 boundary, then back to y=290 at frame 462. The pedestrian appeared to remain inside while another person passed in front.

## Reproduce

From the project root, download the sample and supply a trusted YOLO11n detect export. Commands below assume the evaluation scripts and CSV files are in the `evaluation/` directory.

```powershell
python -m src.download_sample
python -m evaluation.trace_events --source data/sample_pedestrians.avi --weights data/yolo11n.onnx --out data/pilot-predictions.csv
python -m evaluation.score_events evaluation/pilot-manual-events.csv data/pilot-predictions.csv
```

The generation run used Python 3.14.3, OpenCV 5.1.0, Supervision 0.30.9, Ultralytics 8.4.223 and ONNX Runtime 1.32.0 on CPU. The reference sample SHA-256 is `45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf`. `pilot-pipeline-events.csv` contains the observed trace for the full clip. For line events the trace records the counter increment as a frame and leaves the tracking ID blank.


