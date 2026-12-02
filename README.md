# Smart Zone CV Pipeline

A local computer vision portfolio project for monitoring pedestrian flow and restricted areas in recorded footage. The Streamlit dashboard shows annotated frames and counts as processing runs. Each restricted-zone entry is stored in SQLite with an evidence image.

## Architecture

```mermaid
flowchart LR
    A[Uploaded or sample video] --> B[OpenCV decode]
    B --> C[YOLO11n on CPU]
    C --> D[Supervision ByteTrack]
    D --> E[LineZone and PolygonZone]
    E --> F[Streamlit preview and metrics]
    E --> G[FFmpeg H.264 MP4]
    E --> H[SQLite and JPEG evidence]
    I[Synthetic ground truth] --> D
```

## Run on Windows

Use 64-bit Python 3.14.3 to match the benchmark environment.

```powershell
cd smart-zone-cv-pipeline
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

On Linux or macOS, use `python3.14 -m venv .venv` and replace the executable above with `.venv/bin/python`. The `imageio-ffmpeg` wheel supplies the local encoder on supported platforms. To use an existing FFmpeg build with `libx264`, set `IMAGEIO_FFMPEG_EXE` to its executable path. Use a dedicated environment because Ultralytics and the headless OpenCV package share the `cv2` namespace.

Select **Sample video**, choose a backend, and click **Process video**. The first run downloads OpenCV's [vtest.avi](https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi) to the local cache at `data/sample_pedestrians.avi`. You can also run `python -m src.download_sample` inside the virtual environment to fetch it ahead of time. Ultralytics downloads a YOLO11n checkpoint when one is needed, and ONNX Runtime mode exports it locally. Processing runs on the local CPU.

### Run without internet

Install packages from a prepared wheelhouse on an air-gapped computer or prepare the virtual environment before disconnecting. Copy a trusted `yolo11n.pt` to `data/` for real inference. You can also copy a compatible `yolo11n.onnx` into `data/`. Enable **Offline mode** to use local assets. When the real demo clip is unavailable, the app generates a synthetic clip and feeds its known boxes through ByteTrack, both zones, SQLite, JPEG capture, and H.264 encoding. The dashboard labels that run as synthetic. To use YOLO on real footage offline, upload a clip or copy the public video into `data/`.

```powershell
.\.venv\Scripts\python.exe -m src.download_sample
.\.venv\Scripts\python.exe -m src.download_sample --offline
```

### Geometry and events

Edit `src/config.py` for each fixed viewpoint. Coordinates are fractions of the image dimensions. The orange polygon uses the bottom-center of each tracked box. The cyan line is directional and counts crossings within its endpoints. Reversing the endpoints swaps **In** and **Out**. These totals count crossing events and can include the same person more than once.

A track first observed inside the polygon produces an entry. A visible exit followed by re-entry produces another. Short missed detections preserve the last known zone state. A new tracker ID after occlusion can produce a new entry. Each event includes the run ID, track ID, zero-based frame index, estimated video time, UTC recording time, and local snapshot path. H.264 output is silent and preserves the source's nominal frame rate. The live FPS depends on the machine and clip.

## CPU benchmark

```powershell
.\.venv\Scripts\python.exe -m src.download_sample
.\.venv\Scripts\python.exe -m src.benchmark --source data/sample_pedestrians.avi --frames 30 --warmup 5
.\.venv\Scripts\python.exe -m src.benchmark --offline --source data/sample_pedestrians.avi --onnx data/yolo11n.onnx
```

The benchmark uses the same decoded frames, 640×640 inference input, and confidence and IoU thresholds for both backends. Warm-ups and model export are outside the timed region. Latency includes preprocessing, inference, NMS, and detection conversion. FPS is 1,000 divided by mean latency in milliseconds. Dashboard FPS additionally reflects decoding, tracking, logging, encoding, and preview overhead.

| Backend | Mean latency (ms) | P95 latency (ms) | FPS |
| --- | ---: | ---: | ---: |
| PyTorch CPU | 42.36 | 45.28 | 23.61 |
| ONNX Runtime CPU | 33.91 | 35.34 | 29.49 |

The reference run used Windows 11, an Intel Core i7-11700, Python 3.14.3, PyTorch 2.15.0 CPU, and ONNX Runtime 1.32.0. It used pretrained YOLO11n, the first 30 frames of OpenCV's public clip, and five warm-up calls per backend. ONNX Runtime reduced P95 latency by 22.0% in this run.

A repeat check on the same machine and clip measured 48.14 ms P95 for PyTorch and 37.65 ms P95 for ONNX Runtime, at 28.06 detector FPS for ONNX Runtime. Use each run's measurements as a pair when comparing the backends.

To benchmark another clip, pass `--source path/to/clip.mp4`. A supplied ONNX file should be a trusted YOLO11 detect export at the configured input size with standard Ultralytics metadata. See [Ultralytics ONNX export](https://docs.ultralytics.com/integrations/onnx) and [Supervision LineZone](https://supervision.roboflow.com/latest/detection/tools/line_zone/).

## Counting evaluation

The reference end-to-end ONNX run processed all 795 sample frames at 21.59 processing FPS and reported 16 in crossings, 18 out crossings, and 41 polygon entry records with JPEG evidence. These are tracker outputs. The offline synthetic clip provides a deterministic check of the tracking and event logic with known boxes. It has one in crossing, one out crossing, and two polygon entries. This check supplies boxes directly to the tracker.

### Manual pilot on the real clip

The pilot sampled two 10-second windows, frames 200–299 and 400–499 inclusive, at 10 FPS. The manual labels were made from raw video before comparing predictions. Events were matched one to one by type and window, within ±5 frames. This review covers 200 of 795 frames.

| Event | Clear manual labels | ONNX predictions | Clear matches |
| --- | ---: | ---: | ---: |
| In crossing | 1 | 1 | 1 |
| Out crossing | 5 | 5 | 5 |
| Polygon entry | 6 | 8 | 6 |

The line totals agreed in both directions. The polygon had one additional prediction at an uncertain boundary touch (frame 249) and one unmatched re-trigger for the same track (frame 462) after its entry at frame 453. All 12 clear labels were matched. This pilot describes the two reviewed windows only. The full clip has no complete manual ground truth.

Run the scorer on the committed annotations and detector trace:

```powershell
.\.venv\Scripts\python.exe -m evaluation.score_events evaluation/pilot-manual-events.csv evaluation/pilot-pipeline-events.csv
```

The [evaluation notes](evaluation/README.md) describe the source clip, labeling rules, and how to regenerate the detector trace locally.

### Extend the evaluation

For a real-video accuracy check, label events in the raw clip using the bottom-center anchor and the geometry in `src/config.py`. Count only crossings between the line endpoints. With the default downward line, left-to-right motion counts as in and right-to-left motion as out. Count first appearance inside the polygon as an entry, as well as re-entry after a visible exit. Record the frame, direction or event type, and any uncertain intervals caused by occlusion or borderline anchors. Compare totals per event type and, when frame-level predictions are available, match events one-to-one by type within a declared frame tolerance. Absolute count error is `abs(predicted - annotated)`. Report percentages only for nonzero annotation totals. Match-level results help identify missed and duplicate events that can cancel out in aggregate counts.

Run the local smoke checks with `python -m unittest discover -s tests -v`. They cover rendering the Streamlit dashboard and the offline synthetic path, including counts, SQLite records, JPEG evidence, and H.264 decoding.

## Local files

| Path | Contents |
| --- | --- |
| `data/events.sqlite3` | Restricted-zone entry history |
| `data/processed/` | Annotated H.264 videos |
| `evidence/` | JPEG evidence referenced by the event history |
| `data/` | Cached sample media and model assets |

