"""Streamlit dashboard for local people counting and zone monitoring."""
import os
from pathlib import Path
from time import perf_counter
from uuid import uuid4

os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

import pandas as pd
import streamlit as st
from supervision import Detections

from src.config import DATABASE, EVIDENCE, FALLBACK, UPLOADS, VIDEOS, WEIGHTS, Settings
from src.detector import Detector, export_onnx
from src.download_sample import prepare_sample, simulated_detections
from src.event_store import EventStore
from src.video_processor import Frame, Summary, process_video


def main() -> None:
    """Render the dashboard and process one locally selected video at a time."""
    st.set_page_config(page_title="Smart Zone Monitor", layout="wide")
    st.title("Smart Zone Monitor")
    source_choice = st.sidebar.radio("Video source", ("Sample video", "Upload video"))
    offline = st.sidebar.checkbox("Offline mode", value=False,
                                  help="Use cached assets or the synthetic demo.")
    backend = st.sidebar.selectbox("Inference backend", ("PyTorch", "ONNX Runtime"))
    model_override = st.sidebar.text_input(
        "Local ONNX path", help="Leave blank to export the default YOLO11n model.",
        disabled=backend != "ONNX Runtime",
    )
    upload = st.file_uploader("Choose a video", type=["mp4", "avi", "mov", "mkv"]) \
        if source_choice == "Upload video" else None
    left, right = st.columns([2, 1])
    preview = left.empty()
    status = right.empty()
    columns = right.columns(2)
    metrics = [column.empty() for column in columns] + [
        column.empty() for column in right.columns(2)
    ] + [column.empty() for column in right.columns(2)]

    def show(summary: Summary) -> None:
        values = (
            ("In", summary.in_count), ("Out", summary.out_count),
            ("In restricted zone", summary.occupancy), ("Peak occupancy", summary.peak_occupancy),
            ("Entry events", summary.entries), ("Processing FPS", f"{summary.fps:.1f}"),
        )
        for slot, (name, value) in zip(metrics, values, strict=True):
            slot.metric(name, value)

    if st.button("Process video", type="primary",
                 disabled=source_choice == "Upload video" and upload is None):
        staged_upload: Path | None = None
        st.session_state.pop("result", None)
        try:
            settings = Settings()
            store = EventStore(DATABASE, EVIDENCE)
            with st.spinner("Preparing video and model"):
                if upload is None:
                    source = prepare_sample(allow_download=not offline)
                else:
                    UPLOADS.mkdir(parents=True, exist_ok=True)
                    staged_upload = UPLOADS / f"{uuid4().hex}{Path(upload.name).suffix.lower()}"
                    staged_upload.write_bytes(upload.getbuffer())
                    source = staged_upload

                if source == FALLBACK:
                    detect = simulated_detections
                    left.info("Synthetic demo uses generated boxes and bypasses YOLO inference.")
                else:
                    if backend == "PyTorch":
                        model = Detector(WEIGHTS, settings, allow_download=not offline)
                    else:
                        path = Path(model_override).expanduser() if model_override else WEIGHTS.with_suffix(".onnx")
                        if not model_override and not path.is_file():
                            Detector(WEIGHTS, settings, allow_download=not offline)
                            path = export_onnx(WEIGHTS)
                        model = Detector(path, settings)

                    def detect(frame: Frame, index: int) -> Detections:
                        return model.detect(frame)

            output = VIDEOS / f"{uuid4().hex}.mp4"
            displayed_at = 0.0

            def update(frame: Frame, summary: Summary) -> None:
                nonlocal displayed_at
                now = perf_counter()
                if now - displayed_at < 0.2:
                    return
                preview.image(frame, channels="BGR")
                show(summary)
                count = str(summary.frames)
                if summary.total_frames >= summary.frames:
                    count += f" / {summary.total_frames}"
                status.caption(f"Frames processed · {count}")
                displayed_at = now

            summary = process_video(source, output, detect, settings, store, update)
            st.session_state.result = (output, summary, source == FALLBACK)
        except Exception as exc:
            st.error(f"Processing failed · {exc}")
        finally:
            if staged_upload is not None:
                staged_upload.unlink(missing_ok=True)

    current_run = None
    if result := st.session_state.get("result"):
        output, summary, synthetic = result
        current_run = summary.run_id
        show(summary)
        status.caption(f"Completed · {summary.frames} frames")
        preview.video(str(output))
        left.caption(f"Saved locally · {output.name}" + (" · Synthetic demo" if synthetic else ""))
    st.subheader("Restricted-zone entries")
    all_runs = st.checkbox("Show all runs", value=current_run is None)
    if DATABASE.exists():
        try:
            events = EventStore(DATABASE, EVIDENCE).list_events(None if all_runs else current_run)
            if events:
                st.dataframe(pd.DataFrame(events), hide_index=True)
                index = st.selectbox(
                    "Evidence snapshot", range(len(events)), index=None,
                    format_func=lambda i: (
                        f"Run {events[i]['run_id'][:8]} · ID {events[i]['track_id']} "
                        f"· {events[i]['video_seconds']:.2f}s"
                    ),
                )
                if index is not None:
                    snapshot = Path(events[index]["snapshot"])
                    if snapshot.is_file():
                        st.image(str(snapshot), width=640)
                    else:
                        st.warning("This snapshot is no longer on disk.")
            else:
                st.caption("No entries recorded.")
        except Exception as exc:
            st.error(f"Could not read the event store · {exc}")
    else:
        st.caption("No entries recorded.")


if __name__ == "__main__":
    main()
