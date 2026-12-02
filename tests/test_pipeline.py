import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

class Pipeline(unittest.TestCase):
    def test_offline_pipeline(self):
        import imageio_ffmpeg
        from src.config import Settings
        from src.download_sample import _generate, simulated_detections
        from src.event_store import EventStore
        from src.video_processor import process_video

        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "input.avi"
            output = root / "output.mp4"
            _generate(video)
            store = EventStore(root / "db.sqlite3", root / "evidence")
            run = process_video(video, output, simulated_detections, Settings(), store)
            self.assertEqual(run.frames, 192)
            self.assertEqual((run.in_count, run.out_count), (1, 1))
            self.assertEqual(run.entries, 2)
            self.assertEqual(run.peak_occupancy, 2)
            events = store.list_events(run.run_id)
            self.assertEqual(len(events), 2)
            self.assertTrue(all(Path(event['snapshot']).is_file() for event in events))
            decoded = subprocess.run(
                [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-i', str(output),
                 '-f', 'null', '-'], capture_output=True, check=True
            )
            self.assertIn(b'Video: h264', decoded.stderr)

    def test_dashboard(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(Path("app.py").resolve())).run(timeout=25)
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "Smart Zone Monitor")

