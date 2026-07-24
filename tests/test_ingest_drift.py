from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


ARTIFACT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ARTIFACT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


class FakeDetector:
    def detect_frames(self, frames):
        rows = []
        for index, _frame in enumerate(frames):
            rows.append(
                [
                    {
                        "track_id": 7,
                        "class_name": "truck",
                        "confidence": 0.9,
                        "bbox": [index, 2, index + 4, 8],
                        "color": "red",
                        "action": "turn_left",
                    }
                ]
            )
        return rows


class FakeEncoder:
    dimension = 3

    def encode_images(self, images):
        return [np.array([1.0, float(index), 0.0], dtype=np.float32) for index, _ in enumerate(images)]

    def encode_text(self, text):
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)


class IngestAndDriftTests(unittest.TestCase):
    def test_sketch_builder_opens_the_frame_to_sketch_computation(self) -> None:
        from vicola.ingest import SketchBuilder

        frames = [np.full((8, 8, 3), index, dtype=np.uint8) for index in range(8)]
        builder = SketchBuilder(FakeDetector(), FakeEncoder(), chunk_seconds=2.0, max_keyframes=3)

        sketches = builder.build_frames("camera-a", frames, fps=2.0)

        self.assertEqual(len(sketches), 2)
        self.assertEqual(sketches[0].keyframe_ids[0], 0)
        self.assertIn("truck", sketches[0].object_tags)
        self.assertIn("turn_left", sketches[0].action_tags)
        self.assertIn("red", sketches[0].color_tags)
        self.assertEqual(sketches[0].object_counts, {"truck": 1})
        self.assertEqual(sketches[0].trajectories[0]["track_id"], 7)

    def test_drift_refresh_rebuilds_only_the_selected_interval(self) -> None:
        from vicola import ChunkSketch, DriftEvent, InMemorySketchStore
        from vicola.drift import DriftDetector, DriftRefreshCoordinator

        def sketch(chunk_id, start, end, score):
            return ChunkSketch(
                video_id="camera-a",
                chunk_id=chunk_id,
                start_ts=start,
                end_ts=end,
                embedding=[score, 1.0 - score],
            )

        store = InMemorySketchStore(
            [sketch(0, 0.0, 4.0, 1.0), sketch(1, 4.0, 8.0, 0.5), sketch(2, 8.0, 12.0, 0.2)]
        )
        calls = []

        def rebuild(video_id, start_ts, end_ts):
            calls.append((video_id, start_ts, end_ts))
            return [sketch(1, 4.0, 8.0, 0.9)]

        detector = DriftDetector(refresh_event_count=2, refresh_window_seconds=4.0)
        coordinator = DriftRefreshCoordinator(store, detector, rebuild)
        decisions = coordinator.process(
            [
                DriftEvent("camera-a", 5.0, "truck", 1.2, 1.0, "soft"),
                DriftEvent("camera-a", 6.0, "truck", 1.7, 1.0, "hard"),
            ]
        )

        self.assertEqual(len(decisions), 1)
        self.assertTrue(decisions[0].should_refresh)
        self.assertEqual(calls, [("camera-a", 4.0, 8.0)])
        self.assertEqual([item.chunk_id for item in store.all()], [0, 1, 2])
        np.testing.assert_allclose(store.all()[1].embedding, [0.9, 0.1])


if __name__ == "__main__":
    unittest.main()
