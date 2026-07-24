from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


ARTIFACT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ARTIFACT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


class ExpandedContractTests(unittest.TestCase):
    def test_config_and_sketch_contracts_cover_real_ingest(self) -> None:
        from vicola import ChunkSketch, PipelineConfig

        config = PipelineConfig.from_mapping(
            {
                "models": {"yolo_model": "detector.pt"},
                "runtime": {"chunk_seconds": 2.0, "device": "cpu"},
                "vlm": {"model": "review-model"},
            }
        )
        sketch = ChunkSketch(
            video_id="camera-a",
            chunk_id=2,
            start_ts=4.0,
            end_ts=6.0,
            embedding=np.array([0.6, 0.8], dtype=np.float32),
            keyframe_ids=[20, 25],
            object_tags=["truck"],
            action_tags=["turn_left"],
            color_tags=["red"],
            object_counts={"truck": 1},
            motion={"score": 0.7, "direction": "right"},
            trajectories=[{"track_id": 3, "class_name": "truck"}],
        )

        restored = ChunkSketch.from_dict(sketch.to_dict())

        self.assertEqual(config.models.yolo_model, "detector.pt")
        self.assertEqual(config.runtime.chunk_seconds, 2.0)
        self.assertEqual(restored.keyframe_ids, [20, 25])
        self.assertEqual(restored.object_counts, {"truck": 1})
        np.testing.assert_allclose(restored.embedding, [0.6, 0.8])

    def test_jsonl_store_round_trip_and_interval_replacement(self) -> None:
        from vicola import ChunkSketch, InMemorySketchStore

        def sketch(chunk_id, start, end, value):
            return ChunkSketch(
                video_id="camera-a",
                chunk_id=chunk_id,
                start_ts=start,
                end_ts=end,
                embedding=[value, 1.0 - value],
            )

        store = InMemorySketchStore([sketch(0, 0.0, 4.0, 1.0), sketch(1, 4.0, 8.0, 0.5)])
        store.replace_interval("camera-a", 4.0, 8.0, [sketch(1, 4.0, 8.0, 0.9)])

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sketches.jsonl"
            store.save_jsonl(path)
            restored = InMemorySketchStore.load_jsonl(path)

        self.assertEqual(len(restored.all()), 2)
        np.testing.assert_allclose(restored.all()[1].embedding, [0.9, 0.1])


if __name__ == "__main__":
    unittest.main()
