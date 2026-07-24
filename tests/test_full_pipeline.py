from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


ARTIFACT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ARTIFACT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from test_ingest_drift import FakeDetector, FakeEncoder


class FakeReader:
    def read(self, path, *, max_frames=0):
        frames = [np.full((8, 8, 3), index, dtype=np.uint8) for index in range(8)]
        return frames, 2.0


class FakeVerifier:
    def verify(self, spec, sketch):
        from vicola import VerificationResult

        return VerificationResult(True, 0.88, {"reference": "fake"})


class FullPipelineTests(unittest.TestCase):
    def test_query_parser_routes_action_color_queries(self) -> None:
        from vicola.query import QueryParser

        spec = QueryParser(FakeEncoder()).parse("Find a red truck turning left", budget=3)

        self.assertEqual(spec.query_kind, "action_color")
        self.assertEqual(spec.objects, frozenset({"truck"}))
        self.assertEqual(spec.actions, frozenset({"turn_left"}))
        self.assertEqual(spec.colors, frozenset({"red"}))
        self.assertEqual(spec.verification_budget, 3)

    def test_run_indexes_raw_video_and_returns_verified_results(self) -> None:
        from vicola import PipelineConfig, ViCOLA

        pipeline = ViCOLA(
            PipelineConfig.from_mapping({"runtime": {"chunk_seconds": 2.0}}),
            reader=FakeReader(),
            detector=FakeDetector(),
            encoder=FakeEncoder(),
            verifier=FakeVerifier(),
        )

        response = pipeline.run(
            Path("camera-a.mp4"),
            "red truck turning left",
            top_k=2,
            budget=1,
            run_vlm=True,
        )

        self.assertEqual(response.route, "vlm")
        self.assertEqual(response.stats["sketch_count"], 2)
        self.assertEqual(len(response.results), 2)
        self.assertEqual(response.results[0].verification_status, "accepted")
        self.assertEqual(response.results[1].verification_status, "not_verified")

    def test_pipeline_exposes_the_drift_refresh_closed_loop(self) -> None:
        from vicola import DriftEvent, PipelineConfig, ViCOLA
        from vicola.drift import DriftDetector

        pipeline = ViCOLA(
            PipelineConfig.from_mapping({"runtime": {"chunk_seconds": 2.0}}),
            reader=FakeReader(),
            detector=FakeDetector(),
            encoder=FakeEncoder(),
        )
        pipeline.index_video(Path("camera-a.mp4"))

        decisions = pipeline.refresh_drift(
            [DriftEvent("camera-a", 5.0, "truck", 1.5, 1.0, "hard")],
            detector=DriftDetector(refresh_event_count=1, refresh_window_seconds=4.0),
        )

        self.assertEqual(len(decisions), 1)
        self.assertTrue(decisions[0].should_refresh)
        self.assertEqual(len(pipeline.store.all()), 2)

    def test_rq4_can_disable_drift_refresh(self) -> None:
        from vicola import DriftEvent, PipelineConfig, ViCOLA

        pipeline = ViCOLA(
            PipelineConfig.from_mapping({}),
            reader=FakeReader(),
            detector=FakeDetector(),
            encoder=FakeEncoder(),
            drift_refresh=False,
        )

        decisions = pipeline.refresh_drift(
            [DriftEvent("camera-a", 5.0, "truck", 1.5, 1.0, "hard")]
        )

        self.assertEqual(decisions, [])


if __name__ == "__main__":
    unittest.main()
