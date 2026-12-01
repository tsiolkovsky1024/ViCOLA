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
        self.assertEqual(len(response.results), 1)
        self.assertEqual(response.stats["vlm_calls"], 1)
        self.assertEqual(response.results[0].verification_status, "accepted")

    def test_budget_precedes_return_limit_and_metrics_use_entire_pool(self) -> None:
        from vicola import ChunkSketch, InMemorySketchStore, PipelineConfig, VerificationResult, ViCOLA
        from vicola.experiments.common import _run_queries

        class Verifier:
            def verify(self, spec, sketch):
                if sketch.chunk_id == 0:
                    raise ValueError("invalid reply")
                return VerificationResult(sketch.chunk_id >= 10, sketch.chunk_id / 110)

        store = InMemorySketchStore(
            ChunkSketch("road", i, i, i + 1, [1, 0, 0], object_tags=["truck"], action_tags=["turn_left"])
            for i in range(110)
        )
        pipeline = ViCOLA(PipelineConfig(), store=store, encoder=FakeEncoder(), verifier=Verifier(),
                          temporal_windows=False, adaptive_scheduler=False)
        query = "truck turning left"
        response = pipeline.query(query, top_k=1, budget=12, run_vlm=True)
        self.assertEqual(response.stats["vlm_calls"], 12)
        self.assertEqual(response.stats["verification_errors"], 1)
        self.assertEqual([row.sketch.chunk_id for row in response.results], [11])
        self.assertEqual(pipeline.query(query, budget=0, run_vlm=True).results, [])
        self.assertEqual(pipeline.query(query, top_k=1).results[0].sketch.chunk_id, 0)

        labels = {query: {"events": [{"video_id": "road", "chunk_id": i} for i in (11, 109)]}}
        row = _run_queries("rq2", pipeline, [query], labels, True, 12)["queries"][0]
        self.assertEqual(row["result_count"], 2)
        self.assertEqual(row["metrics"]["candidate_count"], 110)
        self.assertEqual(row["metrics"]["candidate_recall"], 1.0)
        self.assertEqual(row["metrics"]["recall@10"], 0.5)
        self.assertEqual(row["metrics"]["precision@10"], 0.1)

    def test_class_lookup_uses_only_the_stored_tags(self) -> None:
        from vicola import ChunkSketch, InMemorySketchStore, PipelineConfig, ViCOLA

        store = InMemorySketchStore([
            ChunkSketch("road", 0, 0, 4, [1], object_tags=["car"]),
            ChunkSketch("road", 1, 4, 8, [1], object_tags=["truck"]),
        ])
        pipeline = ViCOLA(PipelineConfig(), store=store)
        response = pipeline.query("find trucks", run_vlm=True, budget=2)
        self.assertEqual(response.route, "offline")
        self.assertEqual(response.stats["vlm_calls"], 0)
        self.assertEqual([row.sketch.chunk_id for row in response.results], [1])

    def test_live_cli_respects_explicit_zero_budget(self) -> None:
        import io
        import json
        from contextlib import redirect_stdout
        from unittest.mock import patch

        from vicola import PipelineConfig, ViCOLA
        from vicola.cli import main

        pipeline = ViCOLA(
            PipelineConfig(), reader=FakeReader(), detector=FakeDetector(), encoder=FakeEncoder()
        )
        output = io.StringIO()
        with patch.object(ViCOLA, "from_config", return_value=pipeline), redirect_stdout(output):
            code = main([
                "run", "--config", str(ARTIFACT_ROOT / "configs/paths.example.json"),
                "--video", "fake.mp4", "--query", "truck turning left", "--run-vlm",
                "--confirm-live-calls", "--hard-budget", "25", "--budget", "0",
            ])
        self.assertEqual(code, 0)
        stats = json.loads(output.getvalue())["stats"]
        self.assertGreater(stats["candidate_count"], 0)
        self.assertEqual(stats["budget"], 0)
        self.assertEqual(stats["vlm_calls"], 0)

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
