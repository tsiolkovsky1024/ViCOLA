from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path


ARTIFACT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ARTIFACT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


class PublicApiTests(unittest.TestCase):
    def test_public_package_exports_pipeline_and_drift_contracts(self) -> None:
        import vicola

        required = {
            "ChunkSketch",
            "DriftEvent",
            "DriftRefreshDecision",
            "IndexReport",
            "InMemorySketchStore",
            "PipelineConfig",
            "QueryResponse",
            "QueryResult",
            "QuerySpec",
            "VerificationResult",
            "ViCOLA",
        }
        self.assertTrue(required.issubset(set(vicola.__all__)))

    def test_demo_runs_the_frame_to_result_path_offline(self) -> None:
        result = subprocess.run(
            [sys.executable, str(ARTIFACT_ROOT / "scripts" / "run_demo.py")],
            cwd=str(ARTIFACT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["query"], "red truck turning left")
        self.assertEqual(payload["stats"]["sketch_count"], 3)
        self.assertEqual(payload["stats"]["vlm_calls"], 2)
        self.assertEqual(payload["results"][0]["verification_status"], "accepted")

    def test_relation_demo_budget_and_interval_scores(self) -> None:
        script = ARTIFACT_ROOT / "scripts" / "run_relation_demo.py"
        for budget, checks, recalls in [(0, 0, 0), (2, 2, 0.5), (10, 3, 1.0)]:
            with self.subTest(budget=budget):
                output = subprocess.check_output([sys.executable, str(script), "--budget", str(budget)])
                result = json.loads(output)
                self.assertEqual(result["logical_checks"], checks)
                self.assertEqual(result["metrics"]["recall@10"], recalls)
                self.assertEqual(result["metrics"]["precision@10"], result["returned_count"] / 10)

    def test_relation_matching_handles_overlap_and_touching_endpoints(self) -> None:
        import runpy

        score = runpy.run_path(str(ARTIFACT_ROOT / "scripts" / "run_relation_demo.py"))["score_intervals"]
        events = [(1, 3), (7, 9)]
        self.assertEqual(score([(0, 10), (0, 2)], events), {"precision@10": 0.2, "recall@10": 1.0})
        self.assertEqual(score([(0, 2), (1, 3), (3, 7)], events), {"precision@10": 0.2, "recall@10": 0.5})


if __name__ == "__main__":
    unittest.main()
