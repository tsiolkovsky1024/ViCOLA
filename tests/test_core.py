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


if __name__ == "__main__":
    unittest.main()
