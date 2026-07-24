from __future__ import annotations

import json
import inspect
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ARTIFACT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ARTIFACT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


class ExperimentCliTests(unittest.TestCase):
    def test_rq_modules_expose_bound_run_functions(self) -> None:
        for rq in range(1, 6):
            with self.subTest(rq=rq):
                module = __import__(
                    "vicola.experiments.rq{}".format(rq),
                    fromlist=["run"],
                )
                parameters = list(inspect.signature(module.run).parameters)
                self.assertEqual(parameters[:2], ["config", "output_dir"])

    def test_all_rq_entrypoints_emit_structured_dry_run_plans(self) -> None:
        config = ARTIFACT_ROOT / "configs" / "paths.example.json"
        for rq in range(1, 6):
            with self.subTest(rq=rq):
                result = subprocess.run(
                    [
                        sys.executable,
                        str(ARTIFACT_ROOT / "scripts" / "reproduce_rq{}.py".format(rq)),
                        "--config",
                        str(config),
                        "--dry-run",
                    ],
                    cwd=str(ARTIFACT_ROOT),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                payload = json.loads(result.stdout)
                self.assertEqual(payload["rq"], "rq{}".format(rq))
                self.assertTrue(payload["outputs"]["json"].endswith("rq{}.json".format(rq)))

    def test_live_vlm_requires_confirmation_and_hard_budget(self) -> None:
        result = subprocess.run(
            [
                sys.executable,
                str(ARTIFACT_ROOT / "scripts" / "reproduce_rq2.py"),
                "--config",
                str(ARTIFACT_ROOT / "configs" / "paths.example.json"),
                "--dry-run",
                "--run-vlm",
            ],
            cwd=str(ARTIFACT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 2)
        self.assertIn("confirm-live-calls", result.stderr)

    def test_rq5_actual_run_writes_only_static_json_and_markdown(self) -> None:
        from vicola.config import PipelineConfig
        from vicola.experiments.common import run_rq5

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video_root = root / "videos"
            index_root = root / "indexes"
            output_root = root / "out"
            video_root.mkdir()
            index_root.mkdir()
            (video_root / "one.mp4").write_bytes(b"not-a-real-video")
            (index_root / "one.jsonl").write_text('{"video_id":"a"}\n', encoding="utf-8")
            config = PipelineConfig.from_mapping(
                {
                    "data": {
                        "video_root": str(video_root),
                        "offline_index_root": str(index_root),
                    }
                }
            )

            payload = run_rq5(config, output_root)

            self.assertEqual(payload["video_files"], 1)
            self.assertEqual(payload["index_files"], 1)
            self.assertEqual(payload["sketch_records"], 1)
            self.assertEqual(
                sorted(path.name for path in output_root.iterdir()),
                ["rq5.json", "rq5.md"],
            )


if __name__ == "__main__":
    unittest.main()
