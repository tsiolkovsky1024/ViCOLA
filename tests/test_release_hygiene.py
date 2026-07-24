from __future__ import annotations

import re
import unittest
from pathlib import Path


ARTIFACT_ROOT = Path(__file__).resolve().parents[1]


class ReleaseHygieneTests(unittest.TestCase):
    def test_release_has_no_internal_version_or_research_history_paths(self) -> None:
        paths = [
            path.relative_to(ARTIFACT_ROOT).as_posix()
            for path in ARTIFACT_ROOT.rglob("*")
            if path.is_file() and "__pycache__" not in path.parts
        ]
        forbidden = re.compile(
            r"(?:vicola_v\d+|action_[^/]*_v\d+|diagnos(?:e|is)|tune_|cache_fill|running_test|SOURCE_MANIFEST)",
            re.IGNORECASE,
        )
        for path in paths:
            self.assertIsNone(forbidden.search(path), path)
        self.assertFalse(any(path.endswith((".zip", ".pt", ".pth")) for path in paths))

    def test_runtime_has_no_private_machine_paths_or_embedded_credentials(self) -> None:
        scanned = list((ARTIFACT_ROOT / "src").rglob("*.py")) + list((ARTIFACT_ROOT / "scripts").glob("*.py"))
        patterns = [
            re.compile(r"/home/[^/\s]+/"),
            re.compile(r"(?i)(?:api[_-]?key|authorization)\s*=\s*['\"][^'\"]+['\"]"),
            re.compile(r"from\s+\S*running_test"),
        ]
        for path in scanned:
            text = path.read_text(encoding="utf-8")
            for pattern in patterns:
                self.assertIsNone(pattern.search(text), "{}: {}".format(path, pattern.pattern))

    def test_reviewer_entrypoints_and_docs_are_present(self) -> None:
        required = [
            "scripts/run_pipeline.py",
            "scripts/reproduce_all.py",
            "docs/DATA.md",
            "docs/EXPERIMENTS.md",
            "docs/LIMITATIONS.md",
        ] + ["scripts/reproduce_rq{}.py".format(index) for index in range(1, 6)]
        for relative in required:
            self.assertTrue((ARTIFACT_ROOT / relative).is_file(), relative)


if __name__ == "__main__":
    unittest.main()
