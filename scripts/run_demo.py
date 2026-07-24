#!/usr/bin/env python3
"""Offline frame-to-result demonstration with deterministic adapters."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


ARTIFACT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ARTIFACT_ROOT / "src"))

from vicola import PipelineConfig, VerificationResult, ViCOLA
from vicola.adapters import ReferenceDetector, ReferenceEncoder


class DemoReader:
    def read(self, path, *, max_frames=0):
        frames = []
        for index in range(12):
            frame = np.zeros((96, 128, 3), dtype=np.uint8)
            x = min(110, 12 + index * 7)
            y = 24 + min(index * index // 3, 48)
            frame[max(0, y - 6) : min(96, y + 6), max(0, x - 10) : min(128, x + 10), 2] = 220
            frames.append(frame)
        return frames, 2.0


class DemoVerifier:
    def verify(self, spec, sketch):
        return VerificationResult(True, 0.9, {"source": "offline-demo"})


def main() -> int:
    pipeline = ViCOLA(
        PipelineConfig.from_mapping({"runtime": {"chunk_seconds": 2.0}}),
        reader=DemoReader(),
        detector=ReferenceDetector(),
        encoder=ReferenceEncoder(),
        verifier=DemoVerifier(),
    )
    response = pipeline.run(
        Path("synthetic-demo.mp4"),
        "red truck turning left",
        top_k=3,
        budget=2,
        run_vlm=True,
    )
    print(json.dumps(response.to_dict(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
