from __future__ import annotations

import sys
import unittest
from pathlib import Path


ARTIFACT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ARTIFACT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


class AdapterTests(unittest.TestCase):
    def test_adapter_module_keeps_heavy_dependencies_lazy(self) -> None:
        for name in ("cv2", "torch", "open_clip", "ultralytics"):
            sys.modules.pop(name, None)

        from vicola.adapters import OpenCLIPEncoder, OpenCVVideoReader, YoloByteTrackDetector

        self.assertEqual(OpenCVVideoReader.__name__, "OpenCVVideoReader")
        self.assertEqual(YoloByteTrackDetector.__name__, "YoloByteTrackDetector")
        self.assertEqual(OpenCLIPEncoder.__name__, "OpenCLIPEncoder")
        for name in ("cv2", "torch", "open_clip", "ultralytics"):
            self.assertNotIn(name, sys.modules)


if __name__ == "__main__":
    unittest.main()
