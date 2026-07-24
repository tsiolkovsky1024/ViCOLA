"""In-memory storage for precomputed video sketches."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from .models import ChunkSketch


class InMemorySketchStore:
    def __init__(self, sketches: Iterable[ChunkSketch] = ()) -> None:
        self._sketches: List[ChunkSketch] = []
        self._positions: Dict[Tuple[str, int], int] = {}
        for sketch in sketches:
            self.upsert(sketch)

    def upsert(self, sketch: ChunkSketch) -> None:
        key = (sketch.video_id, sketch.chunk_id)
        position = self._positions.get(key)
        if position is None:
            self._positions[key] = len(self._sketches)
            self._sketches.append(sketch)
        else:
            self._sketches[position] = sketch

    def all(self) -> List[ChunkSketch]:
        return sorted(self._sketches, key=lambda item: (item.video_id, item.chunk_id))

    def replace_interval(
        self,
        video_id: str,
        start_ts: float,
        end_ts: float,
        replacements: Iterable[ChunkSketch],
    ) -> None:
        retained = [
            sketch
            for sketch in self._sketches
            if sketch.video_id != video_id
            or sketch.end_ts <= float(start_ts)
            or sketch.start_ts >= float(end_ts)
        ]
        self._sketches = []
        self._positions = {}
        for sketch in retained:
            self.upsert(sketch)
        for sketch in replacements:
            self.upsert(sketch)

    def save_jsonl(self, path: Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            for sketch in self.all():
                handle.write(json.dumps(sketch.to_dict(), sort_keys=True) + "\n")

    @classmethod
    def load_jsonl(cls, path: Path) -> "InMemorySketchStore":
        sketches = []
        with Path(path).open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    sketches.append(ChunkSketch.from_dict(json.loads(line)))
        return cls(sketches)
