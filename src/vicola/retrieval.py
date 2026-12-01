"""Candidate filtering, temporal continuity scoring, and budget scheduling."""
from __future__ import annotations

from typing import List, Optional, Protocol, Sequence, Tuple

import numpy as np

from .models import ChunkSketch, QuerySpec
from .store import InMemorySketchStore


class Scorer(Protocol):
    def score(self, spec: QuerySpec, sketch: ChunkSketch) -> float:
        ...


class ReferenceScorer:
    def score(self, spec: QuerySpec, sketch: ChunkSketch) -> float:
        if spec.embedding is None:
            return 1.0  # All sketches satisfying the stored predicates are matches.
        if spec.embedding.shape != sketch.embedding.shape:
            raise ValueError("query and sketch embeddings must have the same dimensions")
        left = float(np.linalg.norm(spec.embedding))
        right = float(np.linalg.norm(sketch.embedding))
        if left <= 1e-8 or right <= 1e-8:
            return 0.0
        return float(np.dot(spec.embedding, sketch.embedding) / (left * right))


class CandidateEngine:
    def __init__(
        self,
        store: InMemorySketchStore,
        *,
        scorer: Scorer = None,
        temporal_windows: bool = True,
        color_filter: bool = True,
    ) -> None:
        self.store = store
        self.scorer = scorer or ReferenceScorer()
        self.temporal_windows = bool(temporal_windows)
        self.color_filter = bool(color_filter)

    def retrieve(self, spec: QuerySpec, *, limit: Optional[int] = 1000) -> List[Tuple[float, ChunkSketch]]:
        candidates = []
        sketches = self.store.all()
        keys = {(item.video_id, item.chunk_id) for item in sketches}
        for sketch in sketches:
            if not spec.objects.issubset(sketch.object_tags):
                continue
            if not spec.actions.issubset(sketch.action_tags):
                continue
            if self.color_filter and not spec.colors.issubset(sketch.color_tags):
                continue
            score = self.scorer.score(spec, sketch)
            if self.temporal_windows and spec.actions:
                neighbors = sum(
                    (sketch.video_id, sketch.chunk_id + delta) in keys
                    for delta in (-1, 1)
                )
                score += 0.01 * neighbors
            candidates.append((float(score), sketch))
        candidates.sort(key=lambda item: (-item[0], item[1].video_id, item[1].chunk_id))
        return candidates if limit is None else candidates[: max(0, int(limit))]


class BudgetScheduler:
    def __init__(self, *, adaptive: bool = True) -> None:
        self.adaptive = bool(adaptive)

    def select(
        self,
        candidates: Sequence[Tuple[float, ChunkSketch]],
        budget: int,
    ) -> List[Tuple[float, ChunkSketch]]:
        values = list(candidates)
        if self.adaptive:
            values.sort(
                key=lambda item: (
                    -(item[0] + 0.01 * float(item[1].motion.get("score", 0.0))),
                    item[1].video_id,
                    item[1].chunk_id,
                )
            )
        return values[: max(0, int(budget))]
