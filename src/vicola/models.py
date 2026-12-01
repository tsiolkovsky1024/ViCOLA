"""Serializable public data contracts for ViCOLA."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Tuple

import numpy as np


def _tags(values: Iterable[str]) -> FrozenSet[str]:
    return frozenset(str(value).strip().lower() for value in values if str(value).strip())


def _embedding(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 1 or array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError("embedding must be a non-empty finite one-dimensional vector")
    return array


@dataclass
class ChunkSketch:
    video_id: str
    chunk_id: int
    start_ts: float
    end_ts: float
    embedding: np.ndarray
    keyframe_ids: List[int] = field(default_factory=list)
    object_tags: FrozenSet[str] = field(default_factory=frozenset)
    action_tags: FrozenSet[str] = field(default_factory=frozenset)
    color_tags: FrozenSet[str] = field(default_factory=frozenset)
    object_counts: Dict[str, int] = field(default_factory=dict)
    motion: Dict[str, Any] = field(default_factory=dict)
    trajectories: List[Dict[str, Any]] = field(default_factory=list)
    value_score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.video_id = str(self.video_id).strip()
        self.chunk_id = int(self.chunk_id)
        self.start_ts = float(self.start_ts)
        self.end_ts = float(self.end_ts)
        if not self.video_id or self.chunk_id < 0 or self.start_ts < 0 or self.end_ts <= self.start_ts:
            raise ValueError("invalid video, chunk, or time range")
        self.embedding = _embedding(self.embedding)
        self.keyframe_ids = [int(value) for value in self.keyframe_ids]
        self.object_tags = _tags(self.object_tags)
        self.action_tags = _tags(self.action_tags)
        self.color_tags = _tags(self.color_tags)
        self.object_counts = {str(key): int(value) for key, value in self.object_counts.items()}
        self.motion = dict(self.motion)
        self.trajectories = [dict(value) for value in self.trajectories]
        self.value_score = float(self.value_score)
        self.metadata = dict(self.metadata)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "video_id": self.video_id,
            "chunk_id": self.chunk_id,
            "start_ts": self.start_ts,
            "end_ts": self.end_ts,
            "embedding": self.embedding.tolist(),
            "keyframe_ids": list(self.keyframe_ids),
            "object_tags": sorted(self.object_tags),
            "action_tags": sorted(self.action_tags),
            "color_tags": sorted(self.color_tags),
            "object_counts": dict(self.object_counts),
            "motion": dict(self.motion),
            "trajectories": list(self.trajectories),
            "value_score": self.value_score,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "ChunkSketch":
        return cls(**dict(raw))


@dataclass
class QuerySpec:
    raw_text: str
    embedding: Optional[np.ndarray]
    objects: FrozenSet[str] = field(default_factory=frozenset)
    actions: FrozenSet[str] = field(default_factory=frozenset)
    colors: FrozenSet[str] = field(default_factory=frozenset)
    query_kind: str = "selection"
    verification_budget: int = 0

    def __post_init__(self) -> None:
        if self.embedding is not None:
            self.embedding = _embedding(self.embedding)
        self.objects = _tags(self.objects)
        self.actions = _tags(self.actions)
        self.colors = _tags(self.colors)
        self.verification_budget = int(self.verification_budget)
        if self.verification_budget < 0:
            raise ValueError("verification_budget must be non-negative")


@dataclass
class VerificationResult:
    accepted: bool
    confidence: float
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class QueryResult:
    sketch: ChunkSketch
    candidate_score: float
    verification_status: str = "not_verified"
    accepted: Optional[bool] = None
    confidence: Optional[float] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "video_id": self.sketch.video_id,
            "chunk_id": self.sketch.chunk_id,
            "start_ts": self.sketch.start_ts,
            "end_ts": self.sketch.end_ts,
            "candidate_score": round(float(self.candidate_score), 6),
            "verification_status": self.verification_status,
            "accepted": self.accepted,
            "confidence": self.confidence,
            "error": self.error,
        }


@dataclass
class IndexReport:
    video_id: str
    sketch_count: int
    index_path: Optional[str] = None
    refreshed_chunks: List[int] = field(default_factory=list)


@dataclass
class QueryResponse:
    query: str
    route: str
    results: List[QueryResult]
    stats: Dict[str, Any] = field(default_factory=dict)
    # The experiment drivers use these keys to measure coverage before verification.
    candidate_keys: List[Tuple[str, int]] = field(default_factory=list, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "route": self.route,
            "stats": dict(self.stats),
            "results": [result.to_dict() for result in self.results],
        }


@dataclass
class DriftEvent:
    video_id: str
    timestamp: float
    class_name: str
    distance: float
    threshold: float
    severity: str = "soft"


@dataclass
class DriftRefreshDecision:
    should_refresh: bool
    video_id: str
    start_ts: float
    end_ts: float
    reason: str
    events: List[DriftEvent] = field(default_factory=list)
