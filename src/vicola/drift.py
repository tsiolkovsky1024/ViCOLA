"""Drift event aggregation and local sketch refresh."""
from __future__ import annotations

from collections import defaultdict
from typing import Callable, Dict, List, Sequence

from .models import ChunkSketch, DriftEvent, DriftRefreshDecision
from .store import InMemorySketchStore


class DriftDetector:
    def __init__(
        self,
        *,
        refresh_event_count: int = 3,
        hard_event_count: int = 2,
        refresh_window_seconds: float = 180.0,
    ) -> None:
        self.refresh_event_count = int(refresh_event_count)
        self.hard_event_count = int(hard_event_count)
        self.refresh_window_seconds = float(refresh_window_seconds)
        self._events: Dict[str, List[DriftEvent]] = defaultdict(list)

    def add(self, event: DriftEvent) -> None:
        if event.distance > event.threshold or event.severity in {"soft", "hard"}:
            self._events[event.video_id].append(event)

    def decide(self, video_id: str) -> DriftRefreshDecision:
        events = list(self._events.get(video_id, []))
        hard = [event for event in events if event.severity == "hard"]
        should = len(events) >= self.refresh_event_count or len(hard) >= self.hard_event_count
        if not should:
            return DriftRefreshDecision(False, video_id, 0.0, 0.0, "below_threshold", events)
        center = max(event.timestamp for event in events)
        half = self.refresh_window_seconds / 2.0
        return DriftRefreshDecision(
            True,
            video_id,
            max(0.0, center - half),
            center + half,
            "hard_drift" if len(hard) >= self.hard_event_count else "drift_count",
            events,
        )

    def clear(self, video_id: str) -> None:
        self._events.pop(video_id, None)


class DriftRefreshCoordinator:
    def __init__(
        self,
        store: InMemorySketchStore,
        detector: DriftDetector,
        rebuild: Callable[[str, float, float], Sequence[ChunkSketch]],
    ) -> None:
        self.store = store
        self.detector = detector
        self.rebuild = rebuild

    def process(self, events: Sequence[DriftEvent]) -> List[DriftRefreshDecision]:
        for event in events:
            self.detector.add(event)
        decisions = []
        for video_id in sorted({event.video_id for event in events}):
            decision = self.detector.decide(video_id)
            if not decision.should_refresh:
                continue
            replacements = list(self.rebuild(video_id, decision.start_ts, decision.end_ts))
            self.store.replace_interval(video_id, decision.start_ts, decision.end_ts, replacements)
            self.detector.clear(video_id)
            decisions.append(decision)
        return decisions
