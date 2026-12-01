"""End-to-end video indexing and query execution."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from .adapters import OpenCLIPEncoder, OpenCVVideoReader, YoloByteTrackDetector
from .config import PipelineConfig
from .drift import DriftDetector, DriftRefreshCoordinator
from .ingest import SketchBuilder
from .models import DriftEvent, DriftRefreshDecision, IndexReport, QueryResponse, QueryResult
from .query import QueryParser
from .retrieval import BudgetScheduler, CandidateEngine, ReferenceScorer, Scorer
from .store import InMemorySketchStore
from .verifier import ChatCompletionVerifier, Verifier


class ViCOLA:
    def __init__(
        self,
        config: PipelineConfig,
        *,
        store: Optional[InMemorySketchStore] = None,
        reader: Any = None,
        detector: Any = None,
        encoder: Any = None,
        verifier: Optional[Verifier] = None,
        temporal_windows: bool = True,
        color_filter: bool = True,
        adaptive_scheduler: bool = True,
        drift_refresh: bool = True,
    ) -> None:
        self.config = config
        self.store = store or InMemorySketchStore()
        self.reader = reader
        self.detector = detector
        self.encoder = encoder
        self.verifier = verifier
        self.temporal_windows = bool(temporal_windows)
        self.color_filter = bool(color_filter)
        self.adaptive_scheduler = bool(adaptive_scheduler)
        self.drift_refresh = bool(drift_refresh)

    @classmethod
    def from_config(cls, config: PipelineConfig) -> "ViCOLA":
        reader = OpenCVVideoReader()
        detector = YoloByteTrackDetector(
            config.models.yolo_model,
            device=config.runtime.device,
        )
        encoder = OpenCLIPEncoder(
            config.models.openclip_model,
            config.models.openclip_pretrained,
            device=config.runtime.device,
        )
        verifier = ChatCompletionVerifier(config.vlm)
        return cls(config, reader=reader, detector=detector, encoder=encoder, verifier=verifier)

    def index_video(
        self,
        video_path: Path,
        video_id: Optional[str] = None,
        *,
        index_path: Optional[Path] = None,
    ) -> IndexReport:
        if self.reader is None or self.detector is None or self.encoder is None:
            raise RuntimeError("index_video requires reader, detector, and encoder adapters")
        frames, fps = self.reader.read(Path(video_path), max_frames=self.config.runtime.max_frames)
        builder = SketchBuilder(
            self.detector,
            self.encoder,
            chunk_seconds=self.config.runtime.chunk_seconds,
        )
        resolved_id = video_id or Path(video_path).stem
        sketches = builder.build_frames(resolved_id, frames, fps=fps)
        for sketch in sketches:
            sketch.metadata["video_path"] = str(video_path)
            self.store.upsert(sketch)
        if index_path is not None:
            self.store.save_jsonl(index_path)
        return IndexReport(
            video_id=resolved_id,
            sketch_count=len(sketches),
            index_path=str(index_path) if index_path is not None else None,
        )

    def query(
        self,
        query_text: str,
        *,
        top_k: int = 5,
        budget: Optional[int] = None,
        run_vlm: bool = False,
    ) -> QueryResponse:
        spec = QueryParser(self.encoder).parse(query_text, budget=budget)
        engine = CandidateEngine(
            self.store,
            temporal_windows=self.temporal_windows,
            color_filter=self.color_filter,
        )
        candidates = engine.retrieve(spec, limit=None)
        limit = max(0, int(top_k))
        route = "vlm" if spec.actions else "offline"
        calls = 0
        errors = 0
        first_error = None
        if run_vlm and route == "vlm":
            selected = BudgetScheduler(adaptive=self.adaptive_scheduler).select(
                candidates, spec.verification_budget if limit else 0
            )
            if selected and self.verifier is None:
                raise RuntimeError("run_vlm requires a verifier")
            results = []
            for score, sketch in selected:
                calls += 1
                try:
                    verification = self.verifier.verify(spec, sketch)
                    if verification.accepted:
                        results.append(QueryResult(
                            sketch=sketch,
                            candidate_score=score,
                            verification_status="accepted",
                            accepted=True,
                            confidence=float(verification.confidence),
                        ))
                except Exception as exc:
                    errors += 1
                    if first_error is None:
                        first_error = str(exc)
            results.sort(key=lambda item: (
                -item.confidence, -item.candidate_score, item.sketch.video_id, item.sketch.chunk_id
            ))
            results = results[:limit]
        else:
            results = [
                QueryResult(sketch=sketch, candidate_score=score)
                for score, sketch in candidates[:limit]
            ]
        return QueryResponse(
            query=query_text,
            route=route,
            results=results,
            stats={
                "sketch_count": len(self.store.all()),
                "candidate_count": len(candidates),
                "vlm_calls": calls,
                "verification_errors": errors,
                "returned_count": len(results),
                "budget": spec.verification_budget,
                **({"first_error": first_error} if errors else {}),
            },
            candidate_keys=[(sketch.video_id, sketch.chunk_id) for _, sketch in candidates],
        )

    def run(
        self,
        video_path: Path,
        query_text: str,
        *,
        video_id: Optional[str] = None,
        top_k: int = 5,
        budget: Optional[int] = None,
        run_vlm: bool = False,
    ) -> QueryResponse:
        self.index_video(video_path, video_id)
        return self.query(query_text, top_k=top_k, budget=budget, run_vlm=run_vlm)

    def refresh_drift(
        self,
        events: Any,
        *,
        detector: Optional[DriftDetector] = None,
    ) -> Any:
        if not self.drift_refresh:
            return []
        if self.reader is None or self.detector is None or self.encoder is None:
            raise RuntimeError("drift refresh requires reader, detector, and encoder adapters")

        def rebuild(video_id: str, start_ts: float, end_ts: float) -> Any:
            overlapping = [
                sketch
                for sketch in self.store.all()
                if sketch.video_id == video_id
                and sketch.end_ts > start_ts
                and sketch.start_ts < end_ts
            ]
            if not overlapping:
                return []
            video_path = overlapping[0].metadata.get("video_path")
            if not video_path:
                raise RuntimeError("indexed sketches do not record video_path")
            frames, fps = self.reader.read(Path(video_path), max_frames=self.config.runtime.max_frames)
            aligned_start = min(sketch.start_ts for sketch in overlapping)
            aligned_end = max(sketch.end_ts for sketch in overlapping)
            first_frame = max(0, int(round(aligned_start * fps)))
            last_frame = min(len(frames), int(round(aligned_end * fps)))
            builder = SketchBuilder(
                self.detector,
                self.encoder,
                chunk_seconds=self.config.runtime.chunk_seconds,
            )
            replacements = builder.build_frames(
                video_id,
                frames[first_frame:last_frame],
                fps=fps,
                start_frame=first_frame,
            )
            for sketch in replacements:
                sketch.metadata["video_path"] = str(video_path)
            return replacements

        coordinator = DriftRefreshCoordinator(
            self.store,
            detector or DriftDetector(),
            rebuild,
        )
        return coordinator.process(list(events))


__all__ = ["ReferenceScorer", "Scorer", "Verifier", "ViCOLA"]
