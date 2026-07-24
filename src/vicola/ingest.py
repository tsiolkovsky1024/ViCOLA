"""Video-frame to sketch construction."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Dict, List, Protocol, Sequence

import numpy as np

from .models import ChunkSketch


class FrameDetector(Protocol):
    def detect_frames(self, frames: Sequence[np.ndarray]) -> List[List[Dict[str, Any]]]:
        ...


class MultimodalEncoder(Protocol):
    dimension: int

    def encode_images(self, images: Sequence[np.ndarray]) -> Sequence[np.ndarray]:
        ...

    def encode_text(self, text: str) -> np.ndarray:
        ...


class SketchBuilder:
    def __init__(
        self,
        detector: FrameDetector,
        encoder: MultimodalEncoder,
        *,
        chunk_seconds: float = 4.0,
        max_keyframes: int = 4,
    ) -> None:
        self.detector = detector
        self.encoder = encoder
        self.chunk_seconds = float(chunk_seconds)
        self.max_keyframes = int(max_keyframes)

    def build_frames(
        self,
        video_id: str,
        frames: Sequence[np.ndarray],
        *,
        fps: float,
        start_frame: int = 0,
    ) -> List[ChunkSketch]:
        if fps <= 0:
            raise ValueError("fps must be positive")
        all_frames = list(frames)
        detections = self.detector.detect_frames(all_frames)
        if len(detections) != len(all_frames):
            raise ValueError("detector must return one detection list per frame")
        chunk_length = max(1, int(round(float(fps) * self.chunk_seconds)))
        sketches = []
        for offset in range(0, len(all_frames), chunk_length):
            chunk_frames = all_frames[offset : offset + chunk_length]
            chunk_detections = detections[offset : offset + chunk_length]
            if not chunk_frames:
                continue
            absolute_start = int(start_frame + offset)
            chunk_id = absolute_start // chunk_length
            sketches.append(
                self._build_chunk(
                    video_id,
                    chunk_id,
                    absolute_start,
                    chunk_frames,
                    chunk_detections,
                    fps=float(fps),
                )
            )
        return sketches

    def _build_chunk(
        self,
        video_id: str,
        chunk_id: int,
        start_frame: int,
        frames: Sequence[np.ndarray],
        detections: Sequence[Sequence[Dict[str, Any]]],
        *,
        fps: float,
    ) -> ChunkSketch:
        local_keyframes = _select_keyframes(frames, self.max_keyframes)
        embeddings = self.encoder.encode_images([frames[index] for index in local_keyframes])
        embedding = _normalize(np.mean(np.asarray(embeddings, dtype=np.float32), axis=0))
        trajectories = _summarize_tracks(detections, start_frame)
        counts = Counter()
        action_tags = set()
        color_tags = set()
        drift_events = []
        for trajectory in trajectories:
            counts[str(trajectory["class_name"])] += 1
            action_tags.update(trajectory.get("actions", []))
            color_tags.update(trajectory.get("colors", []))
            if trajectory.get("is_drift"):
                drift_events.append(
                    {
                        "timestamp": float((trajectory["end_frame"] + 1) / fps),
                        "class_name": trajectory["class_name"],
                        "distance": float(trajectory.get("match_distance", 0.0)),
                        "threshold": float(trajectory.get("drift_threshold", 1.0)),
                        "severity": str(trajectory.get("drift_type", "soft")),
                    }
                )
        motion = _motion_summary(frames, trajectories)
        value_score = 1.0 / (1.0 + math.exp(-(0.3 * sum(counts.values()) + float(motion["score"]))))
        return ChunkSketch(
            video_id=video_id,
            chunk_id=chunk_id,
            start_ts=float(start_frame / fps),
            end_ts=float((start_frame + len(frames)) / fps),
            embedding=embedding,
            keyframe_ids=[start_frame + index for index in local_keyframes],
            object_tags=set(counts),
            action_tags=action_tags,
            color_tags=color_tags,
            object_counts=dict(counts),
            motion=motion,
            trajectories=trajectories,
            value_score=value_score,
            metadata={"fps": fps, "drift_events": drift_events},
        )


def _select_keyframes(frames: Sequence[np.ndarray], limit: int) -> List[int]:
    if not frames:
        return []
    if len(frames) <= limit:
        return list(range(len(frames)))
    scores = []
    for index in range(1, len(frames)):
        left = np.asarray(frames[index - 1], dtype=np.float32)
        right = np.asarray(frames[index], dtype=np.float32)
        scores.append((float(np.mean(np.abs(right - left))), index))
    chosen = {0, len(frames) - 1}
    for _score, index in sorted(scores, reverse=True):
        chosen.add(index)
        if len(chosen) >= limit:
            break
    return sorted(chosen)


def _summarize_tracks(
    detections: Sequence[Sequence[Dict[str, Any]]],
    start_frame: int,
) -> List[Dict[str, Any]]:
    grouped: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for local_frame, items in enumerate(detections):
        for item in items:
            row = dict(item)
            row["frame_id"] = int(start_frame + local_frame)
            grouped[row.get("track_id", "{}:{}".format(local_frame, len(grouped)))].append(row)
    output = []
    for track_id, rows in grouped.items():
        boxes = [row.get("bbox", [0, 0, 0, 0]) for row in rows]
        points = [[(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0] for box in boxes]
        output.append(
            {
                "track_id": track_id,
                "class_name": str(rows[0].get("class_name", "object")).lower(),
                "start_frame": rows[0]["frame_id"],
                "end_frame": rows[-1]["frame_id"],
                "path_points": points,
                "actions": sorted({str(row["action"]).lower() for row in rows if row.get("action")}),
                "colors": sorted({str(row["color"]).lower() for row in rows if row.get("color")}),
                "is_drift": any(bool(row.get("is_drift")) for row in rows),
                "drift_type": next((str(row.get("drift_type")) for row in rows if row.get("drift_type")), "soft"),
                "match_distance": max(float(row.get("match_distance", 0.0)) for row in rows),
                "drift_threshold": max(float(row.get("drift_threshold", 1.0)) for row in rows),
            }
        )
    return output


def _motion_summary(frames: Sequence[np.ndarray], trajectories: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    changes = [
        float(np.mean(np.abs(np.asarray(frames[index], dtype=np.float32) - np.asarray(frames[index - 1], dtype=np.float32))))
        / 255.0
        for index in range(1, len(frames))
    ]
    dx = dy = 0.0
    if trajectories and len(trajectories[0].get("path_points", [])) >= 2:
        first, last = trajectories[0]["path_points"][0], trajectories[0]["path_points"][-1]
        dx, dy = float(last[0] - first[0]), float(last[1] - first[1])
    direction = "static"
    if abs(dx) > abs(dy) and abs(dx) > 1:
        direction = "right" if dx > 0 else "left"
    elif abs(dy) > 1:
        direction = "down" if dy > 0 else "up"
    return {"score": float(np.mean(changes)) if changes else 0.0, "direction": direction}


def _normalize(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(array))
    return array if norm <= 1e-8 else array / norm
