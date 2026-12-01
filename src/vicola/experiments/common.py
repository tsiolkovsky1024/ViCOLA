"""Shared experiment planning, preflight, execution, and reporting."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..config import PipelineConfig
from ..metrics import count_metrics, ranked_metrics
from ..pipeline import ViCOLA


RQ_SPECS: Dict[str, Dict[str, Any]] = {
    "rq1": {
        "requires": ["video_root", "class_label_root"],
        "metrics": ["f1", "1-mape"],
    },
    "rq2": {
        "requires": ["video_root", "action_label_root", "offline_index_root"],
        "metrics": ["candidate_count", "candidate_recall", "precision@10", "recall@10", "vlm_calls"],
    },
    "rq3": {
        "requires": ["video_root", "action_label_root", "offline_index_root"],
        "metrics": ["candidate_count", "candidate_recall", "precision@10", "recall@10", "color_candidates", "vlm_calls"],
    },
    "rq4": {
        "requires": ["video_root", "action_label_root", "offline_index_root"],
        "metrics": ["primary_metric", "candidate_count", "vlm_calls", "delta_from_full"],
        "variants": [
            "full",
            "no_drift_refresh",
            "no_temporal_windows",
            "no_color_filter",
            "no_adaptive_scheduler",
        ],
    },
    "rq5": {
        "requires": ["video_root", "offline_index_root"],
        "metrics": ["video_files", "video_seconds", "index_files", "index_bytes", "sketch_records"],
    },
}


def build_plan(
    rq: str,
    config: PipelineConfig,
    *,
    output_dir: Optional[Path] = None,
    limit_clips: int = 0,
    run_vlm: bool = False,
    hard_budget: Optional[int] = None,
) -> Dict[str, Any]:
    if rq not in RQ_SPECS:
        raise ValueError("unknown research question: {}".format(rq))
    target = output_dir or config.runtime.output_root / rq
    spec = RQ_SPECS[rq]
    return {
        "rq": rq,
        "mode": "execute",
        "requires": list(spec["requires"]),
        "metrics": list(spec["metrics"]),
        "variants": list(spec.get("variants", [])),
        "limit_clips": int(limit_clips),
        "run_vlm": bool(run_vlm),
        "hard_budget": int(hard_budget or 0),
        "outputs": {
            "json": str(target / "{}.json".format(rq)),
            "markdown": str(target / "{}.md".format(rq)),
        },
    }


def preflight(rq: str, config: PipelineConfig, *, require_vlm: bool = False) -> List[str]:
    issues = []
    for name in RQ_SPECS[rq]["requires"]:
        value = getattr(config.data, name)
        if value is None or not value.exists():
            issues.append("Missing data.{}: {}".format(name, value or "<configure>"))
    if require_vlm:
        import os

        if not os.environ.get(config.vlm.api_key_env):
            issues.append("Missing credential environment variable: {}".format(config.vlm.api_key_env))
    return issues


def execute_rq(
    rq: str,
    config: PipelineConfig,
    output_dir: Path,
    *,
    limit_clips: int = 0,
    run_vlm: bool = False,
    hard_budget: int = 0,
) -> Dict[str, Any]:
    if rq == "rq5":
        return run_rq5(config, output_dir)
    pipeline = ViCOLA.from_config(config)
    videos = sorted(config.data.video_root.rglob("*.mp4"))
    if limit_clips:
        videos = videos[: int(limit_clips)]
    for video in videos:
        pipeline.index_video(video)
    queries = list(
        dict(config.experiments.get(rq, {}) or {}).get(
            "queries",
            ["find trucks", "how many cars", "red truck turning left"],
        )
    )
    ground_truth = _load_ground_truth(_label_root(rq, config))
    if rq == "rq4":
        payload = _run_rq4(pipeline, config, queries, ground_truth, run_vlm, hard_budget)
    else:
        payload = _run_queries(rq, pipeline, queries, ground_truth, run_vlm, hard_budget)
    payload["rq"] = rq
    payload["video_files"] = len(videos)
    _write_outputs(rq, payload, output_dir)
    return payload


def run_rq5(config: PipelineConfig, output_dir: Path) -> Dict[str, Any]:
    videos = sorted(config.data.video_root.rglob("*.mp4"))
    indexes = sorted(config.data.offline_index_root.rglob("*.jsonl"))
    payload = {
        "rq": "rq5",
        "video_files": len(videos),
        "video_seconds": round(sum(_video_seconds(path) for path in videos), 3),
        "video_bytes": sum(path.stat().st_size for path in videos),
        "index_files": len(indexes),
        "index_bytes": sum(path.stat().st_size for path in indexes),
        "sketch_records": sum(_line_count(path) for path in indexes),
    }
    _write_outputs("rq5", payload, output_dir)
    return payload


def _run_queries(
    rq: str,
    pipeline: ViCOLA,
    queries: Sequence[str],
    ground_truth: Mapping[str, Any],
    run_vlm: bool,
    hard_budget: int,
) -> Dict[str, Any]:
    rows = []
    for query in queries:
        response = pipeline.query(
            query,
            top_k=10,
            budget=hard_budget,
            run_vlm=run_vlm,
        )
        predicted = [(item.sketch.video_id, item.sketch.chunk_id) for item in response.results]
        truth = {
            (str(item["video_id"]), int(item["chunk_id"]))
            for item in ground_truth.get(query, {}).get("events", [])
        }
        if rq == "rq1":
            metrics = count_metrics(len(predicted), int(ground_truth.get(query, {}).get("count", len(truth))))
        else:
            metrics = ranked_metrics(predicted, truth)
            covered = truth.intersection(response.candidate_keys)
            metrics["candidate_recall"] = round(len(covered) / max(1, len(truth)), 4)
            metrics["candidate_count"] = response.stats["candidate_count"]
            metrics["vlm_calls"] = response.stats["vlm_calls"]
            if rq == "rq3":
                metrics["color_candidates"] = response.stats["candidate_count"]
        rows.append({"query": query, "metrics": metrics, "result_count": len(predicted)})
    return {"queries": rows}


def _run_rq4(
    base: ViCOLA,
    config: PipelineConfig,
    queries: Sequence[str],
    ground_truth: Mapping[str, Any],
    run_vlm: bool,
    hard_budget: int,
) -> Dict[str, Any]:
    variants = {}
    settings = {
        "full": (True, True, True, True),
        "no_drift_refresh": (True, True, True, False),
        "no_temporal_windows": (False, True, True, True),
        "no_color_filter": (True, False, True, True),
        "no_adaptive_scheduler": (True, True, False, True),
    }
    for name, flags in settings.items():
        pipeline = ViCOLA(
            config,
            store=base.store,
            reader=base.reader,
            detector=base.detector,
            encoder=base.encoder,
            verifier=base.verifier,
            temporal_windows=flags[0],
            color_filter=flags[1],
            adaptive_scheduler=flags[2],
            drift_refresh=flags[3],
        )
        result = _run_queries("rq3", pipeline, queries, ground_truth, run_vlm, hard_budget)
        primary = sum(row["metrics"]["recall@10"] for row in result["queries"]) / max(1, len(result["queries"]))
        variants[name] = {"primary_metric": round(primary, 4), "queries": result["queries"]}
    full = variants["full"]["primary_metric"]
    for value in variants.values():
        value["delta_from_full"] = round(value["primary_metric"] - full, 4)
    return {"variants": variants}


def _load_ground_truth(root: Optional[Path]) -> Dict[str, Any]:
    path = root / "ground_truth.json" if root is not None else None
    if path is None or not path.exists():
        return {}
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _label_root(rq: str, config: PipelineConfig) -> Optional[Path]:
    return config.data.class_label_root if rq == "rq1" else config.data.action_label_root


def _write_outputs(rq: str, payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "{}.json".format(rq)).write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    lines = ["# {}".format(rq.upper()), "", "```json", json.dumps(payload, indent=2, sort_keys=True), "```", ""]
    (output_dir / "{}.md".format(rq)).write_text("\n".join(lines), encoding="utf-8")


def _line_count(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _video_seconds(path: Path) -> float:
    if not path.exists() or path.stat().st_size < 32:
        return 0.0
    try:
        import cv2  # type: ignore

        capture = cv2.VideoCapture(str(path))
        frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        capture.release()
        return frames / fps if fps > 0 else 0.0
    except Exception:
        return 0.0
