"""Command line interface for indexing and querying videos."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from .config import PipelineConfig
from .pipeline import ViCOLA
from .store import InMemorySketchStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the ViCOLA video-query pipeline.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    index = subparsers.add_parser("index")
    index.add_argument("--config", type=Path, required=True)
    index.add_argument("--video", type=Path, required=True)
    index.add_argument("--video-id")
    index.add_argument("--output", type=Path, required=True)

    query = subparsers.add_parser("query")
    query.add_argument("--config", type=Path, required=True)
    query.add_argument("--index", type=Path, required=True)
    query.add_argument("--query", required=True)
    query.add_argument("--top-k", type=int, default=5)
    query.add_argument("--budget", type=int)
    _live_arguments(query)

    run = subparsers.add_parser("run")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--video", type=Path, required=True)
    run.add_argument("--video-id")
    run.add_argument("--query", required=True)
    run.add_argument("--top-k", type=int, default=5)
    run.add_argument("--budget", type=int)
    _live_arguments(run)
    return parser


def _live_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run-vlm", action="store_true")
    parser.add_argument("--confirm-live-calls", action="store_true")
    parser.add_argument("--hard-budget", type=int, default=0)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    config = PipelineConfig.load(args.config)
    if args.command == "index":
        pipeline = ViCOLA.from_config(config)
        report = pipeline.index_video(args.video, args.video_id, index_path=args.output)
        print(json.dumps(report.__dict__, indent=2, sort_keys=True))
        return 0
    if args.run_vlm:
        hard_budget = int(args.hard_budget or args.budget or 0)
        if not args.confirm_live_calls or hard_budget <= 0:
            print("Error: live VLM requires --confirm-live-calls and a positive hard budget.", file=sys.stderr)
            return 2
        args.budget = hard_budget if args.budget is None else min(args.budget, hard_budget)
    pipeline = ViCOLA.from_config(config)
    if args.command == "query":
        pipeline.store = InMemorySketchStore.load_jsonl(args.index)
        response = pipeline.query(
            args.query,
            top_k=args.top_k,
            budget=args.budget,
            run_vlm=args.run_vlm,
        )
    else:
        response = pipeline.run(
            args.video,
            args.query,
            video_id=args.video_id,
            top_k=args.top_k,
            budget=args.budget,
            run_vlm=args.run_vlm,
        )
    print(json.dumps(response.to_dict(), indent=2, sort_keys=True))
    return 0
