"""Unified command-line contract for RQ1--RQ5."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from ..config import PipelineConfig
from .common import build_plan, execute_rq, preflight


def build_parser(rq: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the ViCOLA {} experiment".format(rq.upper()))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--limit-clips", type=int, default=0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--run-vlm", action="store_true")
    parser.add_argument("--confirm-live-calls", action="store_true")
    parser.add_argument("--hard-budget", type=int, default=0)
    return parser


def main(rq: str, argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser(rq).parse_args(argv)
    config = PipelineConfig.load(args.config)
    if args.run_vlm and (not args.confirm_live_calls or args.hard_budget <= 0):
        print("Error: live VLM requires --confirm-live-calls and a positive --hard-budget.", file=sys.stderr)
        return 2
    if rq in {"rq1", "rq5"} and args.run_vlm:
        print("Error: {} does not use live VLM calls.".format(rq.upper()), file=sys.stderr)
        return 2
    output_dir = args.output_dir or config.runtime.output_root / rq
    if args.dry_run:
        print(
            json.dumps(
                build_plan(
                    rq,
                    config,
                    output_dir=output_dir,
                    limit_clips=args.limit_clips,
                    run_vlm=args.run_vlm,
                    hard_budget=args.hard_budget,
                ),
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    issues = preflight(rq, config, require_vlm=args.run_vlm)
    if issues:
        for issue in issues:
            print(issue, file=sys.stderr)
        return 2
    if args.check:
        print("Preflight OK for {}".format(rq.upper()))
        return 0
    execute_rq(
        rq,
        config,
        output_dir,
        limit_clips=args.limit_clips,
        run_vlm=args.run_vlm,
        hard_budget=args.hard_budget,
    )
    return 0
