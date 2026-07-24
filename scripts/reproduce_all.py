#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from _bootstrap import add_src

add_src()
from vicola.config import PipelineConfig
from vicola.experiments.cli import main as run_one
from vicola.experiments.common import build_plan


def main() -> int:
    parser = argparse.ArgumentParser(description="Run or plan all ViCOLA research questions.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = PipelineConfig.load(args.config)
    if args.dry_run:
        plans = [
            build_plan(
                "rq{}".format(index),
                config,
                output_dir=(args.output_dir / "rq{}".format(index)) if args.output_dir else None,
            )
            for index in range(1, 6)
        ]
        print(json.dumps({"plans": plans}, indent=2, sort_keys=True))
        return 0
    for index in range(1, 6):
        rq = "rq{}".format(index)
        forwarded = ["--config", str(args.config)]
        if args.check:
            forwarded.append("--check")
        if args.output_dir:
            forwarded.extend(["--output-dir", str(args.output_dir / rq)])
        code = run_one(rq, forwarded)
        if code:
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
