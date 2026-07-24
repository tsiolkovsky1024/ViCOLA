# ViCOLA VLDB 2027 Reviewer Artifact

This repository contains the core ViCOLA implementation needed to inspect and
exercise the paper's complete system path:

1. decode a raw video;
2. detect and track objects;
3. compute chunk-level multimodal sketches;
4. detect drift and refresh affected sketch intervals;
5. parse a natural-language query, retrieve candidates, schedule a verification
   budget, and verify selected keyframes with a vision-language model;
6. emit ranked events, counts, and execution statistics.

It also contains experiment drivers for RQ1--RQ5. The release is intentionally
reviewer-oriented: it exposes the algorithms and experiment wiring without
shipping private datasets, weights, historical exploratory scripts, or internal
prompt/tuning records. The released VLM prompt is a compact functional prompt,
so hosted-model results are not expected to be bit-exact across providers or
dates.

## Quick validation

Python 3.8+ is required. These commands exercise the code without downloading
models or requiring private data:

```bash
python -m unittest discover -s tests -v
python scripts/run_demo.py
python scripts/reproduce_all.py --config configs/paths.example.json --dry-run
```

The demo uses deterministic local adapters but follows the same public
`ViCOLA.index_video()` and `ViCOLA.query()` path as a real run.

## Environment

For a full run, create the pinned environment:

```bash
conda env create -f environment.yml
conda activate vicola-artifact
```

Alternatively:

```bash
python -m pip install -e '.[full]'
```

Copy `configs/paths.example.json` to `configs/paths.local.json`, then replace
placeholder paths and model identifiers. Keep API tokens in environment
variables; the configuration stores only variable names.

## Raw video to final query result

Index raw videos into a reusable JSONL sketch store:

```bash
python scripts/run_pipeline.py index \
  --config configs/paths.local.json \
  --video /path/to/video.mp4 \
  --output outputs/sketches.jsonl
```

Query that index:

```bash
python scripts/run_pipeline.py query \
  --config configs/paths.local.json \
  --index outputs/sketches.jsonl \
  --query "find red cars, then report how many appear"
```

Or execute indexing and querying together:

```bash
python scripts/run_pipeline.py run \
  --config configs/paths.local.json \
  --video /path/to/video.mp4 \
  --query "find a person entering after a truck"
```

The default adapters use OpenCV, Ultralytics YOLO with ByteTrack, OpenCLIP, and
a Chat-Completions-compatible multimodal endpoint. Imports are lazy so reviewers
can inspect and dry-run the artifact without installing GPU dependencies.

## Reproducing RQ1--RQ5

Inspect all planned runs:

```bash
python scripts/reproduce_all.py \
  --config configs/paths.local.json \
  --output-dir outputs/experiments \
  --dry-run
```

Execute an individual research question:

```bash
python scripts/reproduce_rq4.py \
  --config configs/paths.local.json \
  --output-dir outputs/rq4
```

Live VLM evaluation is opt-in and budget-gated:

```bash
python scripts/reproduce_rq4.py \
  --config configs/paths.local.json \
  --output-dir outputs/rq4 \
  --run-vlm --confirm-live-calls --hard-budget 200
```

Each driver writes machine-readable JSON and a compact Markdown summary. RQ4
includes the full system and the `no_drift_refresh`, `no_temporal_windows`,
`no_color_filter`, and `no_adaptive_scheduler` variants.

See [data preparation](docs/DATA.md), [experiment definitions](docs/EXPERIMENTS.md),
and [limitations](docs/LIMITATIONS.md) for the artifact contract.

## Release scope

Copyright © ViCOLA authors. All rights reserved. No license or permission to use,
copy, modify, or redistribute this reviewer artifact is granted.
