# Experiment definitions

All experiment scripts share the same configuration and end-to-end ViCOLA
pipeline. With `--dry-run`, they report required inputs, variants, metrics, and
output paths without loading models or calling a remote service.

## RQ1: class/count effectiveness

Runs ViCOLA on the configured class/count workload and reports F1 and
`1 - MAPE`. This reviewer release evaluates ViCOLA itself; third-party baseline
implementations are outside the release.

## RQ2: action-query effectiveness and cost

Reports candidate recall, precision@10, recall@10, and VLM calls for the action
query workload.

## RQ3: compositional filtering

Reports candidate recall, precision@10, recall@10, color-conditioned candidate
counts, and VLM calls.

## RQ4: component ablations

Runs these variants through the shared pipeline:

- `full`
- `no_drift_refresh`: disables drift-triggered interval replacement
- `no_temporal_windows`: disables temporal-window filtering
- `no_color_filter`: disables color filtering
- `no_adaptive_scheduler`: uses a fixed verification schedule

## RQ5: storage/workload footprint

Inspects configured videos and precomputed indexes and reports video count,
video duration, index count, index bytes, and sketch-record count. It makes no
model or network calls.

## Commands and outputs

Each RQ has a dedicated driver:

```bash
python scripts/reproduce_rq1.py --config configs/paths.local.json --dry-run
python scripts/reproduce_rq2.py --config configs/paths.local.json --dry-run
python scripts/reproduce_rq3.py --config configs/paths.local.json --dry-run
python scripts/reproduce_rq4.py --config configs/paths.local.json --dry-run
python scripts/reproduce_rq5.py --config configs/paths.local.json --dry-run
```

Remove `--dry-run` for execution. For live RQ2--RQ4 verification, additionally
pass `--run-vlm --confirm-live-calls --hard-budget N`. RQ1 and RQ5 do not use
live VLM calls. Outputs are deliberately limited to JSON and Markdown.
