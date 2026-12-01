# Experiment definitions

All experiment scripts share the same configuration and end-to-end ViCOLA
pipeline. With `--dry-run`, they report required inputs, variants, metrics, and
output paths without loading models or calling a remote service.

## RQ1: class/count effectiveness

Runs ViCOLA on the configured class/count workload and reports F1 and
`1 - MAPE`. This reviewer release evaluates ViCOLA itself; third-party baseline
implementations are outside the release.

## RQ2: action-query effectiveness and cost

Candidates and labels are identified by video and chunk ID. Candidate recall
is the fraction of labeled chunks in the full retrieved pool. Recall@10 uses
only returned chunks, and precision@10 divides relevant returns by ten.
In preview mode the returns are the highest-ranked candidates. With verification
enabled the returns are accepted candidates. Each query reports the pool size,
the number of verifier attempts (`vlm_calls`, including errors), and the number
returned. A logical attempt counts once even with a local verifier.

## RQ3: compositional filtering

Reports candidate recall, precision@10, recall@10, color-conditioned candidate
counts, and VLM calls.

## Vehicle-pair example

`run_relation_demo.py` takes candidate windows in input order. Its local
predicate checks lane membership and longitudinal order at two timestamps.
It stops at the budget, pool exhaustion, or ten accepts. A returned interval
earns precision credit for strictly positive overlap with a labeled event.
Recall uses a maximum one-to-one matching of returns to events in that video.
Precision@10 always uses ten as its denominator.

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
