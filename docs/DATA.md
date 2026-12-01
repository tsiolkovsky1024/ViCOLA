# Data and model preparation

The repository does not redistribute videos, annotations, model weights, or API
credentials. Configure local resources in a copy of
`configs/paths.example.json`; do not commit the local copy.

## Video inputs and sketches

`data.video_root` contains the input MP4 files. Every file is decoded in
presentation order. Its stem becomes `video_id`, and frames are grouped into
`runtime.chunk_seconds` intervals.

For each chunk, the public precomputation path records:

- start/end timestamps and selected keyframe timestamps;
- tracked object labels, track identifiers, colors, actions, and motion;
- an OpenCLIP visual embedding;
- lightweight drift metadata used by interval refresh.

The resulting store is newline-delimited JSON. It is reusable across queries and
can be inspected without loading the model stack.

The default YOLO/ByteTrack adapter supplies classes and tracks. Action and
color queries require the corresponding tags in the input sketches or detector
observations. The offline demo supplies both.

## Labels

RQ1 reads `ground_truth.json` under `data.class_label_root`; RQ2--RQ4 read it
under `data.action_label_root`. The file is one object keyed by query text:

```json
{
  "find red cars": {
    "events": [
      {"video_id": "camera_01", "chunk_id": 12},
      {"video_id": "camera_01", "chunk_id": 13}
    ],
    "count": 2
  }
}
```

`events` supports ranking metrics and `count` supports counting error. A query
may provide either field when the experiment does not require both.

## Paired tracks in the offline example

The [synthetic input](../examples/truck_behind_car.json) contains one video and
an ordered list of proposed windows. Each window gives its interval in seconds
and a car and truck track. Each track has an ID, a directed lane ID, and two
longitudinal positions sampled at the beginning and end of the interval.
Positions increase in the lane's travel direction. The separate `events` list
contains labeled intervals for scoring. Pass a file of this form to
`run_relation_demo.py --input PATH`.

## Models and hosted verification

The example configuration names a YOLO detector, an OpenCLIP visual/text
encoder, and a Chat-Completions-compatible VLM endpoint. Set the token in the
environment variable named by `vlm.api_key_env`; never put tokens in a
configuration file.

Only keyframes selected after sketch retrieval are sent to the remote verifier.
Review the provider's data policy before enabling live calls.
