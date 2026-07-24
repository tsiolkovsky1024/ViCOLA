# Scope and limitations

- Private evaluation videos, annotations, model weights, credentials, and
  unreleased baseline code are not included. Reviewers must supply compatible
  local inputs.
- RQ1 in this package evaluates ViCOLA only. It does not recreate third-party
  baselines whose code or redistribution terms are outside the artifact.
- Hosted VLM behavior can change with provider, model revision, region, and
  date. The compact released prompt preserves the verification interface but
  does not promise bit-exact reproduction of submission-time responses.
- Detector, tracker, and embedding results depend on configured checkpoints,
  GPU libraries, decoding backend, and numerical precision.
- The reference query parser covers object, color, action, count, aggregation,
  and simple temporal language used by the public workflow. Unusual phrasing
  may require an application-specific parser extension.
- Drift refresh operates on detected time intervals. It cannot recover events
  that the detector and embedding stack fail to represent.
- Runtime and cost results are meaningful only with the hardware, dataset,
  endpoint, and concurrency conditions recorded alongside the output.

This scope exposes the paper's core computation and complete query flow while
protecting unpublished data and exploratory research assets during review.
