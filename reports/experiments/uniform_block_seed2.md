# uniform_block_seed2

Status: **complete**. Completed updates: 3175.

Method, data, optimization rationale, fixed endpoints, and analysis assumptions are specified once in [the protocol](../../docs/protocol.md). This run uses the paired initialization and data schedule for its seed.

[Archived trajectory and window errors](../evaluation/uniform_block_seed2.json)

## Measured twelve-step errors

- rayleigh_benard_uniform: 28689.43414710991
- turbulent_radiative_layer_2D: 0.3680027474815684

## Interpretation and learnings

This single run cannot establish a seed-robust architecture effect. Interpret it with the preregistered paired analysis and all failures. No explanation of its error is inferred from a single curve.

The [completed-study interpretation](../interpretation.md) discusses absolute persistence comparisons, physical failures, controls, and the post-hoc metric diagnosis.

Exact run metadata:

```json
{
  "mode": "uniform_block",
  "seed": 2,
  "updates": 3175,
  "microbatch": 4,
  "freeze_sha256": "fcdfc583a123a39706e60fc87aa83bce07be52baa2e13154bc5f02e2c9d2eda4",
  "commit": "4583931575ec13683da4beb18a66ccb4fd4c2d3e",
  "status": "complete",
  "started": "2026-10-26T03:06:29+00:00",
  "step": 3175,
  "prior_seconds": 0,
  "seconds": 2238.1576907000053,
  "peak_memory_bytes": 362658816,
  "ended": "2026-10-26T03:43:48+00:00"
}
```
