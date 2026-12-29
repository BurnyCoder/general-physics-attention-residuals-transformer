# Independent review progress

29 December 2026, UTC. [Review plan](plan.md) · [Study status](runs.md) · [Scientific verdict](reviews/2026-12-29-review.md)

- The primary score reconstruction, vendor and log checks, saved-field comparison, publication review and focused regression tests passed. See the [seed analysis](reviews/2026-12-29-statistics.md), [architecture](reviews/2026-12-29-methods.md), [saved examples](reviews/2026-12-29-fields.md) and [media](reviews/2026-12-29-media.md).
- At 21:25 the raw simulation pass had finished the convection files and was processing the radiative files. The [data record](reviews/2026-12-29-data.md) documents the final scope. The full file and split checks subsequently passed for both datasets. No exact test target frame appeared in training, though early inputs can be very similar. See [the recorded measurements](../results/archive-data.json).
- The [combined relative improvement](primary_analysis.json) survives recalculation. The [convection failure and physical limitations](interpretation.md) remain. A matched output-scale control is an unrun proposal.
- This review used local CPU and disk. No model execution, GPU usage, cloud training or paid inference was requested or started. CPU utilization and peak host memory were not instrumented. The [study ledger](gpu_budget.json) covers the original experiment. No new training budget was consumed.
