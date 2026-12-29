# Run matrix and status

The [generated experiment index](experiments/experiments.md) joins each final checkpoint to its own initialized comparison, per-dataset score and record. The [original execution order](frozen_protocol.json), [run table](experiments.csv), [training completion records](training_completion.json) and [per-run times and memory](costs.csv) retain the underlying measurements. All planned training runs are complete. No new runs were scheduled for the review.

| Group | Change from paired baseline | Evidential role |
|---|---|---|
| Standard | Original additive residuals | Reference for the fixed primary comparison |
| Block | Learned depth attention over groups of four sublayer outputs | Paired primary alternative |
| Full | Routes over individual earlier sublayer outputs | Exploratory change to grouping |
| Uniform Block | Frozen equal weighting over the Block source bank | Exploratory training control |
| Initialized variants | Reconstruct the corresponding model with zero updates | Post-hoc control for architecture and initialization |
| Persistence | Repeat the last observed frame | Deterministic reference on the same test population |
| Uniform and shuffled interventions | Change routing in the trained Block checkpoint | Matched subset only, retaining the unmodified reference on that subset |

The [training specification](../docs/protocol.md#runs-optimization-and-budget) fixes the optimizer, sample schedule and final-checkpoint rule. The [profile](profiling.md) determines the shared update budget before outcomes. Equal exposure costs different amounts of time. The [ledger](gpu_budget.json) measures GPU-phase wall time and retains failed attempts. PyTorch peak allocated memory in the cost table does not measure total device usage or host RAM. The available records do not support a dollar cost, full CPU utilization series or a historical host-memory peak per run. [Future studies](../README.md#to-do-and-next-steps) have no allocated run time or cost.
