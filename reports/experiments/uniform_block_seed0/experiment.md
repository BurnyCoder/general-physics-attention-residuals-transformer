# Uniform Block, seed 0

This exploratory control uses equal weights over groups throughout training. The final checkpoint follows 3,175 updates. The [reconstruction](../../../docs/untrained-baselines.md) took place after the trained results were known.

[Training record](../uniform_block_seed0.md) · [Initialized record](../../untrained/runs/uniform_block_seed0.md) · [Trained scores](../../evaluation/uniform_block_seed0.json) · [Initialized scores](../../untrained/evaluation/uniform_block_seed0.json)

Lower normalized mean squared error (NMSE) means a closer forecast over the full test split.

| Dataset | Steps | Initialized NMSE | Trained NMSE | Persistence NMSE |
|---|---:|---:|---:|---:|
| Convection | 1 | 143.667 | 233.469 | 0.0414165 |
| Convection | 12 | 6,758.61 | 20,095.3 | 0.217383 |
| Convection | 24 | 12,699 | 21,681.6 | 0.329564 |
| Radiative | 1 | 0.155341 | 0.144651 | 0.152938 |
| Radiative | 12 | 0.54091 | 0.341596 | 0.419013 |
| Radiative | 24 | 0.994475 | 0.55847 | 0.540279 |

[Learnings](learnings.md) · [Design and index](../experiments.md) · [Persistence](../persistence/experiment.md)
