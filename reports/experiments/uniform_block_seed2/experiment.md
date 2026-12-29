# Uniform Block, seed 2

This exploratory control uses equal weights over groups throughout training. The final checkpoint follows 3,175 updates. The [reconstruction](../../../docs/untrained-baselines.md) took place after the trained results were known.

[Training record](../uniform_block_seed2.md) · [Initialized record](../../untrained/runs/uniform_block_seed2.md) · [Trained scores](../../evaluation/uniform_block_seed2.json) · [Initialized scores](../../untrained/evaluation/uniform_block_seed2.json)

Lower normalized mean squared error (NMSE) means a closer forecast over the full test split.

| Dataset | Steps | Initialized NMSE | Trained NMSE | Persistence NMSE |
|---|---:|---:|---:|---:|
| Convection | 1 | 174.363 | 195.332 | 0.0414165 |
| Convection | 12 | 7,061.03 | 28,689.4 | 0.217383 |
| Convection | 24 | 12,177.7 | 30,238.7 | 0.329564 |
| Radiative | 1 | 0.154913 | 0.144848 | 0.152938 |
| Radiative | 12 | 0.520824 | 0.368003 | 0.419013 |
| Radiative | 24 | 0.92205 | 0.701351 | 0.540279 |

[Learnings](learnings.md) · [Design and index](../experiments.md) · [Persistence](../persistence/experiment.md)
