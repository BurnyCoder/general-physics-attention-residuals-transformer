# Block, seed 5

This primary treatment uses learned weights over groups of sublayers. The final checkpoint follows 3,175 updates. The [reconstruction](../../../docs/untrained-baselines.md) took place after the trained results were known.

[Training record](../block_seed5.md) · [Initialized record](../../untrained/runs/block_seed5.md) · [Trained scores](../../evaluation/block_seed5.json) · [Initialized scores](../../untrained/evaluation/block_seed5.json)

Lower normalized mean squared error (NMSE) means a closer forecast over the full test split.

| Dataset | Steps | Initialized NMSE | Trained NMSE | Persistence NMSE |
|---|---:|---:|---:|---:|
| Convection | 1 | 190.18 | 309.361 | 0.0414165 |
| Convection | 12 | 7,965.93 | 23,424.7 | 0.217383 |
| Convection | 24 | 14,855.4 | 36,517.9 | 0.329564 |
| Radiative | 1 | 0.156443 | 0.131883 | 0.152938 |
| Radiative | 12 | 0.580668 | 0.28736 | 0.419013 |
| Radiative | 24 | 1.07717 | 0.444461 | 0.540279 |

## Routing interventions

Each [matched comparison](../../interventions.csv) measures 12-step error after replacing the trained routing weights with equal weights or randomly permuting them across sources. The ratio divides the altered error by the ordinary error on the same subset.

| Routing | Dataset | Trajectories | Ordinary subset | Altered | Ratio |
|---|---|---:|---:|---:|---:|
| [Uniform](../../evaluation/block_seed5_uniform.json) | Convection | 4 | 9,530.71 | 32,971 | 3.459× |
| [Uniform](../../evaluation/block_seed5_uniform.json) | Radiative | 4 | 0.279579 | 3.11547 | 11.143× |
| [Shuffled](../../evaluation/block_seed5_shuffle.json) | Convection | 4 | 9,530.71 | 44,562.7 | 4.676× |
| [Shuffled](../../evaluation/block_seed5_shuffle.json) | Radiative | 4 | 0.279579 | 2.97503 | 10.641× |

[Learnings](learnings.md) · [Design and index](../experiments.md) · [Persistence](../persistence/experiment.md)
