# Block, seed 0

This primary treatment uses learned weights over groups of sublayers. The final checkpoint follows 3,175 updates. The [reconstruction](../../../docs/untrained-baselines.md) took place after the trained results were known.

[Training record](../block_seed0.md) · [Initialized record](../../untrained/runs/block_seed0.md) · [Trained scores](../../evaluation/block_seed0.json) · [Initialized scores](../../untrained/evaluation/block_seed0.json)

Lower normalized mean squared error (NMSE) means a closer forecast over the full test split.

| Dataset | Steps | Initialized NMSE | Trained NMSE | Persistence NMSE |
|---|---:|---:|---:|---:|
| Convection | 1 | 143.667 | 148.014 | 0.0414165 |
| Convection | 12 | 6,758.61 | 29,278 | 0.217383 |
| Convection | 24 | 12,699 | 35,530.6 | 0.329564 |
| Radiative | 1 | 0.155341 | 0.136604 | 0.152938 |
| Radiative | 12 | 0.54091 | 0.303272 | 0.419013 |
| Radiative | 24 | 0.994475 | 0.490738 | 0.540279 |

## Routing interventions

Each [matched comparison](../../interventions.csv) measures 12-step error after replacing the trained routing weights with equal weights or randomly permuting them across sources. The ratio divides the altered error by the ordinary error on the same subset.

| Routing | Dataset | Trajectories | Ordinary subset | Altered | Ratio |
|---|---|---:|---:|---:|---:|
| [Uniform](../../evaluation/block_seed0_uniform.json) | Convection | 4 | 18,807.4 | 38,339.9 | 2.039× |
| [Uniform](../../evaluation/block_seed0_uniform.json) | Radiative | 4 | 0.320121 | 1.40474 | 4.388× |
| [Shuffled](../../evaluation/block_seed0_shuffle.json) | Convection | 4 | 18,807.4 | 39,114.3 | 2.080× |
| [Shuffled](../../evaluation/block_seed0_shuffle.json) | Radiative | 4 | 0.320121 | 1.48955 | 4.653× |

[Learnings](learnings.md) · [Design and index](../experiments.md) · [Persistence](../persistence/experiment.md)
