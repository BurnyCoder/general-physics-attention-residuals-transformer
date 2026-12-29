# Block, seed 4

This primary treatment uses learned weights over groups of sublayers. The final checkpoint follows 3,175 updates. The [reconstruction](../../../docs/untrained-baselines.md) took place after the trained results were known.

[Training record](../block_seed4.md) · [Initialized record](../../untrained/runs/block_seed4.md) · [Trained scores](../../evaluation/block_seed4.json) · [Initialized scores](../../untrained/evaluation/block_seed4.json)

Lower normalized mean squared error (NMSE) means a closer forecast over the full test split.

| Dataset | Steps | Initialized NMSE | Trained NMSE | Persistence NMSE |
|---|---:|---:|---:|---:|
| Convection | 1 | 204.051 | 161.224 | 0.0414165 |
| Convection | 12 | 8,691.7 | 40,223 | 0.217383 |
| Convection | 24 | 15,728.4 | 51,448.8 | 0.329564 |
| Radiative | 1 | 0.157031 | 0.136617 | 0.152938 |
| Radiative | 12 | 0.613931 | 0.28886 | 0.419013 |
| Radiative | 24 | 1.20311 | 0.422077 | 0.540279 |

## Routing interventions

Each [matched comparison](../../interventions.csv) measures 12-step error after replacing the trained routing weights with equal weights or randomly permuting them across sources. The ratio divides the altered error by the ordinary error on the same subset.

| Routing | Dataset | Trajectories | Ordinary subset | Altered | Ratio |
|---|---|---:|---:|---:|---:|
| [Uniform](../../evaluation/block_seed4_uniform.json) | Convection | 4 | 29,170.1 | 58,290.1 | 1.998× |
| [Uniform](../../evaluation/block_seed4_uniform.json) | Radiative | 4 | 0.312981 | 1.69197 | 5.406× |
| [Shuffled](../../evaluation/block_seed4_shuffle.json) | Convection | 4 | 29,170.1 | 47,278.5 | 1.621× |
| [Shuffled](../../evaluation/block_seed4_shuffle.json) | Radiative | 4 | 0.312981 | 5.36562 | 17.144× |

[Learnings](learnings.md) · [Design and index](../experiments.md) · [Persistence](../persistence/experiment.md)
