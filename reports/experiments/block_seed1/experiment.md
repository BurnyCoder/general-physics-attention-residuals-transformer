# Block, seed 1

This primary treatment uses learned weights over groups of sublayers. The final checkpoint follows 3,175 updates. The [reconstruction](../../../docs/untrained-baselines.md) took place after the trained results were known.

[Training record](../block_seed1.md) · [Initialized record](../../untrained/runs/block_seed1.md) · [Trained scores](../../evaluation/block_seed1.json) · [Initialized scores](../../untrained/evaluation/block_seed1.json)

Lower normalized mean squared error (NMSE) means a closer forecast over the full test split.

| Dataset | Steps | Initialized NMSE | Trained NMSE | Persistence NMSE |
|---|---:|---:|---:|---:|
| Convection | 1 | 234.276 | 150.357 | 0.0414165 |
| Convection | 12 | 9,522.65 | 27,437 | 0.217383 |
| Convection | 24 | 16,728.5 | 39,563 | 0.329564 |
| Radiative | 1 | 0.154 | 0.134106 | 0.152938 |
| Radiative | 12 | 0.512778 | 0.300929 | 0.419013 |
| Radiative | 24 | 0.955396 | 0.431923 | 0.540279 |

## Routing interventions

Each [matched comparison](../../interventions.csv) measures 12-step error after replacing the trained routing weights with equal weights or randomly permuting them across sources. The ratio divides the altered error by the ordinary error on the same subset.

| Routing | Dataset | Trajectories | Ordinary subset | Altered | Ratio |
|---|---|---:|---:|---:|---:|
| [Uniform](../../evaluation/block_seed1_uniform.json) | Convection | 4 | 16,093.8 | 58,066.7 | 3.608× |
| [Uniform](../../evaluation/block_seed1_uniform.json) | Radiative | 4 | 0.316626 | 0.943996 | 2.981× |
| [Shuffled](../../evaluation/block_seed1_shuffle.json) | Convection | 4 | 16,093.8 | 32,099.6 | 1.995× |
| [Shuffled](../../evaluation/block_seed1_shuffle.json) | Radiative | 4 | 0.316626 | 1.47588 | 4.661× |

[Learnings](learnings.md) · [Design and index](../experiments.md) · [Persistence](../persistence/experiment.md)
