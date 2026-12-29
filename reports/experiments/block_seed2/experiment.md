# Block, seed 2

This primary treatment uses learned weights over groups of sublayers. The final checkpoint follows 3,175 updates. The [reconstruction](../../../docs/untrained-baselines.md) took place after the trained results were known.

[Training record](../block_seed2.md) · [Initialized record](../../untrained/runs/block_seed2.md) · [Trained scores](../../evaluation/block_seed2.json) · [Initialized scores](../../untrained/evaluation/block_seed2.json)

Lower normalized mean squared error (NMSE) means a closer forecast over the full test split.

| Dataset | Steps | Initialized NMSE | Trained NMSE | Persistence NMSE |
|---|---:|---:|---:|---:|
| Convection | 1 | 174.363 | 156.374 | 0.0414165 |
| Convection | 12 | 7,061.03 | 27,481.5 | 0.217383 |
| Convection | 24 | 12,177.7 | 39,336.3 | 0.329564 |
| Radiative | 1 | 0.154913 | 0.130629 | 0.152938 |
| Radiative | 12 | 0.520824 | 0.271887 | 0.419013 |
| Radiative | 24 | 0.92205 | 0.373539 | 0.540279 |

## Routing interventions

Each [matched comparison](../../interventions.csv) measures 12-step error after replacing the trained routing weights with equal weights or randomly permuting them across sources. The ratio divides the altered error by the ordinary error on the same subset.

| Routing | Dataset | Trajectories | Ordinary subset | Altered | Ratio |
|---|---|---:|---:|---:|---:|
| [Uniform](../../evaluation/block_seed2_uniform.json) | Convection | 4 | 14,142.3 | 26,226.1 | 1.854× |
| [Uniform](../../evaluation/block_seed2_uniform.json) | Radiative | 4 | 0.273847 | 0.752197 | 2.747× |
| [Shuffled](../../evaluation/block_seed2_shuffle.json) | Convection | 4 | 14,142.3 | 51,756.1 | 3.660× |
| [Shuffled](../../evaluation/block_seed2_shuffle.json) | Radiative | 4 | 0.273847 | 1.37762 | 5.031× |

[Learnings](learnings.md) · [Design and index](../experiments.md) · [Persistence](../persistence/experiment.md)
