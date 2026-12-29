# Block, seed 3

This primary treatment uses learned weights over groups of sublayers. The final checkpoint follows 3,175 updates. The [reconstruction](../../../docs/untrained-baselines.md) took place after the trained results were known.

[Training record](../block_seed3.md) · [Initialized record](../../untrained/runs/block_seed3.md) · [Trained scores](../../evaluation/block_seed3.json) · [Initialized scores](../../untrained/evaluation/block_seed3.json)

Lower normalized mean squared error (NMSE) means a closer forecast over the full test split.

| Dataset | Steps | Initialized NMSE | Trained NMSE | Persistence NMSE |
|---|---:|---:|---:|---:|
| Convection | 1 | 207.841 | 165.461 | 0.0414165 |
| Convection | 12 | 9,041.11 | 32,191.6 | 0.217383 |
| Convection | 24 | 16,551.5 | 42,149 | 0.329564 |
| Radiative | 1 | 0.158342 | 0.129463 | 0.152938 |
| Radiative | 12 | 0.667112 | 0.282736 | 0.419013 |
| Radiative | 24 | 1.35733 | 0.399362 | 0.540279 |

## Routing interventions

Each [matched comparison](../../interventions.csv) measures 12-step error after replacing the trained routing weights with equal weights or randomly permuting them across sources. The ratio divides the altered error by the ordinary error on the same subset.

| Routing | Dataset | Trajectories | Ordinary subset | Altered | Ratio |
|---|---|---:|---:|---:|---:|
| [Uniform](../../evaluation/block_seed3_uniform.json) | Convection | 4 | 17,560.3 | 42,712.7 | 2.432× |
| [Uniform](../../evaluation/block_seed3_uniform.json) | Radiative | 4 | 0.279676 | 5.11013 | 18.272× |
| [Shuffled](../../evaluation/block_seed3_shuffle.json) | Convection | 4 | 17,560.3 | 30,732.6 | 1.750× |
| [Shuffled](../../evaluation/block_seed3_shuffle.json) | Radiative | 4 | 0.279676 | 4.19844 | 15.012× |

[Learnings](learnings.md) · [Design and index](../experiments.md) · [Persistence](../persistence/experiment.md)
