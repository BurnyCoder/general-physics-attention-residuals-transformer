# Full, seed 2

This exploratory comparison uses learned weights over individual sublayers. The final checkpoint follows 3,175 updates. The [reconstruction](../../../docs/untrained-baselines.md) took place after the trained results were known.

[Training record](../full_seed2.md) · [Initialized record](../../untrained/runs/full_seed2.md) · [Trained scores](../../evaluation/full_seed2.json) · [Initialized scores](../../untrained/evaluation/full_seed2.json)

Lower normalized mean squared error (NMSE) means a closer forecast over the full test split.

| Dataset | Steps | Initialized NMSE | Trained NMSE | Persistence NMSE |
|---|---:|---:|---:|---:|
| Convection | 1 | 21.9586 | 129.124 | 0.0414165 |
| Convection | 12 | 998.566 | 24,075.8 | 0.217383 |
| Convection | 24 | 1,906.64 | 32,243.2 | 0.329564 |
| Radiative | 1 | 0.152472 | 0.134837 | 0.152938 |
| Radiative | 12 | 0.409022 | 0.311561 | 0.419013 |
| Radiative | 24 | 0.541431 | 0.44194 | 0.540279 |

[Learnings](learnings.md) · [Design and index](../experiments.md) · [Persistence](../persistence/experiment.md)
