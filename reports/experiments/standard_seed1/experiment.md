# Standard, seed 1

This primary baseline uses additive residuals. The final checkpoint follows 3,175 updates. The [reconstruction](../../../docs/untrained-baselines.md) took place after the trained results were known.

[Training record](../standard_seed1.md) · [Initialized record](../../untrained/runs/standard_seed1.md) · [Trained scores](../../evaluation/standard_seed1.json) · [Initialized scores](../../untrained/evaluation/standard_seed1.json)

Lower normalized mean squared error (NMSE) means a closer forecast over the full test split.

| Dataset | Steps | Initialized NMSE | Trained NMSE | Persistence NMSE |
|---|---:|---:|---:|---:|
| Convection | 1 | 9,586.05 | 394.899 | 0.0414165 |
| Convection | 12 | 405,010 | 32,921.3 | 0.217383 |
| Convection | 24 | 1.7282e+06 | 42,841.2 | 0.329564 |
| Radiative | 1 | 0.275958 | 0.143472 | 0.152938 |
| Radiative | 12 | 6.40722 | 0.438368 | 0.419013 |
| Radiative | 24 | 51.7374 | 0.852659 | 0.540279 |

[Learnings](learnings.md) · [Design and index](../experiments.md) · [Persistence](../persistence/experiment.md)
