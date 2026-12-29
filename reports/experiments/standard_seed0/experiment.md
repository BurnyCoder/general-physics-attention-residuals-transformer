# Standard, seed 0

This primary baseline uses additive residuals. The final checkpoint follows 3,175 updates. The [reconstruction](../../../docs/untrained-baselines.md) took place after the trained results were known.

[Training record](../standard_seed0.md) · [Initialized record](../../untrained/runs/standard_seed0.md) · [Trained scores](../../evaluation/standard_seed0.json) · [Initialized scores](../../untrained/evaluation/standard_seed0.json)

Lower normalized mean squared error (NMSE) means a closer forecast over the full test split.

| Dataset | Steps | Initialized NMSE | Trained NMSE | Persistence NMSE |
|---|---:|---:|---:|---:|
| Convection | 1 | 7,055.46 | 310.274 | 0.0414165 |
| Convection | 12 | 337,309 | 31,067.7 | 0.217383 |
| Convection | 24 | 1.20757e+06 | 37,565.3 | 0.329564 |
| Radiative | 1 | 0.265604 | 0.14074 | 0.152938 |
| Radiative | 12 | 7.22475 | 0.383242 | 0.419013 |
| Radiative | 24 | 57.7189 | 0.687216 | 0.540279 |

[Learnings](learnings.md) · [Design and index](../experiments.md) · [Persistence](../persistence/experiment.md)
