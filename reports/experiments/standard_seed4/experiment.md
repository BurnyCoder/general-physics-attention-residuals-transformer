# Standard, seed 4

This primary baseline uses additive residuals. The final checkpoint follows 3,175 updates. The [reconstruction](../../../docs/untrained-baselines.md) took place after the trained results were known.

[Training record](../standard_seed4.md) · [Initialized record](../../untrained/runs/standard_seed4.md) · [Trained scores](../../evaluation/standard_seed4.json) · [Initialized scores](../../untrained/evaluation/standard_seed4.json)

Lower normalized mean squared error (NMSE) means a closer forecast over the full test split.

| Dataset | Steps | Initialized NMSE | Trained NMSE | Persistence NMSE |
|---|---:|---:|---:|---:|
| Convection | 1 | 7,362.61 | 270.575 | 0.0414165 |
| Convection | 12 | 338,998 | 34,420 | 0.217383 |
| Convection | 24 | 1.25969e+06 | 42,241.4 | 0.329564 |
| Radiative | 1 | 0.266389 | 0.143312 | 0.152938 |
| Radiative | 12 | 7.45941 | 0.395711 | 0.419013 |
| Radiative | 24 | 50.1624 | 0.711386 | 0.540279 |

[Learnings](learnings.md) · [Design and index](../experiments.md) · [Persistence](../persistence/experiment.md)
