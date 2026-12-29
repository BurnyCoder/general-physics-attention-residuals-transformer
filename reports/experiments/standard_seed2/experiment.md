# Standard, seed 2

This primary baseline uses additive residuals. The final checkpoint follows 3,175 updates. The [reconstruction](../../../docs/untrained-baselines.md) took place after the trained results were known.

[Training record](../standard_seed2.md) · [Initialized record](../../untrained/runs/standard_seed2.md) · [Trained scores](../../evaluation/standard_seed2.json) · [Initialized scores](../../untrained/evaluation/standard_seed2.json)

Lower normalized mean squared error (NMSE) means a closer forecast over the full test split.

| Dataset | Steps | Initialized NMSE | Trained NMSE | Persistence NMSE |
|---|---:|---:|---:|---:|
| Convection | 1 | 8,073.95 | 346.441 | 0.0414165 |
| Convection | 12 | 313,091 | 34,469.5 | 0.217383 |
| Convection | 24 | 1.18929e+06 | 39,913.5 | 0.329564 |
| Radiative | 1 | 0.273774 | 0.140331 | 0.152938 |
| Radiative | 12 | 7.07116 | 0.385764 | 0.419013 |
| Radiative | 24 | 57.8277 | 0.646907 | 0.540279 |

[Learnings](learnings.md) · [Design and index](../experiments.md) · [Persistence](../persistence/experiment.md)
