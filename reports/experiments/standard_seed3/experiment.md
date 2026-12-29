# Standard, seed 3

This primary baseline uses additive residuals. The final checkpoint follows 3,175 updates. The [reconstruction](../../../docs/untrained-baselines.md) took place after the trained results were known.

[Training record](../standard_seed3.md) · [Initialized record](../../untrained/runs/standard_seed3.md) · [Trained scores](../../evaluation/standard_seed3.json) · [Initialized scores](../../untrained/evaluation/standard_seed3.json)

Lower normalized mean squared error (NMSE) means a closer forecast over the full test split.

| Dataset | Steps | Initialized NMSE | Trained NMSE | Persistence NMSE |
|---|---:|---:|---:|---:|
| Convection | 1 | 8,551.82 | 372.777 | 0.0414165 |
| Convection | 12 | 405,335 | 59,270.3 | 0.217383 |
| Convection | 24 | 1.75189e+06 | 58,942.9 | 0.329564 |
| Radiative | 1 | 0.269676 | 0.141913 | 0.152938 |
| Radiative | 12 | 7.88743 | 0.372479 | 0.419013 |
| Radiative | 24 | 61.6668 | 0.643877 | 0.540279 |

[Learnings](learnings.md) · [Design and index](../experiments.md) · [Persistence](../persistence/experiment.md)
