# Standard, seed 5

This primary baseline uses additive residuals. The final checkpoint follows 3,175 updates. The [reconstruction](../../../docs/untrained-baselines.md) took place after the trained results were known.

[Training record](../standard_seed5.md) · [Initialized record](../../untrained/runs/standard_seed5.md) · [Trained scores](../../evaluation/standard_seed5.json) · [Initialized scores](../../untrained/evaluation/standard_seed5.json)

Lower normalized mean squared error (NMSE) means a closer forecast over the full test split.

| Dataset | Steps | Initialized NMSE | Trained NMSE | Persistence NMSE |
|---|---:|---:|---:|---:|
| Convection | 1 | 7,374.86 | 313.579 | 0.0414165 |
| Convection | 12 | 304,710 | 43,556.2 | 0.217383 |
| Convection | 24 | 1.02454e+06 | 52,137.7 | 0.329564 |
| Radiative | 1 | 0.260431 | 0.143176 | 0.152938 |
| Radiative | 12 | 6.0753 | 0.381049 | 0.419013 |
| Radiative | 24 | 43.6677 | 0.674929 | 0.540279 |

[Learnings](learnings.md) · [Design and index](../experiments.md) · [Persistence](../persistence/experiment.md)
