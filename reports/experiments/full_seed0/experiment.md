# Full, seed 0

This exploratory comparison uses learned weights over individual sublayers. The final checkpoint follows 3,175 updates. The [reconstruction](../../../docs/untrained-baselines.md) took place after the trained results were known.

[Training record](../full_seed0.md) · [Initialized record](../../untrained/runs/full_seed0.md) · [Trained scores](../../evaluation/full_seed0.json) · [Initialized scores](../../untrained/evaluation/full_seed0.json)

Lower normalized mean squared error (NMSE) means a closer forecast over the full test split.

| Dataset | Steps | Initialized NMSE | Trained NMSE | Persistence NMSE |
|---|---:|---:|---:|---:|
| Convection | 1 | 11.8328 | 43.0203 | 0.0414165 |
| Convection | 12 | 566.75 | 15,813 | 0.217383 |
| Convection | 24 | 1,103.51 | 34,504.3 | 0.329564 |
| Radiative | 1 | 0.153171 | 0.13765 | 0.152938 |
| Radiative | 12 | 0.429435 | 0.300589 | 0.419013 |
| Radiative | 24 | 0.579135 | 0.428543 | 0.540279 |

[Learnings](learnings.md) · [Design and index](../experiments.md) · [Persistence](../persistence/experiment.md)
