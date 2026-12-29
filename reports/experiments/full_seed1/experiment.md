# Full, seed 1

This exploratory comparison uses learned weights over individual sublayers. The final checkpoint follows 3,175 updates. The [reconstruction](../../../docs/untrained-baselines.md) took place after the trained results were known.

[Training record](../full_seed1.md) · [Initialized record](../../untrained/runs/full_seed1.md) · [Trained scores](../../evaluation/full_seed1.json) · [Initialized scores](../../untrained/evaluation/full_seed1.json)

Lower normalized mean squared error (NMSE) means a closer forecast over the full test split.

| Dataset | Steps | Initialized NMSE | Trained NMSE | Persistence NMSE |
|---|---:|---:|---:|---:|
| Convection | 1 | 57.5132 | 106.888 | 0.0414165 |
| Convection | 12 | 2,430.69 | 15,304.6 | 0.217383 |
| Convection | 24 | 4,186.76 | 27,033.9 | 0.329564 |
| Radiative | 1 | 0.151676 | 0.141771 | 0.152938 |
| Radiative | 12 | 0.400829 | 0.339909 | 0.419013 |
| Radiative | 24 | 0.574278 | 0.436698 | 0.540279 |

[Learnings](learnings.md) · [Design and index](../experiments.md) · [Persistence](../persistence/experiment.md)
