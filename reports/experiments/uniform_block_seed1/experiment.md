# Uniform Block, seed 1

This exploratory control uses equal weights over groups throughout training. The final checkpoint follows 3,175 updates. The [reconstruction](../../../docs/untrained-baselines.md) took place after the trained results were known.

[Training record](../uniform_block_seed1.md) · [Initialized record](../../untrained/runs/uniform_block_seed1.md) · [Trained scores](../../evaluation/uniform_block_seed1.json) · [Initialized scores](../../untrained/evaluation/uniform_block_seed1.json)

Lower normalized mean squared error (NMSE) means a closer forecast over the full test split.

| Dataset | Steps | Initialized NMSE | Trained NMSE | Persistence NMSE |
|---|---:|---:|---:|---:|
| Convection | 1 | 234.276 | 173.072 | 0.0414165 |
| Convection | 12 | 9,522.65 | 26,176.3 | 0.217383 |
| Convection | 24 | 16,728.5 | 35,032.7 | 0.329564 |
| Radiative | 1 | 0.154 | 0.144359 | 0.152938 |
| Radiative | 12 | 0.512778 | 0.332437 | 0.419013 |
| Radiative | 24 | 0.955396 | 0.524579 | 0.540279 |

[Learnings](learnings.md) · [Design and index](../experiments.md) · [Persistence](../persistence/experiment.md)
