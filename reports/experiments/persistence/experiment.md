# Persistence

Repeat the last observed frame at every forecast step. This deterministic comparison uses no fitted weights, optimizer or training seed.

| Dataset | Forecast steps | NMSE |
|---|---:|---:|
| Convection | 1 | 0.0414165 |
| Convection | 12 | 0.217383 |
| Convection | 24 | 0.329564 |
| Radiative | 1 | 0.152938 |
| Radiative | 12 | 0.419013 |
| Radiative | 24 | 0.540279 |

[Window scores](../../evaluation/persistence.json) · [Learnings](learnings.md) · [Index](../experiments.md)
