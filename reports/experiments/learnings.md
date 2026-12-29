# What the experiments establish

The [paired analysis](../primary_analysis.json) estimates a 24.52% reduction in 12-step error for Block relative to Standard across 6 seeds (95% interval 11.56% to 35.58%, exact two-sided p = 0.03125). The comparison averages log error ratios, giving both datasets equal weight. The interval assumes independent, approximately normal seed effects on these fixed test cases. The [paired permutation test](../../docs/protocol.md) requires invariance under independent sign reversals under its null hypothesis.

## Did the trained model beat its reconstructed initialization?

Each value counts paired seeds with lower trained error at the primary horizon. These [post-hoc comparisons](../untrained/comparison.csv) use reconstructed starting weights. The [initialization protocol](../../docs/untrained-baselines.md) explains that the original training runs did not retain step-zero checkpoints.

| Architecture | Convection | Radiative |
|---|---:|---:|
| Standard | 6/6 | 6/6 |
| Block | 0/6 | 6/6 |
| Full | 0/3 | 3/3 |
| Uniform Block | 0/3 | 3/3 |

## Limits of the comparison

The [persistence benchmark](persistence/learnings.md) exposes the absolute convection failure. Low standardized velocity energy gives early convection errors high weight. The [field checks](../reviews/2026-12-29-fields.md) document that sensitivity. Radiative error can fall while [negative density](../physical_diagnostics.csv) persists.

Both [routing interventions](../interventions.csv) increased the subset's mean error at the primary horizon for each measured seed and dataset. This shows dependence on routing in those trained models. Training with uniform weights lets the network adapt throughout optimization. The [exploratory controls](../metrics.csv) therefore answer a different question. Neither comparison inherits the primary test's significance.

The [architecture sources](../../docs/sources.md) motivate weighting earlier layers by their content. Block and Uniform Block start with the same weights on their common seeds. Their [matching forecasts](../reviews/2026-12-29-fields.md) at initialization give no independent evidence for learned routing.

[Shared initial conditions](../data-preparation.md), coarse resolution and a single optimization schedule limit generalization.
