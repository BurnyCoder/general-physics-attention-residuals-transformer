# Independent reconstruction of the paired result

29 December 2026 · [Protocol](../../docs/protocol.md#primary-endpoint-and-inference) · [Raw scores](../evaluation/) · [Independent calculation](../../scripts/verify_seed_statistics.py) · [Full precision](../../results/seed-statistics.json)

## Prespecified comparison

Block reduced the primary endpoint by **24.52%** relative to Standard, with a transformed 95% t interval of **11.56% to 35.58%** and an exact two-sided sign-flip p-value of **0.03125**. The interval clears the prespecified 5% practical threshold. The p-value tests the zero-centered sign-symmetry null. It does not test the practical threshold or the ranking against all baselines.

For each horizon, first average the three scores within each trajectory, then the trajectories within each dataset. For seed $i$, let $D_i$ be the average across the two datasets of the log of the Block score divided by the Standard score, with the ratio taken inside the logarithm. The 6 effects have mean -0.281303 and sample SD 0.150958. Transform the mean using $1-\exp(\bar D)$. For the interval, apply the same decreasing transformation to the endpoints of $\bar D\pm t_{0.975,5}s/\sqrt{6}$ in reverse order. See [NIST on confidence limits](https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm).

| Seed | Convection reduction | Radiative reduction | Paired log ratio | Paired reduction | Pooled reduction excluding this seed |
|---:|---:|---:|---:|---:|---:|
| 0 | 5.76% | 20.87% | -0.14668 | 13.64% | 26.53% |
| 1 | 16.66% | 31.35% | -0.27921 | 24.36% | 24.55% |
| 2 | 20.27% | 29.52% | -0.28820 | 25.04% | 24.42% |
| 3 | 45.69% | 24.09% | -0.44303 | 35.79% | 22.04% |
| 4 | -16.86% | 27.00% | -0.07947 | 7.64% | 27.51% |
| 5 | 46.22% | 24.59% | -0.45123 | 36.32% | 21.91% |

Negative reductions indicate a larger error with Block. Every combined effect favors Block. One convection comparison favors Standard. The final column is a retrospective influence check and each row there uses a different smaller sample.

Under independent sign invariance, all 64 sign patterns are equally probable conditional on the absolute effects. Only the two patterns with a common sign attain the observed absolute mean. The result is the smallest attainable two-sided p-value. Losing unanimity would prevent rejection at 0.05. Exchangeability within each pair is sufficient, while a zero mean alone is insufficient. The t interval additionally relies on independent, approximately Gaussian effects. A small fixed set of paired seeds cannot establish these assumptions. Frames, pixels and test trajectories do not add independent training replicates. See [SciPy, paired permutations](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html).

The [prospective grid](../power_sensitivity.csv) gives simulated rejection probabilities for a true 5% reduction of 96.9% at SD 0.02, 37.1% at SD 0.05, 11.6% at SD 0.1, 5.1% at SD 0.2. These scenarios assume Gaussian log effects and are not estimates of power based on the observed effect. The [verifier](../../scripts/verify_seed_statistics.py) checks all 12 scenarios. A non-rejection in a small control group would carry little evidence of equivalence.

## Sensitivity to start time

Post hoc, the standardized velocity target had a spatial mean square below the NMSE stabilizer in 338/360 convection cases at the first start, 0/360 at the middle start and 0/360 at the last. Each case is one velocity component at one forecast step in one test trajectory. This makes the first start especially sensitive to small absolute errors. Using just the two later starts on both datasets gives a descriptive paired error reduction of 21.72%. The primary result retains all starts. The review checked the aggregation of all 2,952 window records. Arrays allowed direct rescoring for 98 examples, including 2 reconstructed persistence examples and 24 of 864 primary windows.

| Starts included | Convection | Radiative | Combined |
|---|---:|---:|---:|
| All (primary) | 22.68% | 26.32% | 24.52% |
| First | 22.68% | 12.90% | 17.93% |
| Middle | 11.51% | 38.14% | 26.01% |
| Last | 15.58% | 16.52% | 16.05% |
| Omit first | 13.00% | 29.57% | 21.72% |
| Omit middle | 22.68% | 15.15% | 19.00% |
| Omit last | 22.68% | 30.91% | 26.91% |

Each row uses the same start selection on both datasets and repeats the entire aggregation before taking ratios. All values are geometric relative reductions across paired seeds. Only the combined entry in the first row is confirmatory. The other entries are descriptive. No extra significance tests or alternate denominators were used. The result keeps its direction across these selections. Its magnitude depends on the window and cannot be generalized to an arbitrary start distribution.

## Audit boundary

Reconciled rows by table include metrics (186), initialized (108), parameters (864), diagnostics (155), stability (62), interventions (72). The [field review](2026-12-29-fields.md) separates scores reconstructed from forecasts from aggregation of stored numbers. The [primary record](../primary_analysis.json) remains unchanged. Arithmetic agreement alone cannot verify the historical generation of every prediction.
