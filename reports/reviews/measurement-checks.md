# Independent check of the saved measurements

The [calculation](../../scripts/recheck_measurements.py) starts with the
[prespecified endpoint](../../docs/protocol.md), the [test manifest](../data_manifest.json),
[evaluation windows](../evaluation/) and [later initialization controls](../untrained/evaluation/).
It imports no study code. The [machine-readable results](measurement-checks.json)
give the checked counts and estimates. The [prior control specification](../../docs/untrained-baselines.md)
dates those additional comparisons relative to the trained results.

## What can be reproduced

Run these commands from the repository root in the locked environment. The first
checks the verifier on synthetic cases. The second uses the published archive.
The third additionally needs the original storage directory with the processed
grids, visual arrays and training logs. Use the actual path in place of
`<STUDY_ROOT>`. Neither command that reads results executes a model.

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:HIP_VISIBLE_DEVICES = '-1'
uv run --no-sync python -m pytest -q tests/test_recheck_measurements.py
uv run --no-sync python scripts/recheck_measurements.py
uv run --no-sync python scripts/recheck_measurements.py --storage '<STUDY_ROOT>'
```

The verifier requires the complete planned archive. It stops on missing pairs,
duplicate table keys, mismatched source identities, incomplete forecasts or
invalid inputs to the logarithm. It checks full-precision values with relative
tolerance `1e-10` and absolute tolerance `1e-12` to allow for summation order
and serialization. It compares all [training records](../training_completion.json)
with the [frozen schedule](../frozen_protocol.json). The storage check also tests
the recorded log digests, step order, learning rate, median update time, throughput
and reported memory allocation. The [budget](../gpu_budget.json) measures
recorded session times. A sum of these times cannot exclude unrecorded activity.

## Interpreting the primary estimate

For each paired seed, average the two dataset log error ratios, giving each
dataset equal weight. The [primary reduction](../primary_analysis.json) is one
minus the exponential of the mean of those seed effects. This differs from a
ratio of the [arithmetic means](../accuracy_summary.csv).

The independent calculation enumerates all sign assignments. It counts outcomes
at least as extreme as the observed absolute mean, including numerical ties.
This agrees with the [paired sign permutation convention](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html).
Every seed favors Block on the combined measure, so only the two all-aligned
assignments reach the observed magnitude. Exact enumeration assumes that the
joint null distribution is invariant under the separate sign changes. A zero
mean alone does not ensure this symmetry.

The [Student t interval](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.t.html)
uses the sample standard deviation of seed log ratios. Transforming the endpoints
to reductions reverses their order. The interval clears the [practical threshold](../../docs/protocol.md)
under independent, approximately normal seed effects on the fixed test population.
It does not quantify uncertainty across new datasets, simulations or physical
systems. The [manifest](../data_manifest.json) records no matching whole-trajectory
hash across splits within a dataset. Every test trajectory shares an initial-state
hash with training at a different parameter setting.

For the [planned power sensitivity](../power_sensitivity.json), the verifier
uses the [noncentral t distribution](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.nct.html)
with the stated effect and hypothetical dispersion. It allows absolute error
`1e-7` between numerical implementations. Under the assumed continuous Gaussian
model and planned sample size, rejection by the exact test requires every seed
effect to have the same sign. The theoretical probability is
`p^n + (1-p)^n`, where `p` is the Gaussian probability of a positive effect.
The verifier checks the reported Monte Carlo frequencies against this value
within five binomial simulation standard deviations plus a single draw. This
is a numerical check of the simulation, with no change to the primary test.

## Controls and limits

- The [intervention ratios](../interventions.csv) compare each modified model
  with its original predictions on exactly the same subset. Each reported
  mean ratio averages the individual seed ratios. All selected convection
  trajectories share one Rayleigh number. The radiative subset covers only
  the settings listed in the [reconstruction](measurement-checks.json).
- The exploratory Full and Uniform Block ratios compare only common seeds
  with the same equal weighting on the log scale as the primary estimate.
  The [initialization comparison](../untrained/comparison.csv) instead uses
  the ratio of trained and initialized arithmetic means within each dataset.
  No new significance test is attached to either comparison.
- Local processed grids allow independent checks of training means and population
  standard deviations, persistence errors and the sign of radiative target
  pressure and density. For saved first-window forecasts, the verifier also checks
  target alignment, inactive channels, normalized field errors and [physical
  diagnostics](../physical_diagnostics.csv) using [finite differences](https://numpy.org/doc/stable/reference/generated/numpy.gradient.html).
  Other learned windows retain scores rather than full fields. Their aggregation
  can be checked, but their field errors cannot be independently regenerated
  from those scores. Synthetic tests cannot establish the historical GPU arithmetic.
