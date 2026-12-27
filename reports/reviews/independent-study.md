# Independent review of the physics transformer study

27 December 2026 · [Starting revision](https://github.com/BurnyCoder/general-physics-attention-residuals-transformer/tree/a4f6701c495aba5f7e592ce91c15c689f26290ba) · [File inventory](coverage.csv) · [Publication checks](README.md)

**The primary comparison holds for the stated endpoint.** The most consequential qualification concerns convection. A model can lose badly to persistence on average while doing better at the two later forecast starts. The aggregate alone obscures that distinction. There is also evidence against treating the radiative model as a physically reliable solver.

## What survives independent calculation

The [frozen study design](../../docs/protocol.md), [training records](../training_completion.json) and [saved windows](../evaluation/) determine the analysis. Earlier reviews and their calculations were excluded as evidence. The [independent calculation](../../scripts/recheck_measurements.py) does not import the study implementation. See the [computed results](measurement-checks.json) and [checks and assumptions](measurement-checks.md).

| Question | Evidence and interpretation |
| --- | --- |
| Does Block improve the prespecified error measure? | All six pairs favor Block. Its estimated reduction relative to Standard is 24.52%, with a transformed 95% Student t interval of 11.56% to 35.58%. The interval clears the [5% threshold](../../docs/protocol.md#primary-endpoint-and-inference) under the seed assumptions. |
| How strong is the test? | Two of the 64 sign assignments are at least as extreme as observed, giving a two-sided p-value of 0.03125. This is the smallest attainable two-sided value here. It relies on sign symmetry under the null. The sample size is six pairs, regardless of the number of grid cells. |
| Does Block win on every dataset, seed and measurement? | No. Its [mean 12-step radiative score](../accuracy_summary.csv) ranks first in the specified full-test comparison. Full has lower error for [seed zero](../metrics.csv). The headline was selected after observing results. The primary test does not establish significance for this ranking. |
| Does training help relative to initialization? | [Post-hoc comparisons](../untrained/comparison.csv) show lower radiative error for every architecture. Convection error increases for all three routing variants relative to their own reconstructed initial states. These later controls cannot change the prior hypothesis. |
| Does the study identify why the change works? | [Matched routing interventions](../interventions.csv) increase error on the selected subset. Later states can change as a consequence. The three-seed comparison with [fixed averaging](../metrics.csv) has mixed signs, and the intervention subset covers only one convection parameter setting. A unique causal explanation is unresolved. |
| Do lower errors imply physical reliability? | [Radiative predictions](../physical_diagnostics.csv) have negative density in 27.30% of cells for Block and 26.04% for Standard, averaged over runs, trajectories, windows and all 24 steps. The [independent target check](measurement-checks.json) found no negative density or pressure in the corresponding coarsened targets. The original evaluator recorded only the prediction fractions. |

## How much does the first window matter?

The [new table](../window_errors.csv) covers every scheduled origin for the trained and initialized architectures and persistence on both systems. It uses the original 12-step errors. For each dataset and variant, average by trajectory and run at each origin. Divide the first mean by the sum of all three means to measure its contribution. The [generator](../../src/gphyt_attnres_study/window_errors.py) checks that the equally weighted average recovers each archived endpoint.

On convection the first window contributes more than 99.999% of the total error for each trained architecture. Block has lower mean error than persistence at the middle and final starts, and its own initialized counterpart is also worse there. On radiative flow, the first window contributes less than a quarter of the total for trained Block. The breakdown is descriptive and post hoc. It neither drops the first window nor adds a significance test.

The first saved convection example has very low standardized velocity target energy. The fixed denominator can amplify errors there. The calculation by window locates the concentration in time. Establishing this field-level cause for every individual forecast would require more saved predictions. See the [metric definition](../../docs/protocol.md#primary-endpoint-and-inference) and [example decomposition](../interpretation.md#absolute-failures-matter).

## What the archive can establish

- **Recalculated.** The [numerical review](measurement-checks.md) reconciles the 49 evaluations, 984 trajectory records, 2,952 windows and 14 original CSV tables. It checks all 57,150 recorded optimizer updates for consistency, without executing any. The training schedule fixes data exposure and update count. [GPU phase times](../gpu_budget.json) differ by architecture and include overhead. Cost-table throughput divides batch size by the median update duration.
- **Checked against arrays.** The saved grids reproduce the normalization statistics and all persistence windows. The 98 archived first-window previews allow direct comparison with targets, including the control cases. Elsewhere only the reported errors can be aggregated. The analysis does not reproduce training, test checkpoint fidelity by inference, or establish the arithmetic of previous GPU kernels.
- **Generalization.** Every test trajectory shares its first frame with training at a different parameter value. No fixed four-frame test input exactly matched any eligible four-frame training input in the [retrospective context comparison](methods-and-data.md). Neither result rules out strong dependence between simulations.
- **Checked against sources.** The [methods review](methods-and-data.md) traces GPhyT, Attention Residuals, The Well, the reference operator, local changes, schedule and data handling. The human protocol and dated amendments retain their original meaning. [AGENTS.md](../../AGENTS.md) defines working rules. Its requirements alone do not prove historical compliance.

## Corrections and verification

| Location | Correction and test |
| --- | --- |
| [Scoring](../../src/gphyt_attnres_study/evaluation.py) | A synthetic NaN in an absent target could contaminate the denominator. The [test](../../tests/test_independent_methods.py) now distinguishes absent channels from nonfinite active targets. The archived inactive channels are zero, so this fix changes no archived score. |
| [README](../../README.md) and [generator](../../src/gphyt_attnres_study/readme.py) | Qualify the headline by metric, horizon and timing. Derive fixed-averaging comparisons directly from seed results. Reject [duplicate seeds and incomplete interventions](../../tests/test_readme.py). Clarify the rolling context, source bank, plot scale and the scope of the historical checkpoint check. |
| [Paper](../../paper/main.pdf) and [experiment reports](../experiments/) | Cite measurements, distinguish forecast starts, state sign-test assumptions, identify the protocol differences and update the authorship details. Link each trained run to its archived trajectory errors. Retain the original estimates and all figures. |
| [Interactive and static visuals](visuals.md) | Fix field orientation, clipping, stale selections, uncertainty limits and deterministic baseline labels. Preserve all GIFs, videos and historical screenshots. The MP4 captions now explain the original target-only scales. |
| [Hub model cards](../../src/gphyt_attnres_study/cards.py) | Separate card generation from the full publisher. The [test](../../tests/test_model_cards.py) renders all four cards from the archive without importing the model library. [Original publication receipt](../publication.json). |

The paper and site were rebuilt in isolation from copies of saved inputs. All original numerical CSVs matched. The independent browser checks exercised six animation controls, eight saved field selections, the forecast slider, the dataset, horizon, run and curve controls, desktop and phone layouts, and all four local dashboard tabs. The [coverage check](../../scripts/check_audit_coverage.py) confirms file retention, README image references, relative Markdown paths, unchanged original evaluation files and identical paper copies. It checks file presence and identity separately from scientific interpretation.

### Coverage and limits

The [inventory](coverage.csv) accounts for every tracked file in the clean starting checkout. There were no additional untracked study sources to reconcile. The [inventory script](../../scripts/check_audit_coverage.py) classifies 52 original files as revised and 240 as retained within the indicated scope. It excludes 17 previous reviews, audit scripts and publication receipts as evidence. Three files have narrower checks. The lockfile and bundled Plotly library were identified as dependencies, and the CUDA verification script was read without execution. No original tracked file was inaccessible. These counts describe files, not independent observations or a tally of true sentences.

| Claim group | Evidence, check and outcome | Where the result is used |
| --- | --- | --- |
| Study design versus subsequent decisions | Compare the [original protocol](../../docs/protocol.md), [frozen settings](../frozen_protocol.json), [later control design](../../docs/untrained-baselines.md) and [run history](../execution.md). The forecast-start analysis and emphasis on radiative flow followed evaluation. Neither changes the endpoint. | [README](../../README.md), [paper](../../paper/main.tex), [interpretation](../interpretation.md), [summary](../summary.md), [cards](../../src/gphyt_attnres_study/cards.py), [viewer](../../site/index.html) |
| Architecture, data, precision and scope | Compare the [pinned code](../../vendor/provenance.json), [adapter](../../src/gphyt_attnres_study/model.py), raw files and prepared samples. All 36 input file digests matched the [manifest](../data_manifest.json). Sampling, resolution, finite differences and precision constrain transfer of claims from the original papers. | [Methods](../../paper/methods.tex), [source notes](../../docs/sources.md), [methods review](methods-and-data.md), README, diagrams and model cards |
| Completion, resource limits and costs | Check the [run receipts](../training_completion.json), logs, [costs](../costs.csv) and [ledger](../gpu_budget.json). All planned trained runs reached their fixed step count. The earlier total excludes subsequent initialization controls. Timing and allocation figures apply to the recorded machine and phases. | [Execution](../execution.md), [release history](../../docs/completion.md), [experiments](../experiments/), [dashboard](../../src/gphyt_attnres_study/dashboard.py), viewer and paper |
| Errors, uncertainty, baselines and controls | Reconcile all 1,609 original CSV rows with the [independent calculation](measurement-checks.json). Compare the [trained](../experiments/) and [initialized](../untrained/runs/) reports against the underlying evaluations. All 36 run documents agreed. The seven [generated results tables](../../paper/results.tex) contained 50 matching rows. The [export](../../site/data/study.json) matched all 360 rows across seven data tables and all 12 routing records. The exports preserve the original primary creation date separately from the rebuild timestamps. | [Primary record](../primary_analysis.json), [paper results](../../paper/results.tex), [post-hoc table](../../paper/window-errors.tex), [control report](../untrained/summary.md), README, summary graphics, viewer, dashboard and model cards |
| Physics, failure cases and mechanism | Check [target signs](measurement-checks.json), [predicted fractions](../physical_diagnostics.csv), [subset ratios](../interventions.csv) and the [window table](../window_errors.csv). Lower error coexists with physical failures. The tests do not isolate the effect of learned selection during training. | [Discussion](../../paper/discussion.tex), [interpretation](../interpretation.md), README, public viewer, dashboard and model cards |
| Examples and plot conventions | Compare the [saved examples, field orientation, ranges, labels and frame counts](visuals.md). All 22 README image references and 13 manuscript graphics remain. Historical captures and the original videos retain their original presentation with clarified captions. | [Animations](../animations/README.md), [videos](../videos/README.md), [figures](../figures/), README, viewer, dashboard, paper and model-card links |

The designated storage contained the simulation inputs, processed grids, run records, logs, evaluation files, saved visual arrays and staged model releases. The isolated rebuild used copies of the non-weight reporting inputs. The [forecast-start generator](../../src/gphyt_attnres_study/window_errors.py) now requires evaluations from the active storage directory during a rebuild, preventing an old checkout from filling absent inputs. The recorded file checks are independent of any previous review folders. Credentials, package caches, earlier manuscript previews and redundant publication staging files have no role in the numerical reconstruction.

**Remaining uncertainty.** The 98 field previews and 72 persistence windows allow direct array checks. The other learned forecasts have scores only in this archive. There are no historical step-zero weights to compare with the reconstructed controls. No test establishes that unrecorded hardware activity was absent or that the prespecified analysis generalizes to other systems. A full numerical rerun and historical GPU verification were excluded. These limits prevent a guarantee about every calculation behind the saved measurements.

### Reproduce the review

Use the [locked environment](../../README.md#install) and a checkout with the starting commit available. The [numerical](measurement-checks.md), [methods](methods-and-data.md) and [visual](visuals.md) notes give the storage requirements and optional checks. The CPU test selection excludes the optimizer and checkpoint-resume exercise. Tests of current code cannot certify historical behavior. Verify release claims using the dated records, not the mere availability of a test.

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:HIP_VISIBLE_DEVICES = '-1'
$env:MPLBACKEND = 'Agg'
uv run --no-sync python scripts/recheck_measurements.py
uv run --no-sync python scripts/check_method_sources.py
uv run --no-sync python -m gphyt_attnres_study.window_errors
uv run --no-sync python -m pytest -q --deselect=tests/test_experiment.py::test_checkpoint_restores_optimizer_and_sample_rng
node --test tests/viewer.test.cjs
uv run --no-sync python scripts/check_audit_coverage.py
```

On Windows with Python 3.13.18, 110 selected Python tests passed and the optimizer-resume test was deselected. All three Node tests passed with Node 24.22.1. The [NeurIPS reporting guidance](https://neurips.cc/public/guides/PaperChecklist) informs the checks on evidence, scope, reproducibility and uncertainty. This review does not certify third-party internals or validate every pixel of every archived forecast.
