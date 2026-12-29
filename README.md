<!-- readme-headline:start -->

# GPhyT with Block Attention Residuals has the lowest mean 12-step radiative-flow error among the tested models

**On the full radiative test split, GPhyT + Block Attention Residuals ranks first by mean 12-step normalized mean squared error (NMSE) at 0.28917 across four trained models, four initialized models and persistence. That is 26.38% lower than GPhyT without Attention Residuals (0.39277) and 30.99% lower than persistence (0.41901).** It also has lower mean error than trained Full Attention Residuals (0.31735) and trained Uniform Block (0.34735), and than all four untrained models. [Trained and persistence scores](reports/accuracy_summary.csv) · [Untrained scores](reports/untrained/accuracy_summary.csv)

This descriptive ranking was chosen for emphasis after seeing results. It varies by seed. Standard and Block use six seeds each, Full and Uniform Block use three each, and persistence has no seed. Initialized controls are post-hoc. The preregistered two-dataset test remains separate and does not establish significance against every comparator. Block still has the lowest mean among the trained variants on shared seeds 0–2; Full Attention Residuals beats it in seed 0 (0.30059 vs 0.30327). [Matched seed scores](reports/metrics.csv)

**Unchanged preregistered result across both datasets:** Block Attention Residuals reduce the paired 12-step error endpoint by **24.52% versus GPhyT without Attention Residuals** (95% CI **11.56–35.58%**, exact paired **p = 0.03125**, six pairs). This inference concerns the equally weighted two-dataset comparison, not the radiative ranking against all baselines. All six primary pairs favor Block. The baseline retains GPhyT's original additive residual connections and transformer self-attention; `standard` means **without Attention Residuals**, not without self-attention. [Primary analysis](reports/primary_analysis.json)
<!-- readme-headline:end -->

This repository compares GPhyT **with and without Attention Residuals**, trained the same way from scratch on two physics datasets. It reuses the official GPhyT backbone and FLA's Attention Residuals operator and evaluates free-running forecasts across paired seeds within a fixed GPU-hour budget. `uv run gphyt-study readme` regenerates the marked result sections and summary graphics from the committed records. See the [independent review](reports/reviews/2026-12-29-review.md) for what could be recalculated from those records.

**[Paper (PDF)](paper/main.pdf)** · **[Interactive results explorer](https://burnycoder.github.io/general-physics-attention-residuals-transformer/)** · **[Hugging Face model collection](https://huggingface.co/collections/BurnyCoder/gphyt-attention-residuals-6adee5fe6ceb5f9ae1ccb873)** · **[Rollout videos](reports/videos)** · **[Live training dashboard](#dashboard-and-public-viewer)** · **[All experiments](reports/summary.md)**

## TL;DR

<!-- readme-tldr:start -->

- **What:** a controlled test of whether *Attention Residuals* (AttnRes), which replace a transformer's fixed "add every layer's output" residual stream with learned attention over earlier layers ([Kimi Team, 2026](https://arxiv.org/abs/2603.15031)), improve the *General Physics Transformer* (GPhyT, [Wiesner et al., 2025](https://arxiv.org/abs/2509.13805)) at forecasting two 2-D fluid simulations from [The Well](https://arxiv.org/abs/2412.00568) (Rayleigh–Bénard convection and a turbulent radiative layer).
- **Why:** the AttnRes paper reports that standard PreNorm residuals accumulate layer outputs with fixed unit weights, so hidden states grow with depth and each layer's contribution is diluted; it reported gains in language models. GPhyT uses the same additive residual design and is rolled out autoregressively, so whether the fix transfers to physics forecasting is an open, testable question.
- **How it works:** each model sees 4 frames at a common stride and predicts the next sampled frame. During stride-one evaluation, its own predictions are fed back for up to 24 steps and compared with the simulator's ground truth using normalized mean squared error (NMSE, lower is better).
- **Method:** four depth-composition variants on one GPhyT-S backbone (12 layers, width 192, about 7.9M parameters): the original additive residuals, Block AttnRes (the method under test), Full AttnRes, and a fixed-averaging Uniform Block control. Paired seeds share initial backbone weights and the exact training examples; every trained run takes 3,175 updates at effective batch 16. The primary endpoint, test, and 5% practical threshold were [preregistered](docs/protocol.md); initialized (zero-update) controls were added post hoc.
- **Positive results:** Block has the lowest mean radiative-flow 12-step error of all nine tested models (0.28917). On the preregistered two-dataset endpoint it reduces error by 24.52% versus GPhyT without AttnRes (95% CI 11.56–35.58%, exact p = 0.03125, six paired seeds).
- **Negative results:** on convection, every trained model is far worse than simply repeating the last frame (persistence 0.21738 vs 18,397.80–39,284.16 NMSE), and training made all three routing variants *worse* than their own untrained initializations there. Block also predicts more physically impossible negative densities than the baseline (27.30% vs 26.04% of cells) and costs more GPU time and memory. Whether *learned* routing beats *fixed* averaging is unresolved.
- **Novelty:** this study tests a transfer of an existing mechanism. It combines the [upstream backbone and reference operator](vendor/provenance.json) with a [local implementation of the depth connections](src/gphyt_attnres_study/model.py). What this repository adds is the controlled test itself (AttnRes inside a physics-forecasting backbone, with paired seeds, a preregistered endpoint, and untrained, fixed-averaging, and random-routing controls). Web, GitHub, Hugging Face, and Kaggle searches found no identical study, which is not proof that none exists ([source review](docs/sources.md)).
- **Stack:** PyTorch (BF16 autocast), the official [GPhyT](https://github.com/FloWsnr/General-Physics-Transformer) and [FLA AttnRes](https://github.com/fla-org/flash-linear-attention) code (vendored), [uv](https://docs.astral.sh/uv/), SciPy/statsmodels, Matplotlib, Streamlit/Plotly, LaTeX, GitHub Pages, and Hugging Face.
<!-- readme-tldr:end -->

## The whole study in one picture

**For an X/Twitter post** (16:9):

![One-image summary of the study for X/Twitter: setup, radiative-flow ranking of all nine models, the preregistered paired effect, and the convection failure](assets/summary-x.png)

**As a NeurIPS-style poster:**

![Poster: motivation, method diagram, setup and controls, main result, preregistered endpoint, error versus horizon, convection negative result, example forecasts versus ground truth, takeaways and limitations](assets/poster.png)

Both images are drawn by [`summary_figures.py`](src/gphyt_attnres_study/summary_figures.py) from the same committed facts as this page. On log-scale axes they use dots, not bars, and untrained (post-hoc) controls are hollow.

## Architecture

![Architecture and controlled comparison](assets/architecture.svg)

The comparison changes **how each transformer sublayer and the final output read earlier activations** (the "depth composition"). At initialization the routed models average their available sources. The final read goes straight to the affine detokenizer without a final LayerNorm, so this also changes signal scale. The effect cannot be assigned uniquely to learned selection ([equations and code review](reports/reviews/2026-12-29-methods.md)). Tokenizer, attention and MLP modules, detokenizer, and GPhyT's outer next-state update are the unchanged upstream code. The graph below follows the FLA reference operator ([`vendor/fla_attnres.py`](vendor/fla_attnres.py)) and the project's source schedule ([`model.py`](src/gphyt_attnres_study/model.py)).

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart TB
  IN["Context frames + finite differences → patch tokens → embedding h0"]
  subgraph STD["Baseline: no Attention Residuals"]
    S1["x ← x + Attn(Norm(x))"] --> S2["x ← x + MLP(Norm(x))"] --> S3["repeat per layer"]
  end
  subgraph AR["Block / Full / Uniform Block AttnRes"]
    BANK["Source bank v_i<br/>Block: h0, block sums, partial sum<br/>Full: h0, every sublayer output"] --> READ["Depth read before each sublayer<br/>α_i = softmax_i(w_l · RMSNorm(v_i)); input = Σ α_i v_i<br/>Uniform Block: w_l frozen at 0 → equal weights (a mean)"] --> SUB["Attn(Norm) or MLP(Norm)<br/>Full: append the raw output<br/>Block: add it to the current block sum<br/>repeat per sublayer"]
  end
  IN --> S1
  IN --> BANK
  S3 --> OUT["Detokenizer → next frame = last frame + increment"]
  SUB -- "final depth read" --> OUT
```

- **Standard residuals (baseline):** each sublayer adds its output to one running sum with weight 1, as in the upstream GPhyT code.
- **Block Attention Residuals (method under test):** sublayer outputs are summed within fixed-size blocks. Before every sublayer, a learned per-site pseudo-query `w_l` scores the RMS-normalized embedding, completed block sums, and any nonempty partial block. A softmax over those depth sources gives the weights, and the sublayer receives their weighted sum ([Attention Residuals, eq. 2–6](https://arxiv.org/abs/2603.15031)).
- **Full Attention Residuals (exploratory):** the read includes the embedding and every preceding raw sublayer output.
- **Uniform Block (control):** the Block source schedule with queries frozen at zero, so every source gets equal weight (a mean, not the standard sum). It tests whether *learning* the weights matters.
- Queries start at zero and key-normalization scales at one, so every learned read starts as a uniform mean ([FLA reference](https://github.com/fla-org/flash-linear-attention/blob/a400aff6ec0eb81cc88721aedba782cd7d535357/fla/ops/attnres/naive.py), [protocol](docs/protocol.md)).

## Results at a glance

<!-- readme-results:start -->

| Model | Role | Seeds | Convection 12-step NMSE ↓ | Radiative-layer 12-step NMSE ↓ |
| --- | --- | --- | --- | --- |
| **GPhyT without Attention Residuals** (`standard`) | Trained baseline | 6 | 39,284.16 | 0.39277 |
| **GPhyT + Block Attention Residuals** (`block`) | New method | 6 | 30,005.97 | 0.28917 |
| Full Attention Residuals | Exploratory architecture | 3 | 18,397.80 | 0.31735 |
| Uniform Block | Trained fixed-averaging control | 3 | 24,987.04 | 0.34735 |
| GPhyT without Attention Residuals, **untrained** | Initialized baseline (0 updates) | 6 | 350,741.97 | 7.02088 |
| GPhyT + Block Attention Residuals, **untrained** | Initialized baseline (0 updates) | 6 | 8,173.50 | 0.57270 |
| Full Attention Residuals, **untrained** | Initialized baseline (0 updates) | 3 | 1,332.00 | 0.41310 |
| Uniform Block, **untrained** | Initialized fixed-averaging control (0 updates) | 3 | 7,780.76 | 0.52484 |
| Persistence | Parameter-free baseline | deterministic | 0.21738 | 0.41901 |

Values cover the **full test population** (24 test trajectories × 3 fixed windows), with arithmetic seed means from the [trained-model and persistence scores](reports/accuracy_summary.csv) and [untrained-model scores](reports/untrained/accuracy_summary.csv). The untrained rows are **post-hoc controls with zero optimizer updates**, evaluated on the same test population and architecture-specific seeds as their trained counterparts; they do not enter the original confirmatory comparison. The separate preregistered 24.52% result uses the six primary pairs and equally weighted dataset **log-error ratios**, not the ratio of these table means. Standard and Block use seeds 0–5; Full and Uniform Block use seeds 0–2; persistence has no seed uncertainty. See the [paper tables](paper/main.pdf) and the [trained](reports/accuracy_summary.csv) and [initialized](reports/untrained/accuracy_summary.csv) CSVs for all horizons and seed intervals.

**Why the convection average is so large (post hoc).** The three forecast starts have equal weight. The first accounts for 99.99941% of Block’s summed 12-step error across seeds and trajectories. Block’s mean NMSE there is 90,017.39 versus 0.04172 for persistence. In the middle and last windows Block has lower mean error (0.34056 vs 0.41193 and 0.18895 vs 0.19850). All windows remain in the primary comparison. [All models and both datasets](reports/window_errors.csv) · [Calculation](src/gphyt_attnres_study/window_errors.py)

**Independent checks.** Post hoc, the standardized velocity target had a spatial mean square below the NMSE stabilizer in 338/360 convection cases at the first start, 0/360 at the middle start and 0/360 at the last. Each case is one velocity component at one forecast step in one test trajectory. This makes the first start especially sensitive to small absolute errors. Using just the two later starts on both datasets gives a descriptive paired error reduction of 21.72%. The primary result retains all starts. The review checked the aggregation of all 2,952 window records. Arrays allowed direct rescoring for 98 examples, including 2 reconstructed persistence examples and 24 of 864 primary windows. [Field checks](results/saved-fields.json) · [All sensitivity estimates](results/seed-statistics.json)
<!-- readme-results:end -->

**Side by side: Block versus every comparator, at both datasets and both long horizons.**

<!-- readme-comparison:start -->

| Block mean error ÷ comparator mean error | Convection 12-step | Convection 24-step | Radiative 12-step | Radiative 24-step |
| --- | --- | --- | --- | --- |
| GPhyT without Attention Residuals (trained) | 0.76× · Block better | 0.89× · Block better | 0.74× · Block better | 0.61× · Block better |
| Full Attention Residuals (trained) | 1.63× · Block worse | 1.30× · Block worse | 0.91× · Block better | 0.98× · Block better |
| Uniform Block (trained) | 1.20× · Block worse | 1.41× · Block worse | 0.83× · Block better | 0.72× · Block better |
| Persistence | 138,033× · Block worse | 123,671× · Block worse | 0.69× · Block better | 0.79× · Block better |
| GPhyT without Attention Residuals (untrained, post-hoc) | 0.09× · Block better | 0.03× · Block better | 0.04× · Block better | 0.01× · Block better |
| GPhyT + Block Attention Residuals (untrained, post-hoc) | 3.67× · Block worse | 2.76× · Block worse | 0.50× · Block better | 0.39× · Block better |
| Full Attention Residuals (untrained, post-hoc) | 22.53× · Block worse | 16.99× · Block worse | 0.70× · Block better | 0.76× · Block better |
| Uniform Block (untrained, post-hoc) | 3.86× · Block worse | 2.94× · Block worse | 0.55× · Block better | 0.45× · Block better |

Ratios below 1 mean Block has the lower mean error. These are **descriptive ratios of arithmetic seed means** (Block: six seeds; Full and Uniform Block: three), not the preregistered paired estimand, and carry no significance claim. Matched three-seed comparisons are in the plain-language section below.
<!-- readme-comparison:end -->

![Mean seed NMSE versus forecast horizon for every trained architecture and persistence, convection and radiative flow](reports/figures/forecast_errors.png)

*Error versus forecast horizon (1, 12, and 24 steps; seed means, linear axes starting at zero).* On convection, persistence has a positive error too small to distinguish from zero on this scale. On radiative flow, Block and Full have lower mean error than persistence at all three reported horizons. Source: [accuracy_summary.csv](reports/accuracy_summary.csv).

![Paired seed effects and confidence interval](reports/figures/paired_effects.png)

*The preregistered endpoint.* Each dot is one paired seed: Block versus the baseline with matching initial weights and training examples. The diamond and bar show the pooled improvement and its 95% interval. The dashed line is the preregistered practical threshold. Source: [primary_analysis.json](reports/primary_analysis.json).

## Concrete inputs and outputs versus ground truth

<!-- readme-io:start -->

- **Input:** 4 sampled frames at a common stride, each with 5 standardized field channels (pressure, density, buoyancy, velocity x, velocity y; absent channels are zero and masked) on a 128×64 grid, plus GPhyT's finite-difference features.
- **Output:** the next frame. For evaluation the prediction is appended to the context and the model runs free for 24 steps from 3 fixed start windows per test trajectory; errors are reported at 1, 12, and 24 steps.
- **Ground truth:** the official simulation frames from The Well, area-averaged to the same grid. Convection panels show buoyancy (not temperature); radiative panels show density.
<!-- readme-io:end -->

## Animated physics fields

These synchronized GIFs show **all 24 saved forecast steps** for the same seed-zero first test trajectory/window, alongside ground truth and persistence. Each GIF uses one color scale across every model and time step; scales differ between GIFs. They show how the forecasts evolve, including their errors, without new inference or selected favorable cases. [Encoding, source hashes, and reproduction](reports/animations/README.md) · [Interactive animation selector and playback](https://burnycoder.github.io/general-physics-attention-residuals-transformer/#animations).

**All trained models — radiative flow (density):**

![Animated radiative density: truth, persistence, GPhyT without Attention Residuals, Block, Full, and Uniform Block](reports/animations/trained_radiative_flow.gif)

**All trained models — convection (buoyancy, not temperature):**

![Animated convection buoyancy: truth, persistence, GPhyT without Attention Residuals, Block, Full, and Uniform Block](reports/animations/trained_convection.gif)

### Initialized models and routing controls

**Initialized models, zero updates (post-hoc baselines):**

![Animated initialized radiative-flow models with truth and persistence](reports/animations/initialized_radiative_flow.gif)

![Animated initialized convection models with truth and persistence](reports/animations/initialized_convection.gif)

**Routing interventions on the same trained Block model:** original, uniform, and random-shuffled routing, with the trained GPhyT baseline, truth, and persistence.

![Animated radiative-flow routing interventions and matched baselines](reports/animations/interventions_radiative_flow.gif)

![Animated convection routing interventions and matched baselines](reports/animations/interventions_convection.gif)

Truth-versus-prediction MP4 clips for Standard and Block (seed 0, both datasets, all 24 steps) are in [reports/videos](reports/videos). These legacy clips use the truth range, so out-of-range predictions saturate. Their first spatial axis runs down the image. Use the GIFs above for shared ranges covering both truth and predictions.

### Still frames: every trained model on the same held-out case

![Ground truth and physics fields predicted by GPhyT without Attention Residuals, Block AttnRes, Full AttnRes, and Uniform Block](reports/figures/field_comparison.png)

**Matched visual examples:** ground truth and every trained variant use the same held-out case, seed 0, first test trajectory/window, and forecast step 12. Top: convection buoyancy (not temperature); bottom: radiative-layer density. Each row shares one color scale spanning all five panels without clipping; values are training-standardized. This comparison layout was added after results using the already fixed preview cases, rather than choosing cases by appearance. [Full-resolution figure](reports/figures/field_comparison.pdf) · [Interactive fields](https://burnycoder.github.io/general-physics-attention-residuals-transformer/#comparison).

## What the results mean

### In plain language

A fluid simulator solves physics equations step by step, which is slow. A neural network can instead learn to guess the next "frame" of a simulation from the last few frames, and then keep guessing by feeding its own guesses back in. This project tested a recent change to *how a transformer network passes information between its layers*. Normally every layer adds its result onto one running total. With **Attention Residuals**, each layer instead *chooses* how much to look at each earlier layer's result. We trained small models both ways on two simulated fluids: a fluid heated from below that churns (convection) and a turbulent gas layer that cools by radiating heat (radiative flow). We then let each model forecast many steps ahead and measured how far it drifted from the true simulation.

For the radiative layer, Block had the lowest mean 12-step error of the tested methods, including simply repeating the last frame (persistence). On convection, every neural model was far *worse* than just repeating the last frame, and training made the new versions worse than they were before training. Block beat standard GPhyT on mean error in both problems. It beat persistence on just one. These results do not establish that the models can reliably replace a simulator.

### For experts

- **Estimand and test.** For each paired seed, the endpoint averages the two datasets' log ratios of Block to standard 12-step trajectory-averaged NMSE. The reported improvement is one minus the exponential of the seed mean. Inference uses a two-sided exact sign-permutation test over all sign assignments and a Student-t interval on the seed log ratios, both specified in the [preregistered protocol](docs/protocol.md). Every pair favors Block, so the observed p-value is the smallest this number of pairs allows. Seeds are the replicates. The interval assumes independent, approximately normal paired log ratios. The [sign-flip test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html) requires invariance under independent sign reversals under the null. A zero mean alone is insufficient.
- **What is controlled.** Paired models use the same seeded backbone constructor, draw the same training examples from a separate sampler RNG, and use the same optimizer, schedule, update count, precision, and final-checkpoint rule. Historical step-zero checkpoints were never saved. The [reconstruction and sampler checks](reports/reviews/2026-12-29-methods.md) support pairing but cannot certify every historical weight. Equal updates match data exposure. Compute differs because all three AttnRes-style variants used more training time and peak memory than the baseline ([costs](reports/costs.csv)).
- **What is not established.** The nine-model radiative ranking is descriptive: Full and Uniform Block have fewer seeds, and the untrained controls were specified after results. It carries no significance claim against every comparator. Learned versus fixed routing is unresolved. The routing interventions show dependence on routing *inside trained Block models*, not that learned routing explains the Block–standard difference.
- **Metric caveat.** In a post-hoc decomposition of one saved convection example (Standard, seed 0, first test window), the two velocity terms dominate NMSE: their minimum standardized target energies fall below the fixed denominator stabilizer, so small target energy amplifies velocity errors. This explains one example's contributions, not every large error. The [decomposition of four fixed cases](reports/final_metric_audit.json) and the [interpretation](reports/interpretation.md) give the values; no metric setting was changed after outcomes.
- **Generalization caveat.** Test trajectories share first frames with training trajectories at other parameter settings ([data audit](reports/data-preparation.md)). A [retrospective comparison](reports/reviews/methods-and-data.md) found no exact match to the four-frame test inputs among eligible training contexts. The [independent split checks](reports/reviews/2026-12-29-data.md) found no exact match for a complete test context or target frame, before or after normalization. Some early contexts were very close. Every test trajectory shared its initial frame with training, so this cannot establish generalization to unseen initial conditions.

### Where the methods got better or worse

"Routing" means how the model mixes information from earlier layers.

<!-- readme-plain-language:start -->

- **Better than the original trained model:** Block made smaller average 12-step prediction errors on both physics datasets (30,005.97 vs 39,284.16 on convection; 0.28917 vs 0.39277 on radiative flow). Its preregistered combined error score was 24.52% lower. Full Attention Residuals also beat the original model on both datasets when comparing the same three seeds. [Measured errors](reports/metrics.csv)
- **Still much worse than a very simple baseline on convection:** persistence means predicting that the next frame will look exactly like the last observed frame. Every trained variant lost badly to this simple rule on convection under the study's fixed error measure (0.21738 for persistence). On radiative flow, GPhyT + Block Attention Residuals and Full Attention Residuals beat persistence at both 12 and 24 steps; GPhyT without Attention Residuals and Uniform Block beat it at 12 steps but fell behind at 24. [All forecast horizons](reports/accuracy_summary.csv)
- **Full versus Block was a tradeoff:** on the same three seeds, Full had lower 12-step error on convection (18,397.80 vs 28,065.50) but higher error on radiative flow (0.31735 vs 0.29203) than Block. These three-seed comparisons are exploratory; they do not establish a generally best architecture. [Matched runs](reports/metrics.csv)
- **Learning the routing weights did not clearly beat fixed averaging:** the trained Uniform Block control had lower convection error (24,987.04 vs 28,065.50) but higher radiative-flow error (0.34735 vs 0.29203) than Block on the same three seeds. Their combined log-ratio comparison favored Uniform Block in one and Block in two of the three seeds, so the extra benefit of learning these weights remains unresolved. [Matched measurements](reports/metrics.csv) · [Historical comparison](reports/final_metric_audit.json)
- **Disrupting a trained Block model made it worse:** replacing its learned routing with equal weights or randomly shuffling those weights increased 12-step error in all 24 seed × dataset × intervention comparisons on the smaller diagnostic subset (first four test trajectories per dataset; smallest increase ×1.62). The convection subset covers only one Rayleigh number. Changing the weights also changes later hidden states and forecast inputs. This test shows routing dependence in the trained models on that subset. It leaves the benefit over training with fixed averaging unresolved. [Matched intervention results](reports/interventions.csv) · [Subset and implementation](reports/reviews/methods-and-data.md)
- **Lower prediction error came with costs and physical mistakes:** Block and Full took longer to train (mean 2,460 s and 2,756 s per run versus 1,570 s) and used more peak GPU memory (366 and 546 MiB versus 278 MiB) than the original model in these runs. Block also produced more physically impossible negative-density cells than the original model in the 24-step radiative forecasts: 27.30% versus 26.04%. Better error scores therefore did not mean better behavior on every physical check. [Measured costs](reports/costs.csv) · [Physical diagnostics](reports/physical_diagnostics.csv)
- **The untrained baselines expose a training failure on convection:** training lowered 12-step radiative-flow error in all 18 architecture/seed comparisons. On convection, however, Block, Full, and Uniform Block became worse than their own initialized models in every tested seed; their mean errors increased by factors of **3.67, 13.81, 3.21**, respectively. The model without Attention Residuals improved on convection in 6/6 seeds, but still lost badly to persistence. These later, explicitly post-hoc controls show why beating the trained baseline alone is insufficient. [Initialized-versus-trained evidence](reports/untrained/summary.md)
<!-- readme-plain-language:end -->

## Detailed results

### Initialized versus trained models

<!-- initialization-results:start -->

**Post-hoc initialization-only controls: 18/18 evaluations complete.** These models have zero training updates and were reconstructed with the original constructor, frozen configuration, and seeds. They were requested after the trained results were known. Both columns use the same full test population and the same seeds for each architecture. Lower 12-step NMSE is better; finite/planned counts describe initialized seed endpoints.

| Dataset | Model | Finite/planned | Initialized (0 updates) | Trained (3,175 updates) |
| --- | --- | --- | --- | --- |
| Convection | GPhyT without AttnRes | 6/6 | 350742 | 39284.2 |
| Convection | Block AttnRes | 6/6 | 8173.5 | 30006 |
| Convection | Full AttnRes | 3/3 | 1332 | 18397.8 |
| Convection | Uniform Block | 3/3 | 7780.76 | 24987 |
| Radiative | GPhyT without AttnRes | 6/6 | 7.02088 | 0.392769 |
| Radiative | Block AttnRes | 6/6 | 0.572704 | 0.289174 |
| Radiative | Full AttnRes | 3/3 | 0.413095 | 0.317353 |
| Radiative | Uniform Block | 3/3 | 0.524838 | 0.347345 |

All 1/12/24-step scores, seed SDs, and descriptive intervals are in [the comparison CSV](reports/untrained/comparison.csv). Missing or divergent seeds remain undefined. The original six-pair primary comparison is unchanged. Block and Uniform have identical initial routing on their shared seeds 0–2; their overall means differ because Block also includes seeds 3–5. [Additional protocol](docs/untrained-baselines.md).

![Ground truth, persistence, initialized and trained GPhyT without AttnRes on matching convection and radiative cases](reports/figures/initialization_standard.png)

![Ground truth, persistence, initialized and trained Block AttnRes on matching convection and radiative cases](reports/figures/initialization_block.png)

![Ground truth, persistence, initialized and trained Full AttnRes on matching convection and radiative cases](reports/figures/initialization_full.png)

![Ground truth, persistence, initialized and trained Uniform Block on matching convection and radiative cases](reports/figures/initialization_uniform_block.png)

Examples use seed 0, first test trajectory/window, forecast step 12: convection buoyancy above, radiative density below. Each row has one common unclipped color range; magenta marks nonfinite predictions.

<!-- initialization-results:end -->

### Trained models and routing controls

<!-- readme-controls:start -->

**Fixed and random controls — matched diagnostic subset:** the same six trained Block checkpoints, evaluated on the first four test trajectories per dataset, without retraining.

| Model / routing control | Convection 12-step NMSE ↓ | Radiative-layer 12-step NMSE ↓ |
| --- | --- | --- |
| Block, original routing on this subset | 17,550.77 | 0.29714 |
| Block, uniform-routing intervention | 42,767.76 | 2.16975 |
| Block, shuffled depth weights **(random control)** | 40,923.97 | 2.81369 |

Compare these arithmetic six-seed means **within this table**, not with the full-test table above. Uniform replaces routing with equal weights; the random control permutes learned source-depth weight assignments with fixed RNG seed 20261025 ([code](src/gphyt_attnres_study/model.py)). Neither is a separately trained random model; trained Uniform Block is listed in the full-test table. [Absolute scores, seed counts, SDs, and intervals](reports/intervention_accuracy_summary.csv) · [Per-seed matched scores and ratios](reports/interventions.csv)
<!-- readme-controls:end -->

![Ground truth, persistence, no-Attention-Residuals baseline, Block AttnRes, uniform intervention, and shuffled random-routing control on the same physics fields](reports/figures/control_comparison.png)

These control examples reuse the same first cases and step 12 shown above, with a common unclipped color scale per row. Persistence repeats the final observed context frame; both intervention panels reuse saved forecasts from the same trained Block checkpoint. [Full-resolution control figure](reports/figures/control_comparison.pdf) · [Public control scores and examples](https://burnycoder.github.io/general-physics-attention-residuals-transformer/#controls).

### Training curves

![Training MSE for every recorded run in fixed update bins, log scale](reports/figures/learning_curves.png)

Each panel shows one architecture on shared axes. Colors identify paired seeds. Each point averages masked next-frame training MSE over a disjoint bin of 50 updates or the remaining updates in the last bin. The logarithmic vertical scale shows the training objective. See the [dashboard](#dashboard-and-public-viewer) for individual curves and [per-run reports](reports/experiments) for held-out errors.

### Learned routing weights

| Block AttnRes, seed 0 | Full AttnRes, seed 0 |
|---|---|
| ![Block routing weights by read site and source depth](reports/figures/routing_block_seed0.png) | ![Full routing weights by read site and source depth](reports/figures/routing_full_seed0.png) |

Token-mean depth-routing weights at the final forecast step of the first convection test trajectory and first window, seed zero. Rows are read sites (one before each attention and MLP sublayer, plus the final read). Columns are available sources (0 = embedding). Blank cells are sources that do not exist yet at that depth. A heatmap alone does not establish causal importance; the interventions above test that.

### Cost, release, and audit record

<!-- readme-budget:start -->

All 18 training runs and 31 original evaluations completed, but these forecasts are not physically reliable substitutes for a simulator. The conclusions apply to the tested datasets, resolution, model size, and training budget. See [interpretation and limitations](reports/interpretation.md), [all experiments](reports/summary.md), and [primary statistical results](reports/primary_analysis.json).

The **[GPhyT without Attention Residuals baseline is on Hugging Face](https://huggingface.co/BurnyCoder/gphyt-attnres-standard)** with all six seed checkpoints, configurations, normalization statistics, training logs, and evaluation results. At release its seed-0 checkpoint was downloaded, hash-checked, and re-evaluated on the first test trajectory of each dataset. [Release evidence](reports/publication.json) records the match. All four repositories ([collection](https://huggingface.co/collections/BurnyCoder/gphyt-attention-residuals-6adee5fe6ceb5f9ae1ccb873): 18 trained + 18 initialized checkpoints) also contain the **initialized, zero-update weights** under `untrained/seedN/model.safetensors`, with a separate `untrained/config.json`, provenance, and full-test errors. These reconstructed initializations are distinct from the trained `seedN/` checkpoints.

Including the initialization extension, the project used **12.208877 of 24 GPU-hours**: 11.068 of the 18 training hours, 1.119727 of the 2 evaluation hours (test evaluation, initialized controls, and the release-checkpoint re-evaluation), and 0.021 of the 2 profiling/validation hours (timing profile, pre-training verification, and the CUDA implementation checks); the 2 contingency hours were not used. The complete [GPU ledger](reports/gpu_budget.json) and [budget verification](reports/untrained_baseline_verification.json) record every session.

Data preparation selected 240 trajectories from 36 official files (38.6 GB of raw HDF5; 24 test trajectories). The [data audit](reports/data-preparation.md) found no exact complete-trajectory duplication across splits, but all test trajectories share their first frame with training at a different parameter setting. Claims therefore concern these official splits, not entirely unseen initial conditions.

The [measured schedule](reports/profiling.md) is frozen at **3,175 updates per run**, microbatch **4**, and effective batch **16**; every run completed that schedule without a failure or omission. The [independent architecture audit](reports/architecture-audit.md) found the intended GPhyT/AttnRes composition and disclosed a mixed-precision description error. Intervention arithmetic was corrected before test evaluation; the training computation and frozen schedule were preserved. All 16 neutral-intervention and FLA-parity checks subsequently passed on CUDA within the original profiling/validation allowance ([evidence](reports/cuda_intervention_verification.json)).
<!-- readme-budget:end -->

## Methodology

The study uses GPhyT-S with either standard residuals, Block Attention Residuals, Full Attention Residuals, or fixed uniform Block routing. Training uses four frames to predict one future frame. The primary outcome is 12-step autoregressive NMSE for the final fixed-update checkpoint, aggregated by trajectory, dataset, and paired seed. See the [complete frozen protocol](docs/protocol.md), [source review](docs/sources.md), and [completion checklist](docs/completion.md).

<!-- readme-method:start -->

- **Model:** GPhyT-S from the official code: 12 transformer layers, width 192, MLP width 768, 3 heads, 1×16×16 patches, absolute positions, finite-difference input features, and the upstream outer next-state update. Parameters: 7,919,045 (standard) and 7,928,645 (AttnRes variants; Uniform Block freezes its 9,600 routing parameters). Block groups 4 sublayers (2 transformer layers) per block.
- **Data:** [The Well](https://arxiv.org/abs/2412.00568) `rayleigh_benard_uniform` (Prandtl 1, Rayleigh 1e6, 1e8, 1e10) and `turbulent_radiative_layer_2D` (all cooling settings), official train/valid/test splits, area-averaged to 128×64, standardized with training-split statistics only.
- **Training:** next-frame masked MSE with AdamW (lr 0.0001, weight decay 0.0001), 5% warmup then cosine decay to 1e-06, gradient clipping 1, BF16 autocast, effective batch 16 (microbatch 4), 3,175 updates, balanced sampling over datasets, parameters, trajectories, and strides 1–8. The final fixed-update checkpoint is evaluated; no checkpoint is selected on test data.
- **Evaluation:** stride-1 free-running rollouts from start fractions 0, 0.5, 1 of the valid range of starts for the longest rollout. NMSE per frame and active field is spatial MSE divided by the mean squared training-standardized target plus 1e-06, averaged over fields, frames, windows, then trajectories. Horizons: 1, 12, 24 steps.
- **Statistics:** for each of the six paired seeds, the primary effect averages the Block/standard log-error ratios of the two datasets; the improvement is 1 − exp(mean). A two-sided exact sign-permutation test over all 2^6 sign assignments and a Student-t 95% interval are preregistered; 5% is the practical threshold. Full and Uniform Block comparisons are exploratory.
<!-- readme-method:end -->

**Why these settings.** The model size, data subset, resolution, and update count were chosen so the whole run matrix fits the fixed GPU allowance on one laptop GPU. The update count was then frozen from measured per-variant timing before any confirmatory training ([profiling](reports/profiling.md)). Optimizer settings follow the protocol and were not tuned on test data. Seeds and the practical threshold were fixed in advance, and [prospective power](reports/power_sensitivity.json) was published before training.

### Run matrix

<!-- readme-run-matrix:start -->

| Run family | Depth composition | Role | Seeds | Updates | Evaluation |
| --- | --- | --- | --- | --- | --- |
| GPhyT without Attention Residuals | Upstream additive residuals | Trained baseline | 0–5 | 3,175 | Full test: 24 trajectories × 3 windows |
| GPhyT + Block Attention Residuals | Learned softmax over block sums (4 sublayers) | Primary architecture | 0–5 | 3,175 | Full test: 24 trajectories × 3 windows |
| Full Attention Residuals | Learned softmax over every sublayer output | Exploratory architecture | 0–2 | 3,175 | Full test: 24 trajectories × 3 windows |
| Uniform Block | Fixed equal weights over the Block sources | Fixed-averaging control | 0–2 | 3,175 | Full test: 24 trajectories × 3 windows |
| All four, untrained | As above, freshly initialized | Post-hoc zero-update baselines | Same as trained | 0 | Full test: 24 trajectories × 3 windows |
| Block + uniform routing | Trained Block, weights replaced by equal weights | Intervention control | 0–5 | 0 extra | First 4 test trajectories per dataset |
| Block + shuffled routing | Trained Block, source-depth weights permuted | Random control | 0–5 | 0 extra | First 4 test trajectories per dataset |
| Persistence | Repeat the last input frame | Parameter-free baseline | — | 0 | Full test: 24 trajectories × 3 windows |

Both primary models use the same seeds **0–5**, identical shared backbone initialization and paired training examples, AdamW settings and learning-rate schedule, **3,175 optimizer updates**, effective batch **16**, BF16 autocast, and the same final-checkpoint evaluation. This matches the training procedure and update count; GPU time differs by architecture. Full and Uniform Block reuse the same recipe on seeds 0–2; only the depth composition differs. Training data for the four trained variants: the train splits of both datasets (192 trajectories).
<!-- readme-run-matrix:end -->

![Prospective exact-test power for six independent pairs under assumed effect sizes and seed standard deviations](reports/figures/power_sensitivity.png)

*Prospective power*, computed before training under explicitly assumed seed-effect standard deviations. It is a sensitivity calculation, not observed accuracy ([data](reports/power_sensitivity.csv)).

## Glossary

| Term | In plain words | Technical meaning |
|---|---|---|
| GPhyT | A transformer trained to predict how physical fields evolve | General Physics Transformer ([Wiesner et al.](https://arxiv.org/abs/2509.13805)); a neural differentiator over tubelet tokens plus an outer state update |
| Residual connection | Each layer adds its result onto a running total | Skip path `x = x + f(Norm(x))` around every attention and MLP sublayer (PreNorm) |
| Attention Residuals (AttnRes) | Each layer chooses how much to use each earlier layer | Softmax over depth sources with a learned per-site pseudo-query and RMS-normalized keys ([Kimi Team](https://arxiv.org/abs/2603.15031)) |
| Block / Full AttnRes | Look back at groups of layers, or at every single layer | Block reads embedding + block sums + partial sum; Full reads every raw sublayer output |
| Uniform Block | Look back at every group with equal weight | Block schedule with queries frozen at zero: a fixed mean over sources |
| Routing intervention | Overwrite a trained model's choices to see if it relied on them | Replace learned depth weights by uniform weights or permute them across sources, without retraining |
| Persistence | Predict that nothing changes | Repeat the last context frame for every forecast step |
| Rollout (autoregressive) | Keep predicting by feeding guesses back in | Each prediction replaces the oldest frame in the sliding context. No future target is fed back. |
| NMSE | How wrong a forecast is, scaled by the size of the true field | Spatial MSE divided by mean squared standardized target plus a small stabilizer, per frame and field |
| Paired seed | Two models with matching starting backbone weights and examples | Shared backbone initialization and sampler RNG; only the depth composition differs |
| Log-error ratio | "How many times larger" an error is, on a log scale | `log(E_block / E_standard)`; averaged across datasets per seed for the primary endpoint |
| Exact sign-permutation test | Checks whether all seeds leaning one way could be luck | Enumerates every sign flip of the paired effects to obtain an exact two-sided p-value |
| Confidence interval (CI) | A plausible range for the true improvement | Student-t interval on seed log-ratios, back-transformed to percent; assumes independent, roughly normal seed effects |
| Preregistration / post hoc | Plan written before vs added after seeing results | Endpoint, test, seeds, and threshold fixed in [docs/protocol.md](docs/protocol.md); later additions are labeled post-hoc |
| BF16 autocast | Faster, lower-precision arithmetic | PyTorch mixed precision with bfloat16 matrix operations |
| AdamW, cosine schedule | The training algorithm and how its step size shrinks | Adam with decoupled weight decay; linear warmup then cosine decay of the learning rate |
| Buoyancy | How strongly warm fluid wants to rise | The convection scalar in The Well's Rayleigh–Bénard data (not temperature) |
| Rayleigh–Bénard convection | Fluid heated from below that churns | Buoyancy-driven flow between plates, set by Rayleigh and Prandtl numbers |
| Turbulent radiative layer | Mixing gas layers that cool by radiation | 2-D turbulent mixing layer with radiative cooling and open boundaries ([Fielding et al.](https://doi.org/10.3847/2041-8213/ab8d2c)) |

## Independent verification

The [December 29 review](reports/reviews/2026-12-29-review.md) includes the [paired and sensitivity calculations](reports/reviews/2026-12-29-statistics.md), [field checks](reports/reviews/2026-12-29-fields.md) and [CPU-only reproduction steps](docs/usage.md#checking-the-archived-study-without-model-execution). Run `uv run --no-sync python scripts/verify_seed_statistics.py` to check the published scores without loading a model.

The [earlier independent review](reports/reviews/independent-study.md) links the evidence for the conclusions, corrections and limits. To check the saved measurements from a clone after installation, run `uv run --no-sync python scripts/recheck_measurements.py`. [Verification instructions](reports/reviews/measurement-checks.md) distinguish the public checks from those requiring the original arrays. The [window breakdown](reports/window_errors.csv) can be rebuilt with `uv run --no-sync python -m gphyt_attnres_study.window_errors`.

## How to use the repository

### Install

Windows with an NVIDIA GPU supporting the selected CUDA build is the execution target. The reference code and CPU tests also use ordinary PyTorch. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), Git, and the GitHub/Hugging Face CLIs if publishing. Python 3.13 is managed by uv.

```powershell
git clone https://github.com/BurnyCoder/general-physics-attention-residuals-transformer
cd general-physics-attention-residuals-transformer
Copy-Item .env.example .env
uv sync --locked
```

Set `STUDY_ROOT` in `.env` to an artifact directory with at least 55 GB free. The study selects the raw HDF5 files whose total size is listed in the [cost, release, and audit record](#cost-release-and-audit-record), and stores smaller processed arrays and checkpoints separately. Authentication belongs in `gh auth login` and `hf auth login`, not Git or configuration committed to the repository. The public dataset downloads need no login. Optional segmented downloads with aria2 are described in [docs/usage.md](docs/usage.md#faster-raw-data-downloads).

### Pipeline commands

```powershell
uv run gphyt-study prepare
uv run pytest -q
uv run gphyt-study power
uv run gphyt-study verify
uv run gphyt-study profile
# Commit and push reports/frozen_protocol.json before the train phase.
uv run gphyt-study train
# Optional implementation audit, serialized under the same profiling/validation budget:
uv run --no-sync python scripts/verify_cuda_interventions.py
uv run gphyt-study evaluate
# Additional user-requested post-hoc controls: initialized models, zero training updates.
uv run --no-sync python -m gphyt_attnres_study untrained
uv run gphyt-study analyze
uv run gphyt-study report
# Optional: rebuild only the GIFs and public viewer from saved rollouts, without model execution.
uv run --no-sync python -m gphyt_attnres_study animate
# Optional: rebuild only the README numbers and summary images from committed reports (CPU only, no prior study data, writable log directory).
uv run gphyt-study readme
uv run gphyt-study dashboard
uv run gphyt-study publish
```

Each phase resumes durable artifacts independently. `profile` requires completed preparation and freezes the common horizon; commit and push its generated protocol before `train`. The training runner restores model, optimizer, and RNG state, reconstructs the learning-rate schedule from the saved update, and preserves failed attempts. Do not delete the GPU ledger to restart the allowance. `report` also refreshes analysis; pending or divergent primary endpoints remain explicitly undefined. `publish` uploads completed checkpoints and verifies the first completed/evaluated checkpoint in the frozen execution order, normally Standard seed 0. This availability rule is fixed before training and never chooses by accuracy.

Running several long phases at once, Windows sleep prevention, the independent compute-deadline supervisor, LaTeX setup for the paper, and README regeneration are documented in [docs/usage.md](docs/usage.md).

### Replicating the study

To replicate this study at its original update count, run `prepare`, then `uv run gphyt-study reproduce` **instead of `profile`**. Preparation reuses the published source manifest; `reproduce` checks a portable fingerprint of data hashes, split membership, coordinates, and training-only statistics before adopting `reports/frozen_protocol.json`. It does not overwrite a different locally frozen study. Retain the original locked environment and configuration; a fresh timing profile defines a separate budgeted experiment, not an exact replication of the original schedule.

### What happens when it runs

1. Download the selected official files and save their source revision, checksums, and split metadata.
2. Validate uniform grids and fields, detect duplicate trajectories, resize on CPU, and fit normalization on training trajectories only.
3. Publish prospective power sensitivity; profile all model variants and freeze a common update count.
4. Train six baseline/Block pairs, then three pairs of Full and Uniform Block controls with the same shared initialization and data schedules.
5. Evaluate fixed forecast windows, persistence, physical diagnostics, and routing interventions; analyze independent seed effects.
6. Generate reports, plots, videos, dashboard inputs, a paper, the README numbers and summary images, and publication-ready checkpoints.

```mermaid
flowchart LR
  A[Official The Well files] --> B[Hashes, splits, grid checks]
  B --> C[Resize and train-only normalization]
  C --> D[Paired sample schedule]
  D --> E[GPhyT backbone]
  E --> F{Depth composition}
  F --> G[Standard / Block / Full / Uniform]
  G --> H[Final fixed-update checkpoint]
  H --> I[Autoregressive evaluation]
  I --> J[Seed-level analysis]
  J --> K[Reports, dashboard, PDF, model collection]
  K --> R[README numbers and summary images]
  L[Persistent GPU budget ledger] --> G
  L --> I
```

### Dashboard and public viewer

The dashboard runs at [localhost:8501](http://127.0.0.1:8501). It provides run/dataset filters, loss and gradient curves, costs, field comparisons, routing heatmaps, and prospective power. The live run status and logs depend on the configured local study directory. Committed tables and field examples can still display archived results in a fresh checkout.

The [public study explorer](https://burnycoder.github.io/general-physics-attention-residuals-transformer/) is a static GitHub Pages snapshot of the same saved evidence. `report` exports its tables, curves, routing weights, fixed-case field previews, and compiled paper into `site/`. Preview with `uv run --no-sync python -m http.server 8765 --bind 127.0.0.1 --directory site`. Merging changes to `site/` into `main` deploys through the Pages workflow; raw datasets, credentials, and local paths are excluded. The local dashboard additionally supports all active fields.

The completed dashboard and public viewer were checked against the saved metrics, including dataset/horizon filters, routing, and forecast frames; see [release verification](reports/final-verification.md).

![Earlier public results explorer at the October release](assets/public-results.png)

This screenshot shows the earlier explorer. The [live viewer](https://burnycoder.github.io/general-physics-attention-residuals-transformer/) now aligns the field axes with the GIFs and uses one color scale over all saved frames of each selected prediction and target.

## Features and technologies

- Pinned MIT-licensed [GPhyT](https://github.com/FloWsnr/General-Physics-Transformer) and [FLA](https://github.com/fla-org/flash-linear-attention) source with byte-level provenance.
- PyTorch/BF16 training, NumPy/HDF5 data, safetensors release weights, and resumable optimizer checkpoints.
- JSON experiment configuration, `.env` paths, `uv.lock`, timestamped complete process logs, and a shared GPU budget ledger.
- SciPy/statsmodels inference and power sensitivity; Matplotlib publication figures; Streamlit/Plotly exploration.
- LaTeX paper and Markdown experiment reports grounded in saved results.
- A CPU-only README generator for marked result sections and summary images, with checks on the direction and completeness of the main comparisons.
- Synchronized GIF and MP4 rollouts, a live local dashboard, and a GitHub Pages explorer, all built from the same saved evaluations.

## Repository layout

```text
configs/study.json        frozen study configuration (model, data, optimizer, seeds, budget)
docs/                     protocol, sources, data preparation, post-hoc control protocol, usage, checklist
src/gphyt_attnres_study/  pipeline phases: data, model, training, evaluation, analysis, reporting, README, viewer
tests/                    CPU test suite (equations, gradients, resume, reporting, README generator)
vendor/                   pinned upstream GPhyT and FLA code with licenses and provenance
reports/                  raw evaluations, tables, figures, GIFs, videos, per-run reports, audits
paper/                    LaTeX manuscript and compiled PDF
site/                     static GitHub Pages explorer
assets/                   architecture diagram, summary image, poster, screenshots
```

## To-do and next steps

These are plans, not results; none of them has been run.

- [ ] **Diagnose the convection training failure.** All routing variants got worse with training on convection. Test whether the low-energy velocity terms in NMSE, per-field loss weighting, or the mixed-stride objective drive this.
- [ ] **Preregister a low-energy-aware metric** (for example, a field-wise or energy-floored normalization) for a follow-up study, without changing this study's endpoint.
- [ ] **Add explicit temporal conditioning** (a stride/time-step token), since training mixes strides without telling the model which one it sees.
- [ ] **Add physical admissibility constraints**, such as positivity of density, and report conservation-aware diagnostics.
- [ ] **Run more Full and Uniform Block seeds** to resolve learned versus fixed routing, and save step-zero checkpoints instead of reconstructing initializations.
- [ ] **Evaluate on a held-out-initial-condition split** and on additional datasets from The Well.
- [ ] **Scale up** to larger GPhyT sizes, longer training, and native resolution.
- [ ] **Isolate the final read.** Compare against an additive baseline with a matched output scale. Prespecify a learning-rate and regularization sensitivity analysis before training.
- [ ] **Extend the presentation.** The learning curves now separate architectures and use consistent colors for paired seeds. Add the summary image and poster to the public site and paper.

## Reuse and scientific limits

Core references: [Towards a Physics Foundation Model](https://arxiv.org/abs/2509.13805), [Attention Residuals](https://arxiv.org/abs/2603.15031), [FLA reference code](https://github.com/fla-org/flash-linear-attention/blob/a400aff6ec0eb81cc88721aedba782cd7d535357/fla/ops/attnres/naive.py), and [The Well](https://arxiv.org/abs/2412.00568). Original licenses remain in `vendor/`; source links and implementation caveats are centralized in [docs/sources.md](docs/sources.md).

The model is trained from scratch on selected convection and radiative-flow simulations. This does not establish zero-shot generalization, foundation-model scale performance, exact conservation, or superiority over numerical solvers. The convection scalar is buoyancy, not temperature. Training failures and nonsignificant results remain part of the record.
