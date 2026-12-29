# Experiments and controls

We tested how well the General Physics Transformer (GPhyT) tracks simulations when it feeds its predictions back as inputs. The [datasets](../data_manifest.json) cover convection in a heated fluid and a radiatively cooling gas layer.

Each row links the trained model to its reconstructed starting point. Runs with the same seed use matching initial backbone weights and training samples. Persistence repeats the last observation.

**Lower is better.** The table shows 12-step normalized mean squared error (NMSE). Each field's spatial mean squared error is divided by its training-standardized target's mean square plus 1e-06, then averaged across active fields, steps, windows and trajectories. These continuous forecasts have no classification accuracy or fill rate.

[Findings](learnings.md) · [Uncertainty across seeds](../untrained/comparison.csv) · [Run statuses](../experiments.csv) · [Costs](../costs.csv)

| Architecture and seed | Status | Updates | Initial convection | Trained convection | Initial radiative | Trained radiative |
|---|---|---:|---:|---:|---:|---:|
| [Standard · 0](standard_seed0/experiment.md) | complete | 3,175 | 337,309 | 31,067.7 | 7.22475 | 0.383242 |
| [Block · 0](block_seed0/experiment.md) | complete | 3,175 | 6,758.61 | 29,278 | 0.54091 | 0.303272 |
| [Standard · 1](standard_seed1/experiment.md) | complete | 3,175 | 405,010 | 32,921.3 | 6.40722 | 0.438368 |
| [Block · 1](block_seed1/experiment.md) | complete | 3,175 | 9,522.65 | 27,437 | 0.512778 | 0.300929 |
| [Standard · 2](standard_seed2/experiment.md) | complete | 3,175 | 313,091 | 34,469.5 | 7.07116 | 0.385764 |
| [Block · 2](block_seed2/experiment.md) | complete | 3,175 | 7,061.03 | 27,481.5 | 0.520824 | 0.271887 |
| [Block · 3](block_seed3/experiment.md) | complete | 3,175 | 9,041.11 | 32,191.6 | 0.667112 | 0.282736 |
| [Standard · 3](standard_seed3/experiment.md) | complete | 3,175 | 405,335 | 59,270.3 | 7.88743 | 0.372479 |
| [Standard · 4](standard_seed4/experiment.md) | complete | 3,175 | 338,998 | 34,420 | 7.45941 | 0.395711 |
| [Block · 4](block_seed4/experiment.md) | complete | 3,175 | 8,691.7 | 40,223 | 0.613931 | 0.28886 |
| [Standard · 5](standard_seed5/experiment.md) | complete | 3,175 | 304,710 | 43,556.2 | 6.0753 | 0.381049 |
| [Block · 5](block_seed5/experiment.md) | complete | 3,175 | 7,965.93 | 23,424.7 | 0.580668 | 0.28736 |
| [Full · 0](full_seed0/experiment.md) | complete | 3,175 | 566.75 | 15,813 | 0.429435 | 0.300589 |
| [Uniform Block · 0](uniform_block_seed0/experiment.md) | complete | 3,175 | 6,758.61 | 20,095.3 | 0.54091 | 0.341596 |
| [Uniform Block · 1](uniform_block_seed1/experiment.md) | complete | 3,175 | 9,522.65 | 26,176.3 | 0.512778 | 0.332437 |
| [Full · 1](full_seed1/experiment.md) | complete | 3,175 | 2,430.69 | 15,304.6 | 0.400829 | 0.339909 |
| [Uniform Block · 2](uniform_block_seed2/experiment.md) | complete | 3,175 | 7,061.03 | 28,689.4 | 0.520824 | 0.368003 |
| [Full · 2](full_seed2/experiment.md) | complete | 3,175 | 998.566 | 24,075.8 | 0.409022 | 0.311561 |

Each [Block intervention](../interventions.csv) is listed in its seed's report. Those evaluations use a smaller matched subset. [Persistence](persistence/experiment.md) uses the full test split.

## Shared design

The [frozen configuration](../frozen_protocol.json) uses GPhyT-S with 12 layers, 3 heads and width 192. Block groups 4 sublayers per completed block. Each architecture uses the same optimizer settings. AdamW minimizes masked next-frame squared error with batch size 16, peak learning rate 0.0001, 5% warmup and cosine decay. The [timing rule](../profiling.md) fixed equal update counts within the compute budget. The common schedule matches data exposure. Compute time differs by architecture, and optimal settings for each architecture remain unknown.

Each input contains 4 frames on a 128 × 64 grid. Sampling balances datasets and physical settings throughout training, without a staged curriculum. Training strides range from 1 to 8 frames. The [test protocol](../../docs/protocol.md) uses adjacent frames and the same fixed windows for every horizon.

| Architecture | How earlier layers contribute | Role |
|---|---|---|
| Standard | Additive residuals | Primary baseline |
| Block | Learned weights over groups of sublayers | Primary treatment |
| Full | Learned weights over individual sublayers | Exploratory comparison |
| Uniform Block | Equal weights over groups throughout training | Exploratory control |

See [method sources](../../docs/sources.md), [training](../../src/gphyt_attnres_study/training.py) and [reconstruction design](../../docs/untrained-baselines.md). Regenerate this supplement from the repository root with `uv run --no-sync python scripts/render_experiment_index.py`.
