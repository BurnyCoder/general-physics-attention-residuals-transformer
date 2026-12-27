# Independent review of the physics transformer, data and evaluation

The [protocol](../../docs/protocol.md) specifies a comparison on two sets of coarsened simulations. Both systems occur in training. The experiment can address prediction error under this particular training schedule and test mixture. It cannot establish transfer to new governing equations, numerical solver accuracy or accuracy on independently sampled initial conditions.

## What required correction

- **Absent targets could invalidate the error.** A synthetic missing field containing NaN propagated through the denominator of [frame NMSE](../../src/gphyt_attnres_study/evaluation.py). The numerator was already masked. The [regression test](../../tests/test_independent_methods.py) failed before the change and passed once the denominator also excluded absent channels. Actual nonfinite targets in active fields still produce undefined scores. The [preprocessing and normalization code](../../src/gphyt_attnres_study/data.py) sets absent fields to zero. This repair concerns malformed or externally supplied inputs and gives no reason to replace the saved measurements.
- **The historical radiative diagnostics saved predicted fractions only.** The [protocol](../../docs/protocol.md#secondary-and-mechanism-analyses) also asks for comparison against truth. A separate [measurement check](measurement-checks.json) found no negative pressure or density in the coarsened radiative targets over the fixed test windows. Compare that reference with the [reported model fractions](../physical_diagnostics.csv). A lower average error does not guarantee physically admissible predictions.
- **The intervention propagates through the forecast.** [The adapter](../../src/gphyt_attnres_study/model.py) preserves the source tensors for the current read, then recomputes later activations and future frames. Permuting weights preserves their multiset at that read. It does not preserve the later source tensors from an ordinary forecast. No comparison here identifies a unique cause of a training gain.

## Primary sources and implementation

The [pinned source list](../../vendor/provenance.json) covers the imported modules and licenses. The [source checker](../../scripts/check_method_sources.py) obtained matching bytes from both pinned repositories for all listed files. It also checked the selected filenames, splits and URLs against [The Well registry at the recorded revision](https://github.com/PolymathicAI/the_well/blob/aac88c0b5eb9cbe4b7b2797eaaa550a43706fb44/the_well/utils/registry.yaml). Byte equality establishes the provenance of those files. Scientific equivalence also depends on the surrounding code.

### GPhyT

[Wiesner et al., §3 and Appendix A.4, Tables 2–3](https://arxiv.org/pdf/2509.13805v4#page=13) describe a transformer that predicts changes to a sequence of physical states. The [frozen study](../frozen_protocol.json) uses the S dimensions, learned absolute positions and joint attention over space and time. The [original attention block](https://github.com/FloWsnr/General-Physics-Transformer/blob/df1527c4773ababc6f8af0d117fb5803fa3bf74b/gphyt/models/transformer/attention.py) first projects the inputs into queries, keys and values and then applies PyTorch multihead attention with its own projections.

The [source checker](../../scripts/check_method_sources.py) reconstructs the local parameter counts from the [patch operators](../../vendor/gphyt/models/tokenizer/tokenizer.py), [position embedding](../../vendor/gphyt/models/transformer/pos_encodings.py) and [attention blocks](../../vendor/gphyt/models/transformer/attention.py). They agree with the [recorded profile](../frozen_protocol.json). The paper’s rounded S count should not be substituted for the actual local count. Uniform Block stores the extra routing tensors but freezes them.

The [upstream finite differences](../../vendor/gphyt/models/transformer/derivatives.py) subtract the previous sample from the next and repeat edge samples at the boundaries. They omit the usual division by twice the physical spacing. The [upstream forward pass](https://github.com/FloWsnr/General-Physics-Transformer/blob/df1527c4773ababc6f8af0d117fb5803fa3bf74b/gphyt/models/transformer/model.py) adds the network output directly to its input and returns the last updated frame. This resembles a unit-step Euler update. The configured integrator and step size do not participate. These choices do not establish that the model estimates calibrated physical time derivatives.

The differences from [the original experiments, §§3.2, 4.3 and Appendix A.5](https://arxiv.org/pdf/2509.13805v4#page=15) matter. Their training used seven datasets, bicubic resizing, random flips and a larger grid. The radiative layer was a test of novel physics there. Here, both datasets undergo area averaging, the convection channel is buoyancy, and the [training sampler](../../src/gphyt_attnres_study/data.py) uses no flips. Their reported median errors are not directly comparable with the local arithmetic means and paired log ratios.

### Attention Residuals

[Kimi Team, §§2–3, equations 1–6](https://arxiv.org/pdf/2603.15031v1#page=3) count attention and feed-forward transformations separately. The [implementation](../../src/gphyt_attnres_study/model.py) keeps the embedding once. Full uses each previous transformation’s output. Block sums groups of four transformations and includes an unfinished group only when it has a contribution. A final read combines all available sources before detokenization. The grouping is a study choice. The original paper tested several group sizes in §5.3.

The [pinned FLA operator](https://github.com/fla-org/flash-linear-attention/blob/a400aff6ec0eb81cc88721aedba782cd7d535357/fla/ops/attnres/naive.py) normalizes keys by their root mean square, computes scores using a learned vector and applies softmax over depth at each token. Values remain unnormalized. A zero query gives equal weights, so Uniform Block averages its sources. At the embedding-only read, the single weight is always one and the query and key scale have zero routing gradient. The stored count of trainable parameters therefore need not equal the number influencing the output. The [CPU tests](../../tests/test_independent_methods.py) check this gradient and a nontrivial weight swap.

The implementation casts raw writes to the residual stream’s type before summation. The explicit FP32 conversions in FLA alone do not guarantee FP32 contractions inside [automatic mixed precision](https://docs.pytorch.org/docs/2.14/amp.html#autocast-op-reference). CPU tests cannot certify the arithmetic of historical CUDA kernels. This implementation uses the reference operator. The original language-model paper’s speed and memory findings with its [specialized infrastructure](https://arxiv.org/pdf/2603.15031v1#page=6) do not transfer automatically.

The [authors’ repository](https://github.com/MoonshotAI/Attention-Residuals/tree/85e22310fe5ee860b4a023de312d791de8a5a5e6) supplies pseudocode and the report. The [community implementation](https://github.com/nktkt/attention-residuals/blob/1bc66fc5e6606c7bc827384c7e7df0a378320477/attention_residuals/model.py#L254-L270) keeps standard residuals inside a group and mixes at its boundary, which changes the recurrence. [Fast-AttnRes v2](https://github.com/jon123boss/fast-attnres/tree/26f77e5bed3abee055e54bfbc52d80b81e18b108) specifies CUDA BF16 tensors. The [Liger implementation](https://github.com/linkedin/Liger-Kernel/blob/6ce504c3286178ba6537624252f0a1ee88423b53/src/liger_kernel/ops/attn_res.py) imports Triton. These are source comparisons only.

## Simulation inputs, sampling and forecasts

The [source manifest](../source_manifest.json) selects the uniform convection release only. The [dataset authors](https://github.com/PolymathicAI/the_well/tree/aac88c0b5eb9cbe4b7b2797eaaa550a43706fb44/datasets/rayleigh_benard_uniform) describe how the original and uniform versions reuse simulations. The [radiative layer documentation](https://github.com/PolymathicAI/the_well/tree/aac88c0b5eb9cbe4b7b2797eaaa550a43706fb44/datasets/turbulent_radiative_layer_2D) specifies cooling, periodic horizontal boundaries and zero-gradient vertical boundaries. It does not justify expecting constant energy or a closed mass balance. The [Well paper, Appendices B.3, C.10 and C.15](https://arxiv.org/pdf/2412.00568v3#page=29) provides the format and physical context. This later paper revision is a retrospective reference. The pinned registry controls the historical sample.

For every selected HDF5 file the [metadata check](../../scripts/check_method_sources.py) compared file size, trajectory count, parameter attributes, scalar fields, velocity dimensions, masks and spatial coordinates with the [portable manifest](../data_manifest.json). The spatial spacing passed the stated tolerance. Convection intervals in the stored time arrays vary slightly. A forecast step means one stored frame at evaluation stride one. It need not span precisely the same physical time across examples or systems.

The [source checker](../../scripts/check_method_sources.py) also compared the first and last frame of trajectory zero in the first and last manifest files. Each system is represented once. The initial raw field hashes matched. Independent double-precision means of the original spatial bins matched the prepared arrays to the stated test tolerances, including both velocity components. The absent field was zero in each sample. This checks selected samples only.

**Retrospective check of all eligible training inputs.** Using the [frozen split, lengths and normalization](../data_manifest.json), I compared every legal four-frame training input at each training stride with all fixed four-frame test inputs in its own system. Each ordered tuple contained the SHA-256 digests of the standardized single-precision frames, treating both signs of zero alike. The [context check](../../scripts/check_method_sources.py) covers possible training inputs regardless of which were actually drawn.

| System | Eligible training inputs | Fixed test inputs | Distinct matching inputs |
|---|---:|---:|---:|
| Convection | 174,720 | 45 | 0 |
| Radiative layer | 47,808 | 27 | 0 |

Individual frames still overlap. Grouping the [initial frame hashes](../data_manifest.json) by dataset and split independently confirmed that every test trajectory shares its initial state with training at another parameter setting. Distinct four-frame inputs therefore do not imply independent initial conditions. This retrospective comparison extends the original first-window check without changing the train or test set.

[Preparation](../../src/gphyt_attnres_study/data.py) uses [area interpolation](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.interpolate.html) in stored axis order. The selected shapes give groups of four by two samples for convection and one by six for the radiative layer. These are averages of grid samples. Convection divergence uses coarse spacing between group centers, [NumPy gradients](https://numpy.org/doc/stable/reference/generated/numpy.gradient.html) and one-sided edge differences even at the horizontal periodic boundary. Compare the residual with equally processed truth. It is not a test of the simulator’s own discrete conservation equations.

The training sampler draws the dataset, parameter and trajectory in succession and then the stride and legal start. The last legal target can be the last stored frame. Training-only statistics are specific to each system. [Training](../../src/gphyt_attnres_study/training.py) uses mean squared error over active fields, equal microbatch accumulation, global gradient clipping and [AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html). The learning rate warms up through the ceiling of the scheduled fraction, then decays by cosine. The same seed reconstructs the shared backbone and separately seeds sampling. This design supports pairing. A seed alone cannot prove that every historical draw was identical.

The [timing calculation](../../scripts/check_method_sources.py) independently expanded the [profile](../frozen_protocol.json) in the scheduled order. The chosen common update count fits the margin. A single additional update for each run would exceed it. This is a forecast of the time needed, distinct from [measured use](../gpu_budget.json).

**Line endings affect file identity.** The [published schedule](../frozen_protocol.json) uses LF in the reviewed checkout. Each [training receipt](../training_completion.json) records the SHA-256 digest of the local CRLF version. The local and published schedules matched after newline conversion. The [source checker](../../scripts/check_method_sources.py) tests both byte encodings and verifies the portable data fingerprint. Matching the manifest identifies what was recorded. It cannot certify every byte consumed by an earlier process.

The [run receipts](../training_completion.json) identify the Git revision at the start of each run. Relative to the [first run](https://github.com/BurnyCoder/general-physics-attention-residuals-transformer/commit/5ceae76f399c6504bf61e3cb1649d201e4c99056), later revisions include reporting changes and a [change to intervention arithmetic](https://github.com/BurnyCoder/general-physics-attention-residuals-transformer/commit/750ace9a62e6227fb73a3fc0b0e80e2ad394dee6). The latter replaces a multiply-and-sum with a flattened contraction only when an intervention is requested. The ordinary training path, training sampler, vendored code, study configuration and dependency lock agree across the recorded revisions. A revision identifier records the checkout and does not attest to the live state of an already running process.

[Evaluation](../../src/gphyt_attnres_study/evaluation.py) appends only masked predictions to the context. It averages normalized errors over the first requested forecast steps at each fixed origin. The [Well paper, Appendix E.3](https://arxiv.org/pdf/2412.00568v3#page=47) defines normalized mean squared error with a stabilizer of `1e-7`. This [study](../frozen_protocol.json) uses `1e-6` on standardized fields. A nearly zero target second moment can inflate the ratio. This differs from The Well’s headline variance-scaled root mean squared error, which centers the denominator spatially and takes a square root.

The four intervention cases per system are the first in [manifest order](../data_manifest.json). In convection they all belong to the same Rayleigh setting. The shuffle uses one depth permutation shared across tokens per read. Its random stream advances through calls and resets per evaluation. Divergent forecasts can consume fewer draws, so a common seed does not guarantee that later cases receive identical permutations in every run.

## Reproduction and limits

Run from the repository root in PowerShell. The online check only downloads public source text. The local checks read existing arrays and HDF5 files.

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:HIP_VISIBLE_DEVICES = '-1'
$storage = 'D:\AI\general-physics-attention-residuals-transformer'
uv run --no-sync python -m pytest -q tests/test_independent_methods.py
uv run --no-sync python scripts/check_method_sources.py --online --metadata --samples --storage $storage
uv run --no-sync python scripts/check_method_sources.py --contexts --storage $storage
uv run --no-sync python scripts/check_method_sources.py --raw --storage $storage
```

The synthetic tests, upstream source comparisons, metadata and context checks passed. Every original HDF5 file in the [data manifest](../data_manifest.json) was read end to end. All 36 SHA-256 digests matched, with no missing files or mismatches. This compares local files to the recorded study inputs. It does not independently reproduce the simulations or verify every coarsened value.

No checkpoint was loaded, no training or inference with trained models was run, and no GPU was used. Exact matching cannot rule out near-duplicates or dependence between simulations.
