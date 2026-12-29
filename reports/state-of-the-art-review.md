# Which performance comparisons are justified?

Retrospective assessment, 29 December 2026. **No state-of-the-art ranking is established.** The most informative comparison here is the matched additive transformer. The [full score table](accuracy_summary.csv) measures relative performance within the selected test distribution and the [persistence baseline](evaluation/persistence.json) tests whether forecasting improves on repeating the last observation.

## Outside comparators

[The Well, Tables 2 and 3](https://arxiv.org/pdf/2412.00568#page=8) reports FNO, TFNO, U-Net and ConvNeXt U-Net under its benchmark-specific loss and horizons. Its [model distribution](https://huggingface.co/polymathic-ai) and the [updated neural-operator training repository](https://github.com/neuraloperator/the_well_baselines) are useful starting points for future controls. [Pincha et al.](https://arxiv.org/pdf/2610.33967#page=2) found gains from dataset-specific TFNO tuning while explicitly warning against architecture rankings from that comparison. Resolution, conditioning, checkpoint selection, task mixtures and normalization must be aligned before comparing those scores with this study.

[The upstream transformer](https://arxiv.org/pdf/2509.13805v4) trains on a substantially broader setting. [Attention Residuals](https://arxiv.org/pdf/2603.15031v1) investigates a different domain. The [reference implementation](https://github.com/fla-org/flash-linear-attention/tree/a400aff6ec0eb81cc88721aedba782cd7d535357/fla/ops/attnres) supports checking the mathematical operation. The local timing data do not establish the performance of optimized kernels or larger models.

## What an external comparison would require

A future benchmark could fix split membership, field masks, normalization, physical time horizon, rollout interface, hardware and tuning budget before looking at test scores. It should include a tuned operator or convolutional baseline, hold out whole initial-condition families, and evaluate both a physical metric and the current metric. These are proposals. The [run matrix](runs.md) records what was actually tested. The literature search was targeted and cannot establish priority or exclude concurrent work.
