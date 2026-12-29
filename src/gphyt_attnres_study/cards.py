"""Model card rendering from archived evidence only, without the GPU publishing phase.

See https://huggingface.co/docs/hub/model-cards for the Hub Markdown format.
"""
from pathlib import Path

from .archive_note import archive_note
from .headlines import radiative_highlight
from .runtime import PROJECT, read_json

STUDY = "https://github.com/BurnyCoder/general-physics-attention-residuals-transformer/blob/main"


def model_card(mode, frozen, initialized):
    """Use one headline for all four repositories and label each model separately."""
    highlight = radiative_highlight()
    model_label = {"standard": "GPhyT-S without Attention Residuals (Standard baseline)", "block": "GPhyT-S with Block Attention Residuals", "full": "GPhyT-S with Full Attention Residuals", "uniform_block": "GPhyT-S with Uniform Block routing (fixed averaging)"}[mode]  # Global: distinguish the unchanged upstream baseline, learned routing, and fixed-averaging control directly on Hugging Face.
    lead = "\n**Study headline: " + highlight["title"] + ".**\n\n" + highlight["summary"] + "\n\n" + highlight["scope"] + "\n" if highlight else ""  # Global: baseline/control cards describe the study winner without relabeling their own architecture.
    card = f"""---
license: mit
library_name: pytorch
tags:
- physics
- simulation
- attention-residuals
- gphyt
---
# {model_label}
{lead}

Final fixed-update checkpoints from the paired GPhyT Attention Residuals study by Libor Burian.
The architecture uses twelve layers, width 192, MLP width 768, three heads, four context frames,
128x64 fields, and five canonical channels. Mode: `{mode}`. Training updates: {frozen['updates']}.

The [GPhyT without Attention Residuals baseline](https://huggingface.co/BurnyCoder/gphyt-attnres-standard)
contains all six seeds (0–5). It keeps the original GPhyT additive residual connections and
transformer self-attention. The primary Block Attention Residuals comparison uses the same
six seeds, matched backbone initialization procedures and paired training examples, AdamW and
learning-rate schedule, effective batch size 16, BF16 autocast, and fixed update count.
The models have matched training procedures and updates, not identical GPU time.
The [baseline table and all-model physics-field examples](https://github.com/BurnyCoder/general-physics-attention-residuals-transformer#readme)
show the measured comparison; Full and Uniform Block use three exploratory seeds.

## Evidence and limits

The [primary analysis]({STUDY}/reports/primary_analysis.json) compares Block with Standard
over both datasets. The [protocol]({STUDY}/docs/protocol.md) specifies equal weighting of
dataset log error ratios and paired inference over seeds. The radiative ranking is a separate
description chosen after evaluation. See [all trained scores]({STUDY}/reports/accuracy_summary.csv)
and [initialized scores]({STUDY}/reports/untrained/accuracy_summary.csv).

The [post-hoc breakdown by forecast start]({STUDY}/reports/window_errors.csv) shows that the
first window dominates average convection error for the trained models. Block has lower mean
error than persistence at both later starts. All windows remain in the reported comparison.
[Saved examples]({STUDY}/reports/animations/README.md) show the first test trajectory and
first forecast window at seed zero. See the [independent review]({STUDY}/reports/reviews/independent-study.md)
for coverage and remaining limitations.

## Use and evaluation

Clone the [study repository](https://github.com/BurnyCoder/general-physics-attention-residuals-transformer),
install with `uv sync --locked`, and construct `make_model(config, residual_mode, seed)` from
`gphyt_attnres_study.model`. Load `seedN/model.safetensors` with `safetensors.torch.load_file`.
Normalize each active channel using this release's per-dataset `normalization.json`; absent
channels remain zero and must be masked out of metrics and autoregressive feedback.
See the [forecast and scoring code]({STUDY}/src/gphyt_attnres_study/evaluation.py) and [tests]({STUDY}/tests/test_experiment.py).

Each `seedN/evaluation.json`, when available, reports measured one-step, 12-step, and 24-step
errors. `runs.json` retains failed or omitted seeds. No unmeasured improvement is asserted here.
These models were trained from scratch on the preregistered subset of
[The Well](https://arxiv.org/abs/2412.00568), with official trajectory splits and train-only normalization.
They are research surrogates, not numerical solvers or validated predictors for unseen physics.
Coarse spatial resolution, a bounded local compute budget, and six primary seed pairs limit inference.
The completed study finds a relative Block-versus-Standard error reduction, but all trained
variants lose to persistence on convection under the fixed metric, and radiative predictions
frequently have negative density. See the [measured interpretation](https://github.com/BurnyCoder/general-physics-attention-residuals-transformer/blob/main/reports/interpretation.md)
for effect sizes, uncertainty, exploratory controls, and absolute failures.
Buoyancy is a separate channel and is not temperature.
Training used BF16 autocast. Eligible FLA routing contractions inherit autocast despite explicit
FP32 tensor casts; raw Block sums accumulate in the FP32 residual stream. The post-freeze
precision-description disclosure and pre-evaluation intervention correction are documented in
the [architecture audit](https://github.com/BurnyCoder/general-physics-attention-residuals-transformer/blob/main/reports/architecture-audit.md).
All selected held-out trajectories share their first frame with training at another physical parameter setting.
The official-split evaluation does not establish generalization to entirely unseen initial conditions;
see the [data report]({STUDY}/reports/data-preparation.md) and [overlap counts]({STUDY}/reports/data_audit.json) for the exact overlap audit.

## Sources and attribution

- [GPhyT paper](https://arxiv.org/abs/2509.13805) and [official MIT code](https://github.com/FloWsnr/General-Physics-Transformer).
- [Attention Residuals](https://arxiv.org/abs/2603.15031) and [FLA MIT operator](https://github.com/fla-org/flash-linear-attention).
- [Pinned revisions and licenses]({STUDY}/vendor/provenance.json), [run records]({STUDY}/reports/experiments.csv) and [paper]({STUDY}/paper/main.pdf).
"""  # Global: model-card claims are bounded by the released artifacts and exact configuration.
    if initialized:
        card += f"\n## Initialization-only baselines (post-hoc)\n\n{sum(row['status'] == 'complete' for row in initialized)}/{len(initialized)} initialization-only evaluations completed. `untrained/seedN/model.safetensors` contains reconstructed initialized weights with **zero optimizer updates**, not a trained checkpoint. Use `untrained/config.json` and the same top-level normalization statistics. `untrained/seedN/evaluation.json` and `initialization_status.json` preserve exact hashes and measured scores. These user-requested controls were specified after the trained results were known and do not change the original confirmatory comparison. The original constructor and seeds reconstruct the states; historical step-zero files were not saved during training.\n\nSee the [initialized-versus-trained scores and field examples](https://github.com/BurnyCoder/general-physics-attention-residuals-transformer/blob/main/reports/untrained/summary.md) for the complete measured comparison. The archived Block and Uniform Block initial states and saved first-window predictions agree for shared seeds; do not count them as independent evidence.\n"  # Global: clearly distinguish stage, provenance, and post-result status on the public model card.
        card += "\nIn these post-hoc 12-step comparisons, training lowers radiative-flow error for all four architectures, but increases convection error for Block, Full, and Uniform Block in every tested seed. GPhyT without Attention Residuals improves on both datasets. Final trained-model rankings therefore do not establish improvement over each architecture's own initialized state. These are descriptive findings on the fixed test population.\n"  # Global: disclose the newly measured training failure alongside the released initialized weights.
    primary = read_json(PROJECT / "reports/primary_analysis.json", {})
    note = archive_note(primary)
    if note:
        lo, hi = primary["improvement_ci95"]
        card += ("\n## Independent checks of the archived results\n\n"
                 f"The paired two-dataset reduction was **{primary['improvement']:.2%}** "
                 f"(95% t interval {lo:.2%} to {hi:.2%}, exact two-sided p = {primary['permutation_p']:.5f}). "
                 "This conditions on the selected trajectories and assumes independent seed pairs. "
                 "The interval assumes approximately normal paired log ratios. The test assumes sign "
                 "invariance under the null. The historical starting weights were reconstructed.\n\n"
                 f"{note}\n\n"
                 "Depth averaging also changes the scale of the signal entering the decoder. "
                 "The baseline comparison alone cannot isolate the effect of learning the routing weights. "
                 f"See the [independent review]({STUDY}/reports/reviews/2026-12-29-review.md), "
                 f"[recorded fields]({STUDY}/results/saved-fields.json) and "
                 f"[sensitivity calculations]({STUDY}/results/seed-statistics.json).\n")
    return card


def render_cards(destination):
    """Write just the four README files to a separate directory for card-only updates."""
    reports = PROJECT / "reports"
    frozen = read_json(reports / "frozen_protocol.json")
    for mode in read_json(reports / "publication.json")["models"]:
        records = [read_json(reports / "untrained/evaluation" / f"{mode}_seed{spec['seed']}.json")
                   for spec in frozen["order"] if spec["mode"] == mode]
        if not records or not all(r and r["status"] == "complete" and r["training_updates"] == 0 for r in records):
            raise ValueError(f"Cannot document an incomplete initialization archive for {mode}")
        folder = Path(destination) / mode
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "README.md").write_text(model_card(mode, frozen, records), encoding="utf-8", newline="\n")
