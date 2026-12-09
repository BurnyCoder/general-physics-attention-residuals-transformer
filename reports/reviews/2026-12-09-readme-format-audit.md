# README format and fact-check audit (2026-12-09)

**Scope.** This audit restructures `README.md` to follow the human specification's README section, then checks every claim on the page independently. No GPU was used: every command ran with `CUDA_VISIBLE_DEVICES=""`. No checkpoint was loaded and no model was executed. `reports/` and both GPU ledgers are unchanged. All numbers come from files already committed under `reports/` and `configs/`.

## What changed

| Specification item | Before | After |
|---|---|---|
| Every number generated from result files by one command | Only the initialization block was generated | `uv run gphyt-study readme` ([readme.py](../../src/gphyt_attnres_study/readme.py)) writes ten marker blocks: headline, TL;DR, results, side-by-side comparison, inputs/outputs, better/worse, controls, budget, method, and run matrix. `report` also calls it at the end. |
| Short description, motivation, method, positive/negative highlights, novelty, technologies at the top | Spread across sections | Generated TL;DR block |
| Whole paper as an X/Twitter image and as a NeurIPS poster | Missing | `assets/summary-x.png` (1600×900) and `assets/poster.png` (2400×1600), drawn by [summary_figures.py](../../src/gphyt_attnres_study/summary_figures.py) from the same facts. Log axes use dots, not bars; untrained controls are hollow; labels are direct. |
| Graph-based architecture visualization | Pipeline SVG only | Added a Mermaid depth-routing graph checked against [FLA's reference](../../vendor/fla_attnres.py), [model.py](../../src/gphyt_attnres_study/model.py), and AttnRes eqs. 2–6 |
| Side-by-side better/worse comparison | Prose only | Generated table of Block ÷ each comparator at convection and radiative 12/24 steps, with words, not color alone |
| Concrete inputs and outputs versus ground truth | Implicit | Generated input/output/ground-truth block above the existing GIFs and still frames |
| Layman and expert explanations, glossary | Partial | "In plain language", "For experts", and a 19-term glossary (plain words versus technical meaning) |
| Loss, horizon, routing, and power figures | In `reports/figures/` but not shown | Now shown, with captions checked against each image |
| Run matrix and to-do list | Missing | Generated run matrix; to-do list grounded in [interpretation.md](../interpretation.md) |
| Long operational text | In README | Moved verbatim to [docs/usage.md](../../docs/usage.md) and linked |

## No-loss check

A script compared every link and image target, and every number, in `git show HEAD:README.md` against the new `README.md` plus `docs/usage.md`.
- **Links and images:** all were kept. The only difference is the aria2 paragraph's `docs/data-preparation.md` link. It moved into `docs/usage.md` as the equivalent relative link `data-preparation.md`.
- **Numbers:** only `20261025.` and `64.` were reported missing. Both are punctuation artifacts: `20261025` and `128×64` are still present.
- **Media:** all six GIFs, the videos folder, `field_comparison`, `control_comparison`, the four `initialization_*` figures, `paired_effects`, the architecture SVG, and the public-site screenshot are still present. `tests/test_readme.py::test_readme_keeps_every_visualization` now enforces this.

## Fact-check findings

1. **Corrected: incomplete persistence sentence.** The old README said that, on radiative flow, Uniform Block beat persistence at 12 steps but not at 24. It omitted that GPhyT without Attention Residuals does the same (12-step 0.39277 vs persistence 0.41901; 24-step 0.70283 vs 0.54028, [accuracy_summary.csv](../accuracy_summary.csv)). The generated sentence now derives both lists from the data.
2. **Narrowed: metric caveat.** A new expert sentence first generalized the low-target-energy velocity explanation to all large convection errors. [interpretation.md](../interpretation.md) states that the decomposition explains one saved example, not every large error. The README now says so.
3. **Extended and guarded: cost claim.** "AttnRes variants cost more" was checked for all three variants in [costs.csv](../costs.csv), Uniform Block included. The generator's guard now covers all three.
4. **Verified against primary sources.**
   - The AttnRes motivation (fixed unit weights, hidden-state growth, diluted contributions, LLM experiments) is from the [abstract](https://arxiv.org/abs/2603.15031).
   - Eqs. 2–4 (Full) and 5–6 (Block) were checked in the paper PDF, pages 4–5.
   - Zero pseudo-queries and unit RMS scales match [docs/protocol.md](../../docs/protocol.md) and `model.py`.
   - GPhyT's "neural differentiator" with numerical integration and its tubelet tokens are from [arXiv 2509.13805](https://arxiv.org/abs/2509.13805), §3.1.
   - The Fielding et al. DOI matches [docs/sources.md](../../docs/sources.md).
5. **Verified against figures.** The `forecast_errors.png` caption (linear axes from zero; Block and Full below persistence on radiative flow at every horizon) matches the image and the CSV. The learning-curve caption now says plainly that colors repeat across runs.
6. **Guarded claims.** Every qualitative sentence in a generated block checks its premise and raises `ClaimError` if the data disagree. Examples: every trained model loses to persistence on convection; training worsens all three routing models on convection; Uniform/Block seed effects have mixed signs. A test changes the persistence mean to confirm that this fails loudly.

## Remaining hand-typed values

Configuration constants outside generated blocks were left as prose because they are fixed by the protocol, not measured:
- the GIF section's "24 saved forecast steps";
- seed 0 / step 12 in figure captions;
- "at least 55 GB free";
- dashboard ports;
- the 16:9 image format.

Every measured result is generated.

## Not changed (out of scope, on the README to-do list)

The paper, the public site, and the Hugging Face cards were not rebuilt, because that would need `report`/`publish`. The summary images and the poster are therefore not yet in the paper or on the site. The learning-curve figure still colors lines per run.

## Verification

- `CUDA_VISIBLE_DEVICES="" uv run --no-sync pytest -q`: 85 passed.
- Running `uv run --no-sync gphyt-study readme` twice gives a byte-identical README (idempotent).
- Both summary images were inspected visually.

## Plan-completion recheck (same day)

A second pass over every item of the approved plan found four gaps, which are now fixed:

- **Poster title overclaimed scope.** "Attention Residuals in a Physics Foundation Model" became "Attention Residuals in the General Physics Transformer". The trained models are small and trained from scratch, and the README says foundation-model-scale performance is not established.
- **Poster motivation misstated the control.** "Under a fixed compute budget" became "when seeds, training examples, and update count are held fixed". Equal updates match data exposure, not compute: all three AttnRes-style variants used more GPU time ([costs.csv](../costs.csv)).
- **Poster colors did not follow the entity.** The embedded `forecast_errors.png` colored Uniform Block red and persistence purple, while every other poster panel used purple for Uniform Block and gray for persistence. The horizon panels are now redrawn from [accuracy_summary.csv](../accuracy_summary.csv) in the shared palette, on linear axes from zero, with one legend that covers no data. The README still shows the original figure, which has its own legend.
- **A planned test was missing.** The plan required that missing values render as "undefined" in tables, not only in single numbers. `test_markdown_table_marks_missing_values_undefined` now covers this, and pipe escaping too.

Other checks in this pass:
- The `D:\AI` GPU ledger was last modified on 2026-10-26, so it was untouched.
- The README content is unchanged by regeneration.
- `CUDA_VISIBLE_DEVICES="" uv run --no-sync pytest -q`: 86 passed.
