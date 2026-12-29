# Independent review progress

29 December 2026, UTC. [Review plan](plan.md) · [Study status](runs.md) · [Scientific verdict](reviews/2026-12-29-review.md)

- The primary score reconstruction, vendor and log checks, saved-field comparison, publication review and focused regression tests passed. See the [seed analysis](reviews/2026-12-29-statistics.md), [architecture](reviews/2026-12-29-methods.md), [saved examples](reviews/2026-12-29-fields.md) and [media](reviews/2026-12-29-media.md).
- At 21:25 the raw simulation pass had finished the convection files and was processing the radiative files. The [data record](reviews/2026-12-29-data.md) documents the final scope. The full file and split checks subsequently passed for both datasets. No exact test target frame appeared in training, though early inputs can be very similar. See [the recorded measurements](../results/archive-data.json).
- The [combined relative improvement](primary_analysis.json) survives recalculation. The [convection failure and physical limitations](interpretation.md) remain. A matched output-scale control is an unrun proposal.
- This review used local CPU and disk. No model execution, GPU usage, cloud training or paid inference was requested or started. CPU utilization and peak host memory were not instrumented. The [study ledger](gpu_budget.json) covers the original experiment. No new training budget was consumed.

## Completed release checks

The [verification record](../results/review-publication.json) pins the [published revision](https://github.com/BurnyCoder/general-physics-attention-residuals-transformer/commit/b72fe96483b8283ba11a78d84b6084b96d8f0935), [successful deployment](https://github.com/BurnyCoder/general-physics-attention-residuals-transformer/actions/runs/52617891495), exact file digests, Hub revisions and [scoped test results](../docs/review-tests.md). It supplements the historical training and evaluation receipts.

- Compared the raw README with the Git object and the image references in GitHub's rendered HTML with the original inventory. No image was missing or inside a collapsed block.
- Compared every deployed [explorer](https://burnycoder.github.io/general-physics-attention-residuals-transformer/) file with its committed bytes, including the paper. All manuscript copies agree. The display checks cover rendered PDF pages, archived media, Streamlit AppTest and Node viewer behavior. They do not test browser-specific layout or hardware acceleration.
- Read back every revised model card from the [Hugging Face collection](https://huggingface.co/collections/BurnyCoder/gphyt-attention-residuals-6adee5fe6ceb5f9ae1ccb873). Compared each repository's release-file identifiers before and after the card update. Weights, metadata, logs and evaluation records were unchanged. The counts exclude the Hub-managed attributes file.

The review is complete. Further generalization, hyperparameter and matched-scale experiments are proposals with no running jobs.
