# Independent review plan

This retrospective record describes the 29 December 2026 CPU-only review. The [research protocol](preregistration.md) and [training matrix](runs.md) are separate historical documents.

1. Establish chronology, provenance and rules from the original protocol, run schedule and logs. Exclude prior reviews as sources of conclusions.
2. Compare the architecture, data transformations and statistical estimand to [primary papers](literature-review.md), [reference code](reviews/2026-12-29-methods.md) and [standard definitions](standardized-methods-review.md).
3. Reconcile raw simulations with processed records and test for overlaps. Recompute saved field scores where possible. Separate unavailable arrays from verified numbers.
4. Recalculate primary inference from recorded scores. Look for failure exclusions, selection, denominator effects and unexpected sensitivity across seeds and forecast starts. Label new analyses as retrospective.
5. Correct the public interpretation, check the [media inventory](reviews/2026-12-29-media.md), protect regenerated results with tests and compare staged and published files. Preserve the historical raw results and every README visualization.
6. Record the [verdict](reviews/2026-12-29-review.md) and [progress](progress.md). If a defect requires new training, document its effect and defer the experiment. No model evaluation, training, GPU rendering or GPU tests are part of this review.
