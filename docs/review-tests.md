# Regression checks for the December archive

Use the [locked environment](usage.md#checking-the-archived-study-without-model-execution). The following selection exercises recorded measurements, arithmetic, input validation, publication and display code. It omits model construction, forward passes, training and CUDA tests. It includes a Streamlit application test and uses a headless plotting backend. The JavaScript tests use Node with a simulated page, so they check behavior without testing browser-specific graphics or layout.

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:HIP_VISIBLE_DEVICES = '-1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:MPLBACKEND = 'Agg'
$env:STUDY_ROOT = "$PWD/.cache/review-tests"
uv run --no-sync python -m pytest -q -o addopts="" tests/test_archive_data.py tests/test_archive_note.py tests/test_saved_fields.py tests/test_method_records.py tests/test_seed_statistics.py tests/test_primary_archive.py tests/test_results.py tests/test_reporting.py tests/test_readme.py tests/test_model_cards.py tests/test_training_plot.py tests/test_summary_boundaries.py tests/test_headlines.py tests/test_dashboard_fields.py tests/test_command_logging.py tests/test_comparisons.py tests/test_animations.py tests/test_review_render.py tests/test_experiment_index.py tests/test_review_media.py tests/test_archive_release.py
node --test tests/viewer.test.cjs
```

The [data](../reports/reviews/2026-12-29-data.md), [methods](../reports/reviews/2026-12-29-methods.md) and [field](../reports/reviews/2026-12-29-fields.md) checks explain which original files are needed beyond these tests. The full pipeline has a different scope. The historical GPU receipts describe executions from the study itself.
