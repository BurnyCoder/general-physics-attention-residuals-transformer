# Operational usage notes

These notes supplement the README. The README's [usage section](../README.md#how-to-use-the-repository) covers installation, the pipeline commands, resuming, replication, the dashboard, and the public viewer.

## Checking the archived study without model execution

Use a full Git checkout with the [pre-review revision](https://github.com/BurnyCoder/general-physics-attention-residuals-transformer/commit/64c049b5d388803328596eac21ac33eef05c2d7b) in history. After `uv sync --frozen`, the first two commands below recalculate the public statistics and check the recorded method without opening a checkpoint. The third is a convenience command that repeats those checks and rebuilds the December review tables, experiment folders, marked README content, summary graphics, revised paired and learning plots, staged cards, and manuscript. It checks the viewer data and media. It leaves raw records, predictions, older illustrations and archived data-verification receipts in place.

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:MPLBACKEND = 'Agg'
uv run --no-sync python scripts/verify_seed_statistics.py
uv run --no-sync python scripts/verify_method_records.py
uv run --no-sync python scripts/render_review.py
```

The last command requires [Tectonic](https://tectonic-typesetting.github.io/) or pdfLaTeX, [Poppler](https://poppler.freedesktop.org/) tools `pdfimages` and `pdftotext`, and [FFmpeg and ffprobe](https://ffmpeg.org/documentation.html) on PATH. The manuscript may acquire different PDF metadata on a rebuild. The viewer snapshot supplies the binned loss histories. Staged model cards go to `.cache/review-cards/`. This procedure makes no uploads. Run `node --test tests/viewer.test.cjs` to exercise viewer behavior without launching a browser.

With the original **trusted** study archive available under `STUDY_ROOT`, separate checks can verify [raw files and prepared cells](../reports/reviews/2026-12-29-data.md#reproduce), [saved fields](../reports/reviews/2026-12-29-fields.md#reproduce) and [training records and pinned sources](../reports/reviews/2026-12-29-methods.md). The public aggregate records cannot reconstruct all forecast arrays. The [scope and limitations](../reports/reviews/2026-12-29-review.md) apply even when these checks pass. Avoid the ordinary full test suite and the `publish`, `evaluate` and `report` phases for an archive-only review. These paths can execute models or generate new baseline predictions.

## Faster raw-data downloads

The default downloader uses bounded HTTP ranges. Optionally install [official aria2](https://github.com/aria2/aria2/releases) and set `ARIA2C` in `.env` to its executable for segmented transfers; `.tools/aria2c.exe` is also detected. See [storage and download details](data-preparation.md). The raw data server can be slow; download time does not consume the GPU allowance.

## Running long phases at the same time on Windows

For simultaneous long-running phases on Windows, synchronize once, then use `uv run --no-sync python -m gphyt_attnres_study PHASE`. This avoids attempting to replace a console-script executable that another process has open. Do not modify locked dependencies during active experiments.

## Sleep prevention and the compute deadline

GPU phases use a process-scoped Windows request to prevent automatic idle sleep; the display can still turn off, manual sleep remains possible, and the request is released when the phase exits. No persistent power-plan setting is changed. An independent supervisor enforces the phase and total compute deadlines even if a model call stops checking the cooperative budget.

## Compiling the paper

The manuscript is in `paper/main.tex`. Before `report`, install [Tectonic](https://tectonic-typesetting.github.io/en-US/install.html) or pdfLaTeX and put it on PATH, or set `LATEX_EXECUTABLE` in `.env` to the compiler executable. `report` regenerates numerical results, figures, and animated GIF supplements, compiles the PDF, and exports the public viewer. The Codex LaTeX editor can also compile and preview the source. The October release had 21 pages. See the [independent review](../reports/reviews/independent-study.md) for the revised manuscript and checks. Rendering tools are separate from the Python training environment.

## Regenerating only the README

`uv run gphyt-study readme` rewrites every generated block in `README.md` (between `<!-- readme-*:start -->` and `<!-- readme-*:end -->` markers) and the two summary images `assets/summary-x.png` and `assets/poster.png`. It reads committed results and configuration, extracts the shuffle seed from `model.py`, never imports PyTorch, never acquires the GPU budget lease, and needs no previous study data. The CLI writes [logs](../src/gphyt_attnres_study/runtime.py) to a writable `STUDY_ROOT/logs` directory (default `artifacts/logs`). If a guarded sentence's premise is no longer supported by the data (for example, if Block stopped beating the baseline), it raises `ClaimError` instead of printing the sentence. `tests/test_readme.py` fails whenever the committed README differs from what the generator would write.
