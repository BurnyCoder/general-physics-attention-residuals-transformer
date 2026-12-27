# Operational usage notes

These notes supplement the README. The README's [usage section](../README.md#how-to-use-the-repository) covers installation, the pipeline commands, resuming, replication, the dashboard, and the public viewer.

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
