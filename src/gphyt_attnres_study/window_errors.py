"""Post-hoc description of the three fixed origins in docs/protocol.md.

Use the archived 12-step scores without reweighting the primary comparison.
The persistence baseline is deterministic. All other rows average over the
same seed sets as the published tables, including the later zero-update runs.
"""
import json
import math
from statistics import fmean

import pandas as pd

from .runtime import PROJECT


def window_means(rows, dataset, identities):
    """Keep the original ordering of windows and require all held-out trajectories."""
    selected = [r for r in rows if r["dataset"] == dataset]
    if not identities or len(selected) != len(identities) or {r["source_sha256"] for r in selected} != identities:
        raise ValueError(f"Unmatched trajectory set for {dataset}")
    errors = [[w["12"] for w in r["windows"]] for r in selected]
    if any(len(row) != 3 or any(x is None or not math.isfinite(x) or x < 0 for x in row) for row in errors):
        raise ValueError(f"Invalid or missing 12-step windows for {dataset}")
    return tuple(map(fmean, zip(*errors, strict=True)))


def breakdown(folder, *, measurements=None):
    """Cross-check each run before pooling. See docs/untrained-baselines.md for seed matching."""
    # A full rebuild must use its own evaluation tree, even when the checkout has older copies.
    source = folder if measurements is None else measurements
    records = json.loads((folder / "data_manifest.json").read_text(encoding="utf-8"))["records"]
    cfg = json.loads((folder / "frozen_protocol.json").read_text(encoding="utf-8"))["config"]
    samples = {d: {r["sha256"] for r in records if r["dataset"] == d and r["split"] == "test"} for d in cfg["data"]}
    results = []
    for stage, prefix in [("Trained", ""), ("Initialized", "untrained/"), ("Persistence", "")]:
        for mode in (["persistence"] if stage == "Persistence" else ["standard", "block", "full", "uniform_block"]):
            seeds = cfg["seeds"] if mode in ("standard", "block") else cfg["control_seeds"]
            names = [mode] if stage == "Persistence" else [f"{mode}_seed{s}" for s in seeds]
            grouped = {d: [] for d in samples}
            for name in names:
                data = json.loads((source / f"{prefix}evaluation/{name}.json").read_text(encoding="utf-8"))
                expected = "untrained_" + name if prefix else name
                if data.get("run", "persistence") != expected or data.get("intervention"):
                    raise ValueError(f"Unexpected run in {name}")
                for dataset, hashes in samples.items():
                    means = window_means(data["trajectories"], dataset, hashes)
                    if not math.isclose(fmean(means), data["datasets"][dataset]["12"], rel_tol=1e-12):
                        raise ValueError(f"Window average disagrees with {name} on {dataset}")
                    grouped[dataset].append(means)
            for dataset, runs in grouped.items():
                a, b, c = map(fmean, zip(*runs, strict=True))
                share = 100 * a / (a + b + c) if a + b + c else None
                results.append(dict(dataset=dataset, stage=stage, mode=mode, runs=len(names),
                                    first=a, middle=b, last=c, first_percent=share))
    return pd.DataFrame(results)


def export_windows(folder=PROJECT / "reports", *, measurements=None):
    """Generate the CSV and manuscript table from identical, unrounded measurements."""
    frame = breakdown(folder, measurements=measurements)
    frame.to_csv(folder / "window_errors.csv", index=False)
    frame["dataset"] = frame.dataset.map({"rayleigh_benard_uniform": "Convection", "turbulent_radiative_layer_2D": "Radiative"})
    frame["mode"] = frame["mode"].replace({"uniform_block": "uniform block", "persistence": ""}).str.title()
    frame.columns = ["Dataset", "Stage", "Model", "Runs", "First", "Middle", "Last", "First (%)"]
    tex = frame.sort_values("Dataset", kind="stable").to_latex(index=False, escape=True, na_rep="undefined",
                                                              float_format="%.6g", formatters={"First (%)": "{:.5f}".format})
    (folder.parent / "paper/window-errors.tex").write_text(tex, encoding="utf-8")
    return frame


if __name__ == "__main__":
    export_windows()
