"""One bin definition for the static loss plot and interactive training histories."""
import json

import matplotlib.pyplot as plt
import pandas as pd

from .readme import MODES, SHORT


def binned_history(path):
    """Keep the last logged value per step on resume. Never skip a malformed record."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        return []
    frame = pd.DataFrame(rows).drop_duplicates("step", keep="last")
    # https://pandas.pydata.org/docs/user_guide/groupby.html#named-aggregation
    groups = frame.groupby((frame.step - 1) // 50).agg(
        step=("step", "max"), loss=("loss", "mean"),
        gradient_norm=("gradient_norm", "mean"), seconds=("seconds", "mean"))
    return json.loads(groups.to_json(orient="records"))


def plot_history(curves):
    """Separate architectures while keeping shared axes and one color per paired seed."""
    # https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html
    figure, grid = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(10, 6))
    axes = dict(zip(MODES, grid.flat))
    palette = ("#135B99", "#C34B18", "#00796C", "#813BB5", "#9E285F", "#897325")
    handles = {}
    for name, rows in sorted(curves.items()):
        mode, suffix = name.rsplit("_seed", 1)
        seed = int(suffix)
        if rows:
            line, = axes[mode].plot([r["step"] for r in rows], [r["loss"] for r in rows],
                                    color=palette[seed], linewidth=1.05, label=f"Seed {seed}")
            handles[seed] = line
    for mode, axis in axes.items():
        axis.set(yscale="log", title=SHORT[mode])
        axis.grid(axis="y", which="both", alpha=.2)
        if not axis.lines:
            axis.text(.5, .5, "No recorded updates", ha="center", transform=axis.transAxes)
    figure.supylabel("Training MSE (log scale)", x=.005, fontsize=11)
    figure.supxlabel("Optimizer update at end of bin", fontsize=11)
    figure.legend(handles=[handles[s] for s in sorted(handles)], loc="upper center", ncol=6, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, .94))
    return figure
