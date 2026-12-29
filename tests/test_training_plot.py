"""Use artificial loss records to check binning and figure identity, without executing a model."""
import json

import matplotlib.pyplot as plt
import pytest

from gphyt_attnres_study.learning import binned_history, plot_history


def test_plot_keeps_short_last_bin_and_matches_colors_across_seeds(tmp_path):
    log = tmp_path / "metrics.jsonl"
    records = [dict(step=i, loss=i, seconds=.1, gradient_norm=.2) for i in range(1, 54)]
    log.write_text("".join(json.dumps(r) + "\n" for r in records))
    data = binned_history(log)
    assert [(r["step"], r["loss"]) for r in data] == [(50, 25.5), (53, 52)]
    chart = plot_history({"standard_seed1": data, "block_seed1": data, "full_seed0": data})
    try:
        assert [len(ax.lines) for ax in chart.axes] == [1, 1, 1, 0]
        assert chart.axes[0].lines[0].get_color() == chart.axes[1].lines[0].get_color()
        assert chart.axes[0].lines[0].get_color() != chart.axes[2].lines[0].get_color()
        assert chart.axes[0].get_yscale() == "log"
        assert chart.axes[0].get_ylim() == chart.axes[1].get_ylim()
    finally:
        plt.close(chart)
    log.write_text(log.read_text() + "incomplete\n")
    with pytest.raises(ValueError):
        binned_history(log)
