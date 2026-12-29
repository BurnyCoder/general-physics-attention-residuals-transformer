"""Use a synthetic saved field to test the dashboard without a browser, training or a checkpoint."""
import json
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest


def test_full_rollout_scale_and_axis_order(tmp_path, monkeypatch):
    """Include extrema outside the selected frame and keep x horizontal, as in the GIFs."""
    monkeypatch.setenv("STUDY_ROOT", str(tmp_path))
    folder = tmp_path / "visuals"
    folder.mkdir()
    truth = np.arange(24 * 3 * 2, dtype=float).reshape(24, 3, 2, 1)
    forecast = truth.copy()
    forecast[0, 0, 0, 0], forecast[-1, -1, -1, 0] = -2, 210
    np.savez(folder / "fixture.npz", truth=truth, prediction=forecast, active=[True])
    # https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest
    script = Path(__file__).parents[1] / "src/gphyt_attnres_study/dashboard.py"
    app = AppTest.from_file(str(script)).run(timeout=45)
    assert not app.exception
    charts = [json.loads(c.proto.spec) for c in app.get("plotly_chart")]
    errors = next(c for c in charts if c["layout"].get("title", {}).get("text") == "Full-test NMSE by dataset and run")
    assert {row["yaxis"] for row in errors["data"]} == {"y", "y2"}
    assert all(errors["layout"][axis].get("matches") is None for axis in ("yaxis", "yaxis2"))
    assert any("21.72%" in item.value for item in app.markdown)
    assert any(item.value == "No local ledger" for item in app.sidebar.metric)
    heatmaps = [c for c in charts if c["data"][0]["type"] == "heatmap"]
    assert len(heatmaps) == 3
    for chart in heatmaps[:2]:
        layout = chart["layout"]
        assert layout["coloraxis"]["cmin"] == -2
        assert layout["coloraxis"]["cmax"] == 210
        assert layout["yaxis"].get("autorange") != "reversed"
        assert layout["xaxis"]["title"]["text"] == "x grid index"
