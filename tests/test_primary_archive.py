"""Primary inference must not trust a stale cached aggregate or a renamed result."""
import json

import pytest

from gphyt_attnres_study import analysis


@pytest.mark.parametrize("defect", ["run", "intervention", "trajectory", "window", "divergence", "score"])
def test_corrupt_primary_records_cannot_produce_a_p_value(defect):
    """Challenge the validator with an intact dataset mean but invalid underlying evidence."""
    folder = analysis.PROJECT / "reports"
    result = json.loads((folder / "evaluation/block_seed0.json").read_text())
    manifest = json.loads((folder / "data_manifest.json").read_text())
    test = [r for r in manifest["records"] if r["split"] == "test"]
    analysis.validate_primary("block_seed0", result, test)
    if defect == "run":
        result["run"] = "block_seed1"
    elif defect == "intervention":
        result["intervention"] = "uniform"
    elif defect == "trajectory":
        result["trajectories"][1] = result["trajectories"][0]
    elif defect == "window":
        result["trajectories"][0]["windows"].pop()
    elif defect == "divergence":
        result["trajectories"][0]["windows"][0]["finite_forecast_steps"] = 11
    else:
        result["trajectories"][0]["windows"][0]["12"] *= .5
    with pytest.raises(ValueError, match="block_seed0"):
        analysis.validate_primary("block_seed0", result, test)


def test_divergence_after_primary_horizon_preserves_primary_score():
    """A later failure must leave the finite prefix intact."""
    folder = analysis.PROJECT / "reports"
    result = json.loads((folder / "evaluation/block_seed0.json").read_text())
    test = [r for r in json.loads((folder / "data_manifest.json").read_text())["records"] if r["split"] == "test"]
    window = result["trajectories"][0]["windows"][0]
    window.update(finite_forecast_steps=12)
    window["24"] = None
    analysis.validate_primary("block_seed0", result, test)
