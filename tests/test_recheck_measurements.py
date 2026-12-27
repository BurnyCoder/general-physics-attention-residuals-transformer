"""Independent checks for the CPU archive verifier, using hand-computable examples."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

# The independent checker lives outside the Python package. Load its definitions
# without invoking its CLI or depending on the launcher's import search path.
checker = run_path(str(Path(__file__).resolve().parents[1] / "scripts/recheck_measurements.py"))
infer, score, verify_rows = (checker[k] for k in ("infer", "score", "verify_rows"))


def test_log_pairs_and_exact_ties():
    """A twofold gain on one dataset and parity on the other have equal log weight."""
    baseline = np.ones((6, 2))
    result = infer(baseline, baseline * [0.5, 1.0])
    assert result["improvement"] == pytest.approx(1 - 2**-0.5)
    assert result["permutation_p"] == 2 / 64
    assert infer(baseline, baseline)["permutation_p"] == 1
    varied = infer(baseline, np.arange(1, 13).reshape(6, 2))
    low, high = varied["improvement_ci95"]
    assert low < varied["improvement"] < high


@pytest.mark.parametrize("invalid", [0, -1, np.inf, np.nan])
def test_reject_invalid_log_inputs_and_missing_seeds(invalid):
    """A missing seed or invalid error must never silently shrink the sample."""
    values = np.ones((6, 2))
    with pytest.raises(ValueError):
        infer(values[:-1], values[:-1])
    values[2, 1] = invalid
    with pytest.raises(ValueError):
        infer(np.ones_like(values), values)


def test_average_normalized_fields_before_horizons():
    """The first prediction errs on one active channel and the second is exact."""
    truth = np.array([[[[2., 1., 0.]]]] * 24)
    pred = truth.copy()
    pred[0, 0, 0] = [0., 1., 900.]
    result = score(pred, truth, [True, True, False])
    for horizon, value in result.items():
        assert value == pytest.approx(2 / (4 + 1e-6) / int(horizon))


def test_table_alignment_detects_duplicate_or_changed_records():
    """Matching counts never excuse duplicate IDs or changed values."""
    rows = [{"seed": "1", "nmse": "2"}, {"seed": "2", "nmse": "4"}]
    verify_rows(rows, {("1",): [2], ("2",): [4]}, "seed")
    for bad in (rows[:1], rows[:1] * 2, rows + rows, [rows[0], dict(rows[1], nmse="5")]):
        with pytest.raises(ValueError):
            verify_rows(bad, {("1",): [2], ("2",): [4]}, "seed")
