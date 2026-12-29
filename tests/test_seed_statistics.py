"""Model-free counterexamples for the closed, fixed-sample study."""
from math import log

import pytest

from scripts.verify_seed_statistics import interval, paired, scores


def test_paired_uses_six_effects_and_reverses_limits():
    """The two tails each contain one assignment when all effects favor Block."""
    effects = [log(x) for x in (.7, .7, .7, .8, .8, .8)]
    result = paired(effects)
    assert result["permutation_p"] == 2 / 64
    assert result["improvement"] == pytest.approx(1 - (.7 * .8) ** .5)
    low, high = result["improvement_ci95"]
    assert low < result["improvement"] < high
    assert paired([0.] * 6)["permutation_p"] == 1
    assert interval([1.])[1:] == (None, None, None)


@pytest.mark.parametrize("effects", [[0.] * 5, [0.] * 5 + [float("nan")]])
def test_no_success_only_sample(effects):
    with pytest.raises(ValueError):
        paired(effects)


def test_no_dropped_window_or_unreported_failure():
    window = {"1": 1., "12": 2., "24": 3., "finite_forecast_steps": 24}
    assert scores([window] * 3) == (1., 2., 3.)
    for bad in ([window] * 2, [window, window, dict(window, finite_forecast_steps=23)],
                [window, window, {**window, "12": None}]):
        with pytest.raises(ValueError):
            scores(bad)
