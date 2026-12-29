"""Model-free counterexamples for the closed, fixed-sample study."""
from math import log

import pytest

from scripts.verify_seed_statistics import interval, paired, scores, origin_effect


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


def test_origin_check_preserves_dataset_weights_and_all_seeds():
    """The two datasets have different trajectory counts and opposing effects."""
    raw = {}
    for seed in range(6):
        for mode, a, b in (("standard", 1., 1.), ("block", .5, 2.)):
            for dataset, value, n in (("a", a, 2), ("b", b, 1)):
                raw["", f"{mode}_seed{seed}", dataset] = [
                    {"windows": [{"12": value}, {"12": 1.}, {"12": 1.}]} for _ in range(n)]
    assert origin_effect(raw, ["a", "b"], [0]) == pytest.approx(0.)
    assert origin_effect(raw, ["a"], [0]) == pytest.approx(.5)
    assert origin_effect(raw, ["a"], [1, 2]) == pytest.approx(0.)
