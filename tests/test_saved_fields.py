"""Model-free counterexamples for the independent archive check."""

import numpy as np
import pytest

from scripts.verify_saved_fields import TRL, check_preview, divergence, low_energy, rescore, validate_window


def test_normalize_before_averaging():
    """A pooled energy denominator or inclusion of the absent field must fail."""
    truth = np.zeros((24, 1, 2, 3))
    truth[..., 0] = [1, 3]
    truth[1:, ..., 1] = 2
    prediction = truth + 1
    prediction[..., 2] = 0
    scores, by_field = rescore(prediction, truth, [True, True, False])
    a, b = 1 / (5 + 1e-6), 1 / (4 + 1e-6)
    assert scores["1"] == pytest.approx((a + 1e6) / 2)
    assert by_field == pytest.approx([a, (1e6 + 11 * b) / 12])
    assert scores["24"] == pytest.approx((a + (1e6 + 23 * b) / 24) / 2)


def test_divergence_leaves_only_complete_horizons():
    """A nonfinite suffix must invalidate every horizon that touches it."""
    truth = np.ones((24, 1, 1, 1))
    prediction = truth.copy()
    prediction[12:] = np.nan
    scores, _ = rescore(prediction, truth, [True])
    assert scores == {"1": 0, "12": 0, "24": None, "finite_forecast_steps": 12}
    validate_window(scores, {"status": "nonfinite"}, TRL)
    with pytest.raises(ValueError):
        validate_window({**scores, "24": 0}, {"status": "nonfinite"}, TRL)
    prediction[-1] = 0
    with pytest.raises(ValueError):
        rescore(prediction, truth, [True])


@pytest.mark.parametrize("fraction", [None, -0.01, 1.01, np.inf])
def test_missing_or_invalid_fraction_is_rejected(fraction):
    """Fail on incomplete diagnostics in windows with no retained predictions."""
    scores = {"1": 0, "12": 0, "24": 0, "finite_forecast_steps": 24}
    diagnostic = {"negative_pressure_fraction": 0}
    if fraction is not None:
        diagnostic["negative_density_fraction"] = fraction
    with pytest.raises(ValueError):
        validate_window(scores, diagnostic, TRL)


def test_structurally_absent_channels_must_stay_zero():
    """A masked value is still a feedback error if it was saved as nonzero."""
    prediction = np.ones((24, 1, 1, 2))
    with pytest.raises(ValueError):
        rescore(prediction, np.zeros_like(prediction), [True, False])


def test_anisotropic_grid_and_one_sided_edges():
    """Quadratic velocity distinguishes central, wrapped and edge stencils."""
    velocity = np.zeros((1, 3, 4, 5))
    velocity[0, :, :, 3] = np.square([0, 2, 4])[:, None]
    velocity[0, :, :, 4] = [0, 3, 6, 9]
    coords = {"x": np.arange(6), "y": np.arange(0, 12, 3)}
    np.testing.assert_allclose(divergence(velocity, coords)[0], np.repeat([[3], [5], [7]], 4, axis=1))


def test_stabilizer_is_compared_to_spatial_energy_within_the_primary_horizon():
    """Zero spatial means with large energy must not count as small denominators."""
    truth = np.zeros((24, 1, 2, 5))
    truth[:8, ..., 3] = [-1, 1]
    truth[2:, ..., 4] = 1
    assert low_energy(truth) == (4, 2)


def test_preview_must_retain_axis_order_and_values():
    """A flipped forecast can preserve its distribution while changing the picture."""
    data = np.zeros((2, 1, 2, 5), np.float32)
    data[:, 0, 0, 1] = 0.123456
    expected = np.round(data[..., 1], 5)
    payload = dict(truth=expected.tolist(), prediction=expected.tolist(), field="density",
                   resolution=[1, 2], visual_decimal_places=5)
    archive = dict(truth=data, prediction=data)
    assert check_preview(payload, archive, TRL) == 8
    payload["prediction"] = expected[..., ::-1].tolist()
    with pytest.raises(ValueError):
        check_preview(payload, archive, TRL)
