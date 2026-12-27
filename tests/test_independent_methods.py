"""Independent CPU probes of local choices in docs/protocol.md, without checkpoints."""

import numpy as np
import torch

from gphyt_attnres_study.evaluation import nmse_frames, physical_diagnostics
from gphyt_attnres_study.model import DepthRead
from gphyt.models.transformer.derivatives import FiniteDifference


def test_shuffle_reassigns_source_weights_together_across_tokens(monkeypatch):
    """A forced swap distinguishes permuting source assignments from permuting tokens."""
    # The normalized keys in https://arxiv.org/abs/2603.15031v1, Eqs. 2–4,
    # have different signs across tokens. Unequal magnitudes expose value normalization.
    reader = DepthRead(1)
    with torch.no_grad():
        reader.query.fill_(0.75)
    a = torch.tensor([[[1.0], [-4.0]]])
    b = torch.tensor([[[-2.0], [3.0]]])
    monkeypatch.setattr(torch, "randperm", lambda n, **kwargs: torch.tensor([1, 0]))
    changed = reader([a, b], intervention="shuffle", capture=True)
    # Softmax over two sources reduces to a logistic function of the logit difference.
    score = 0.75 * (a / (a.square() + 1e-6).sqrt() - b / (b.square() + 1e-6).sqrt())
    weight_a = score.sigmoid()
    torch.testing.assert_close(changed, (1 - weight_a) * a + weight_a * b)
    torch.testing.assert_close(reader.weights[1], weight_a.squeeze(-1))


def test_single_source_has_unit_weight_and_zero_routing_gradient():
    """At the first read the softmax has no alternative source, even with a nonzero query."""
    reader = DepthRead(2)
    with torch.no_grad():
        reader.query.fill_(1)
    source = torch.tensor([[[2.0, -3.0]]], requires_grad=True)
    result = reader([source])
    torch.testing.assert_close(result, source)
    result.sum().backward()  # Differentiate the analytical fixture without updating parameters.
    torch.testing.assert_close(source.grad, torch.ones_like(source))
    for parameter in reader.parameters():
        torch.testing.assert_close(parameter.grad, torch.zeros_like(parameter))


def test_stencil_features_are_unscaled_and_replicate_boundary_samples():
    """Check all tensor axes against the pinned GPhyT filters in vendor/gphyt."""
    t, x, y = torch.meshgrid(*(torch.arange(3.0) for _ in range(3)), indexing="ij")
    field = (t + 3 * x + 7 * y)[None, ..., None]
    dt, dx, dy = FiniteDifference(num_channels=1)(field)
    # Replicating boundaries gives half the interior difference on this ramp.
    torch.testing.assert_close(dt[0, :, 1, 1, 0], torch.tensor([1., 2., 1.]))
    torch.testing.assert_close(dx[0, 1, :, 1, 0], torch.tensor([3., 6., 3.]))
    torch.testing.assert_close(dy[0, 1, 1, :, 0], torch.tensor([7., 14., 7.]))


def test_coarse_divergence_uses_original_coordinates_and_velocity_scales():
    """Unequal grid spacings and scales expose axis swaps and missing inverse transforms."""
    record = dict(dataset="rayleigh_benard_uniform",
                  coordinates={"x": np.arange(12) * 0.25, "y": np.arange(6) * 1.5})
    stats = dict(mean=[0., 0., 0., 2., -1.], std=[1., 1., 1., 3., 6.])
    target = np.zeros((1, 3, 3, 5))
    target[..., 3] = np.arange(3)[:, None]  # 3 units per coarse x interval of 1.
    pred = target.copy()
    pred[..., 4] = -np.arange(3)  # -6 units per coarse y interval of 3.
    result = physical_diagnostics(pred, target, record, stats)
    assert result == dict(divergence_rms=1., target_divergence_rms=3., divergence_error_rms=2.)


def test_nmse_is_a_mean_of_field_ratios_including_near_zero_targets():
    """The study adds its own epsilon before division, as specified in docs/protocol.md."""
    target = torch.tensor([[[[[0., 2., 0.], [0., 4., 0.]]]]])
    pred = torch.tensor([[[[[1., 4., 7.], [1., 6., 8.]]]]])
    actual = nmse_frames(pred, target, torch.tensor([[True, True, False]]))
    np.testing.assert_allclose(actual, [[(1 / 1e-6 + 4 / (10 + 1e-6)) / 2]], rtol=1e-13)


def test_absent_nonfinite_targets_never_enter_nmse_denominator():
    """Mask undefined structural channels while retaining failures in actual measurements."""
    truth = torch.tensor([[[[[2., float("nan"), float("inf")]]]]])
    model_output = torch.zeros_like(truth)
    masked = nmse_frames(model_output, truth, torch.tensor([[True, False, False]]))
    np.testing.assert_allclose(masked, [[4 / (4 + 1e-6)]], rtol=1e-13)
    for active in ([True, True, False], [True, False, True]):
        assert not np.isfinite(nmse_frames(model_output, truth, torch.tensor([active]))).any()
