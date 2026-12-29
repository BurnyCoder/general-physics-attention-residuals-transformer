"""Model-free counterexamples for the recorded depth reads and optimizer history."""

import math

import pytest

from scripts.verify_method_records import check_site, check_steps, source_count


def test_source_count_at_boundaries():
    """Include the embedding once and clear the partial slot when a block closes."""
    assert [source_count(i, "block", 4) for i in range(6)] == [1, 2, 2, 2, 2, 3]
    assert source_count(24, "block", 4) == source_count(24, "uniform_block", 4) == 7
    assert source_count(24, "full", 4) == 25


@pytest.mark.parametrize("size", [7, 25])
def test_initialized_read_requires_both_mean_weights_and_maximum_entropy(size):
    """Averaging peaked token distributions can hide violations of uniform routing."""
    row = dict(site=24, sources=size, weights=[1 / size] * size, entropy=math.log(size), rms=1)
    check_site(row, 24, size, uniform=True)
    with pytest.raises(ValueError):
        check_site(dict(row, entropy=0), 24, size, uniform=True)
    with pytest.raises(ValueError):
        check_site(dict(row, weights=[1] + [0] * (size - 1)), 24, size, uniform=False)
    with pytest.raises(ValueError):
        check_site(row, 24, size + 1, uniform=True)


def test_step_repetition_and_selective_validation_fail():
    """A complete row count can still conceal a missing update or monitoring result."""
    cfg = dict(warmup_fraction=.5, learning_rate=.1, minimum_lr=.01, validation_every=2)
    start = dict(step=1, lr=.1, seconds=1, loss=1, gradient_norm=1)
    end = dict(start, step=2, lr=.01, validation_loss=.2)
    assert check_steps([start, end], 2, cfg) == 1
    with pytest.raises(ValueError):
        check_steps([start, start], 2, cfg)
    with pytest.raises(ValueError):
        check_steps([start, dict(start, step=2, lr=.01)], 2, cfg)
    with pytest.raises(ValueError):
        check_steps([start, dict(end, lr=.02)], 2, cfg)
