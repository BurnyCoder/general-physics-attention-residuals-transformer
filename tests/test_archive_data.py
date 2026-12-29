"""Exercise the data-only audit with tiny, model-free counterexamples."""

import numpy as np
import pytest

from scripts.verify_archive_data import (
    RBC, TRL, block_mean, cached_result, check_contexts, frame_ids, initial_distances, moments,
    review_numbers, train_stats,
)


def test_block_mean_keeps_orientation_and_rejects_bad_shapes():
    # Rectangular tiles distinguish axis order and expose accidental transposes.
    frames = np.arange(48, dtype=np.float32).reshape(2, 4, 6)
    expected = [[4, 7], [16, 19]]
    np.testing.assert_array_equal(block_mean(frames, (2, 2))[0], expected)
    with pytest.raises(ValueError):
        block_mean(frames, (3, 2))


def test_training_population_variance_separates_absent_and_constant_fields():
    # The second trajectory adds between-trajectory variance to the first field.
    samples = [np.array([[1., 9., 7.], [3., 9., 7.]]), np.array([[5., 9., 7.]])]
    stats = train_stats([moments(a) for a in samples], [True, False, True])
    np.testing.assert_allclose(stats["mean"], [3., 0., 7.])
    np.testing.assert_allclose(stats["std"], [np.sqrt(8 / 3), 1., 1e-6])
    assert stats["count"] == [3, 0, 3]


def test_contexts_include_all_legal_strides_but_require_a_target():
    # A test context matches the last valid stride-two training window.
    train = [list(range(10))]
    heldout = [[1, 3, 5, 7] + list(range(10, 34))]
    counts = check_contexts(train, heldout)
    assert counts["matching_contexts"] == 1
    assert counts["training_windows"] == 8
    assert counts["target_slots_seen_in_training"] == 0
    assert check_contexts([train[0][:-1]], heldout)["matching_contexts"] == 0
    # A reused first frame alone is insufficient to identify a context.
    heldout[0][1] = -1
    assert check_contexts(train, heldout)["matching_contexts"] == 0


def test_context_distance_matches_only_same_start_and_excludes_absent_fields():
    # A perfect but unrelated training example must not win the comparison.
    prefix = np.zeros((4, 1, 1, 2))
    changed = prefix.copy()
    changed[1:, ..., 0] = 2.
    changed[..., 1] = 99.
    train = {"A": [changed], "B": [prefix]}
    distances = initial_distances(train, [("A", prefix)], [2., 1.], [True, False])
    np.testing.assert_allclose(distances["minimum"], np.sqrt(3/4))


def test_normalized_hashes_include_rounding_and_mask_absent_channels():
    # Distinct unscaled frames can become equal in single precision.
    frames = np.array([[0., 1.], [1e-8, -1.]], dtype="f")
    stats = {"mean": [1., 0.], "std": [1., 1.]}
    assert len(set(frame_ids(frames))) == 2
    assert len(set(frame_ids(frames, stats, [True, False]))) == 1


def test_resume_requires_matching_source_and_verifier_identity(tmp_path):
    marker = tmp_path / "verified.json"
    marker.write_text('{"identity": ["a", 9], "file": "A"}')
    assert cached_result(marker, ["a", 9])["file"] == "A"
    assert cached_result(marker, ["b", 9]) is None
    marker.write_text('{"identity"')
    assert cached_result(marker, ["a", 9]) is None


def test_report_distinguishes_prepared_and_normalized_matches():
    dataset = dict(trajectories=dict(train=8, valid=1, test=1), cross_split_initial_states=1,
                   cross_split_trajectories=0, initially_seen_in_train=dict(test=1, valid=1),
                   same_parameter_cross_split_initial_states=0, frame_interval_range=[1., 1.],
                   nearest_same_initial_state_context_rmse=dict(minimum=.01, median=.02, maximum=.03))
    dataset["prepared"] = dict(training_windows=32, test_windows=3, test_target_slots=72,
                               matching_contexts=0, target_slots_seen_in_training=0)
    dataset["normalized"] = dict(dataset["prepared"], matching_contexts=1)
    data = {"files": 6, "trajectories": 20, "bytes": 1, RBC: dataset, TRL: dataset}
    table = review_numbers(data)
    assert "| Convection | Prepared | 32 | 3 | 0 |" in table
    assert "| Convection | Normalized | 32 | 3 | 1 |" in table
