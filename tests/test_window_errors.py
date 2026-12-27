"""Check the descriptive window breakdown without training or inference."""
import pytest

from gphyt_attnres_study.runtime import PROJECT
from gphyt_attnres_study.window_errors import breakdown, window_means


def example(errors, identity="A"):
    """Make one archived trajectory with known errors at three forecast origins."""
    return dict(dataset="flow", source_sha256=identity, windows=[{"12": x} for x in errors])


def test_origin_means_keep_all_windows_and_equal_trajectory_weights():
    """Averaging these three means must recover the original dataset endpoint."""
    rows = [example([6, 3, 0]), example([2, 1, 0], "B")]
    assert window_means(rows, "flow", {"A", "B"}) == (4, 2, 0)


@pytest.mark.parametrize("errors", [[0, 1], [1, None, 1], [1, -1, 1], [1, float("inf"), 1]])
def test_no_window_selection(errors):
    """Incomplete or invalid evidence cannot support a comparison."""
    with pytest.raises(ValueError):
        window_means([example(errors)], "flow", {"A"})


def test_duplicate_trajectory_cannot_replace_missing_one():
    """Two copies of the same trajectory still count as missing evidence."""
    with pytest.raises(ValueError):
        window_means([example([1, 2, 3])] * 2, "flow", {"A", "B"})


def test_missing_current_evaluations_cannot_fall_back_to_committed_runs(tmp_path):
    """The release archive can be complete even when a reproduction has no measurements."""
    with pytest.raises(FileNotFoundError) as exc:
        breakdown(PROJECT / "reports", measurements=tmp_path)
    assert exc.value.filename == str(tmp_path / 'evaluation/standard_seed0.json')
