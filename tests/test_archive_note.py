"""Keep post-hoc numerical claims tied to the exact released comparison."""
from gphyt_attnres_study.archive_note import archive_note
from gphyt_attnres_study.runtime import PROJECT, read_json


def test_stale_review_cannot_describe_another_result():
    primary = read_json(PROJECT / "reports/primary_analysis.json")
    assert archive_note({}) is None
    assert archive_note(dict(primary, status="undefined")) is None
    assert archive_note(dict(primary, effects=primary["effects"][::-1])) is None
    assert archive_note(dict(primary, improvement=-.3)) is None
    note = archive_note(primary)
    assert "post hoc" in note.lower()
    assert "338/360" in note and "21.72%" in note
    assert "98" in note and "2,952" in note
