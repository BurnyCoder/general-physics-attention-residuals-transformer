"""Prevent sensitivity tables from changing the released estimand or dropping exceptions."""
import pytest

from gphyt_attnres_study.review import evidence, render
from gphyt_attnres_study.runtime import PROJECT


def test_reporting_preserves_adverse_seed_and_all_omissions():
    markdown, latex = render(*evidence())
    for name in ("First", "Middle", "Last"):
        assert f"Omit {name.lower()}" in markdown and f"Omit {name.lower()}" in latex
    assert "-16.86%" in markdown
    assert "21.72%" in markdown and "24.52%" in markdown
    assert markdown == (PROJECT / "reports/reviews/2026-12-29-statistics.md").read_text(encoding="utf-8")
    assert latex == (PROJECT / "paper/audit-results.tex").read_text(encoding="utf-8")


def test_render_rejects_stale_derived_results():
    audit, published, power = evidence()
    audit["descriptive_only"]["origin_improvements"]["all"]["combined"] = 0.3
    with pytest.raises(ValueError):
        render(audit, published, power)
