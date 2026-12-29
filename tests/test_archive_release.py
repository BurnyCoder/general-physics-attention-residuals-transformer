"""Prevent partial release data from acquiring a complete-study interpretation."""
import pytest

from scripts.render_review import check_site
from gphyt_attnres_study.runtime import PROJECT, read_json


def test_public_records_are_consistent():
    site = read_json(PROJECT / "site/data/study.json")
    check_site(site)
    site["metrics"][0]["nmse"] = 0.0
    with pytest.raises(ValueError, match="metrics"):
        check_site(site)


def test_missing_training_history_is_rejected():
    site = read_json(PROJECT / "site/data/study.json")
    site["curves"].pop("block_seed1")
    with pytest.raises(ValueError, match="curves"):
        check_site(site)


def test_missing_compiler_override_uses_installed_compiler(monkeypatch):
    from gphyt_attnres_study import reporting

    calls = []
    monkeypatch.setenv("LATEX_EXECUTABLE", "obsolete/path/tectonic")
    monkeypatch.setattr(reporting.shutil, "which", lambda name: "/bin/tectonic" if name == "tectonic" else None)
    monkeypatch.setattr(reporting, "run_logged", lambda command, cwd: calls.append(command))
    reporting.compile_paper()
    assert calls == [["/bin/tectonic", "--keep-logs", "main.tex"]]
