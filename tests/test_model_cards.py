"""Verify that release notes can be corrected without invoking the GPU publisher."""
import json
import subprocess
import sys

from gphyt_attnres_study.runtime import PROJECT


def test_render_cards_from_archive(tmp_path):
    """Render every architecture from saved files only and verify the evidence links."""
    code = "import sys; from gphyt_attnres_study.cards import render_cards; render_cards(sys.argv[1]); assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True)
    released = json.loads((PROJECT / "reports/publication.json").read_text())
    for mode in released["models"]:
        card = (tmp_path / mode / "README.md").read_text(encoding="utf-8")
        assert f"Mode: `{mode}`" in card
        assert "reports/window_errors.csv" in card and "reports/primary_analysis.json" in card
        assert "post-hoc" in card and "first test trajectory" in card
        assert "lowest mean 12-step" in card
        assert (tmp_path / mode / "README.md").is_file()
    assert len(list(tmp_path.rglob("*.*"))) == len(released["models"])
