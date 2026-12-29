"""Global: README numbers, figures, and links must come from committed evidence; local: CPU-only checks.

Sources: https://docs.pytest.org/en/stable/how-to/monkeypatch.html and https://spec.commonmark.org/0.31.2/#links.
"""
import copy  # Local: mutate a private copy of the real facts without touching committed reports.
import re  # Local: extract Markdown link targets with the CommonMark inline-link shape.
import subprocess  # Local: import the generator in a fresh interpreter to observe its module graph.
import sys  # Local: reuse the current locked interpreter for that fresh process.
import pytest  # Local: assert that contradicted claims fail loudly.
from gphyt_attnres_study import markdown, readme  # Global: test the production renderers, not copied prose.
from gphyt_attnres_study.runtime import PROJECT  # Local: the committed README and reports are the system under test.

README = PROJECT / "README.md"  # Local: one public document is checked against its generator.


def test_replace_block_only_touches_its_own_block():
    """Local: prose outside the markers is preserved byte for byte."""
    text = "intro\n<!-- a:start -->\nold\n<!-- a:end -->\nmiddle\n<!-- b:start -->\nkeep\n<!-- b:end -->\n"  # Local: two adjacent managed blocks.
    result = markdown.replace_block(text, "a", "new")  # Local: rewrite only block a.
    assert result == "intro\n<!-- a:start -->\n\nnew\n<!-- a:end -->\nmiddle\n<!-- b:start -->\nkeep\n<!-- b:end -->\n"  # Global: block b and prose are untouched.


@pytest.mark.parametrize("text", ["no markers", "<!-- a:start -->\nunterminated"])
def test_replace_block_refuses_missing_markers(text):
    """Global: a missing marker must never truncate or silently drop generated results."""
    with pytest.raises(ValueError):
        markdown.replace_block(text, "a", "new")  # Local: both absent and unterminated blocks are rejected.


def test_number_formatting_matches_published_precision():
    """Local: large errors keep two decimals with separators, small errors five decimals, missing stays undefined."""
    assert readme.number(39284.1631852322) == "39,284.16"  # Local: convection-scale value.
    assert readme.number(0.3927686713871381) == "0.39277"  # Local: radiative-scale value.
    assert readme.number(float("nan")) == "undefined"  # Global: absent measurements never print as numbers.


def test_markdown_table_marks_missing_values_undefined():
    """Local: tables print missing measurements as undefined and escape pipes; global: no NaN reaches the README."""
    import pandas as pd  # Local: the renderer consumes pandas frames.
    table = markdown.markdown_table(pd.DataFrame({"model": ["a|b"], "nmse": [float("nan")], "seeds": [6]}))  # Local: one row with a gap.
    assert table.splitlines()[-1] == "| a\\|b | undefined | 6 |"  # Global: gaps stay visible and cells cannot break the table.


def test_generated_blocks_match_committed_readme():
    """Global: hand edits to generated numbers, or stale results, fail this check."""
    text = README.read_text(encoding="utf-8")  # Local: current public document.
    assert readme.apply(text, readme.blocks(readme.load())) == text  # Global: regeneration is a no-op only when every block is current.


def test_contradicted_claim_raises():
    """Global: a sentence whose premise the data no longer support must not be rendered."""
    facts = copy.deepcopy(readme.load())  # Local: private copy of the real committed evidence.
    rows = facts["trained"]  # Local: full-test trained and persistence means.
    mask = (rows["mode"] == "persistence") & (rows["dataset"] == readme.CONV) & (rows["horizon"] == 12)  # Local: persistence convection 12-step mean.
    rows.loc[mask, "mean"] = 1e9  # Local: make persistence worse than every trained model, contradicting the published premise.
    with pytest.raises(readme.ClaimError):
        readme.blocks(facts)  # Global: the generator refuses rather than printing a false claim.


def test_missing_or_duplicated_seed_cannot_support_a_comparison():
    """The row count alone cannot show whether every intended seed is present."""
    facts = readme.load()
    rows = facts["seeds"]
    mask = (rows["mode"] == "block") & (rows.seed == 1)
    rows.loc[mask, "seed"] = 0
    with pytest.raises(readme.ClaimError):
        readme.seed_mean(facts, "block", readme.CONV, [0, 1, 2])


def test_incomplete_intervention_cannot_support_all_seeds_claim():
    """An incomplete panel can otherwise pass a check of all remaining ratios."""
    facts = readme.load()
    ratios = facts["interventions"]
    facts["interventions"] = ratios.drop(ratios[ratios.horizon == 12].index[0])
    with pytest.raises(readme.ClaimError):
        readme.plain_language(facts)


def test_readme_keeps_every_visualization():
    """Global: restructuring must not drop GIFs, videos, figures, or summary images."""
    text = README.read_text(encoding="utf-8")  # Local: public document under test.
    required = [f"reports/animations/{path.name}" for path in sorted((PROJECT / "reports/animations").glob("*.gif"))]  # Local: every animated physics field.
    required += [f"reports/figures/{name}.png" for name in ("field_comparison", "control_comparison", "paired_effects", "forecast_errors", "learning_curves", "routing_block_seed0", "routing_full_seed0", "power_sensitivity", "initialization_standard", "initialization_block", "initialization_full", "initialization_uniform_block")]  # Local: concrete examples and result plots.
    required += ["reports/videos", "assets/architecture.svg", "assets/summary-x.png", "assets/poster.png", "assets/public-results.png"]  # Local: videos, diagrams, and the verified viewer screenshot.
    missing = [item for item in required if item not in text]  # Local: report every omission at once.
    assert not missing, missing  # Global: no visualization disappears silently.
    # GitHub keeps images inside closed disclosures in the DOM even when readers cannot see them.
    # https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/organizing-information-with-collapsed-sections
    visible = re.sub(r"<details\b(?![^>]*\bopen\b)[^>]*>.*?</details>", "", text, flags=re.I | re.S)
    images = set(re.findall(r"!\[[^\]]*\]\(([^)]+)\)", visible))
    hidden = [item for item in required if item != "reports/videos" and item not in images]
    assert not hidden, hidden


def test_readme_relative_links_resolve():
    """Local: every repository-relative link or image points at a committed path."""
    targets = re.findall(r"\]\(([^)\s]+)\)", README.read_text(encoding="utf-8"))  # Local: inline link and image destinations.
    local = [target.split("#")[0] for target in targets if not target.startswith(("http://", "https://", "mailto:", "#"))]  # Local: external URLs are checked by the browser verification instead.
    broken = [target for target in local if target and not (PROJECT / target).exists()]  # Local: collect all broken paths.
    assert not broken, broken  # Global: readers never follow a dead repository link.


def test_readme_generator_never_imports_torch():
    """Global: the README phase is CPU-only and cannot reach a GPU through torch."""
    code = "import sys, gphyt_attnres_study.readme; assert 'torch' not in sys.modules"  # Local: inspect the fresh module graph.
    subprocess.run([sys.executable, "-c", code], check=True, cwd=PROJECT)  # Local: a nonzero exit fails the test.


def test_readme_cli_does_not_initialize_torch(monkeypatch):
    """CLI setup must honor the same import boundary as the generator itself."""
    from gphyt_attnres_study import pipeline
    monkeypatch.setattr(pipeline, "start_logging", lambda phase: None)
    monkeypatch.setattr(pipeline, "cpu_threads", lambda: pytest.fail("unnecessary torch import"))
    monkeypatch.setattr(readme, "readme", lambda: None)
    monkeypatch.setattr(sys, "argv", ["gphyt-study", "readme"])
    pipeline.main()


def test_summary_graphics_render(tmp_path):
    """Local: both shareable summary images are produced at their intended aspect ratios."""
    import matplotlib.image as image  # Local: read back the exported PNG dimensions.
    readme.summary_graphics(readme.load(), tmp_path)  # Local: render into a temporary folder, not the public assets.
    x_post, poster = (image.imread(tmp_path / name) for name in ("summary-x.png", "poster.png"))  # Local: decoded arrays expose height and width.
    assert abs(x_post.shape[1] / x_post.shape[0] - 16 / 9) < .02  # Local: X/Twitter cards display 16:9 images uncropped.
    assert poster.shape[1] > poster.shape[0]  # Local: landscape poster layout.
