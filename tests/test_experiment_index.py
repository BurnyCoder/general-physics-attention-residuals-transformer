"""Verify publication coverage using only the tracked study records."""

import csv
import json
import re

import pytest

from scripts.render_experiment_index import ROOT, render, relative_error


@pytest.fixture(scope="module")
def pages():
    """Render the complete set once without writing to the working tree."""
    return render()


def test_comparison_preserves_direction_and_refuses_missing_scores():
    """Error ratios above one mean the score worsened."""
    assert relative_error(6, 3) == "2.000×"
    assert relative_error(2, 4) == "0.500×"
    for bad in (None, float("nan"), -1):
        with pytest.raises(ValueError):
            relative_error(bad, 4)
    with pytest.raises(ValueError):
        relative_error(1, 0)


def test_index_covers_the_frozen_matrix_with_live_relative_links(pages):
    """Every ordinary, intervention and later evaluation must be reachable."""
    reports = ROOT / "reports"
    base = reports / "experiments"
    order = json.loads((reports / "frozen_protocol.json").read_bytes())["order"]
    expected = {"persistence"} | {f"{s['mode']}_seed{s['seed']}" for s in order}
    assert set(pages) == {"experiments.md", "learnings.md"} | {
        f"{run}/{file}.md" for run in expected for file in ("experiment", "learnings")
    }
    visited = set()
    for path, content in pages.items():
        for href in re.findall(r"\]\(([^)]+)\)", content):
            if href.startswith("https://"):
                continue
            target = ((base / path).parent / href.split("#")[0]).resolve()
            generated = target.is_relative_to(base) and target.relative_to(base).as_posix() in pages
            assert generated or target.is_file(), (path, target)
            visited.add(target)
    for area in ("evaluation", "untrained/evaluation", "untrained/runs"):
        assert set((reports / area).glob("*.*")) <= visited
    assert all((base / f"{run}.md") in visited for run in expected - {"persistence"})
    assert not any((base / p).resolve() == (base / f"{r}.md") for r in expected for p in pages)


def test_interventions_compare_only_the_matched_subset(pages):
    """A full-test Block score would be the wrong denominator."""
    block = pages["block_seed0/experiment.md"]
    for label in ("uniform", "shuffle"):
        path = ROOT / f"reports/evaluation/block_seed0_{label}.json"
        changed = json.loads(path.read_bytes())
        original = json.loads((path.parent / "block_seed0.json").read_bytes())
        for dataset in changed["datasets"]:
            ids = {x["source_sha256"] for x in changed["trajectories"] if x["dataset"] == dataset}
            values = [x["nmse"]["12"] for x in original["trajectories"] if x["source_sha256"] in ids]
            assert f"{sum(values) / len(values):,.6g}" in block
            assert f"{changed['datasets'][dataset]['12']:,.6g}" in block
    assert "block_seed0_shuffle.json" not in pages["uniform_block_seed0/experiment.md"]


def test_counts_use_only_the_trained_runs_in_the_denominator(pages):
    """Compare raw comparisons with the independent all-run CSV for both systems."""
    with (ROOT / "reports/metrics.csv").open(newline="", encoding="utf-8") as file:
        rows = [r for r in csv.DictReader(file) if r["horizon"] == "12" and not r["intervention"]]
    for dataset, label in (("rayleigh_benard_uniform", "Convection"), ("turbulent_radiative_layer_2D", "Radiative")):
        scores = {r["run"]: float(r["nmse"]) for r in rows if r["dataset"] == dataset}
        persistence = scores.pop("persistence")
        n = sum(value < persistence for value in scores.values())
        assert f"| {label} | {n} | {len(scores)} |" in pages["persistence/learnings.md"]


def test_published_intervention_conclusion_matches_every_subset_mean(pages):
    """Treat the directional sentence as a property of this particular release."""
    with (ROOT / "reports/interventions.csv").open(newline="", encoding="utf-8") as file:
        rows = [r for r in csv.DictReader(file) if r["horizon"] == "12"]
    block_runs = sum(name.startswith("block_") and name.endswith("/experiment.md") for name in pages)
    assert len(rows) == 2 * 2 * block_runs > 0
    for row in rows:
        assert float(row["intervened_nmse"]) > float(row["original_nmse"])
        assert f"{float(row['ratio']):,.3f}×" in pages[f"{row['run']}/experiment.md"]
