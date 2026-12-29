"""Rebuild the December review from the public archive. No training, forecasts or uploads."""
import os
import shutil
import subprocess
import sys

# Keep plotting, TeX export and arithmetic on CPU, even on a training machine.
os.environ.update(CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", MPLBACKEND="Agg")
from gphyt_attnres_study.archive_note import archive_note
from gphyt_attnres_study.runtime import PROJECT, read_json, stamp, write_json
from gphyt_attnres_study.web_export import table_records


def check_site(site):
    """Match the release to the local reports before attaching interpretation."""
    reports = PROJECT / "reports"
    for key, path in (("runs", "experiments.csv"), ("metrics", "metrics.csv"),
                      ("interventions", "interventions.csv"), ("accuracy", "accuracy_summary.csv"),
                      ("intervention_accuracy", "intervention_accuracy_summary.csv"),
                      ("initialization_accuracy", "untrained/comparison.csv")):
        if not site.get(key) or site[key] != table_records(path):
            raise ValueError(f"{key} differs from {path}")
    if set(site["curves"]) != {r["run"] for r in site["runs"]}:
        raise ValueError("Missing or unexpected training curves")
    for run in site["runs"]:
        name = run["run"]
        steps = [v["step"] for v in site["curves"][name]]
        if steps != [*range(50, run["updates"], 50), run["updates"]]:
            raise ValueError(f"Incomplete training curves for {name}")
    expected = {}
    for path in (reports / "evaluation").glob("*.json"):
        result = read_json(path)
        if result.get("routing") and result.get("intervention") is None:
            expected[path.stem] = result["routing"][0]
    ledger = read_json(reports / "gpu_budget.json")
    for key, value in (("routing", expected), ("primary", read_json(reports / "primary_analysis.json")),
                       ("radiative_highlight", read_json(reports / "radiative_highlight.json")),
                       ("power", read_json(reports / "power_sensitivity.json")["rows"]),
                       ("gpu_hours", sum(s["seconds"] for s in ledger["sessions"]) / 3600)):
        if site[key] != value:
            raise ValueError(f"{key} differs from the release records")


def build():
    """Only update reviewed outputs. Do not invoke the full experimental reporting pipeline."""
    from gphyt_attnres_study.cards import render_cards
    from gphyt_attnres_study.learning import plot_history
    from gphyt_attnres_study.readme import readme
    from gphyt_attnres_study.review import write_review

    def run(script, *args):
        print(stamp(), script, flush=True)
        subprocess.run([sys.executable, PROJECT / "scripts" / script, *args], cwd=PROJECT, check=True)

    site_path = PROJECT / "site/data/study.json"
    site = read_json(site_path)
    check_site(site)
    run("verify_seed_statistics.py")
    run("verify_method_records.py")
    run("render_experiment_index.py")
    write_review()
    readme()
    render_cards(PROJECT / ".cache/review-cards")
    note = archive_note(site["primary"])
    if site.get("archive_note") != note:
        site.update(archive_note=note, updated=stamp())
        write_json(site_path, site)
    # Only use the plotting and TeX helpers. The full pipeline also produces persistence previews.
    from gphyt_attnres_study.reporting import compile_paper, empirical_figures, save_figure
    import pandas as pd
    import matplotlib.pyplot as plt

    def keep_paired(figure, name):
        if name == "paired_effects":
            save_figure(figure, name)
        else:
            plt.close(figure)

    os.environ["STUDY_ROOT"] = str(PROJECT / "reports")
    save_figure(plot_history(site["curves"]), "learning_curves")
    empirical_figures({"accuracy_summary": pd.read_csv(PROJECT / "reports/accuracy_summary.csv")},
                      site["primary"], keep_paired)
    compile_paper()
    for path in ("site/paper.pdf", "reports/paper.pdf"):
        shutil.copyfile(PROJECT / "paper/main.pdf", PROJECT / path)
    run("verify_review_media.py", "--write")
    print(stamp(), "Verified and rebuilt the archived review.", flush=True)


if __name__ == "__main__":
    build()
