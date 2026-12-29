"""Publish linked experiment notes from the complete archived study, without model imports.

The design comes from docs/protocol.md and docs/untrained-baselines.md. See
https://docs.python.org/3/library/csv.html#csv.DictReader for the table reader.
"""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
DATA = {"rayleigh_benard_uniform": "Convection", "turbulent_radiative_layer_2D": "Radiative"}
MODES = {
    "standard": ("Standard", "Additive residuals", "Primary baseline"),
    "block": ("Block", "Learned weights over groups of sublayers", "Primary treatment"),
    "full": ("Full", "Learned weights over individual sublayers", "Exploratory comparison"),
    "uniform_block": ("Uniform Block", "Equal weights over groups throughout training", "Exploratory control"),
}
PRIMARY = "12"  # Fixed by docs/protocol.md, independent of which horizon looks best.


def read(name):
    """Keep archived JSON at full precision until rendering."""
    return json.loads((REPORTS / name).read_bytes())


def relative_error(value, baseline):
    """Do not turn an absent or divergent score into an apparent improvement."""
    if any(v is None or not math.isfinite(v) or v < 0 for v in (value, baseline)) or baseline == 0:
        raise ValueError(f"Undefined comparison: {value} / {baseline}")
    return f"{value / baseline:,.3f}×"


def direction(value, reference):
    """Keep the text accurate even if rounding hides a small difference."""
    if value == reference:
        return "equal to"
    return "below" if value < reference else "above"


def intervention_notes(run, original):
    """Compare altered routing only with ordinary Block on the same trajectories."""
    lines = ["## Routing interventions", "",
             f"Each [matched comparison](../../interventions.csv) measures {PRIMARY}-step error after "
             "replacing the trained routing weights with equal weights or randomly permuting them across sources. "
             "The ratio divides the altered error by the ordinary error on the same subset.", "",
             "| Routing | Dataset | Trajectories | Ordinary subset | Altered | Ratio |",
             "|---|---|---:|---:|---:|---:|"]
    for action, title in (("uniform", "Uniform"), ("shuffle", "Shuffled")):
        file = f"evaluation/{run}_{action}.json"
        changed = read(file)
        if (changed["run"], changed["intervention"]) != (run, action):
            raise ValueError(file)
        for ds, label in DATA.items():
            subset = [r for r in changed["trajectories"] if r["dataset"] == ds]
            matched = [r for r in original["trajectories"] if r["dataset"] == ds][:4]
            if len(matched) != 4 or [r["source_sha256"] for r in matched] != [r["source_sha256"] for r in subset]:
                raise ValueError(f"Unmatched intervention in {file}")
            baseline = math.fsum(r["nmse"][PRIMARY] for r in matched) / len(matched)
            score = changed["datasets"][ds][PRIMARY]
            lines.append(f"| [{title}](../../{file}) | {label} | {len(subset)} | {baseline:,.6g} | "
                         f"{score:,.6g} | {relative_error(score, baseline)} |")
    return lines


def run_notes(run, zero, final, frozen):
    """Keep the original run reports intact and add direct within-seed comparisons."""
    mode, seed = zero["mode"], zero["seed"]
    title, mechanism, role = MODES[mode]
    model = final[run]
    start, trained, persistence = zero["datasets"], model["datasets"], final["persistence"]["datasets"]
    notes = [
        f"# {title}, seed {seed}", "",
        f"This {role.lower()} uses {mechanism.lower()}. The final checkpoint follows {frozen['updates']:,} updates. "
        "The [reconstruction](../../../docs/untrained-baselines.md) took place after the trained results were known.", "",
        f"[Training record](../{run}.md) · [Initialized record](../../untrained/runs/{run}.md) · "
        f"[Trained scores](../../evaluation/{run}.json) · [Initialized scores](../../untrained/evaluation/{run}.json)", "",
        "Lower normalized mean squared error (NMSE) means a closer forecast over the full test split.", "",
        "| Dataset | Steps | Initialized NMSE | Trained NMSE | Persistence NMSE |", "|---|---:|---:|---:|---:|",
    ]
    for ds, label in DATA.items():
        for h in frozen["config"]["evaluation_horizons"]:
            values = " | ".join(f"{scores[ds][str(h)]:,.6g}" for scores in (start, trained, persistence))
            notes.append(f"| {label} | {h} | {values} |")
    if mode == "block":
        notes.extend(["", *intervention_notes(run, model)])
    notes.extend(["", "[Learnings](learnings.md) · [Design and index](../experiments.md) · "
                  "[Persistence](../persistence/experiment.md)"])
    comparator = "standard" if mode == "block" else "block"
    peer = f"{comparator}_seed{seed}"
    lessons = [f"# What changed for {title}, seed {seed}", "",
               f"Each ratio divides the trained model's {PRIMARY}-step NMSE by the indicated reference. "
               "Below one means lower error. These are descriptive comparisons for this seed.", "",
               f"| Dataset | vs. initialization | vs. persistence | vs. {MODES[comparator][0]} at the same seed |",
               "|---|---:|---:|---:|"]
    for ds, label in DATA.items():
        ratios = " | ".join(relative_error(trained[ds][PRIMARY], ref[ds][PRIMARY])
                            for ref in (start, persistence, final[peer]["datasets"]))
        lessons.append(f"| {label} | {ratios} |")
    for ds, label in DATA.items():
        value = trained[ds][PRIMARY]
        lessons.extend(["", f"{label} error was {direction(value, start[ds][PRIMARY])} the reconstructed "
                        f"starting error and {direction(value, persistence[ds][PRIMARY])} the persistence error."])
    lessons.extend(["", f"[Source scores](experiment.md) · [Matched model](../{peer}/experiment.md) · "
                    "[Evidence across seeds](../learnings.md)"])
    return {f"{run}/experiment.md": "\n".join(notes), f"{run}/learnings.md": "\n".join(lessons)}


def render():
    """Group each trained run with its reconstructed initialization and associated interventions."""
    frozen, primary = read("frozen_protocol.json"), read("primary_analysis.json")
    cfg, updates = frozen["config"], frozen["updates"]
    with (REPORTS / "experiments.csv").open(newline="", encoding="utf-8") as file:
        runs = list(csv.DictReader(file))
    expected = [f"{s['mode']}_seed{s['seed']}" for s in frozen["order"]]
    if [r["run"] for r in runs] != expected or primary["status"] != "complete":
        raise ValueError("This index requires the complete frozen run matrix in execution order")
    final = {run: read(f"evaluation/{run}.json") for run in expected + ["persistence"]}
    unchanged = final["persistence"]["datasets"]
    initial = {run: read(f"untrained/evaluation/{run}.json") for run in expected}
    pages = {}
    summary = [
        "# Experiments and controls", "",
        "We tested how well the General Physics Transformer (GPhyT) tracks simulations when it feeds its "
        "predictions back as inputs. The [datasets](../data_manifest.json) cover convection in a heated fluid "
        "and a radiatively cooling gas layer.", "",
        "Each row links the trained model to its reconstructed starting point. Runs with the same seed use "
        "matching initial backbone weights and training samples. Persistence repeats the last observation.", "",
        f"**Lower is better.** The table shows {PRIMARY}-step normalized mean squared error (NMSE). "
        "Each field's spatial mean squared error is divided by its training-standardized target's mean square plus "
        f"{cfg['metric_epsilon']:g}, then averaged across active fields, steps, windows and trajectories. "
        "These continuous forecasts have no classification accuracy or fill rate.", "",
        "[Findings](learnings.md) · [Uncertainty across seeds](../untrained/comparison.csv) · "
        "[Run statuses](../experiments.csv) · [Costs](../costs.csv)", "",
        "| Architecture and seed | Status | Updates | Initial convection | Trained convection | Initial radiative | Trained radiative |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for spec, entry in zip(frozen["order"], runs, strict=True):
        run, mode, seed = entry["run"], spec["mode"], spec["seed"]
        title = MODES[mode][0]
        model, zero = final[run], initial[run]
        if (model["run"], zero["run"], zero["mode"], zero["seed"]) != (run, f"untrained_{run}", mode, seed):
            raise ValueError(f"Unmatched training and initialization identities for {run}")
        if (zero["training_updates"], zero["status"], entry["status"], int(entry["updates"])) != (0, "complete", "complete", updates):
            raise ValueError(f"Missing pairing or unfinished run for {run}")
        trained, start = model["datasets"], zero["datasets"]
        cells = " | ".join(f"{scores[ds][PRIMARY]:,.6g}" for ds in DATA for scores in (start, trained))
        summary.append(f"| [{title} · {seed}]({run}/experiment.md) | {entry['status']} | {updates:,} | {cells} |")
        pages.update(run_notes(run, zero, final, frozen))
    summary.extend([
        "", "Each [Block intervention](../interventions.csv) is listed in its seed's report. "
        "Those evaluations use a smaller matched subset. [Persistence](persistence/experiment.md) uses the full test split.", "",
        "## Shared design", "",
        f"The [frozen configuration](../frozen_protocol.json) uses GPhyT-S with {cfg['layers']} layers, "
        f"{cfg['heads']} heads and width {cfg['hidden_dim']}. Block groups {cfg['block_size_sublayers']} sublayers "
        "per completed block. Each architecture uses the same optimizer settings. "
        f"AdamW minimizes masked next-frame squared error with batch size {cfg['batch_size']}, "
        f"peak learning rate {cfg['learning_rate']:g}, {cfg['warmup_fraction']:.0%} warmup and cosine decay. "
        "The [timing rule](../profiling.md) fixed equal update counts within the compute budget. "
        "The common schedule matches data exposure. Compute time differs by architecture, and optimal "
        "settings for each architecture remain unknown.", "",
        f"Each input contains {cfg['input_steps']} frames on a {' × '.join(map(str, cfg['resolution']))} grid. "
        "Sampling balances datasets and physical settings throughout training, without a staged curriculum. "
        f"Training strides range from {min(cfg['strides'])} to {max(cfg['strides'])} frames. "
        "The [test protocol](../../docs/protocol.md) uses adjacent frames and the same fixed windows for every horizon.", "",
        "| Architecture | How earlier layers contribute | Role |", "|---|---|---|",
        *(f"| {name} | {method} | {role} |" for name, method, role in MODES.values()), "",
        "See [method sources](../../docs/sources.md), [training](../../src/gphyt_attnres_study/training.py) "
        "and [reconstruction design](../../docs/untrained-baselines.md). "
        "Regenerate this supplement from the repository root with `uv run --no-sync python scripts/render_experiment_index.py`.",
    ])
    pages["experiments.md"] = "\n".join(summary)
    persistence = ["# Persistence", "", "Repeat the last observed frame at every forecast step. "
                   "This deterministic comparison uses no fitted weights, optimizer or training seed.", "",
                   "| Dataset | Forecast steps | NMSE |", "|---|---:|---:|"]
    for ds, label in DATA.items():
        persistence.extend(f"| {label} | {h} | {unchanged[ds][str(h)]:,.6g} |" for h in cfg["evaluation_horizons"])
    persistence.extend(["", "[Window scores](../../evaluation/persistence.json) · [Learnings](learnings.md) · "
                        "[Index](../experiments.md)"])
    pages["persistence/experiment.md"] = "\n".join(persistence)
    comparisons = [f"| {label} | {sum(final[r]['datasets'][ds][PRIMARY] < unchanged[ds][PRIMARY] for r in expected)} "
                   f"| {len(runs)} |" for ds, label in DATA.items()]
    pages["persistence/learnings.md"] = "\n".join([
        "# What a stationary forecast tells us", "",
        f"A lower {PRIMARY}-step error than persistence means the model beats simply copying the last observation. "
        "The counts include repeated seeds and architectures on the same trajectories. They describe the runs without a significance test.", "",
        "| Dataset | Trained runs beating persistence | Trained runs |", "|---|---:|---:|", *comparisons, "",
        "[Baseline errors](experiment.md) · [Per-run scores](../experiments.md) · [Forecast origins](../../window_errors.csv)",
    ])
    pages["learnings.md"] = aggregate_lessons(primary, final, initial)
    return {path: text.rstrip() + "\n" for path, text in pages.items()}


def aggregate_lessons(primary, final, initial):
    """Separate the prespecified comparison from evidence added after training."""
    low, high = primary["improvement_ci95"]
    lines = [
        "# What the experiments establish", "",
        f"The [paired analysis](../primary_analysis.json) estimates a {primary['improvement']:.2%} reduction in "
        f"{PRIMARY}-step error for Block relative to Standard across {primary['n_pairs']} seeds "
        f"(95% interval {low:.2%} to {high:.2%}, exact two-sided p = {primary['permutation_p']:g}). "
        "The comparison averages log error ratios, giving both datasets equal weight. "
        "The interval assumes independent, approximately normal seed effects on these fixed test cases. "
        "The [paired permutation test](../../docs/protocol.md) requires invariance under independent sign reversals "
        "under its null hypothesis.", "",
        "## Did the trained model beat its reconstructed initialization?", "",
        "Each value counts paired seeds with lower trained error at the primary horizon. "
        "These [post-hoc comparisons](../untrained/comparison.csv) use reconstructed starting weights. "
        "The [initialization protocol](../../docs/untrained-baselines.md) explains that the original training runs "
        "did not retain step-zero checkpoints.", "",
        "| Architecture | Convection | Radiative |", "|---|---:|---:|",
    ]
    for mode, (name, _, _) in MODES.items():
        runs = [r for r in initial if r.startswith(mode + "_seed")]
        wins = [sum(final[r]["datasets"][ds][PRIMARY] < initial[r]["datasets"][ds][PRIMARY] for r in runs) for ds in DATA]
        lines.append(f"| {name} | {wins[0]}/{len(runs)} | {wins[1]}/{len(runs)} |")
    lines.extend(["", "## Limits of the comparison", "",
                  "The [persistence benchmark](persistence/learnings.md) exposes the absolute convection failure. "
                  "Low standardized velocity energy gives early convection errors high weight. "
                  "The [field checks](../reviews/2026-12-29-fields.md) document that sensitivity. "
                  "Radiative error can fall while [negative density](../physical_diagnostics.csv) persists.", "",
                  "Both [routing interventions](../interventions.csv) increased the subset's mean error at the primary horizon "
                  "for each measured seed and dataset. This shows dependence on routing in those trained models. "
                  "Training with uniform weights lets the network adapt throughout optimization. "
                  "The [exploratory controls](../metrics.csv) therefore answer a different question. "
                  "Neither comparison inherits the primary test's significance.", "",
                  "The [architecture sources](../../docs/sources.md) motivate weighting earlier layers by their content. "
                  "Block and Uniform Block start with the same weights on their common seeds. Their [matching forecasts]"
                  "(../reviews/2026-12-29-fields.md) at initialization give no independent evidence for learned routing.", "",
                  "[Shared initial conditions](../data-preparation.md), "
                  "coarse resolution and a single optimization schedule limit generalization."])
    return "\n".join(lines)


if __name__ == "__main__":
    for filename, body in render().items():
        destination = REPORTS / "experiments" / filename
        destination.parent.mkdir(exist_ok=True, parents=True)
        destination.write_text(body, encoding="utf-8", newline="\n")
