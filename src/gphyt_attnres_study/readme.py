"""Global: regenerate the measured blocks in README.md, plus the X/Twitter summary and poster images, from committed reports.

Local: CPU-only and torch-free. Reads committed results, config and the shuffle seed in model.py, so a fresh clone reproduces the README
without the large study root, a GPU, or model execution. For guarded comparisons, if the data stop
supporting it, generation raises `ClaimError` instead of printing a false claim.
Sources: https://pandas.pydata.org/docs/user_guide/io.html#io-read-csv-table and https://matplotlib.org/stable/api/pyplot_summary.html.
"""
import json  # Local: read committed JSON evidence without the study root.
import math  # Local: transform paired log-ratios back to percentage improvements.
import re  # Local: read the fixed intervention RNG seed from the model source that defines it.
import matplotlib  # Local: headless rendering for reproducible batch images.
matplotlib.use("Agg")  # Local: never open a native window; https://matplotlib.org/stable/users/explain/figure/backends.html.
import matplotlib.pyplot as plt  # Local: standard figure/axes API.
import pandas as pd  # Local: the report CSVs are small tidy tables.
from .archive_note import archive_note
from .headlines import radiative_highlight  # Global: one guarded radiative claim shared with paper, site, and model cards.
from .markdown import markdown_table, replace_block  # Global: shared torch-free table renderer and bounded-block replacer.
from .runtime import LOG, PROJECT, config  # Local: project paths, logger, and the versioned study configuration.

CONV, RAD = "rayleigh_benard_uniform", "turbulent_radiative_layer_2D"  # Local: The Well dataset identifiers used in every CSV.
MODES = ("standard", "block", "full", "uniform_block")  # Local: fixed architecture order, never sorted by outcome.
NAMES = dict(standard="GPhyT without Attention Residuals", block="GPhyT + Block Attention Residuals", full="Full Attention Residuals", uniform_block="Uniform Block", persistence="Persistence")  # Local: public labels.
SHORT = dict(standard="No AttnRes", block="Block AttnRes", full="Full AttnRes", uniform_block="Uniform Block", persistence="Persistence")  # Local: compact chart labels.
COLORS = dict(standard="#257de0", block="#f47230", full="#00b894", uniform_block="#6a4ce2", persistence="#737373")  # Local: validated categorical slots (dataviz validator, light mode, all checks pass); gray is the neutral baseline.
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 6: "six", 9: "nine"}  # Local: spell small counts in prose; other counts print as digits.
REPO = "https://github.com/BurnyCoder/general-physics-attention-residuals-transformer"  # Local: public repository for image footers.
SITE = "https://burnycoder.github.io/general-physics-attention-residuals-transformer/"  # Local: public GitHub Pages viewer.


class ClaimError(RuntimeError):
    """Global: raised when committed data no longer support a sentence the README would print."""


def require(condition, message):
    """Local: guard one qualitative premise; global: refuse to render unsupported prose."""
    if not condition:
        raise ClaimError(message)  # Global: generation fails loudly rather than publishing a false sentence.


def number(value):
    """Local: published precision: thousands separators and 2 decimals at or above 100, else 5 decimals."""
    if value is None or not math.isfinite(value):
        return "undefined"  # Global: missing measurements never print as numbers.
    return f"{value:,.2f}" if abs(value) >= 100 else f"{value:.5f}"  # Local: same convention as the original README table.


def count(value):
    """Local: spell small counts as words in running prose."""
    return WORDS.get(value, f"{value:,}")  # Local: fall back to digits with separators.


def span(seeds):
    """Local: render a contiguous seed list compactly, e.g. 0–5."""
    seeds = sorted(seeds)  # Local: order-independent input.
    return f"{seeds[0]}–{seeds[-1]}" if seeds == list(range(seeds[0], seeds[-1] + 1)) else ", ".join(map(str, seeds))  # Local: only contiguous ranges use a dash.


def names(modes):
    """Local: join display names as natural-language lists."""
    labels = [NAMES[mode] for mode in modes]  # Local: preserve fixed architecture order.
    return "none" if not labels else labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]  # Local: Oxford-free English list.


def seeded(frame):
    """Local: add mode/seed columns to per-run tables keyed like `block_seed3`; drop persistence."""
    frame = frame[frame.run.str.contains("_seed")].copy()  # Local: persistence has no seed.
    frame["mode"] = frame.run.str.replace(r"_seed\d+$", "", regex=True)  # Local: architecture prefix.
    frame["seed"] = frame.run.str.extract(r"_seed(\d+)$")[0].astype(int)  # Local: integer seed suffix.
    return frame  # Local: tidy per-run frame.


def load(folder=None):
    """Global: read every committed artifact the README cites; local: no study root, no torch."""
    folder = folder or PROJECT / "reports"  # Local: public evidence directory.
    read = lambda name: pd.read_csv(folder / name)  # Local: all CSVs share the default dialect.
    load_json = lambda name: json.loads((folder / name).read_text(encoding="utf-8"))  # Local: committed JSON evidence.
    metrics = read("metrics.csv")  # Local: per-run, per-dataset, per-horizon NMSE including interventions.
    return dict(
        trained=read("accuracy_summary.csv"),  # Local: full-test seed means for trained models and persistence.
        initialized=read("untrained/accuracy_summary.csv"),  # Local: post-hoc zero-update seed means.
        seeds=seeded(metrics[metrics.intervention.isna()]),  # Local: ordinary trained endpoints per seed.
        initialized_seeds=read("untrained/metrics.csv"),  # Local: zero-update endpoints per seed.
        controls=read("intervention_accuracy_summary.csv"),  # Local: matched-subset routing interventions.
        interventions=read("interventions.csv"),  # Local: per-seed intervention ratios.
        costs=seeded(read("costs.csv")),  # Local: wall time, throughput, and peak memory per run.
        physical=seeded(read("physical_diagnostics.csv").loc[lambda frame: frame.intervention.isna()]),  # Local: ordinary runs only (missing intervention label).
        experiments=read("experiments.csv"),  # Local: completion status of the 18 trained runs.
        initialized_runs=read("untrained/experiments.csv"),  # Local: completion status of the 18 initialized evaluations.
        primary=load_json("primary_analysis.json"),  # Local: preregistered paired endpoint and exact test.
        windows=read("window_errors.csv"),  # Local: descriptive breakdown from every saved forecast origin.
        budget=load_json("gpu_budget.json"),  # Local: every charged GPU session.
        frozen=load_json("frozen_protocol.json"),  # Local: frozen update count, microbatch, and parameter counts.
        manifest=load_json("data_manifest.json"),  # Local: trajectory records and raw file sizes.
        cuda=load_json("cuda_intervention_verification.json"),  # Local: implementation equality probes.
        evaluations=len(list((folder / "evaluation").glob("*.json"))),  # Local: original evaluation files.
        config=config(),  # Global: versioned study configuration.
        intervention_seed=int(re.search(r"Generator\(\)\.manual_seed\((\d+)\)", (PROJECT / "src/gphyt_attnres_study/model.py").read_text(encoding="utf-8")).group(1)),  # Local: the fixed shuffle RNG seed as defined in code.
    )


def mean(frame, mode, dataset, horizon=12):
    """Local: one seed-mean cell; global: exactly one matching row must exist."""
    rows = frame[(frame["mode"] == mode) & (frame["dataset"] == dataset) & (frame["horizon"] == horizon)]  # Local: select the cell.
    require(len(rows) == 1, f"Expected one {mode}/{dataset}/{horizon} row, found {len(rows)}")  # Global: no silent duplicates or gaps.
    return float(rows["mean"].iloc[0])  # Local: arithmetic seed mean.


def seed_mean(facts, mode, dataset, seeds, horizon=12):
    """Local: arithmetic mean over an explicit seed subset, for matched comparisons."""
    rows = facts["seeds"][(facts["seeds"]["mode"] == mode) & (facts["seeds"].dataset == dataset) & (facts["seeds"].horizon == horizon) & facts["seeds"].seed.isin(seeds)]  # Local: matched subset.
    require(sorted(rows.seed) == sorted(seeds) and all(math.isfinite(x) and x >= 0 for x in rows.nmse), f"Missing, duplicate or invalid {mode} seeds for {dataset}")  # Global: matched means need every seed.
    return float(rows.nmse.mean())  # Local: arithmetic mean like the summary tables.


def seed_values(frame, mode, dataset, horizon=12):
    """Local: per-seed NMSE series indexed by seed."""
    rows = frame[(frame["mode"] == mode) & (frame["dataset"] == dataset) & (frame["horizon"] == horizon)]  # Local: one architecture, dataset, horizon.
    return rows.set_index("seed").nmse.sort_index()  # Local: align trained and initialized series by seed.


def gpu_hours(facts, phase=None):
    """Local: charged GPU-hours for one phase or all phases, from the committed ledger."""
    return sum(row["seconds"] for row in facts["budget"]["sessions"] if phase in (None, row["phase"])) / 3600  # Local: seconds to hours.


def negative_density(facts):
    """Local: mean percentage of negative-density cells over 24-step radiative forecasts, per architecture."""
    rows = facts["physical"][(facts["physical"].dataset == RAD) & (facts["physical"].diagnostic == "negative_density_fraction")]  # Local: positivity diagnostic.
    return rows.groupby("mode").value.mean() * 100  # Local: fraction to percent, seed mean per architecture.


def parameters(facts, key="parameters"):
    """Local: measured parameter counts per architecture from the frozen profile."""
    return {row["mode"]: row[key] for row in facts["frozen"]["measurements"]}  # Local: keyed by mode, never by list position.


def headline(facts):
    """Global: title, guarded radiative headline, and the unchanged preregistered result."""
    highlight = radiative_highlight()  # Global: the shared claim requires all nine complete comparator means.
    require(highlight is not None, "Radiative headline is not supported by the committed scores")  # Global: no winner claim without evidence.
    trained, initialized, primary = facts["trained"], facts["initialized"], facts["primary"]  # Local: evidence sources.
    block = mean(trained, "block", RAD)  # Local: highlighted method's radiative mean.
    others = [mean(trained, mode, RAD) for mode in ("standard", "full", "uniform_block", "persistence")] + [mean(initialized, mode, RAD) for mode in MODES]  # Local: all eight comparators.
    require(all(block < value for value in others), "Block is not strictly lowest on radiative flow")  # Global: re-check the strict ranking on these facts.
    shared = facts["config"]["control_seeds"]  # Local: seeds shared by all four trained architectures.
    matched = {mode: seed_mean(facts, mode, RAD, shared) for mode in MODES}  # Local: matched-seed radiative means.
    require(min(matched, key=matched.get) == "block", "Block is not lowest on shared seeds")  # Global: guard the shared-seed sentence.
    beaten = []  # Local: seeds where another trained architecture beats Block on radiative flow.
    for seed in shared:
        values = {mode: float(seed_values(facts["seeds"], mode, RAD).loc[seed]) for mode in MODES}  # Local: per-seed radiative NMSE.
        beaten += [f"{NAMES[mode]} beats it in seed {seed} ({number(values[mode])} vs {number(values['block'])})" for mode in MODES if values[mode] < values["block"]]  # Local: every exception is listed.
    effects = primary["effects"]  # Local: six paired log-ratios; negative favors Block.
    favor = sum(effect < 0 for effect in effects)  # Local: count pairs favoring Block.
    low, high = primary["improvement_ci95"]  # Local: transformed Student-t interval.
    text = f"# {highlight['title']}\n\n**{highlight['summary']}** It also has lower mean error than trained {NAMES['full']} ({number(mean(trained, 'full', RAD))}) and trained {NAMES['uniform_block']} ({number(mean(trained, 'uniform_block', RAD))}), and than all {count(len(MODES))} untrained models. [Trained and persistence scores](reports/accuracy_summary.csv) · [Untrained scores](reports/untrained/accuracy_summary.csv)\n\n"  # Local: lead with the guarded descriptive ranking.
    text += f"{highlight['scope']} Block still has the lowest mean among the trained variants on shared seeds {span(shared)}" + ("; " + "; ".join(beaten) if beaten else "") + ". [Matched seed scores](reports/metrics.csv)\n\n"  # Global: per-seed exceptions stay visible.
    text += f"**Unchanged preregistered result across both datasets:** Block Attention Residuals reduce the paired 12-step error endpoint by **{100 * primary['improvement']:.2f}% versus GPhyT without Attention Residuals** (95% CI **{100 * low:.2f}–{100 * high:.2f}%**, exact paired **p = {primary['permutation_p']:.5f}**, {count(primary['n_pairs'])} pairs). This inference concerns the equally weighted two-dataset comparison, not the radiative ranking against all baselines. {'All' if favor == len(effects) else favor} {count(len(effects)) if favor == len(effects) else 'of ' + count(len(effects))} primary pairs favor Block. The baseline retains GPhyT's original additive residual connections and transformer self-attention; `standard` means **without Attention Residuals**, not without self-attention. [Primary analysis](reports/primary_analysis.json)"  # Local: unchanged confirmatory statement from the saved analysis.
    return text  # Local: one generated block.


def tldr(facts):
    """Global: the top-of-page summary, with every number taken from committed evidence."""
    trained, primary, cfg, frozen = facts["trained"], facts["primary"], facts["config"], facts["frozen"]  # Local: evidence sources.
    conv = {mode: mean(trained, mode, CONV) for mode in (*MODES, "persistence")}  # Local: convection 12-step means.
    require(all(conv[mode] > conv["persistence"] for mode in MODES), "A trained model beats persistence on convection")  # Global: guard the negative headline.
    worse = [mode for mode in ("block", "full", "uniform_block") if mean(trained, mode, CONV) > mean(facts["initialized"], mode, CONV)]  # Local: routing models worse after training on convection.
    require(worse == ["block", "full", "uniform_block"], "Training no longer worsens every routing model on convection")  # Global: guard the training-failure sentence.
    low, high = primary["improvement_ci95"]  # Local: preregistered interval.
    negative = negative_density(facts)  # Local: 24-step radiative negative-density percentages.
    lines = [
        "- **What:** a controlled test of whether *Attention Residuals* (AttnRes), which replace a transformer's fixed \"add every layer's output\" residual stream with learned attention over earlier layers ([Kimi Team, 2026](https://arxiv.org/abs/2603.15031)), improve the *General Physics Transformer* (GPhyT, [Wiesner et al., 2025](https://arxiv.org/abs/2509.13805)) at forecasting two 2-D fluid simulations from [The Well](https://arxiv.org/abs/2412.00568) (Rayleigh–Bénard convection and a turbulent radiative layer).",  # Local: one-sentence project description with primary sources.
        "- **Why:** the AttnRes paper reports that standard PreNorm residuals accumulate layer outputs with fixed unit weights, so hidden states grow with depth and each layer's contribution is diluted; it reported gains in language models. GPhyT uses the same additive residual design and is rolled out autoregressively, so whether the fix transfers to physics forecasting is an open, testable question.",  # Local: motivation as stated in the cited abstracts.
        f"- **How it works:** each model sees {cfg['input_steps']} frames at a common stride and predicts the next sampled frame. During stride-one evaluation, its own predictions are fed back for up to {max(cfg['evaluation_horizons'])} steps and compared with the simulator's ground truth using normalized mean squared error (NMSE, lower is better).",  # Local: the input/output contract.
        f"- **Method:** four depth-composition variants on one GPhyT-S backbone ({cfg['layers']} layers, width {cfg['hidden_dim']}, about {parameters(facts)['standard'] / 1e6:.1f}M parameters): the original additive residuals, Block AttnRes (the method under test), Full AttnRes, and a fixed-averaging Uniform Block control. Paired seeds share initial backbone weights and the exact training examples; every trained run takes {frozen['updates']:,} updates at effective batch {cfg['batch_size']}. The primary endpoint, test, and {100 * primary['minimum_meaningful_improvement']:.0f}% practical threshold were [preregistered](docs/protocol.md); initialized (zero-update) controls were added post hoc.",  # Local: method summary from config and frozen protocol.
        f"- **Positive results:** Block has the lowest mean radiative-flow 12-step error of all nine tested models ({number(mean(trained, 'block', RAD))}). On the preregistered two-dataset endpoint it reduces error by {100 * primary['improvement']:.2f}% versus GPhyT without AttnRes (95% CI {100 * low:.2f}–{100 * high:.2f}%, exact p = {primary['permutation_p']:.5f}, {count(primary['n_pairs'])} paired seeds).",  # Local: positive highlights.
        f"- **Negative results:** on convection, every trained model is far worse than simply repeating the last frame (persistence {number(conv['persistence'])} vs {number(min(conv[mode] for mode in MODES))}–{number(max(conv[mode] for mode in MODES))} NMSE), and training made all three routing variants *worse* than their own untrained initializations there. Block also predicts more physically impossible negative densities than the baseline ({negative['block']:.2f}% vs {negative['standard']:.2f}% of cells) and costs more GPU time and memory. Whether *learned* routing beats *fixed* averaging is unresolved.",  # Local: negative highlights.
        "- **Novelty:** this study tests a transfer of an existing mechanism. It combines the [upstream backbone and reference operator](vendor/provenance.json) with a [local implementation of the depth connections](src/gphyt_attnres_study/model.py). What this repository adds is the controlled test itself (AttnRes inside a physics-forecasting backbone, with paired seeds, a preregistered endpoint, and untrained, fixed-averaging, and random-routing controls). Web, GitHub, Hugging Face, and Kaggle searches found no identical study, which is not proof that none exists ([source review](docs/sources.md)).",  # Local: novelty wording follows docs/sources.md.
        "- **Stack:** PyTorch (BF16 autocast), the official [GPhyT](https://github.com/FloWsnr/General-Physics-Transformer) and [FLA AttnRes](https://github.com/fla-org/flash-linear-attention) code (vendored), [uv](https://docs.astral.sh/uv/), SciPy/statsmodels, Matplotlib, Streamlit/Plotly, LaTeX, GitHub Pages, and Hugging Face.",  # Local: technologies.
    ]
    return "\n".join(lines)  # Local: one generated bullet list.


def results_table(facts):
    """Local: the nine-model full-test table; global: values are arithmetic seed means from committed CSVs."""
    trained, initialized, cfg = facts["trained"], facts["initialized"], facts["config"]  # Local: evidence sources.
    roles = dict(standard="Trained baseline", block="New method", full="Exploratory architecture", uniform_block="Trained fixed-averaging control")  # Local: role of each trained variant.
    seeds = lambda frame, mode: int(frame[(frame["mode"] == mode) & (frame.dataset == RAD) & (frame.horizon == 12)].n_planned.iloc[0])  # Local: planned seed count per architecture.
    rows = [(f"**{NAMES[mode]}** (`{mode}`)" if mode in ("standard", "block") else NAMES[mode], roles[mode], seeds(trained, mode), number(mean(trained, mode, CONV)), number(mean(trained, mode, RAD))) for mode in MODES]  # Local: trained rows.
    rows += [(f"{NAMES[mode]}, **untrained**", "Initialized " + ("fixed-averaging control" if mode == "uniform_block" else "baseline") + " (0 updates)", seeds(initialized, mode), number(mean(initialized, mode, CONV)), number(mean(initialized, mode, RAD))) for mode in MODES]  # Local: post-hoc initialized rows.
    rows.append(("Persistence", "Parameter-free baseline", "deterministic", number(mean(trained, "persistence", CONV)), number(mean(trained, "persistence", RAD))))  # Local: last-frame baseline.
    table = markdown_table(pd.DataFrame(rows, columns=["Model", "Role", "Seeds", "Convection 12-step NMSE ↓", "Radiative-layer 12-step NMSE ↓"]))  # Local: shared renderer.
    note = f"Values cover the **full test population** ({count(test_trajectories(facts))} test trajectories × {len(cfg['window_fractions'])} fixed windows), with arithmetic seed means from the [trained-model and persistence scores](reports/accuracy_summary.csv) and [untrained-model scores](reports/untrained/accuracy_summary.csv). The untrained rows are **post-hoc controls with zero optimizer updates**, evaluated on the same test population and architecture-specific seeds as their trained counterparts; they do not enter the original confirmatory comparison. The separate preregistered {100 * facts['primary']['improvement']:.2f}% result uses the {count(facts['primary']['n_pairs'])} primary pairs and equally weighted dataset **log-error ratios**, not the ratio of these table means. Standard and Block use seeds {span(cfg['seeds'])}; Full and Uniform Block use seeds {span(cfg['control_seeds'])}; persistence has no seed uncertainty. See the [paper tables](paper/main.pdf) and the [trained](reports/accuracy_summary.csv) and [initialized](reports/untrained/accuracy_summary.csv) CSVs for all horizons and seed intervals."  # Local: population and estimand caveats.
    return table + "\n\n" + note + "\n\n" + window_comparison(facts)


def window_comparison(facts):
    """Describe all three forecast origins, keeping the aggregate endpoint intact."""
    data = facts["windows"]
    rows = data[(data.dataset == CONV) & (data.stage != "Initialized")].set_index("mode")
    block, last = rows.loc["block"], rows.loc["persistence"]
    require(block["first"] > last["first"] and block.middle < last.middle and block["last"] < last["last"],
            "The ordering of Block and persistence across windows changed")
    for mode, row in rows.iterrows():
        require(math.isclose((row["first"] + row.middle + row["last"]) / 3, mean(facts["trained"], mode, CONV), rel_tol=1e-12),
                f"Window scores do not recover {mode} convection NMSE")
    return (
        "**Why the convection average is so large (post hoc).** The three forecast starts have equal weight. "
        f"The first accounts for {block.first_percent:.5f}% of Block’s summed 12-step error across seeds and trajectories. "
        f"Block’s mean NMSE there is {block['first']:,.2f} versus {last['first']:.5f} for persistence. "
        f"In the middle and last windows Block has lower mean error ({block.middle:.5f} vs {last.middle:.5f} "
        f"and {block['last']:.5f} vs {last['last']:.5f}). All windows remain in the primary comparison. "
        "[All models and both datasets](reports/window_errors.csv) · [Calculation](src/gphyt_attnres_study/window_errors.py)"
        + (f"\n\n**Independent checks.** {note} [Field checks](results/saved-fields.json) · "
           "[All sensitivity estimates](results/seed-statistics.json)" if (note := archive_note(facts["primary"])) else "")
    )


def comparison_table(facts):
    """Global: side-by-side Block-versus-comparator ratios of mean error; local: <1 means Block has lower error."""
    trained, initialized = facts["trained"], facts["initialized"]  # Local: evidence sources.
    columns = [(CONV, 12, "Convection 12-step"), (CONV, 24, "Convection 24-step"), (RAD, 12, "Radiative 12-step"), (RAD, 24, "Radiative 24-step")]  # Local: both datasets, both long horizons.
    comparators = [(trained, mode, NAMES[mode] + " (trained)") for mode in ("standard", "full", "uniform_block")] + [(trained, "persistence", "Persistence")] + [(initialized, mode, NAMES[mode] + " (untrained, post-hoc)") for mode in MODES]  # Local: every non-Block comparator.

    def cell(frame, mode, dataset, horizon):
        """Local: one ratio with an explicit better/worse word."""
        ratio = mean(trained, "block", dataset, horizon) / mean(frame, mode, dataset, horizon)  # Local: Block mean ÷ comparator mean.
        value = f"{ratio:,.0f}×" if ratio >= 100 else f"{ratio:.2f}×"  # Local: readable magnitude.
        return f"{value} · Block {'better' if ratio < 1 else 'worse'}"  # Local: words, not color alone.

    rows = [(label, *(cell(frame, mode, dataset, horizon) for dataset, horizon, _ in columns)) for frame, mode, label in comparators]  # Local: one row per comparator.
    table = markdown_table(pd.DataFrame(rows, columns=["Block mean error ÷ comparator mean error", *(name for _, _, name in columns)]))  # Local: shared renderer.
    return table + "\n\nRatios below 1 mean Block has the lower mean error. These are **descriptive ratios of arithmetic seed means** (Block: six seeds; Full and Uniform Block: three), not the preregistered paired estimand, and carry no significance claim. Matched three-seed comparisons are in the plain-language section below."  # Local: estimand caveat.


def test_trajectories(facts):
    """Local: count held-out trajectories in the committed manifest."""
    return sum(record["split"] == "test" for record in facts["manifest"]["records"])  # Local: official test split only.


def io_block(facts):
    """Local: concrete input/output contract from configuration and manifest."""
    cfg = facts["config"]  # Local: frozen study configuration.
    channels = len(facts["manifest"]["records"][0]["active"])  # Local: canonical field channels per frame.
    nx, ny = cfg["resolution"]  # Local: stored axis order of the resized grid (first and second spatial axes).
    return f"- **Input:** {cfg['input_steps']} sampled frames at a common stride, each with {channels} standardized field channels (pressure, density, buoyancy, velocity x, velocity y; absent channels are zero and masked) on a {nx}×{ny} grid, plus GPhyT's finite-difference features.\n- **Output:** the next frame. For evaluation the prediction is appended to the context and the model runs free for {max(cfg['evaluation_horizons'])} steps from {len(cfg['window_fractions'])} fixed start windows per test trajectory; errors are reported at {', '.join(map(str, cfg['evaluation_horizons'][:-1]))}, and {cfg['evaluation_horizons'][-1]} steps.\n- **Ground truth:** the official simulation frames from The Well, area-averaged to the same grid. Convection panels show buoyancy (not temperature); radiative panels show density."  # Local: what goes in and what comes out.


def plain_language(facts):
    """Global: where Block and the controls got better or worse, each sentence guarded by its data premise."""
    trained, initialized, cfg = facts["trained"], facts["initialized"], facts["config"]  # Local: evidence sources.
    shared = cfg["control_seeds"]  # Local: seeds shared by all four architectures.
    matched = {(mode, dataset): seed_mean(facts, mode, dataset, shared) for mode in MODES for dataset in (CONV, RAD)}  # Local: matched-seed means.
    block, standard = ({dataset: mean(trained, mode, dataset) for dataset in (CONV, RAD)} for mode in ("block", "standard"))  # Local: full-test means.
    require(all(block[d] < standard[d] for d in (CONV, RAD)), "Block no longer beats the baseline on both datasets")  # Global: guard bullet one.
    require(all(matched["full", d] < matched["standard", d] for d in (CONV, RAD)), "Full no longer beats the baseline on matched seeds")  # Global: guard bullet one.
    lines = [f"- **Better than the original trained model:** Block made smaller average 12-step prediction errors on both physics datasets ({number(block[CONV])} vs {number(standard[CONV])} on convection; {number(block[RAD])} vs {number(standard[RAD])} on radiative flow). Its preregistered combined error score was {100 * facts['primary']['improvement']:.2f}% lower. Full Attention Residuals also beat the original model on both datasets when comparing the same {count(len(shared))} seeds. [Measured errors](reports/metrics.csv)"]  # Local: positive comparison.
    persistence = {(dataset, horizon): mean(trained, "persistence", dataset, horizon) for dataset in (CONV, RAD) for horizon in (12, 24)}  # Local: last-frame baseline.
    require(all(mean(trained, mode, CONV) > persistence[CONV, 12] for mode in MODES), "A trained model beats persistence on convection")  # Global: guard bullet two.
    both = [mode for mode in MODES if all(mean(trained, mode, RAD, h) < persistence[RAD, h] for h in (12, 24))]  # Local: beat persistence at 12 and 24 steps.
    only12 = [mode for mode in MODES if mean(trained, mode, RAD, 12) < persistence[RAD, 12] and mode not in both]  # Local: beat persistence only at 12 steps.
    lines.append(f"- **Still much worse than a very simple baseline on convection:** persistence means predicting that the next frame will look exactly like the last observed frame. Every trained variant lost badly to this simple rule on convection under the study's fixed error measure ({number(persistence[CONV, 12])} for persistence). On radiative flow, {names(both)} beat persistence at both 12 and 24 steps; {names(only12)} beat it at 12 steps but fell behind at 24. [All forecast horizons](reports/accuracy_summary.csv)")  # Local: persistence comparison.
    require(matched["full", CONV] < matched["block", CONV] and matched["full", RAD] > matched["block", RAD], "Full/Block trade-off direction changed")  # Global: guard bullet three.
    lines.append(f"- **Full versus Block was a tradeoff:** on the same {count(len(shared))} seeds, Full had lower 12-step error on convection ({number(matched['full', CONV])} vs {number(matched['block', CONV])}) but higher error on radiative flow ({number(matched['full', RAD])} vs {number(matched['block', RAD])}) than Block. These {count(len(shared))}-seed comparisons are exploratory; they do not establish a generally best architecture. [Matched runs](reports/metrics.csv)")  # Local: exploratory trade-off.
    ratios = [sum(math.log(seed_mean(facts, "uniform_block", d, [s]) / seed_mean(facts, "block", d, [s])) for d in (CONV, RAD)) / 2 for s in shared]  # Local: log(Uniform/Block) per matched seed.
    require(matched["uniform_block", CONV] < matched["block", CONV] and matched["uniform_block", RAD] > matched["block", RAD], "Uniform/Block direction changed")  # Global: guard bullet four.
    require(min(ratios) < 0 < max(ratios), "Uniform/Block seed effects no longer have mixed signs")  # Global: 'unresolved' requires mixed signs.
    lines.append(f"- **Learning the routing weights did not clearly beat fixed averaging:** the trained Uniform Block control had lower convection error ({number(matched['uniform_block', CONV])} vs {number(matched['block', CONV])}) but higher radiative-flow error ({number(matched['uniform_block', RAD])} vs {number(matched['block', RAD])}) than Block on the same {count(len(shared))} seeds. Their combined log-ratio comparison favored Uniform Block in {count(sum(r < 0 for r in ratios))} and Block in {count(sum(r > 0 for r in ratios))} of the {count(len(ratios))} seeds, so the extra benefit of learning these weights remains unresolved. [Matched measurements](reports/metrics.csv) · [Historical comparison](reports/final_metric_audit.json)")  # Local: learned versus fixed routing.
    at12 = facts["interventions"].query("horizon == 12")  # Local: matched-subset ratios at the primary horizon.
    expected = {(f"block_seed{s}", d, kind) for s in cfg["seeds"] for d in (CONV, RAD) for kind in ("shuffle", "uniform")}
    require(len(at12) == len(expected) and set(zip(at12.run, at12.dataset, at12.intervention)) == expected, "Incomplete intervention comparisons")
    require(all(math.isfinite(x) and x > 1 for x in at12.ratio), "An intervention no longer increases error")  # Global: guard bullet five.
    lines.append(f"- **Disrupting a trained Block model made it worse:** replacing its learned routing with equal weights or randomly shuffling those weights increased 12-step error in all {len(at12)} seed × dataset × intervention comparisons on the smaller diagnostic subset (first {count(int(at12.trajectories.iloc[0]))} test trajectories per dataset; smallest increase ×{at12.ratio.min():.2f}). The convection subset covers only one Rayleigh number. Changing the weights also changes later hidden states and forecast inputs. This test shows routing dependence in the trained models on that subset. It leaves the benefit over training with fixed averaging unresolved. [Matched intervention results](reports/interventions.csv) · [Subset and implementation](reports/reviews/methods-and-data.md)")  # Local: intervention evidence.
    costs = facts["costs"].groupby("mode")[["training_seconds", "peak_memory_mib"]].mean()  # Local: mean per-run cost.
    negative = negative_density(facts)  # Local: percentage of negative-density cells per architecture.
    require(all(costs.loc[mode, column] > costs.loc["standard", column] for mode in ("block", "full", "uniform_block") for column in costs.columns), "An AttnRes-style variant is no longer costlier")  # Global: guard bullet six.
    require(negative["block"] > negative["standard"], "Block no longer has more negative density")  # Global: guard bullet six.
    lines.append(f"- **Lower prediction error came with costs and physical mistakes:** Block and Full took longer to train (mean {costs.loc['block', 'training_seconds']:,.0f} s and {costs.loc['full', 'training_seconds']:,.0f} s per run versus {costs.loc['standard', 'training_seconds']:,.0f} s) and used more peak GPU memory ({costs.loc['block', 'peak_memory_mib']:.0f} and {costs.loc['full', 'peak_memory_mib']:.0f} MiB versus {costs.loc['standard', 'peak_memory_mib']:.0f} MiB) than the original model in these runs. Block also produced more physically impossible negative-density cells than the original model in the 24-step radiative forecasts: {negative['block']:.2f}% versus {negative['standard']:.2f}%. Better error scores therefore did not mean better behavior on every physical check. [Measured costs](reports/costs.csv) · [Physical diagnostics](reports/physical_diagnostics.csv)")  # Local: cost and physics caveats.
    pairs = {(mode, dataset): (seed_values(facts["seeds"], mode, dataset), seed_values(initialized_frame(facts), mode, dataset)) for mode in MODES for dataset in (CONV, RAD)}  # Local: trained and initialized per-seed series.
    radiative_improved = sum(int((trained_values < initial.loc[trained_values.index]).sum()) for (mode, dataset), (trained_values, initial) in pairs.items() if dataset == RAD)  # Local: seeds where training lowered radiative error.
    radiative_total = sum(len(trained_values) for (mode, dataset), (trained_values, _) in pairs.items() if dataset == RAD)  # Local: all radiative architecture/seed comparisons.
    require(radiative_improved == radiative_total, "Training no longer lowers radiative error everywhere")  # Global: guard bullet seven.
    routing = ("block", "full", "uniform_block")  # Local: the three AttnRes-style variants.
    require(all(bool((pairs[mode, CONV][0] > pairs[mode, CONV][1].loc[pairs[mode, CONV][0].index]).all()) for mode in routing), "A routing model improved on convection in some seed")  # Global: guard bullet seven.
    standard_improved = int((pairs["standard", CONV][0] < pairs["standard", CONV][1].loc[pairs["standard", CONV][0].index]).sum())  # Local: baseline seeds improved by training on convection.
    require(standard_improved == len(pairs["standard", CONV][0]), "The baseline no longer improves on convection in every seed")  # Global: guard bullet seven.
    factors = ", ".join(f"{mean(trained, mode, CONV) / mean(initialized, mode, CONV):.2f}" for mode in routing)  # Local: trained ÷ initialized mean convection error.
    lines.append(f"- **The untrained baselines expose a training failure on convection:** training lowered 12-step radiative-flow error in all {radiative_total} architecture/seed comparisons. On convection, however, Block, Full, and Uniform Block became worse than their own initialized models in every tested seed; their mean errors increased by factors of **{factors}**, respectively. The model without Attention Residuals improved on convection in {standard_improved}/{len(pairs['standard', CONV][0])} seeds, but still lost badly to persistence. These later, explicitly post-hoc controls show why beating the trained baseline alone is insufficient. [Initialized-versus-trained evidence](reports/untrained/summary.md)")  # Local: post-hoc training-failure evidence.
    return "\n".join(lines)  # Local: generated bullet list.


def initialized_frame(facts):
    """Local: initialized per-seed metrics already carry mode/seed columns."""
    return facts["initialized_seeds"]  # Local: committed zero-update endpoints.


def controls_table(facts):
    """Local: matched-subset routing-intervention table and caption."""
    frame = facts["controls"]  # Local: intervention seed means.
    labels = [("block", "Block, original routing on this subset"), ("block_uniform", "Block, uniform-routing intervention"), ("block_shuffle", "Block, shuffled depth weights **(random control)**")]  # Local: fixed row order.
    rows = [(label, number(mean(frame, mode, CONV)), number(mean(frame, mode, RAD))) for mode, label in labels]  # Local: 12-step means.
    seeds = int(frame.n_planned.max())  # Local: trained Block checkpoints used.
    trajectories = int(facts["interventions"].trajectories.iloc[0])  # Local: matched-subset trajectories per dataset.
    caption = f"**Fixed and random controls — matched diagnostic subset:** the same {count(seeds)} trained Block checkpoints, evaluated on the first {count(trajectories)} test trajectories per dataset, without retraining.\n\n"  # Local: population statement.
    note = f"\n\nCompare these arithmetic {count(seeds)}-seed means **within this table**, not with the full-test table above. Uniform replaces routing with equal weights; the random control permutes learned source-depth weight assignments with fixed RNG seed {facts['intervention_seed']} ([code](src/gphyt_attnres_study/model.py)). Neither is a separately trained random model; trained Uniform Block is listed in the full-test table. [Absolute scores, seed counts, SDs, and intervals](reports/intervention_accuracy_summary.csv) · [Per-seed matched scores and ratios](reports/interventions.csv)"  # Local: interpretation limits.
    return caption + markdown_table(pd.DataFrame(rows, columns=["Model / routing control", "Convection 12-step NMSE ↓", "Radiative-layer 12-step NMSE ↓"])) + note  # Local: caption, table, note.


def budget_block(facts):
    """Global: completion, release, GPU budget, data, schedule, and audit facts counted from committed files."""
    cfg, frozen, experiments = facts["config"], facts["frozen"], facts["experiments"]  # Local: evidence sources.
    require(bool((experiments.status == "complete").all() and (experiments.updates == frozen["updates"]).all()), "Not every planned run completed the frozen schedule")  # Global: guard the completion sentence.
    require(bool((facts["initialized_runs"].status == "complete").all()), "An initialized evaluation is incomplete")  # Global: guard the release sentence.
    cuda = facts["cuda"]["rows"]  # Local: CUDA equality probes.
    require(all(row["passed"] for row in cuda), "A CUDA verification check failed")  # Global: guard the audit sentence.
    raw_gb = sum(item["bytes"] for item in facts["manifest"]["files"]) / 1e9  # Local: decimal gigabytes of selected raw HDF5.
    allocation = cfg["gpu_hours"]  # Local: per-phase GPU-hour allocation.
    text = f"All {len(experiments)} training runs and {facts['evaluations']} original evaluations completed, but these forecasts are not physically reliable substitutes for a simulator. The conclusions apply to the tested datasets, resolution, model size, and training budget. See [interpretation and limitations](reports/interpretation.md), [all experiments](reports/summary.md), and [primary statistical results](reports/primary_analysis.json).\n\n"  # Local: completion and scope.
    text += f"The **[GPhyT without Attention Residuals baseline is on Hugging Face](https://huggingface.co/BurnyCoder/gphyt-attnres-standard)** with all {count(len(cfg['seeds']))} seed checkpoints, configurations, normalization statistics, training logs, and evaluation results. At release its seed-0 checkpoint was downloaded, hash-checked, and re-evaluated on the first test trajectory of each dataset. [Release evidence](reports/publication.json) records the match. All {count(len(MODES))} repositories ([collection](https://huggingface.co/collections/BurnyCoder/gphyt-attention-residuals-6adee5fe6ceb5f9ae1ccb873): {len(experiments)} trained + {len(facts['initialized_runs'])} initialized checkpoints) also contain the **initialized, zero-update weights** under `untrained/seedN/model.safetensors`, with a separate `untrained/config.json`, provenance, and full-test errors. These reconstructed initializations are distinct from the trained `seedN/` checkpoints.\n\n"  # Local: release record.
    text += f"Including the initialization extension, the project used **{gpu_hours(facts):.6f} of {sum(allocation.values())} GPU-hours**: {gpu_hours(facts, 'train'):.3f} of the {allocation['train']} training hours, {gpu_hours(facts, 'evaluate'):.6f} of the {allocation['evaluate']} evaluation hours (test evaluation, initialized controls, and the release-checkpoint re-evaluation), and {gpu_hours(facts, 'profile'):.3f} of the {allocation['profile']} profiling/validation hours (timing profile, pre-training verification, and the CUDA implementation checks); the {allocation['contingency']} contingency hours were not used. The complete [GPU ledger](reports/gpu_budget.json) and [budget verification](reports/untrained_baseline_verification.json) record every session.\n\n"  # Local: compute budget.
    text += f"Data preparation selected {len(facts['manifest']['records'])} trajectories from {len(facts['manifest']['files'])} official files ({raw_gb:.1f} GB of raw HDF5; {test_trajectories(facts)} test trajectories). The [data audit](reports/data-preparation.md) found no exact complete-trajectory duplication across splits, but all test trajectories share their first frame with training at a different parameter setting. Claims therefore concern these official splits, not entirely unseen initial conditions.\n\n"  # Local: data facts and the initial-state caveat.
    text += f"The [measured schedule](reports/profiling.md) is frozen at **{frozen['updates']:,} updates per run**, microbatch **{frozen['microbatch']}**, and effective batch **{cfg['batch_size']}**; every run completed that schedule without a failure or omission. The [independent architecture audit](reports/architecture-audit.md) found the intended GPhyT/AttnRes composition and disclosed a mixed-precision description error. Intervention arithmetic was corrected before test evaluation; the training computation and frozen schedule were preserved. All {len(cuda)} neutral-intervention and FLA-parity checks subsequently passed on CUDA within the original profiling/validation allowance ([evidence](reports/cuda_intervention_verification.json))."  # Local: schedule and audit.
    return text  # Local: generated block.


def method_block(facts):
    """Local: model, data, training, evaluation, and statistics details from configuration."""
    cfg, frozen, primary = facts["config"], facts["frozen"], facts["primary"]  # Local: evidence sources.
    nx, ny = cfg["resolution"]  # Local: stored axis order (first and second spatial axes).
    counts, trainable = parameters(facts), parameters(facts, "trainable_parameters")  # Local: measured parameter counts.
    rayleigh = ", ".join(cfg["data"][CONV]["rayleigh"])  # Local: selected Rayleigh numbers.
    return "\n".join([
        f"- **Model:** GPhyT-S from the official code: {cfg['layers']} transformer layers, width {cfg['hidden_dim']}, MLP width {cfg['mlp_dim']}, {cfg['heads']} heads, {'×'.join(map(str, cfg['patch_size']))} patches, absolute positions, finite-difference input features, and the upstream outer next-state update. Parameters: {counts['standard']:,} (standard) and {counts['block']:,} (AttnRes variants; Uniform Block freezes its {counts['uniform_block'] - trainable['uniform_block']:,} routing parameters). Block groups {cfg['block_size_sublayers']} sublayers ({cfg['block_size_sublayers'] // 2} transformer layers) per block.",  # Local: model facts.
        f"- **Data:** [The Well](https://arxiv.org/abs/2412.00568) `{CONV}` (Prandtl {cfg['data'][CONV]['prandtl']}, Rayleigh {rayleigh}) and `{RAD}` (all cooling settings), official train/valid/test splits, area-averaged to {nx}×{ny}, standardized with training-split statistics only.",  # Local: data facts.
        f"- **Training:** next-frame masked MSE with AdamW (lr {cfg['learning_rate']:g}, weight decay {cfg['weight_decay']:g}), {100 * cfg['warmup_fraction']:.0f}% warmup then cosine decay to {cfg['minimum_lr']:g}, gradient clipping {cfg['grad_clip']:g}, BF16 autocast, effective batch {cfg['batch_size']} (microbatch {frozen['microbatch']}), {frozen['updates']:,} updates, balanced sampling over datasets, parameters, trajectories, and strides {min(cfg['strides'])}–{max(cfg['strides'])}. The final fixed-update checkpoint is evaluated; no checkpoint is selected on test data.",  # Local: training facts.
        f"- **Evaluation:** stride-1 free-running rollouts from start fractions {', '.join(f'{f:g}' for f in cfg['window_fractions'])} of the valid range of starts for the longest rollout. NMSE per frame and active field is spatial MSE divided by the mean squared training-standardized target plus {cfg['metric_epsilon']:g}, averaged over fields, frames, windows, then trajectories. Horizons: {', '.join(map(str, cfg['evaluation_horizons']))} steps.",  # Local: evaluation facts.
        f"- **Statistics:** for each of the {count(primary['n_pairs'])} paired seeds, the primary effect averages the Block/standard log-error ratios of the two datasets; the improvement is 1 − exp(mean). A two-sided exact sign-permutation test over all 2^{primary['n_pairs']} sign assignments and a Student-t 95% interval are preregistered; {100 * primary['minimum_meaningful_improvement']:.0f}% is the practical threshold. Full and Uniform Block comparisons are exploratory.",  # Local: statistics facts.
    ])


def run_matrix(facts):
    """Local: one row per planned run family and how they differ."""
    cfg, frozen = facts["config"], facts["frozen"]  # Local: evidence sources.
    test, windows = test_trajectories(facts), len(cfg["window_fractions"])  # Local: full-test population.
    subset = int(facts["interventions"].trajectories.iloc[0])  # Local: intervention subset per dataset.
    full = f"Full test: {test} trajectories × {windows} windows"  # Local: shared evaluation description.
    rows = [
        (NAMES["standard"], "Upstream additive residuals", "Trained baseline", span(cfg["seeds"]), f"{frozen['updates']:,}", full),
        (NAMES["block"], f"Learned softmax over block sums ({cfg['block_size_sublayers']} sublayers)", "Primary architecture", span(cfg["seeds"]), f"{frozen['updates']:,}", full),
        (NAMES["full"], "Learned softmax over every sublayer output", "Exploratory architecture", span(cfg["control_seeds"]), f"{frozen['updates']:,}", full),
        (NAMES["uniform_block"], "Fixed equal weights over the Block sources", "Fixed-averaging control", span(cfg["control_seeds"]), f"{frozen['updates']:,}", full),
        ("All four, untrained", "As above, freshly initialized", "Post-hoc zero-update baselines", "Same as trained", "0", full),
        ("Block + uniform routing", "Trained Block, weights replaced by equal weights", "Intervention control", span(cfg["seeds"]), "0 extra", f"First {subset} test trajectories per dataset"),
        ("Block + shuffled routing", "Trained Block, source-depth weights permuted", "Random control", span(cfg["seeds"]), "0 extra", f"First {subset} test trajectories per dataset"),
        ("Persistence", "Repeat the last input frame", "Parameter-free baseline", "—", "0", full),
    ]  # Local: every run family in the study.
    return markdown_table(pd.DataFrame(rows, columns=["Run family", "Depth composition", "Role", "Seeds", "Updates", "Evaluation"])) + f"\n\nBoth primary models use the same seeds **{span(cfg['seeds'])}**, identical shared backbone initialization and paired training examples, AdamW settings and learning-rate schedule, **{frozen['updates']:,} optimizer updates**, effective batch **{cfg['batch_size']}**, BF16 autocast, and the same final-checkpoint evaluation. This matches the training procedure and update count; GPU time differs by architecture. Full and Uniform Block reuse the same recipe on seeds {span(cfg['control_seeds'])}; only the depth composition differs. Training data for the four trained variants: the train splits of both datasets ({sum(r['split'] == 'train' for r in facts['manifest']['records'])} trajectories)."  # Local: shared settings.


def blocks(facts):
    """Global: every generated README block, keyed by marker name."""
    return {
        "readme-headline": headline(facts), "readme-tldr": tldr(facts), "readme-results": results_table(facts),
        "readme-comparison": comparison_table(facts), "readme-io": io_block(facts), "readme-plain-language": plain_language(facts),
        "readme-controls": controls_table(facts), "readme-budget": budget_block(facts), "readme-method": method_block(facts),
        "readme-run-matrix": run_matrix(facts),
    }  # Local: marker name → Markdown.


def apply(text, generated):
    """Local: replace each managed block; prose outside markers is untouched."""
    for name, markdown in generated.items():
        text = replace_block(text, name, markdown)  # Global: a missing marker raises instead of dropping results.
    return text  # Local: updated document text.


def summary_graphics(facts, folder=None):
    """Global: render the X/Twitter summary and the NeurIPS-style poster from the same facts."""
    from .summary_figures import poster, x_summary  # Local: plotting code lives in its own module.
    folder = folder or PROJECT / "assets"  # Local: README images live in assets/.
    folder.mkdir(parents=True, exist_ok=True)  # Local: create the destination when testing into a temporary folder.
    x_summary(facts, folder / "summary-x.png")  # Local: 16:9 social card.
    poster(facts, folder / "poster.png")  # Local: landscape poster.


def readme():
    """Global: regenerate README blocks and summary images from committed evidence; CPU only."""
    facts = load()  # Local: committed reports and configuration.
    path = PROJECT / "README.md"  # Local: public document.
    path.write_text(apply(path.read_text(encoding="utf-8"), blocks(facts)), encoding="utf-8", newline="\n")  # Global: regenerate measured blocks only.
    summary_graphics(facts)  # Local: images use the same facts.
    LOG.info("README blocks and summary images regenerated from committed reports")  # Local: audit trail.
