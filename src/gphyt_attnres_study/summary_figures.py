"""Global: one-image summaries of the whole study (X/Twitter card and NeurIPS-style poster) from committed facts.

Local: Matplotlib only, CPU only. Panels are shared between both images so they cannot disagree. Log axes use
dots, never bars (bar length is meaningless on a log scale). Initialized controls are hollow and labeled post-hoc.
Sources: https://matplotlib.org/stable/users/explain/axes/arranging_axes.html (GridSpec),
https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.errorbar.html, and the dataviz anti-pattern list.
"""
import math  # Local: back-transform paired log-ratios to percentage improvements.
import textwrap  # Local: wrap panel prose to the panel width.
import matplotlib  # Local: headless rendering.
matplotlib.use("Agg")  # Local: no native window; https://matplotlib.org/stable/users/explain/figure/backends.html.
import matplotlib.image as mpimg  # Local: embed existing measured figures instead of redrawing them.
import matplotlib.pyplot as plt  # Local: figure and axes API.
from .readme import CONV, COLORS, MODES, RAD, REPO, SHORT, SITE, count, gpu_hours, mean, negative_density, number, span, test_trajectories  # Global: same facts and formatting as the README.
from .runtime import PROJECT  # Local: locate existing figures.

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"  # Local: text and recessive-grid inks from the reference palette.


def heading(fig, x, y, text, size):
    """Local: bold section heading at absolute figure coordinates, so long titles never collide with tick labels."""
    fig.text(x, y, text, fontsize=size, fontweight="bold", color=INK, va="bottom", linespacing=1.3)  # Local: one or two lines.


def text_panel(ax, lines, size, width):
    """Local: bullet text inside a borderless axis; the heading is placed by the layout."""
    ax.axis("off")  # Local: prose panel, no axes.
    body = "\n".join(textwrap.fill(line, width, subsequent_indent="   ") for line in lines)  # Local: wrap each bullet with a hanging indent.
    ax.text(0, 1, body, va="top", ha="left", fontsize=size, color=INK, linespacing=1.45, transform=ax.transAxes)  # Local: top-left anchored text.


def image_panel(ax, path):
    """Local: embed an existing measured figure; the heading is placed by the layout."""
    ax.imshow(mpimg.imread(PROJECT / path))  # Local: identical pixels to the README/paper figure.
    ax.axis("off")  # Local: the embedded figure carries its own axes.
    ax.set_anchor("NW")  # Local: align the image to the panel's top-left corner.


def style(ax, size):
    """Local: recessive grid and spines for data panels."""
    ax.grid(axis="x", color=GRID, linewidth=0.8)  # Local: light vertical grid aids reading log values.
    ax.set_axisbelow(True)  # Local: marks draw above the grid.
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)  # Local: remove non-data ink.
    ax.tick_params(labelsize=size * 0.9, colors=INK)  # Local: readable ticks.


def radiative_panel(ax, facts, size):
    """Global: all nine radiative 12-step means with 95% seed intervals; Block is lowest."""
    rows = []  # Local: (label, mean, low, high, mode, trained) per model.
    for frame, trained in ((facts["trained"], True), (facts["initialized"], False)):
        for mode in (*MODES, "persistence"):
            if mode == "persistence" and not trained:
                continue  # Local: persistence has no initialization.
            row = frame[(frame["mode"] == mode) & (frame.dataset == RAD) & (frame.horizon == 12)].iloc[0]  # Local: one summary row.
            label = SHORT[mode] + ("" if trained else " (untrained)")  # Local: stage is part of the label.
            rows.append((label, float(row["mean"]), row.get("ci_low"), row.get("ci_high"), mode, trained))  # Local: keep interval bounds when present.
    rows.sort(key=lambda item: item[1], reverse=True)  # Local: lowest error plotted at the top.
    for y, (label, value, low, high, mode, trained) in enumerate(rows):
        if low == low and high == high and low > 0:
            # Keep narrow intervals visible below the marker even on the log scale.
            ax.plot([low, high], [y - .29, y - .29], "|-", color=COLORS[mode], linewidth=1.6)
        marker = "D" if mode == "persistence" else "o"  # Local: shape separates the parameter-free baseline.
        ax.plot(value, y, marker, markersize=size * 0.75, color=COLORS[mode], markerfacecolor=COLORS[mode] if trained else "white", markeredgewidth=2)  # Local: hollow = untrained (post-hoc).
        ax.annotate(number(value), (value, y), xytext=(size * 0.7, size * 0.35), textcoords="offset points", fontsize=size * 0.85, color=INK)  # Local: direct value labels (contrast relief).
    ax.set_yticks(range(len(rows)), [item[0] for item in rows], fontsize=size * 0.9)  # Local: names, not color alone, carry identity.
    for tick, item in zip(ax.get_yticklabels(), rows):
        tick.set_fontweight("bold" if item[4] == "block" and item[5] else "normal")  # Local: emphasize the new method.
    ax.set_xscale("log")  # Local: values span more than an order of magnitude.
    ax.set_xlabel("Radiative-flow 12-step NMSE (log scale; lower is better)", fontsize=size * 0.9, color=INK)  # Local: explicit scale and direction.
    ax.text(-0.62, -0.17, f"Filled = trained ({facts['frozen']['updates']:,} updates). Hollow = untrained (post hoc).\nBar below dot = 95% t interval. Diamond = persistence.", transform=ax.transAxes, va="top", fontsize=size * 0.8, color=MUTED)
    ax.set_xlim(right=ax.get_xlim()[1] * 2.2)  # Local: room for value labels.
    style(ax, size)  # Local: shared styling.


def paired_panel(ax, facts, size):
    """Global: the preregistered paired endpoint: six seed effects, mean, 95% CI, and the 5% threshold."""
    primary = facts["primary"]  # Local: committed analysis.
    improvements = [100 * (1 - math.exp(effect)) for effect in primary["effects"]]  # Local: per-seed improvement in percent.
    low, high = (100 * value for value in primary["improvement_ci95"])  # Local: transformed interval.
    ax.axhspan(low, high, color=COLORS["block"], alpha=0.15, linewidth=0)  # Local: 95% interval band.
    ax.axhline(100 * primary["improvement"], color=COLORS["block"], linewidth=2)  # Local: estimate.
    ax.axhline(100 * primary["minimum_meaningful_improvement"], color=MUTED, linestyle="--", linewidth=1.5)  # Local: preregistered practical threshold.
    ax.axhline(0, color=INK, linewidth=0.8)  # Local: no-effect reference.
    ax.plot(range(len(improvements)), improvements, "o", markersize=size * 0.75, color=COLORS["block"])  # Local: one dot per paired seed.
    ax.set_xticks(range(len(improvements)), [f"seed {i}" for i in range(len(improvements))], fontsize=size * 0.85)  # Local: seeds are the replicates.
    ax.set_ylim(min(0, low, *improvements) - 5, max(high, *improvements, 100 * primary["minimum_meaningful_improvement"]) + 10)
    ax.set_ylabel("Error reduction vs baseline (%)", fontsize=size * 0.9, color=INK)  # Local: direction stated.
    ax.text(0, -0.2, f"Dots: paired seeds. Line, band: estimate, 95% CI {low:.1f}–{high:.1f}%.\nDashed: preregistered {100 * primary['minimum_meaningful_improvement']:.0f}% threshold. Exact p = {primary['permutation_p']:.5f}.", transform=ax.transAxes, va="top", fontsize=size * 0.8, color=MUTED)  # Local: uncertainty legend.
    ax.grid(axis="y", color=GRID, linewidth=0.8)  # Local: horizontal grid for a vertical measure.
    style(ax, size)  # Local: shared styling.
    ax.grid(axis="x", visible=False)  # Local: seed positions are categorical.


def convection_panel(ax, facts, size):
    """Global: the main negative result: training worsened routing models on convection; all lose to persistence."""
    persistence = mean(facts["trained"], "persistence", CONV)  # Local: last-frame baseline.
    for y, mode in enumerate(reversed(MODES)):
        start, end = mean(facts["initialized"], mode, CONV), mean(facts["trained"], mode, CONV)  # Local: initialized → trained.
        ax.annotate("", xy=(end, y), xytext=(start, y), arrowprops=dict(arrowstyle="->", color=COLORS[mode], linewidth=2))  # Local: direction of the training effect.
        ax.plot(start, y, "o", markersize=size * 0.75, color=COLORS[mode], markerfacecolor="white", markeredgewidth=2)  # Local: hollow = untrained.
        ax.plot(end, y, "o", markersize=size * 0.75, color=COLORS[mode])  # Local: filled = trained.
        ax.annotate(f"×{end / start:.2f}", (max(start, end), y), xytext=(size * 0.8, -size * 0.3), textcoords="offset points", fontsize=size * 0.85, color=INK)  # Local: trained ÷ initialized factor.
    ax.axvline(persistence, color=COLORS["persistence"], linestyle="--", linewidth=1.5)  # Local: persistence reference line.
    ax.annotate(f"persistence\n{number(persistence)}", (persistence, len(MODES) - 0.6), xytext=(size * 0.5, 0), textcoords="offset points", fontsize=size * 0.8, color=MUTED, va="top")  # Local: direct label.
    ax.set_yticks(range(len(MODES)), [SHORT[mode] for mode in reversed(MODES)], fontsize=size * 0.9)  # Local: names carry identity.
    ax.set_xscale("log")  # Local: errors span six orders of magnitude.
    ax.set_xlim(persistence / 3, ax.get_xlim()[1] * 4)  # Local: show persistence and room for labels.
    ax.set_ylim(-0.6, len(MODES) - 0.4)  # Local: balanced margins.
    ax.set_xlabel("Convection 12-step NMSE (log scale; lower is better)", fontsize=size * 0.9, color=INK)  # Local: explicit scale and direction.
    ax.text(-0.3, -0.33, "Hollow = untrained → filled = trained; ×factor = trained ÷ untrained error.", transform=ax.transAxes, va="top", fontsize=size * 0.8, color=MUTED)  # Local: encoding legend.
    style(ax, size)  # Local: shared styling.


def horizon_panel(ax, facts, dataset, title, size):
    """Global: seed-mean error versus forecast horizon in the summary palette; local: linear axis from zero, never truncated."""
    horizons = sorted(int(h) for h in facts["trained"].horizon.unique())  # Local: the evaluated horizons, e.g. 1, 12, 24.
    for mode in (*MODES, "persistence"):
        values = [mean(facts["trained"], mode, dataset, horizon) for horizon in horizons]  # Local: one seed mean per horizon.
        ax.plot(horizons, values, "D-" if mode == "persistence" else "o-", color=COLORS[mode], linewidth=2, markersize=size * 0.45, label=SHORT[mode])  # Local: same colors and markers as the other panels.
    ax.set_ylim(bottom=0)  # Local: zero baseline keeps magnitudes honest on a linear axis.
    ax.set_xticks(horizons)  # Local: only measured horizons are ticked.
    ax.set_xlabel("Forecast horizon (steps)", fontsize=size * 0.85, color=INK)  # Local: explicit unit.
    ax.set_title(title, fontsize=size * 0.9, color=INK)  # Local: dataset name.
    style(ax, size * 0.9)  # Local: shared styling.
    ax.grid(axis="x", visible=False)  # Local: horizons are few and labeled.
    ax.grid(axis="y", color=GRID, linewidth=0.8)  # Local: horizontal grid for a vertical measure.


def setup_lines(facts):
    """Local: shared setup bullets for both images."""
    cfg, frozen = facts["config"], facts["frozen"]  # Local: configuration and frozen schedule.
    return [
        f"• Data: The Well, Rayleigh–Bénard convection + turbulent radiative layer, {cfg['resolution'][0]}×{cfg['resolution'][1]}, official splits ({test_trajectories(facts)} test trajectories).",
        f"• Task: {cfg['input_steps']} frames in → next frame out; free-running rollouts to {max(cfg['evaluation_horizons'])} steps; NMSE vs ground truth.",
        f"• GPhyT-S ({cfg['layers']} layers, width {cfg['hidden_dim']}). Standard and Block AttnRes use seeds {span(cfg['seeds'])}. Full AttnRes and fixed Uniform Block use seeds {span(cfg['control_seeds'])}.",
        f"• Fair pairing: same initial backbone weights, same training examples, {frozen['updates']:,} updates each; {gpu_hours(facts):.1f} of {sum(cfg['gpu_hours'].values())} GPU-hours.",
        "• Controls: persistence, untrained models (post-hoc), uniform and random-shuffled routing on trained Block.",
    ]  # Local: every number from facts.


def caveat_lines(facts):
    """Local: limitations and negative findings in short form."""
    negative = negative_density(facts)  # Local: positivity diagnostic.
    return [
        "• Radiative ranking is descriptive (unequal seeds; untrained controls post-hoc), not a significance claim vs every model.",
        f"• Negative density over 24 radiative steps, mean cell fraction. Block {negative['block']:.1f}% vs standard {negative['standard']:.1f}%.",
        "• Learned vs fixed routing unresolved (mixed-sign seed effects); AttnRes variants cost more time and memory.",
        "• Small model, coarse grid, short training; test trajectories share initial frames with training at other parameters.",
    ]  # Local: limitations that bound every claim.


def footer(fig, size):
    """Local: repository and viewer links."""
    fig.text(0.01, 0.012, f"Code, data provenance, paper: {REPO}   ·   Interactive results: {SITE}", fontsize=size * 0.8, color=MUTED)  # Local: where to verify every number.


def titles(facts):
    """Local: claim headings shared by both images, numbers from facts."""
    primary = facts["primary"]  # Local: confirmatory result.
    favor = sum(effect < 0 for effect in primary["effects"])  # Local: seeds favoring Block.
    direction = "lower" if primary["improvement"] > 0 else "higher" if primary["improvement"] < 0 else "change in"
    return dict(
        radiative="Descriptive ranking, 12-step radiative flow\nBlock has the lowest mean of all nine models",
        paired=f"Preregistered two-dataset endpoint\n{100 * abs(primary['improvement']):.1f}% {direction} error. {favor}/{len(primary['effects'])} paired seeds favor Block",
        convection="Convection, 12-step error\nPersistence beats all four trained models",
    )  # Local: two-line headings fit their columns.


def x_summary(facts, path):
    """Global: 16:9 social card summarizing the whole study."""
    size, head = 11.5, titles(facts)  # Local: base font size for a 1600×900 image; shared headings.
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor="white")  # Local: exactly 16:9 pixels.
    fig.text(0.012, 0.95, "Do Attention Residuals help a physics transformer? (GPhyT + Block AttnRes)", fontsize=24, fontweight="bold", color=INK)  # Local: headline question.
    fig.text(0.012, 0.912, f"Preregistered comparison with {count(facts['primary']['n_pairs'])} paired seeds on two fluid datasets. Untrained comparisons were added after seeing results.", fontsize=13, color=MUTED)
    heading(fig, 0.012, 0.835, "Setup", 14)  # Local: what was compared.
    text_panel(fig.add_axes([0.012, 0.47, 0.25, 0.36]), setup_lines(facts), size * 0.95, 52)  # Local: setup bullets.
    heading(fig, 0.012, 0.385, "Caveats", 14)  # Local: limitations.
    text_panel(fig.add_axes([0.012, 0.06, 0.25, 0.32]), caveat_lines(facts), size * 0.95, 52)  # Local: caveat bullets.
    heading(fig, 0.29, 0.81, head["radiative"], 12.5)  # Local: main positive result.
    radiative_panel(fig.add_axes([0.42, 0.21, 0.2, 0.585]), facts, size)  # Local: labels occupy the space left of the axes.
    heading(fig, 0.655, 0.81, head["paired"], 12.5)  # Local: confirmatory inference.
    paired_panel(fig.add_axes([0.705, 0.56, 0.28, 0.235]), facts, size)  # Local: seed-level effects.
    heading(fig, 0.655, 0.37, head["convection"], 12.5)  # Local: main negative result.
    convection_panel(fig.add_axes([0.735, 0.15, 0.25, 0.205]), facts, size)  # Local: untrained → trained arrows.
    footer(fig, 11)  # Local: links.
    fig.savefig(path, dpi=100, facecolor="white")  # Local: fixed pixel size, no tight cropping (keeps 16:9).
    plt.close(fig)  # Local: release memory.


def poster(facts, path):
    """Global: landscape NeurIPS-style poster: motivation, method, setup, results, negatives, examples, limits."""
    size, head, primary = 14, titles(facts), facts["primary"]  # Local: base font for 2400×1600; shared headings; confirmatory result.
    fig = plt.figure(figsize=(24, 16), dpi=100, facecolor="white")  # Local: 3:2 landscape poster.
    fig.text(0.012, 0.955, "Attention Residuals in the General Physics Transformer: a controlled GPhyT study", fontsize=34, fontweight="bold", color=INK)  # Local: names the architecture, not foundation-model scale.
    fig.text(0.012, 0.925, "Libor “Burny” Burian · Hypercurious Lab", fontsize=20, color=MUTED)  # Local: author and affiliation.
    motivation = [
        "• Standard GPhyT adds the output of each attention and MLP sublayer to the residual stream.",
        "• Attention Residuals (Kimi Team, 2026) replace that sum with learned softmax attention over earlier layers; on language models this is reported to curb hidden-state growth and dilution of layer contributions.",
        "• GPhyT (Wiesner et al., 2025) is a transformer that forecasts physical fields from context frames.",
        f"• Question: does Block AttnRes lower GPhyT's {facts['config']['evaluation_horizons'][1]}-step rollout error when seeds, training examples, and update count are held fixed?",
    ]  # Local: motivation from the cited abstracts.
    columns = (0.015, 0.355, 0.69)  # Local: left edges of the three poster columns.
    heading(fig, columns[0], 0.865, "Motivation", 20)  # Local: why.
    text_panel(fig.add_axes([columns[0], 0.63, 0.30, 0.23]), motivation, size, 60)  # Local: motivation bullets.
    heading(fig, columns[0], 0.585, "Method: only the depth composition changes", 20)  # Local: architecture.
    image_panel(fig.add_axes([columns[0], 0.40, 0.30, 0.18]), "reports/figures/architecture.png")  # Local: existing architecture diagram.
    heading(fig, columns[0], 0.345, "Setup and controls", 20)  # Local: design.
    text_panel(fig.add_axes([columns[0], 0.05, 0.30, 0.29]), setup_lines(facts), size, 62)  # Local: setup bullets.
    heading(fig, columns[1], 0.84, head["radiative"], 18)  # Local: main positive result.
    radiative_panel(fig.add_axes([0.465, 0.6, 0.19, 0.23]), facts, size)  # Local: nine-model dot plot.
    heading(fig, columns[1], 0.47, head["paired"], 18)  # Local: confirmatory inference.
    paired_panel(fig.add_axes([0.395, 0.315, 0.26, 0.145]), facts, size)  # Local: seed-level effects.
    heading(fig, columns[1], 0.21, "Error versus forecast horizon (seed means)", 18)  # Local: all horizons.
    horizons = fig.add_axes([0.4, 0.055, 0.11, 0.105])  # Local: convection panel; the radiative panel sits to its right.
    horizon_panel(horizons, facts, CONV, "Convection", size)  # Local: redrawn in the poster palette so colors follow the entity.
    horizon_panel(fig.add_axes([0.55, 0.055, 0.11, 0.105]), facts, RAD, "Radiative flow", size)  # Local: same series and colors.
    fig.legend(*horizons.get_legend_handles_labels(), loc="center", bbox_to_anchor=(0.51, 0.19), ncol=5, frameon=False, fontsize=size * 0.8, columnspacing=1.2, handlelength=1.6)  # Local: one shared legend that covers no data and stays inside the column.
    heading(fig, columns[2], 0.84, head["convection"], 18)  # Local: main negative result.
    convection_panel(fig.add_axes([0.765, 0.62, 0.22, 0.21]), facts, size)  # Local: untrained → trained arrows.
    heading(fig, columns[2], 0.47, "Concrete outputs vs ground truth (seed 0, step 12)", 18)  # Local: example forecasts.
    image_panel(fig.add_axes([columns[2], 0.255, 0.295, 0.21]), "reports/figures/field_comparison.png")  # Local: existing matched-case figure.
    heading(fig, columns[2], 0.20, "Takeaways and limitations", 18)  # Local: bounded conclusions.
    conclusion = [f"• Supported: Block lowers the preregistered paired error by {100 * primary['improvement']:.1f}% (95% CI {100 * primary['improvement_ci95'][0]:.1f}–{100 * primary['improvement_ci95'][1]:.1f}%).", *caveat_lines(facts)]  # Local: takeaways and limits.
    text_panel(fig.add_axes([columns[2], 0.035, 0.295, 0.16]), conclusion, size * 0.95, 64)  # Local: conclusion bullets.
    footer(fig, 13)  # Local: links.
    fig.savefig(path, dpi=100, facecolor="white")  # Local: fixed pixel size.
    plt.close(fig)  # Local: release memory.
