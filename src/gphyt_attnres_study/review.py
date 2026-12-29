"""Generate the statistical review and manuscript supplement from saved CPU checks only."""
import csv
import math

from .archive_note import archive_note
from .runtime import PROJECT, read_json


def evidence():
    """Keep the original endpoint and prospective grid separate from post-hoc calculations."""
    with (PROJECT / "reports/power_sensitivity.csv").open(encoding="utf-8") as file:
        power = [row for row in csv.DictReader(file) if float(row["reduction"]) == .05]
    return (read_json(PROJECT / "results/seed-statistics.json"),
            read_json(PROJECT / "reports/primary_analysis.json"), power)


def render(audit, published, power):
    """Report every subset considered, using the same rows for the paper and the review."""
    note = archive_note(published)
    stats, extra = audit["primary"], audit["descriptive_only"]
    origins = extra["origin_improvements"]
    if not note or not math.isclose(origins["all"]["combined"], stats["improvement"], rel_tol=1e-12):
        raise ValueError("Archived review differs from the primary analysis")
    convection, radiative = "rayleigh_benard_uniform", "turbulent_radiative_layer_2D"
    rows = []
    for key in ("all", "first", "middle", "last", "omit_first", "omit_middle", "omit_last"):
        label = "All (primary)" if key == "all" else key.replace("_", " ").capitalize()
        rows.append([label] + [f"{origins[key][d]:.2%}" for d in (convection, radiative, "combined")])
    body = "\n".join("| " + " | ".join(row) + " |" for row in rows)
    tex = "\n".join(" & ".join(row).replace("%", r"\%") + r" \\" for row in rows)
    seed_rows = []
    for i, effect in enumerate(stats["effects"]):
        rb, tr = [-math.expm1(extra["dataset_log_ratios"][d][i]) for d in (convection, radiative)]
        seed_rows.append(f"| {i} | {rb:.2%} | {tr:.2%} | {effect:.5f} | "
                         f"{extra['seed_improvements'][i]:.2%} | {extra['leave_one_seed_out'][i]:.2%} |")
    low, high = stats["improvement_ci95"]
    n, threshold = len(seed_rows), published["minimum_meaningful_improvement"]
    grid = ", ".join(f"{float(r['sign_flip_power']):.1%} at SD {float(r['seed_log_sd']):g}" for r in power)
    counts = ", ".join(f"{key} ({value:,})" for key, value in audit["verified_rows"].items())
    md = f"""# Independent reconstruction of the paired result

29 December 2026 · [Protocol](../../docs/protocol.md#primary-endpoint-and-inference) · [Raw scores](../evaluation/) · [Independent calculation](../../scripts/verify_seed_statistics.py) · [Full precision](../../results/seed-statistics.json)

## Prespecified comparison

Block reduced the primary endpoint by **{stats['improvement']:.2%}** relative to Standard, with a transformed 95% t interval of **{low:.2%} to {high:.2%}** and an exact two-sided sign-flip p-value of **{stats['permutation_p']:.5f}**. The interval clears the prespecified {threshold:.0%} practical threshold. The p-value tests the zero-centered sign-symmetry null. It does not test the practical threshold or the ranking against all baselines.

For each horizon, first average the three scores within each trajectory, then the trajectories within each dataset. For seed $i$, let $D_i$ be the average across the two datasets of the log of the Block score divided by the Standard score, with the ratio taken inside the logarithm. The {n} effects have mean {stats['mean_log_ratio']:.6f} and sample SD {stats['sd_log_ratio']:.6f}. Transform the mean using $1-\\exp(\\bar D)$. For the interval, apply the same decreasing transformation to the endpoints of $\\bar D\\pm t_{{0.975,{n-1}}}s/\\sqrt{{{n}}}$ in reverse order. See [NIST on confidence limits](https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm).

| Seed | Convection reduction | Radiative reduction | Paired log ratio | Paired reduction | Pooled reduction excluding this seed |
|---:|---:|---:|---:|---:|---:|
{chr(10).join(seed_rows)}

Negative reductions indicate a larger error with Block. Every combined effect favors Block. One convection comparison favors Standard. The final column is a retrospective influence check and each row there uses a different smaller sample.

Under independent sign invariance, all {2**n} sign patterns are equally probable conditional on the absolute effects. Only the two patterns with a common sign attain the observed absolute mean. The result is the smallest attainable two-sided p-value. Losing unanimity would prevent rejection at 0.05. Exchangeability within each pair is sufficient, while a zero mean alone is insufficient. The t interval additionally relies on independent, approximately Gaussian effects. A small fixed set of paired seeds cannot establish these assumptions. Frames, pixels and test trajectories do not add independent training replicates. See [SciPy, paired permutations](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html).

The [prospective grid](../power_sensitivity.csv) gives simulated rejection probabilities for a true {threshold:.0%} reduction of {grid}. These scenarios assume Gaussian log effects and are not estimates of power based on the observed effect. The [verifier](../../scripts/verify_seed_statistics.py) checks all {audit['power_conditions']} scenarios. A non-rejection in a small control group would carry little evidence of equivalence.

## Sensitivity to start time

{note}

| Starts included | Convection | Radiative | Combined |
|---|---:|---:|---:|
{body}

Each row uses the same start selection on both datasets and repeats the entire aggregation before taking ratios. All values are geometric relative reductions across paired seeds. Only the combined entry in the first row is confirmatory. The other entries are descriptive. No extra significance tests or alternate denominators were used. The result keeps its direction across these selections. Its magnitude depends on the window and cannot be generalized to an arbitrary start distribution.

## Audit boundary

Reconciled rows by table include {counts}. The [field review](2026-12-29-fields.md) separates scores reconstructed from forecasts from aggregation of stored numbers. The [primary record](../primary_analysis.json) remains unchanged. Arithmetic agreement alone cannot verify the historical generation of every prediction.
"""
    latex = r"""\subsection{Sensitivity to forecast start}
""" + note.replace("%", r"\%") + r"""
\begin{center}\small
\begin{tabular}{lrrr}\toprule
Starts & Convection & Radiative & Combined \\
\midrule
""" + tex + r"""
\bottomrule\end{tabular}
\end{center}
We repeated the trajectory averages and paired log-ratio analysis with the same retained starts in both datasets. Only the combined entry for all starts is confirmatory. Each column gives the relative reduction in geometric mean error from Standard to Block. The direction persists in every row, while the magnitude depends on the selection. These rows overlap and do not provide independent replications. The \href{https://github.com/BurnyCoder/general-physics-attention-residuals-transformer/blob/main/reports/reviews/2026-12-29-statistics.md}{statistical supplement} also gives every leave-one-seed-out result.
"""
    return md, latex


def write_review():
    """Rebuild only the dated supplement, without opening training logs or loading a model."""
    audit, published, power = evidence()
    md, latex = render(audit, published, power)
    review = PROJECT / "reports/reviews/2026-12-29-review.md"
    begin, end = "<!-- audited-result -->", "<!-- /audited-result -->"
    before, remainder = review.read_text(encoding="utf-8").split(begin)
    _, after = remainder.split(end)
    result = audit["primary"]
    lo, hi = result["improvement_ci95"]
    outcome = (f"[Independent estimate](2026-12-29-statistics.md) — **{result['improvement']:.2%}** reduction "
               f"in 12-step NMSE, 95% interval **{lo:.2%} to {hi:.2%}**, exact two-sided "
               f"**p = {result['permutation_p']:.5f}**, {len(result['effects'])} independent seed pairs assumed."
               f"\n\n{archive_note(published)}")
    review.write_text(f"{before}{begin}\n\n{outcome}\n\n{end}{after}", encoding="utf-8", newline="\n")
    for name, text in (("reports/reviews/2026-12-29-statistics.md", md), ("paper/audit-results.tex", latex)):
        (PROJECT / name).write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    write_review()
