"""Global: prespecified seed-level inference and prospective power sensitivity.

Local: no frame-level p-values, outcome-dependent seed additions, or post-hoc power.
Sources: https://www.statsmodels.org/stable/generated/statsmodels.stats.power.TTestPower.html
and https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html.
"""
import itertools  # Local: enumerate every paired sign assignment exactly.
import math  # Local: translate between log-error effects and relative improvement.
import numpy as np  # Local: transparent numerical simulation and aggregation.
import pandas as pd  # Local: publish machine-readable tables from raw measurements.
from scipy.stats import t, permutation_test  # Local: validated Student-t intervals and exact paired randomization inference.
from statsmodels.stats.power import TTestPower  # Local: reuse a validated noncentral-t power implementation.
from .runtime import LOG, PROJECT, config, read_json, root, stamp, write_json  # Global: results are timestamped and reproducible.


def sign_matrix(n):
    """Local: all 2**n sign assignments; global: no Monte Carlo approximation in the primary test."""
    return np.asarray(list(itertools.product([-1., 1.], repeat=n)))  # Local: paired exchangeability swaps treatment and baseline within a seed.


def paired_summary(effects):
    """Local: inference over independent paired seeds; global: uncertainty does not treat trajectories as replicates."""
    values = np.asarray(effects, dtype=float)  # Local: each input is the equally weighted two-dataset log ratio for one seed.
    if values.size != 6 or not np.isfinite(values).all():
        return dict(status="undefined", n_pairs=int(values.size), finite_pairs=int(np.isfinite(values).sum()), reason="Primary inference requires all six finite preregistered pairs")  # Global: distinguish planned pairs from usable estimates without silently excluding failures.
    mean, sd = float(values.mean()), float(values.std(ddof=1))  # Local: estimate paired variation across initialization/sampling seeds.
    margin = float(t.ppf(.975, 5) * sd / math.sqrt(6))  # Local: t interval assumes approximately normal independent seed effects.
    probability = float(permutation_test((values,), np.mean, permutation_type="samples", alternative="two-sided", n_resamples=np.inf).pvalue)  # Local: one-sample paired permutations enumerate all sign flips, including ties.
    return dict(status="complete", n_pairs=6, effects=values.tolist(), mean_log_ratio=mean, sd_log_ratio=sd, improvement=1 - math.exp(mean), improvement_ci95=[1 - math.exp(mean + margin), 1 - math.exp(mean - margin)], permutation_p=probability, interval_assumption="Independent approximately normal paired seed log ratios; fixed datasets and windows")  # Global: monotone transformation reverses confidence-limit order.


def power():
    """Local: prospective assumption grid; global: quantify uncertainty before training outcomes exist."""
    path = PROJECT / "reports/power_sensitivity.json"  # Local: the preregistration includes reproducible numerical sensitivity.
    if path.exists():
        return read_json(path)  # Global: do not silently replace the prospective simulation after outcomes.
    rng, rows = np.random.default_rng(20261025), []  # Local: Monte Carlo seed is independent of training seeds.
    signs, simulations = sign_matrix(6), 100000  # Local: exact per-draw permutation tests over a fixed simulation budget.
    for reduction in (.05, .10, .20):
        for sd in (.02, .05, .10, .20):
            mean = math.log1p(-reduction)  # Local: improvements map to negative log-error ratios.
            draws = rng.normal(mean, sd, (simulations, 6))  # Local: explicitly assume independent normal seed-pair effects.
            probabilities = (np.abs(draws @ signs.T / 6) >= np.abs(draws.mean(1))[:, None] - 1e-12).mean(1)  # Local: every draw uses the same exact two-sided test as the experiment.
            exact_power = float(np.mean(probabilities <= .05))  # Local: quantify rejection frequency under the stated alternative.
            rows.append(dict(reduction=reduction, seed_log_sd=sd, standardized_effect=abs(mean) / sd, t_power=float(TTestPower().power(abs(mean) / sd, nobs=6, alpha=.05)), sign_flip_power=exact_power, simulation_se=math.sqrt(exact_power * (1 - exact_power) / simulations)))  # Global: report simulation uncertainty instead of false precision.
    result = dict(created=stamp(), seeds=6, simulations=simulations, alpha=.05, minimum_two_sided_p=2 / 64, assumptions="Independent Gaussian paired log-error ratios; variance assumptions are hypothetical, not fitted to test outcomes", rows=rows)  # Global: six pairs impose a coarse exact-test resolution.
    write_json(path, result)  # Local: publish before confirmatory training.
    pd.DataFrame(rows).to_csv(PROJECT / "reports/power_sensitivity.csv", index=False)  # Local: tables are reusable without Python-specific formats.
    LOG.info("Prospective power grid written: %s", path)  # Local: timestamp and provenance appear in the process log.
    return result  # Local: reporting and dashboard consume the same numbers.


def validate_primary(name, result, test):
    """Verify cached 12-step scores before using them for inference (docs/protocol.md).

    An absent run still gives an undefined pair. A present but contradictory record
    must stop publication, including when its old aggregate looks plausible.
    """
    rows = result["trajectories"]
    expected = [(r["dataset"], r["sha256"]) for r in test]
    actual = [(r["dataset"], r["source_sha256"]) for r in rows]
    if (result.get("run") != name or result.get("intervention") or not expected
            or actual != expected or len(set(actual)) != len(actual)):
        raise ValueError(f"{name}: wrong run or test trajectories")

    def checked_mean(values, saved):
        # A divergent forecast invalidates each affected aggregate, including its dataset.
        if None in values:
            if saved is not None:
                raise ValueError(f"{name}: missing error bypassed in aggregate")
            return None
        mean = math.fsum(values) / len(values)
        if saved is None or not math.isfinite(mean) or not math.isclose(mean, saved, rel_tol=1e-12):
            raise ValueError(f"{name}: inconsistent 12-step NMSE")
        return mean

    by_dataset = {}
    for row in rows:
        windows = row["windows"]
        if len(windows) != 3 or any((w["finite_forecast_steps"] < 12 and w["12"] is not None)
                                    or (w["12"] is not None and w["12"] < 0) for w in windows):
            raise ValueError(f"{name}: invalid primary windows")
        score = checked_mean([w["12"] for w in windows], row["nmse"]["12"])
        by_dataset.setdefault(row["dataset"], []).append(score)
    for dataset, values in by_dataset.items():
        checked_mean(values, result["datasets"][dataset]["12"])


def analyze():
    """Local: aggregate existing results only; global: missing experiments remain explicitly missing."""
    cfg, records, effects = config(), [], []  # Local: the planned seeds are fixed, not inferred from successful result files.
    manifest = read_json(PROJECT / "reports/data_manifest.json", {})
    test = [r for r in manifest.get("records", []) if r["split"] == "test"]
    planned = {f"{mode}_seed{s}" for mode in ("standard", "block") for s in cfg["seeds"]}
    primary = {}
    for path in sorted((root() / "evaluation").glob("*.json")):
        result = read_json(path)  # Local: each result retains raw trajectory evidence.
        if path.stem in planned:
            validate_primary(path.stem, result, test)
            primary[path.stem] = result["datasets"]  # Use only the snapshot that passed validation.
        for dataset, metrics in result["datasets"].items():
            for horizon, value in metrics.items():
                records.append(dict(run=result.get("run", "persistence"), intervention=result.get("intervention"), dataset=dataset, horizon=int(horizon), nmse=value))  # Local: one row per aggregate makes filtering transparent.
    for seed in cfg["seeds"]:
        ratios = []  # Local: each seed requires both datasets and both primary variants.
        for dataset in cfg["data"]:
            baseline = primary.get(f"standard_seed{seed}", {}).get(dataset, {}).get("12")
            treatment = primary.get(f"block_seed{seed}", {}).get(dataset, {}).get("12")
            ratios.append(math.log(treatment / baseline) if baseline and treatment and baseline > 0 and treatment > 0 else float("nan"))  # Local: undefined/zero ratios remain explicitly undefined.
        effects.append(float(np.mean(ratios)))  # Global: equal dataset weights precede seed-level inference.
    summary = paired_summary(effects)  # Local: six-pair test or a clearly undefined result.
    summary.update(created=stamp(), minimum_meaningful_improvement=.05, scope="Two selected datasets at 128x64, fixed training budget and GPhyT-S scale")  # Global: prohibit extrapolation beyond this experiment.
    write_json(PROJECT / "reports/primary_analysis.json", summary)  # Local: strict JSON prevents unnoticed NaN serialization.
    pd.DataFrame(records, columns=["run", "intervention", "dataset", "horizon", "nmse"]).to_csv(PROJECT / "reports/metrics.csv", index=False)  # Global: missing values stay blank, not zero.
    secondary_tables()  # Local: matched-subset interventions and per-parameter errors retain their proper comparison scope.
    LOG.info("Primary analysis status=%s", summary["status"])  # Local: reporting cannot confuse an incomplete study with evidence of no effect.
    return summary  # Local: the paper renderer uses measured analysis output.


def secondary_tables():
    """Local: keep diagnostics matched by trajectory; global: subset interventions cannot be compared to full-test means."""
    from .evaluation import finite_mean  # Local: reuse strict missing/divergence propagation without duplicating aggregation rules.
    parameter_rows, intervention_rows = [], []  # Local: preserve distinct scientific questions in distinct tables.
    for path in sorted((root() / "evaluation").glob("*.json")):
        result = read_json(path)  # Local: every secondary estimate derives from raw per-trajectory measurements.
        groups = sorted({(row["dataset"], row["parameter"]) for row in result["trajectories"]})  # Local: parameters are source metadata, not fitted clusters.
        for dataset, parameter in groups:
            selected = [row for row in result["trajectories"] if row["dataset"] == dataset and row["parameter"] == parameter]  # Local: keep official parameter identities.
            for horizon in (1, 12, 24):
                parameter_rows.append(dict(run=result.get("run", "persistence"), intervention=result.get("intervention"), dataset=dataset, parameter=parameter, horizon=horizon, trajectories=len(selected), nmse=finite_mean([row["nmse"][str(horizon)] for row in selected])))  # Global: no frame-level sample-size inflation.
        if result.get("intervention"):
            original = read_json(root() / "evaluation" / f"{result['run']}.json")  # Local: trained-model counterfactual baseline uses identical weights and source trajectories.
            for dataset in result["datasets"]:
                identities = {row["source_sha256"] for row in result["trajectories"] if row["dataset"] == dataset}  # Local: exact subset identity is carried by the intervention result.
                baseline = [row for row in original["trajectories"] if row["dataset"] == dataset and row["source_sha256"] in identities]  # Global: compare the same trajectories, never the whole test set.
                if len(baseline) != len(identities):
                    raise ValueError("Intervention subset cannot be matched to the original model evaluation")  # Local: mismatched subsets invalidate this comparison.
                for horizon in (1, 12, 24):
                    unmodified = finite_mean([row["nmse"][str(horizon)] for row in baseline])  # Local: ordinary routing error on the exact diagnostic subset.
                    altered = result["datasets"][dataset][str(horizon)]  # Local: modified routing error on the same subset.
                    intervention_rows.append(dict(run=result["run"], intervention=result["intervention"], dataset=dataset, horizon=horizon, trajectories=len(baseline), original_nmse=unmodified, intervened_nmse=altered, ratio=altered / unmodified if altered is not None and unmodified is not None and unmodified > 0 else None))  # Global: undefined effects remain undefined.
    pd.DataFrame(parameter_rows, columns=["run", "intervention", "dataset", "parameter", "horizon", "trajectories", "nmse"]).to_csv(PROJECT / "reports/parameter_metrics.csv", index=False)  # Local: publish all measured parameter groups.
    pd.DataFrame(intervention_rows, columns=["run", "intervention", "dataset", "horizon", "trajectories", "original_nmse", "intervened_nmse", "ratio"]).to_csv(PROJECT / "reports/interventions.csv", index=False)  # Global: preserve the within-model causal comparison.
