"""Rebuild the fixed experiment from its window records, without importing study code.

The independent unit is the matched seed. See docs/protocol.md and
https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html
for one-sample sign changes. All additional sensitivity checks are descriptive.
"""
import csv
import itertools
import json
import math
import statistics as stats
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import nct, t

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
DATA = ("rayleigh_benard_uniform", "turbulent_radiative_layer_2D")
HORIZONS = (1, 12, 24)
SEEDS = dict(standard=6, block=6, full=3, uniform_block=3)


def read(name):
    """Public records suffice for this check, including on an independent clone."""
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def check(ok, where):
    """Fail closed even under python -O, with the offending record identified."""
    if not ok:
        raise ValueError(f"Incomplete or inconsistent archive: {where}")


def close(actual, expected):
    """Allow only numerical summation and decimal serialization differences."""
    if expected is None:
        check(actual in ("", None), actual)
    else:
        check(actual is not None and math.isclose(float(actual), expected, rel_tol=1e-11, abs_tol=1e-13),
              (actual, expected))


def scores(windows):
    """All three fixed windows and all horizons must be finite in this completed release."""
    check(len(windows) == 3 and all(w["finite_forecast_steps"] == 24 for w in windows), "window coverage")
    values = [[w[str(h)] for w in windows] for h in HORIZONS]
    check(all(v is not None and math.isfinite(v) and v >= 0 for row in values for v in row), "window NMSE")
    return tuple(map(stats.fmean, values))


def interval(values):
    """Two-sided Student interval over seed estimates. Persistence has no seed SD."""
    mean = stats.fmean(values)
    if len(values) == 1:
        return mean, None, None, None
    sd = stats.stdev(values)
    margin = float(t.isf(.025, len(values) - 1)) * sd / math.sqrt(len(values))
    return mean, sd, mean - margin, mean + margin


def paired(effects):
    """Enumerate both tails directly, including ties, under sign invariance."""
    check(len(effects) == 6 and all(map(math.isfinite, effects)), "primary pairs")
    center, sd, low, high = interval(effects)
    sums = [abs(math.sumprod(effects, signs)) for signs in itertools.product((-1, 1), repeat=6)]
    extreme = sum(value >= abs(math.fsum(effects)) for value in sums)
    return dict(effects=effects, mean_log_ratio=center, sd_log_ratio=sd, improvement=-math.expm1(center),
                improvement_ci95=[-math.expm1(high), -math.expm1(low)], permutation_p=extreme / len(sums))


def verify_table(name, keys, columns, expected):
    """Match every row by identity. Missing, duplicate and extra keys all fail."""
    remaining = dict(expected)
    with (REPORTS / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in keys.split())
            check(key in remaining, (name, key))
            for col, value in zip(columns.split(), remaining.pop(key), strict=True):
                close(row[col], value)
    check(not remaining, (name, list(remaining)[:2]))
    return len(expected)


def reconstruct():
    """Map files independently to the planned identities, matching controls by trajectory."""
    test = [r for r in read("data_manifest.json")["records"] if r["split"] == "test"]
    planned = [f"{mode}_seed{s}" for mode, n in SEEDS.items() for s in range(n)]
    altered = [f"block_seed{s}_{kind}" for s in range(6) for kind in ("shuffle", "uniform")]
    raw, totals, parameters, diagnostics, changes, stability = {}, {}, {}, {}, {}, {}
    for prefix, names in (("", planned + ["persistence"] + altered), ("untrained/", planned)):
        files = {f.stem for f in (REPORTS / prefix / "evaluation").glob("*.json")}
        check(files == set(names), (prefix, files.symmetric_difference(names)))
        for name in names:
            doc = read(f"{prefix}evaluation/{name}.json")
            run, kind = name.rsplit("_", 1) if name in altered else (name, "")
            check(doc.get("run", "persistence") == ("untrained_" if prefix else "") + run and
                  (doc.get("intervention") or "") == kind, name)
            if prefix:
                check(doc["training_updates"] == 0 and doc["post_hoc"] and
                      doc["initial_state_sha256"] == doc["final_state_sha256"], name)
            for d in DATA:
                selected = [r for r in test if r["dataset"] == d]
                if kind:
                    selected = selected[:4]
                rows = [r for r in doc["trajectories"] if r["dataset"] == d]
                check([(r["source_sha256"], r["parameter"], r["trajectory"]) for r in rows] ==
                      [(r["sha256"], r["parameter"], r["trajectory"]) for r in selected], (name, d))
                for r in rows:
                    values = scores(r["windows"])
                    for h, value in zip(HORIZONS, values):
                        close(r["nmse"][str(h)], value)
                raw[prefix, name, d] = rows
                if not prefix:
                    stability[run, kind, d] = (len(rows) * 3, 0, 0)
                    for field in rows[0]["diagnostics"][0]:
                        diagnostics[run, kind, d, field] = (len(rows), stats.fmean(
                            w[field] for r in rows for w in r["diagnostics"]))
                for h in map(str, HORIZONS):
                    mean = stats.fmean(w[h] for r in rows for w in r["windows"])
                    close(doc["datasets"][d][h], mean)
                    totals[prefix, run, kind, d, h] = mean
                    if prefix:
                        continue
                    for param in {r["parameter"] for r in rows}:
                        group = [r for r in rows if r["parameter"] == param]
                        parameters[run, kind, d, param, h] = (len(group), stats.fmean(r["nmse"][h] for r in group))
                    if kind:
                        base = stats.fmean(r["nmse"][h] for r in raw["", run, d][:4])
                        changes[run, kind, d, h] = (4, base, mean, mean / base)
    columns = "run intervention dataset"
    counts = {
        "metrics": verify_table("metrics", columns + " horizon", "nmse",
                                {tuple(k[1:]): (v,) for k, v in totals.items() if not k[0]}),
        "initialized": verify_table("untrained/metrics", "run dataset horizon", "nmse",
                                    {(k[1], *k[3:]): (v,) for k, v in totals.items() if k[0]}),
        "parameters": verify_table("parameter_metrics", columns + " parameter horizon", "trajectories nmse", parameters),
        "diagnostics": verify_table("physical_diagnostics", columns + " diagnostic", "trajectories value", diagnostics),
        "stability": verify_table("rollout_stability", columns, "windows undefined_12 undefined_24", stability),
        "interventions": verify_table("interventions", columns + " horizon",
                                      "trajectories original_nmse intervened_nmse ratio", changes),
    }
    return raw, totals, changes, counts


def summaries(raw, totals, changes):
    """Check all ordinary and matched-subset means and unadjusted descriptive intervals."""
    groups, subset, starts = defaultdict(list), defaultdict(list), defaultdict(list)
    for (prefix, run, kind, d, h), value in totals.items():
        if kind:
            continue
        mode = run.split("_seed")[0]
        groups[prefix, mode, d, h].append(value)
        if h == "12":
            stage = "Persistence" if mode == "persistence" else ("Initialized" if prefix else "Trained")
            starts[d, stage, mode].append([stats.fmean(r["windows"][i][h] for r in raw[prefix, run, d])
                                          for i in range(3)])
    for (_, kind, d, h), (_, original, value, _) in changes.items():
        subset["block_" + kind, d, h].append(value)
        if kind == "uniform":
            subset["block", d, h].append(original)
    def summary(v):
        return (len(v), len(v), *interval(v))
    keys, cols = "mode dataset horizon", "n_finite n_planned mean sd ci_low ci_high"
    comparison = {}
    for stage in ("", "untrained/"):
        expected = {tuple(k[1:]): summary(v) for k, v in groups.items() if k[0] == stage}
        verify_table(stage + "accuracy_summary", keys, cols, expected)
        if stage:
            comparison = {k: v + summary(groups["", *k]) for k, v in expected.items()}
    fields = " ".join(c + suffix for suffix in ("_initial", "_trained") for c in cols.split())
    verify_table("untrained/comparison", keys, fields, comparison)
    verify_table("intervention_accuracy_summary", keys, cols, {k: summary(v) for k, v in subset.items()})
    origins = {}
    for k, runs in starts.items():
        means = list(map(stats.fmean, zip(*runs)))
        origins[k] = (len(runs), *means, 100 * means[0] / sum(means))
    verify_table("window_errors", "dataset stage mode", "runs first middle last first_percent", origins)


def power_check():
    """At alpha .05 six continuous pairs reject iff all signs agree (ties have probability zero)."""
    rng = np.random.default_rng(20261025)
    rows = read("power_sensitivity.json")["rows"]
    check(len(rows) == 12, "prospective grid")
    for row, (gain, sd) in zip(rows, itertools.product((.05, .1, .2), (.02, .05, .1, .2))):
        check((row["reduction"], row["seed_log_sd"]) == (gain, sd), row)
        mu = math.log1p(-gain)
        draws = rng.normal(mu, sd, (100000, 6))
        p = float(((draws.max(axis=1) < 0) | (draws.min(axis=1) > 0)).mean())
        close(row["sign_flip_power"], p)
        close(row["simulation_se"], math.sqrt(p * (1 - p) / len(draws)))
        critical, shift = t.isf(.025, 5), abs(mu) * math.sqrt(6) / sd
        close(row["t_power"], nct.sf(critical, 5, shift) + nct.cdf(-critical, 5, shift))
    return len(rows)


def origin_effect(raw, datasets, indices):
    """Post hoc only. Keep the same seed and dataset weights for each origin subset."""
    effects = []
    for seed in range(6):
        for dataset in datasets:
            means = []
            for mode in ("standard", "block"):
                rows = raw["", f"{mode}_seed{seed}", dataset]
                means.append(stats.fmean(r["windows"][i]["12"] for r in rows for i in indices))
            effects.append(math.log(means[1] / means[0]))
    return -math.expm1(stats.fmean(effects))


def main():
    """Keep the confirmatory estimate separate from post-hoc influence diagnostics."""
    raw, totals, changes, counts = reconstruct()
    summaries(raw, totals, changes)
    effects = {}
    for d in DATA:
        effects[d] = [math.log(totals["", f"block_seed{s}", "", d, "12"] /
                               totals["", f"standard_seed{s}", "", d, "12"]) for s in range(6)]
    pooled = list(map(stats.fmean, zip(*effects.values())))
    primary = paired(pooled)
    published = read("primary_analysis.json")
    for key, value in primary.items():
        np.testing.assert_allclose(published[key], value, atol=1e-13, rtol=1e-11)
    check(published["n_pairs"] == 6 and published["minimum_meaningful_improvement"] == .05, "protocol")
    # Show each start and every leave-one-origin-out subset. Never pick a replacement endpoint.
    subsets = {"first": [0], "middle": [1], "last": [2], "omit_first": [1, 2],
               "omit_middle": [0, 2], "omit_last": [0, 1], "all": [0, 1, 2]}
    origins = {label: {**{d: origin_effect(raw, [d], ix) for d in DATA},
                       "combined": origin_effect(raw, DATA, ix)} for label, ix in subsets.items()}
    close(origins["all"]["combined"], primary["improvement"])
    result = dict(verified_rows=counts, windows=sum(len(r) * 3 for r in raw.values()),
                  power_conditions=power_check(), primary=primary,
                  descriptive_only=dict(dataset_log_ratios=effects, origin_improvements=origins,
                    seed_improvements=[-math.expm1(v) for v in pooled],
                    leave_one_seed_out=[-math.expm1(stats.fmean(pooled[:i] + pooled[i+1:])) for i in range(6)]))
    folder = ROOT / "results"
    folder.mkdir(exist_ok=True)
    (folder / "seed-statistics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                                  encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
