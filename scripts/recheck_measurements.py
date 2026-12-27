"""Reconstruct the published tables independently from the recorded windows.

Run with uv run --no-sync python scripts/recheck_measurements.py [--storage PATH].
The optional directory supplies archived grids, preview arrays and logs only.
No project modules, models, checkpoints or previous review outputs are used.
The statistical and field definitions come from docs/protocol.md.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics as stats
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import nct, norm, t

REPORTS = Path(__file__).resolve().parents[1] / "reports"
RBC, TRL = DATA = ("rayleigh_benard_uniform", "turbulent_radiative_layer_2D")
HORIZONS = ("1", "12", "24")
SEEDS = {"standard": 6, "block": 6, "full": 3, "uniform_block": 3}


def read(name):
    """Keep archived records read-only and resolve paths relative to this project."""
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def require(condition, location):
    """Reject incomplete evidence even under python -O."""
    if not condition:
        raise ValueError(f"Mismatch at {location}")


def check(actual, expected, location):
    """Use tight FP64 tolerances for reduction order and CSV round trips."""
    if isinstance(expected, str):
        require(actual == expected, (location, actual, expected))
    else:
        require(math.isclose(float(actual), expected, rel_tol=1e-10, abs_tol=1e-12),
                (location, actual, expected))


def verify_rows(rows, expected, key_columns):
    """Require each row key exactly once and compare all remaining CSV columns."""
    keys, seen = key_columns.split(), set()
    for row in rows:
        key = tuple(row[k] for k in keys)
        require(key in expected and key not in seen, key)
        seen.add(key)
        columns = [k for k in row if k not in keys]
        for field, value in zip(columns, expected[key], strict=True):
            check(row[field], value, (key, field))
    require(seen == expected.keys(), expected.keys() - seen)


def interval(values):
    """Reconstruct the two-sided Student t interval on the original analysis scale."""
    n = len(values)
    mean = stats.fmean(values)
    if n == 1:  # Persistence has no training seed sampling distribution.
        return [1, 1, mean, "", "", ""]
    sd = stats.stdev(values)
    width = t.ppf(.975, n - 1) * sd / math.sqrt(n)
    return [n, n, mean, sd, mean - width, mean + width]


def infer(standard, block):
    """Use one independent sign per seed, preserving both datasets together.

    https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html
    """
    for errors in (standard, block):
        require(errors.shape == (6, 2) and np.all(np.isfinite(errors) & (errors > 0)), "log inputs")
    d = np.log(block / standard).mean(axis=1).tolist()
    _, _, mean, sd, low, high = interval(d)
    signs = np.array(list(product([-1, 1], repeat=6)))
    null = np.abs((signs * d).mean(axis=1))
    ties = np.isclose(null, abs(mean), rtol=100 * np.finfo(float).eps, atol=0)
    return dict(n_pairs=len(d), effects=d, mean_log_ratio=mean, sd_log_ratio=sd,
                improvement=-math.expm1(mean), improvement_ci95=[-math.expm1(high), -math.expm1(low)],
                permutation_p=float(np.mean((null > abs(mean)) | ties)))


def score(pred, truth, active):
    """Compute each field's ratio before averaging fields and forecast frames."""
    y = truth[..., active].astype(float)
    error = (pred[..., active] - y) ** 2
    ratios = error.mean((1, 2)) / ((y ** 2).mean((1, 2)) + 1e-6)
    return {h: float(ratios[:int(h)].mean()) for h in HORIZONS}


def diagnostics(pred, truth, record, normalization):
    """Check all 24 frames in the saved preview in physical units.

    Finite differences use one-sided edge values and centered interior values.
    https://numpy.org/doc/stable/reference/generated/numpy.gradient.html
    """
    p, y = [x * normalization["std"] + normalization["mean"] for x in (pred, truth)]
    if record["dataset"] == TRL:
        return {"negative_pressure_fraction": (p[..., 0] < 0).mean(),
                "negative_density_fraction": (p[..., 1] < 0).mean()}
    dx, dy = [np.diff(record["coordinates"][axis]).mean() * len(record["coordinates"][axis]) / size
              for axis, size in zip("xy", pred.shape[1:3])]
    a, b = [np.gradient(x[..., 3], dx, axis=1) + np.gradient(x[..., 4], dy, axis=2) for x in (p, y)]
    return {k: np.sqrt((v ** 2).mean()) for k, v in
            [("divergence_rms", a), ("target_divergence_rms", b), ("divergence_error_rms", a - b)]}


def check_grids(storage, manifest, evaluations):
    """Recompute train moments, all persistence windows and each available preview."""
    checked = Counter()
    for dataset in DATA:
        records = [r for r in manifest["records"] if r["dataset"] == dataset]
        transform = manifest["normalization"][dataset]
        total, squares, count = np.zeros(5), np.zeros(5), np.zeros(5)
        first = True
        for r in records:
            if r["split"] == "valid":
                continue
            grid = np.load(storage / r["path"].replace("\\", "/"))
            active = np.array(r["active"])
            require(grid.shape == (r["length"], 128, 64, 5), r["path"])
            if r["split"] == "train":
                x = grid.reshape(-1, 5).astype(float)
                total += x.sum(0)
                squares += (x * x).sum(0)
                count += len(x) * active
                checked["training_trajectories"] += 1
                continue
            require(r["split"] == "test", r["path"])
            # Replicate the stored FP32 preprocessing, then accumulate errors in FP64.
            z = (grid - np.float32(transform["mean"])) / np.float32(transform["std"])
            base = next(a for a in evaluations["persistence"]["trajectories"] if a["source_sha256"] == r["sha256"])
            for i, start in enumerate([0, (len(grid) - 28) // 2, len(grid) - 28]):
                y = z[start + 4:start + 28]
                if dataset == TRL:
                    # Check the ground truth in the same windows and physical units
                    # as evaluation.py, before training-set standardization.
                    target = grid[start + 4:start + 28, ..., :2]
                    checked["radiative_target_cells"] += int(target[..., 0].size)
                    for j, field in enumerate(("pressure", "density")):
                        checked[f"negative_target_{field}"] += int((target[..., j] < 0).sum())
                for h, value in score(z[start + 3], y, active).items():
                    check(base["windows"][i][h], value, ("persistence", r["path"], start, h))
                checked["persistence_windows"] += 1
            if first:
                first = False
                for label, item in evaluations.items():
                    row = next(a for a in item["trajectories"] if a["dataset"] == dataset)
                    with np.load(storage / "visuals" / f"{label}_{dataset}.npz") as arrays:
                        pred, y = arrays["prediction"], arrays["truth"]
                        require(np.array_equal(y, z[4:28]) and np.array_equal(arrays["active"], active), label)
                        require(pred.shape == y.shape and not pred[..., ~active].any(), label)
                    for h, value in score(pred, y, active).items():
                        check(row["windows"][0][h], value, (label, dataset, h))
                    for k, value in diagnostics(pred, y, r, transform).items():
                        check(row["diagnostics"][0][k], value, (label, dataset, k))
                    checked["preview_windows"] += 1
        mean = total / np.maximum(count, 1)
        std = np.where(count, np.sqrt(np.maximum(0, squares / np.maximum(count, 1) - mean**2)), 1)
        for field, values in [("count", count), ("mean", mean), ("std", std)]:
            for a, b in zip(transform[field], values, strict=True):
                check(a, b, (dataset, field))
    for field in ("pressure", "density"):
        checked[f"negative_target_{field}_fraction"] = (
            checked[f"negative_target_{field}"] / checked["radiative_target_cells"])
    return dict(checked)


def check_runs(storage, tables, runs, evaluations):
    """Compare statuses, logs and timing estimates without opening any weights."""
    completed = {item["run"]: item for item in read("training_completion.json")["runs"]}
    frozen = read("frozen_protocol.json")
    require(list(completed) == [f"{r['mode']}_seed{r['seed']}" for r in frozen["order"]], "order")
    require(set(runs) == completed.keys(), "training coverage")
    states, steps = {}, 0
    for run in runs:
        initial = evaluations["untrained_" + run]
        seed, mode = initial["seed"], initial["mode"]
        require(initial["initial_state_sha256"] == initial["final_state_sha256"], run)
        require(initial["shared_backbone_sha256"] == states.setdefault(seed, initial["shared_backbone_sha256"]), run)
        require(initial["post_hoc"] and initial["training_updates"] == 0 and initial["status"] == "complete", run)
        fields = "seconds initial_state_sha256 final_state_sha256 shared_backbone_sha256 checkpoint_sha256"
        tables["untrained/experiments"][run, mode, str(seed)] = [0, "complete", *[initial[k] for k in fields.split()], ""]
        status = completed[run]["status"]
        n = frozen["updates"]
        require(status["step"] == status["updates"] == n and status["status"] == "complete", run)
        require(status["seed"] == seed and status["mode"] == mode and status["microbatch"] == frozen["microbatch"], run)
        tables["experiments"][run,] = ["complete", n, status["seconds"],
                                      *[evaluations[run]["datasets"][d]["12"] for d in DATA]]
        if storage:
            folder = storage / "runs" / run
            require(read(folder / "status.json") == status, run)
            raw = (folder / "metrics.jsonl").read_bytes()
            require(hashlib.sha256(raw).hexdigest() == completed[run]["metrics_sha256"], (run, "metrics"))
            log = [json.loads(line) for line in raw.splitlines()]
            require([r["step"] for r in log] == list(range(1, n + 1)), run)
            for entry in log:
                require(all(math.isfinite(entry[k]) for k in ("loss", "gradient_norm", "seconds", "lr")), run)
                step, warmup = entry["step"], math.ceil(n * .05)
                progress = max(0, step - warmup) / (n - warmup)
                lr = 1e-4 * step / warmup if step <= warmup else 1e-6 + 99e-6 * (1 + math.cos(math.pi * progress)) / 2
                check(entry["lr"], lr, (run, step))
            median = stats.median(r["seconds"] for r in log)
            tables["costs"][run,] = ["complete", n, status["seconds"], median, 16 / median,
                                    status["peak_memory_bytes"] / 2**20]
            steps += n
    return steps


def check_power(tables):
    """Compare planned powers with the noncentral t and analytic sign-flip distributions.

    At 6 pairs and alpha=.05 only the two all-same-sign events reject under
    a continuous Gaussian model. https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.nct.html
    """
    power = read("power_sensitivity.json")
    require(power["seeds"] == 6 and power["alpha"] == .05 and len(power["rows"]) == 12, "power design")
    for row in power["rows"]:
        effect = -math.log1p(-row["reduction"]) / row["seed_log_sd"]
        crit, nc = t.ppf(.975, 5), effect * math.sqrt(6)
        # Reflection avoids loss of precision for a negative tail far from the mean.
        expected = nct.sf(crit, 5, -nc) + nct.sf(crit, 5, nc)
        p = norm.cdf(effect)**6 + norm.sf(effect)**6
        observed, n = row["sign_flip_power"], power["simulations"]
        require(abs(p - observed) <= 5 * math.sqrt(p * (1-p) / n) + 1/n, row)
        check(row["standardized_effect"], effect, "power effect")
        # statsmodels may use a different numerical CDF routine.
        require(abs(row["t_power"] - expected) < 1e-7, row)
        se = math.sqrt(observed * (1 - observed) / n)
        check(row["simulation_se"], se, "power SE")
        tables["power_sensitivity"][str(row["reduction"]), str(row["seed_log_sd"])] = [
            effect, row["t_power"], observed, se]


def audit(storage=None):
    """Regroup from window records before reading the published summary tables."""
    manifest = read("data_manifest.json")
    test = {d: [r for r in manifest["records"] if r["dataset"] == d and r["split"] == "test"] for d in DATA}
    splits, initial_train = defaultdict(set), defaultdict(set)
    for r in manifest["records"]:
        splits[r["dataset"], r["sha256"]].add(r["split"])
        if r["split"] == "train":
            initial_train[r["dataset"], r["initial_sha256"]].add(r["parameter"])
    require(all(len(s) == 1 for s in splits.values()), "cross-split hashes")
    overlap = {d: sum(bool(initial_train[d, r["initial_sha256"]] - {r["parameter"]})
                      for r in test[d]) for d in DATA}
    runs = [f"{m}_seed{s}" for m, n in SEEDS.items() for s in range(n)]
    labels = runs + ["persistence"] + [f"block_seed{s}_{k}" for s in range(6) for k in ("uniform", "shuffle")]
    evaluations, tables = {}, defaultdict(dict)
    for prefix, folder, expected in [("", "evaluation", labels), ("untrained_", "untrained/evaluation", runs)]:
        require({p.stem for p in (REPORTS / folder).glob("*.json")} == set(expected), folder)
        for label in expected:
            evaluations[prefix + label] = read(f"{folder}/{label}.json")
    counts, groups, subset = Counter(), defaultdict(list), {}
    for label, item in evaluations.items():
        initial = label.startswith("untrained_")
        run = item.get("run", "persistence").removeprefix("untrained_")
        mode, _, seed = run.partition("_seed")
        arm = item.get("intervention") or ""
        require(label == item.get("run", "persistence") + ("_" + arm if arm else ""), label)
        rows = item["trajectories"]
        require(len(rows) == (8 if arm else sum(map(len, test.values()))), label)
        for d in DATA:
            key = (run, arm, d)
            cases = [r for r in rows if r["dataset"] == d]
            records = test[d][:4] if arm else test[d]
            for a, b in zip(cases, records, strict=True):
                require(all(a[k] == b[k] for k in ("parameter", "trajectory")), key)
                require(a["source_sha256"] == b["sha256"], key)
                require(len(a["windows"]) == len(a["diagnostics"]) == 3, key)
                require(all(w["finite_forecast_steps"] == 24 for w in a["windows"]), key)
                counts["trajectory_evaluations"] += 1
                counts["windows"] += 3
            if not initial:
                tables["rollout_stability"][key] = [3 * len(cases), 0, 0]
                for field in cases[0]["diagnostics"][0]:
                    values = [diag[field] for a in cases for diag in a["diagnostics"]]
                    tables["physical_diagnostics"][*key, field] = [len(cases), stats.fmean(values)]
            for h in HORIZONS:
                values = [stats.fmean(w[h] for w in a["windows"]) for a in cases]
                for a, v in zip(cases, values):
                    check(a["nmse"][h], v, key)
                mean = stats.fmean(values)
                check(item["datasets"][d][h], mean, key)
                if initial:
                    tables["untrained/metrics"][run, mode, seed, d, h] = [mean]
                    groups["untrained/accuracy_summary", mode, d, h].append(mean)
                    continue
                tables["metrics"][*key, h] = [mean]
                for parameter in {r["parameter"] for r in cases}:
                    group = [v for a, v in zip(cases, values) if a["parameter"] == parameter]
                    tables["parameter_metrics"][*key, parameter, h] = [len(group), stats.fmean(group)]
                if arm:
                    base = subset[run, d, h]
                    tables["interventions"][*key, h] = [len(cases), base, mean, mean/base]
                    groups["intervention_accuracy_summary", "block_" + arm, d, h].append(mean)
                else:
                    groups["accuracy_summary", mode, d, h].append(mean)
                    if mode == "block":
                        subset[run, d, h] = stats.fmean(values[:4])
                        groups["intervention_accuracy_summary", mode, d, h].append(subset[run, d, h])
    for (name, *key), values in groups.items():
        tables[name][tuple(key)] = interval(values)
    for key, row in tables["untrained/accuracy_summary"].items():
        tables["untrained/comparison"][key] = row + tables["accuracy_summary"][key]
    paired = [np.array([groups["accuracy_summary", m, d, "12"] for d in DATA]).T for m in ("standard", "block")]
    result, saved = infer(*paired), read("primary_analysis.json")
    require(saved["status"] == "complete" and saved["minimum_meaningful_improvement"] == .05, "primary status")
    for k, v in result.items():
        np.testing.assert_allclose(saved[k], v, rtol=1e-10, atol=1e-12, err_msg=k)
    counts["logged_updates_checked"] = check_runs(storage, tables, runs, evaluations)
    check_power(tables)
    for name, entries in tables.items():
        with (REPORTS / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            keys = "mode dataset horizon" if "summary" in name or "comparison" in name else " ".join(
                rows.fieldnames[:len(next(iter(entries)))])
            verify_rows(rows, entries, keys)
    budget = read("gpu_budget.json")
    seconds = sum(s["seconds"] for s in budget["sessions"])
    require(seconds <= budget["cap_seconds"] == 86400, "recorded budget")
    extra = check_grids(storage, manifest, evaluations) if storage else {}
    # Distinguish the equal-log-weight paired comparison from absolute mean errors.
    exploratory = {}
    for mode in ("full", "uniform_block"):
        matched = np.array([groups["accuracy_summary", mode, d, "12"] for d in DATA]).T
        exploratory[mode + "_over_block"] = float(np.exp(np.log(matched / paired[1][:3]).mean()))
    for d, arm in product(DATA, ("shuffle", "uniform")):
        values = [row[-1] for (_, kind, dataset, h), row in tables["interventions"].items()
                  if (kind, dataset, h) == (arm, d, "12")]
        exploratory[d + "_" + arm] = dict(mean_ratio=stats.fmean(values), minimum_ratio=min(values))
    for d, mode in product(DATA, SEEDS):
        trained = np.array(groups["accuracy_summary", mode, d, "12"])
        before = np.array(groups["untrained/accuracy_summary", mode, d, "12"])
        exploratory[d + "_" + mode] = dict(improved_seeds=int((trained < before).sum()),
                                            ratio_of_means=float(trained.mean() / before.mean()))
    return dict(primary=result, tests={d: len(v) for d, v in test.items()},
                initial_train_matches_at_other_parameters=overlap, exploratory_12_step=exploratory,
                intervention_settings={d: [r["parameter"] for r in v[:4]] for d, v in test.items()},
                evaluations=len(evaluations), recorded_gpu_seconds=seconds,
                csv_rows={k: len(v) for k, v in sorted(tables.items())}, **counts, **extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", type=Path, help="Local archive containing processed/, runs/ and visuals/")
    print(json.dumps(audit(parser.parse_args().storage), indent=2, allow_nan=False))
