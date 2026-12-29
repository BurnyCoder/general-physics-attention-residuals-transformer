"""Recalculate the archived field metrics with NumPy, without invoking any model.

The fixed design is in docs/protocol.md. The test-only captures cover one window
per dataset per evaluation. Without the fields we can still check target-side
diagnostics and the internal consistency of the recorded values.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path, PureWindowsPath

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
REPORTS = PROJECT / "reports"
RBC, TRL = "rayleigh_benard_uniform", "turbulent_radiative_layer_2D"
MASKS = {RBC: [True, False, True, True, True], TRL: [True, True, False, True, True]}
METRICS = {
    RBC: ("divergence_rms", "target_divergence_rms", "divergence_error_rms"),
    TRL: ("negative_pressure_fraction", "negative_density_fraction"),
}
HORIZONS = (1, 12, 24)
RTOL, ATOL = 1e-11, 1e-13  # Allow FP64 reduction order differences only.


def require(condition, label):
    """Keep checks enabled under optimized Python, including absent evidence."""
    if not condition:
        raise ValueError(f"Archive mismatch: {label}")


def rescore(prediction, truth, active):
    """Divide each spatial error by the corresponding target energy before pooling."""
    require(prediction.shape == truth.shape and len(prediction) == 24, "forecast shape")
    require(np.isfinite(truth).all(), "invalid target")
    active = np.asarray(active, dtype=bool)
    steps = int(np.isfinite(prediction).all(axis=(1, 2, 3)).sum())
    require(np.isnan(prediction[steps:]).all(), "broken nonfinite suffix")
    require(not prediction[:steps, ..., ~active].any(), "nonzero absent fields")
    p = prediction[:steps, ..., active].astype(np.float64)
    t = truth[:steps, ..., active].astype(np.float64)
    ratios = np.square(p - t).mean((1, 2)) / (np.square(t).mean((1, 2)) + 1e-6)
    scores = {str(h): float(ratios[:h].mean()) if steps >= h else None for h in HORIZONS}
    scores["finite_forecast_steps"] = steps
    return scores, ratios[:12].mean(axis=0).tolist() if steps >= 12 else None


def validate_window(window, diagnostic, dataset):
    """Require a complete prefix for every finite score, even without saved arrays."""
    steps = window["finite_forecast_steps"]
    require(type(steps) is int and 0 <= steps <= 24, "invalid completed step count")
    for h in HORIZONS:
        score = window[str(h)]
        valid = score is not None and math.isfinite(score) and score >= 0
        require(valid if h <= steps else score is None, f"invalid score at horizon {h}")
    if steps < 24:
        require(diagnostic == {"status": "nonfinite"}, "unmarked divergence")
    else:
        require(diagnostic.keys() == set(METRICS[dataset]), "missing or extraneous diagnostic")
        for key, value in diagnostic.items():
            require(math.isfinite(value) and value >= 0, key)
            require(not key.endswith("fraction") or value <= 1, key)


def divergence(values, coordinates):
    """Reconstruct NumPy's default gradient from adjacent secants on each axis.

    https://numpy.org/doc/stable/reference/generated/numpy.gradient.html
    """
    result = np.zeros(values.shape[:-1])
    for i, axis in enumerate(("x", "y")):
        component = np.moveaxis(values[..., 3 + i], 1 + i, 0)
        grid = coordinates[axis]
        # A coarse cell averages a whole block of original grid points.
        spacing = (grid[-1] - grid[0]) / (len(grid) - 1) * (len(grid) / len(component))
        secants = np.diff(component, axis=0) / spacing
        interior = (secants[:-1] + secants[1:]) / 2
        result += np.moveaxis(np.concatenate((secants[:1], interior, secants[-1:])), 0, 1 + i)
    return result


def rms(values):
    """Compute one RMS across time and space within this specific window."""
    return float(np.sqrt(np.mean(np.square(values))))


def diagnostics(p, t, coordinates):
    """Check convection in physical units or count radiative positivity violations."""
    if not np.isfinite(p).all():
        return {"status": "nonfinite"}
    if coordinates is None:
        return {f"negative_{field}_fraction": float((p[..., i] < 0).mean())
                for i, field in enumerate(("pressure", "density"))}
    a, b = divergence(p, coordinates), divergence(t, coordinates)
    return dict(divergence_rms=rms(a), target_divergence_rms=rms(b), divergence_error_rms=rms(a - b))


def low_energy(truth):
    """Count low-energy target components without using predictions or outcomes."""
    energy = np.square(truth[:12, ..., 3:].astype(float)).mean((1, 2))
    return tuple(int(n) for n in (energy < 1e-6).sum(axis=0))


def target_checks(root, records, stats):
    """Read each unique target window once, retaining only the first for each dataset."""
    first, references, totals = {}, {}, Counter(negative_pressure=0, negative_density=0)
    convection = []
    for row in records:
        ds = row["dataset"]
        require(row["active"] == MASKS[ds], "manifest field order")
        # The public manifest stores paths relative to the archive, with Windows separators.
        path = root.joinpath(*PureWindowsPath(row["path"]).parts).resolve()
        require(path.is_relative_to(root), "nonlocal data path")
        raw = np.load(path, mmap_mode="r", allow_pickle=False)
        require(raw.shape == (row["length"], 128, 64, 5) and raw.dtype == np.float32, path)
        mean, scale = (np.asarray(stats[ds][k], dtype=np.float32) for k in ("mean", "std"))
        if ds == RBC:
            convection.append(dict(source_sha256=row["sha256"], parameter=row["parameter"],
                                   trajectory=row["trajectory"], origins=[]))
        for index, start in enumerate((0, (len(raw) - 28) // 2, len(raw) - 28)):
            # Include the last observed frame for the persistence identity check.
            z = (raw[start + 3:start + 28] - mean) / scale
            require(np.isfinite(z).all() and not z[..., np.logical_not(MASKS[ds])].any(), path)
            first.setdefault(ds, z)
            totals[ds + "_windows"] += 1
            if ds == RBC:
                physical = z[1:] * stats[ds]["std"] + stats[ds]["mean"]
                references[row["sha256"], index] = rms(divergence(physical, row["coordinates"]))
                x, y = low_energy(z[1:])
                convection[-1]["origins"].append(dict(start=start, horizontal_below_epsilon=x,
                                                       vertical_below_epsilon=y))
                totals[f"origin_{index}_velocity_field_frames"] += 12 * 2
                totals[f"origin_{index}_velocity_fields_below_epsilon"] += x + y
            else:
                fields = raw[start + 4:start + 28]
                totals["radiative_cells_per_field"] += fields[..., 0].size
                totals["negative_pressure"] += int((fields[..., 0] < 0).sum())
                totals["negative_density"] += int((fields[..., 1] < 0).sum())
    return first, references, totals, convection


def verify_case(path, row, coords, expected, stats, persistence):
    """Verify all data before comparing scores, with no executable pickle payloads."""
    with np.load(path, allow_pickle=False) as archive:
        p, t, active = (archive[k] for k in ("prediction", "truth", "active"))
    require(p.dtype == t.dtype == np.float32 and active.dtype == bool, path.name)
    require(np.array_equal(active, MASKS[row["dataset"]]), path.name)
    require(np.array_equal(t, expected[1:]), path.name)
    if persistence:
        require((p == expected[0]).all(), "stored persistence differs from context")
    scores, fields = rescore(p, t, active)
    raw = diagnostics(p * stats["std"] + stats["mean"], t * stats["std"] + stats["mean"], coords)
    errors = {}
    for calculated, reported in ((scores, row["windows"][0]), (raw, row["diagnostics"][0])):
        require(calculated.keys() == reported.keys(), path.name)
        for key, val in calculated.items():
            ref = reported[key]
            if val is None or isinstance(val, str):
                require(val == ref, (path.name, key))
            else:
                require(math.isclose(val, ref, rel_tol=RTOL, abs_tol=ATOL), (path.name, key, val, ref))
                errors[key] = abs(val - ref) / max(1, abs(ref))
    return dict(prediction_sha256=hashlib.sha256(p.tobytes()).hexdigest(), source=row["source_sha256"],
                scores=scores, nmse12_by_active_channel=fields, diagnostics=raw), errors


def check_preview(payload, archive, ds):
    """Compare every exported cell in its stored time, x, y order before plotting."""
    field, channel = ("buoyancy", 2) if ds == RBC else ("density", 1)
    require(payload["field"] == field and payload["visual_decimal_places"] == 5, "field or precision")
    count = 0
    for key in ("truth", "prediction"):
        # Preserve the exporter's FP32 rounding semantics, including JSON nulls.
        # https://numpy.org/doc/stable/reference/generated/numpy.round.html
        expected = np.round(archive[key][..., channel], 5)
        require(payload["resolution"] == list(expected.shape[1:]), "preview grid")
        require(np.array_equal(expected, np.asarray(payload[key], dtype=float), equal_nan=True), key)
        count += expected.size
    return count


def verify_previews(root):
    """Certify the study index, labels and data of all seed-zero viewer examples."""
    public = PROJECT / "site/data"
    index = json.loads((public / "study.json").read_bytes())["rollouts"]
    counts = {}
    for mode in ("standard", "block", "full", "uniform_block"):
        for ds in MASKS:
            label = f"{mode}_seed0_{ds}"
            preview = json.loads((public / f"{label}.json").read_bytes())
            entry = dict(name=label, file=f"data/{label}.json", field=preview["field"])
            require(entry in index, label)
            with np.load(root / "visuals" / f"{label}.npz", allow_pickle=False) as archive:
                counts[label] = check_preview(preview, archive, ds)
    require(len(index) == len(counts), "preview index")
    return counts


def run_matrix():
    """Derive expected capture names independently of the files that survived."""
    frozen = json.loads((REPORTS / "frozen_protocol.json").read_bytes())
    evaluations = {"persistence": ("persistence", None, "persistence")}
    for spec in frozen["order"]:
        name = f"{spec['mode']}_seed{spec['seed']}"
        evaluations[name] = (name, None, "trained")
        evaluations[f"untrained_{name}"] = (f"untrained_{name}", None, "initialized")
        if spec["mode"] == "block":
            for alteration in ("shuffle", "uniform"):
                evaluations[f"{name}_{alteration}"] = (name, alteration, "intervention")
    return evaluations


def check_physical_table(means):
    """Verify every aggregate, preserving nulls if any window failed."""
    count = 0
    with (REPORTS / "physical_diagnostics.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in ("run", "intervention", "dataset", "diagnostic"))
            n, mean = means.pop(key)
            require(n == int(row["trajectories"]), row)
            if mean is None:
                require(row["value"] == "", row)
            else:
                require(math.isclose(mean, float(row["value"]), rel_tol=RTOL, abs_tol=ATOL), row)
            count += 1
    require(not means, "missing diagnostic summary")
    return count


def verify(root):
    """Check all saved cases and recorded windows, including the later controls."""
    manifest = json.loads((REPORTS / "data_manifest.json").read_bytes())
    records = [r for r in manifest["records"] if r["split"] == "test"]
    stats = manifest["normalization"]
    first, reference, targets, convection = target_checks(root.resolve(), records, stats)
    totals, cases, max_errors, means = Counter(nonfinite_windows=0), {}, {}, {}
    for label, (run, alteration, kind) in run_matrix().items():
        folder = "untrained/evaluation" if kind == "initialized" else "evaluation"
        file = Path(folder) / (label.removeprefix("untrained_") + ".json")
        result = json.loads((REPORTS / file).read_bytes())
        require(result == json.loads((root / file).read_bytes()), file)
        require(result.get("run", "persistence") == run and result.get("intervention") == alteration, file)
        require({r["dataset"] for r in result["trajectories"]} == MASKS.keys(), file)
        totals["evaluation_files"] += 1
        for ds in MASKS:
            rows = [r for r in result["trajectories"] if r["dataset"] == ds]
            sources = [r for r in records if r["dataset"] == ds]
            if alteration:
                sources = sources[:4]
            for row, source in zip(rows, sources, strict=True):
                require(row["source_sha256"] == source["sha256"], file)
                require(all(row[k] == source[k] for k in ("parameter", "trajectory")), file)
                require(len(row["windows"]) == len(row["diagnostics"]) == 3, file)
                for j, (window, diag) in enumerate(zip(row["windows"], row["diagnostics"])):
                    validate_window(window, diag, ds)
                    totals[kind + "_windows"] += 1
                    totals["all_windows"] += 1
                    if kind == "trained" and run.startswith(("standard_", "block_")):
                        totals["primary_windows"] += 1
                    if window["finite_forecast_steps"] < 24:
                        totals["nonfinite_windows"] += 1
                    elif ds == RBC:
                        require(math.isclose(reference[source["sha256"], j], diag["target_divergence_rms"],
                                             rel_tol=RTOL, abs_tol=ATOL), file)
            path = root / "visuals" / f"{label}_{ds}.npz"
            coords = sources[0]["coordinates"] if ds == RBC else None
            cases[path.name], errors = verify_case(path, rows[0], coords, first[ds], stats[ds], kind == "persistence")
            for key, error in errors.items():
                max_errors[key] = max(error, max_errors.get(key, 0.0))
            totals[kind + "_captures"] += 1
            if kind == "trained" and run.startswith(("standard_", "block_")):
                totals["primary_captures"] += 1
            if kind != "initialized":
                for key in METRICS[ds]:
                    values = [d.get(key) for row in rows for d in row["diagnostics"]]
                    # Three windows per trajectory makes a flat mean equivalent here.
                    mean = None if None in values else math.fsum(values) / len(values)
                    means[run, alteration or "", ds, key] = (len(rows), mean)
    require(set(cases) == {p.name for p in (root / "visuals").glob("*.npz")}, "capture inventory")
    totals["all_captures"] = len(cases)
    totals["capture_scores"] = len(cases) * len(HORIZONS)
    totals["score_only_windows"] = totals["all_windows"] - len(cases)
    totals["physical_csv_rows"] = check_physical_table(means)
    for seed in range(3):
        for ds in MASKS:
            pair = [cases[f"untrained_{mode}_seed{seed}_{ds}.npz"] for mode in ("block", "uniform_block")]
            require(pair[0]["prediction_sha256"] == pair[1]["prediction_sha256"], (seed, ds))
            totals["identical_initialized_pairs"] += 1
    return dict(coverage=totals, targets=targets, convection_targets=convection,
                max_abs_error_divided_by_max_one_abs_reference=max_errors,
                tolerances=dict(relative=RTOL, absolute=ATOL), cases=cases)


def refresh_review(report):
    """Keep empirical values in the review tied to the saved verification output."""
    c, t = report["coverage"], report["targets"]
    table = ["| Evaluations | Scored windows | Windows with arrays |", "|---|---:|---:|"]
    for kind in ("trained", "initialized", "intervention", "persistence", "all"):
        table.append(f"| {kind.title()} | {c[kind + '_windows']:,} | {c[kind + '_captures']} |")
    table.extend([
        "",
        f"The primary Standard–Block comparison accounts for {c['primary_captures']} captures "
        f"among {c['primary_windows']} windows. Across all evaluations, {c['score_only_windows']:,} "
        f"windows have only score records. The archive reports {c['nonfinite_windows']} nonfinite windows.",
        "",
        f"The checks matched {c['capture_scores']} horizon scores and {c['physical_csv_rows']} rows "
        f"of the physical diagnostics table. The largest absolute discrepancy divided by the greater of "
        f"one and the absolute reference value was {max(report['max_abs_error_divided_by_max_one_abs_reference'].values()):.3g}.",
        "",
        f"Among {t['radiative_cells_per_field']:,} radiative target cells per field, "
        f"{t['negative_pressure']} had negative pressure and {t['negative_density']} had negative density.",
        "",
        f"All {sum(report['public_previews'].values()):,} displayed target and forecast values "
        f"in the {len(report['public_previews'])} [viewer examples](../../site/data/study.json) "
        "matched the selected fields after the [exporter's rounding](../../src/gphyt_attnres_study/web_export.py).",
        "",
        "| Convection origin | Velocity component and step pairs below the stabilizer | Total checked |",
        "|---|---:|---:|",
    ])
    for j, name in enumerate(("First", "Middle", "Last")):
        low = t[f"origin_{j}_velocity_fields_below_epsilon"]
        table.append(f"| {name} | {low} | {t[f'origin_{j}_velocity_field_frames']} |")
    path = REPORTS / "reviews/2026-12-29-fields.md"
    begin, end = "<!-- field-checks:start -->", "<!-- field-checks:end -->"
    before, remainder = path.read_text(encoding="utf-8").split(begin)
    _, after = remainder.split(end)
    path.write_text("\n".join([before + begin, "", *table, "", end + after]), encoding="utf-8", newline="\n")


def save(report):
    """Write the machine-readable result first and build the review from it."""
    target = PROJECT / "results/saved-fields.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    refresh_review(json.loads(target.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.environ.get("STUDY_ROOT"), required=not os.getenv("STUDY_ROOT"))
    parser.add_argument("--write", action="store_true", help="Refresh the verification JSON and review tables")
    args = parser.parse_args()
    report = verify(args.root)
    report["public_previews"] = verify_previews(args.root)
    if args.write:
        save(report)
    print(json.dumps({key: value for key, value in report.items() if key not in ("cases", "convection_targets")}, indent=2))
