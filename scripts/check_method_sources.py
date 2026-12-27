"""Recheck the study's pinned inputs without importing model code or loading checkpoints.

The default verifies the local vendor and manifest. Optional checks read primary
sources, the original HDF5 files or the prepared arrays. See reports/reviews/methods-and-data.md.
"""
import argparse
import hashlib
import json
import math
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path, PureWindowsPath

import h5py
import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[1]


def verify(condition, message):
    """Keep consistency failures visible even with Python optimizations enabled."""
    if not condition:
        raise ValueError(message)


def upstream(url):
    """Only read pinned public sources on GitHub, never execute downloaded code."""
    verify(url.startswith("https://raw.githubusercontent.com/"), url)
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def check_sources(manifest, online):
    """Reconstruct the protocol selection independently from the pinned Well registry."""
    vendors = json.loads((PROJECT / "vendor/provenance.json").read_text())
    for row in vendors:
        data = (PROJECT / row["path"]).read_bytes()
        verify(hashlib.sha256(data).hexdigest() == row["sha256"], row["path"])
        if online:
            verify(data == upstream(row["url"]), row["url"])
    snapshot = json.loads((PROJECT / "reports/source_manifest.json").read_text())
    verify(all(f["url"].endswith("/" + f["filename"]) for f in manifest["files"]), "Source filenames")
    files = Counter((f["dataset"], f["split"], f["url"]) for f in manifest["files"])
    verify(files == Counter((f["dataset"], f["split"], f["url"]) for f in snapshot["sources"]),
           "Source and data manifests differ")
    if online:
        registry = yaml.safe_load(upstream(snapshot["registry_url"]))
        expected = Counter(
            (name, split, url)
            for name in ("rayleigh_benard_uniform", "turbulent_radiative_layer_2D")
            for split in ("train", "valid", "test")
            for url in registry[name][split]
            if name.startswith("turbulent") or re.search(r"Rayleigh_1e(6|8|10)_Prandtl_1\.hdf5$", url)
        )
        verify(expected == files, "Registry subset differs from the public manifests")
    print("vendor files", len(vendors), "sources", files.total(), "upstream compared", online)


def check_counts(plan):
    """Derive parameter counts algebraically, with no model or checkpoint access."""
    cfg = plan["config"]
    d, m, n = cfg["hidden_dim"], cfg["mlp_dim"], cfg["layers"]
    patch = math.prod(cfg["patch_size"])
    tokens = cfg["input_steps"] * math.prod(cfg["resolution"]) // patch
    # Conv3d over five fields and three sets of stencils. ConvTranspose3d has five biases.
    endpoints = (20 * patch + 1) * d + tokens * d + d * patch * 5 + 5
    # QKV, MultiheadAttention, two LayerNorm modules and both MLP projections.
    layer = 3 * d**2 + (4 * d**2 + 4 * d) + 4 * d + (2 * d * m + m + d)
    base = endpoints + n * layer
    routing = (2 * n + 1) * 2 * d  # One query and one RMS scale per depth read.
    for row in plan["measurements"]:
        mode = row["mode"]
        verify(row["parameters"] == base + (0 if mode == "standard" else routing), mode)
        verify(row["trainable_parameters"] == base + (routing if mode in {"block", "full"} else 0), mode)
    print("base parameters", base, "additional routing parameters", routing)


def check_freeze(plan, manifest):
    """Distinguish a changed run specification from Git's line-ending conversion."""
    schedule = (PROJECT / "reports/frozen_protocol.json").read_bytes().replace(b"\r\n", b"\n")
    receipts = json.loads((PROJECT / "reports/training_completion.json").read_text())
    hashes = {r["status"]["freeze_sha256"] for r in receipts["runs"]}
    endings = [label for label, newline in [("LF", b"\n"), ("CRLF", b"\r\n")]
               if hashes == {hashlib.sha256(schedule.replace(b"\n", newline)).hexdigest()}]
    verify(len(endings) == 1, "Training receipt hashes do not agree with the published schedule")
    # Reconstruct the frozen portable object without mutating the source manifest.
    portable = {k: v for k, v in manifest.items() if k != "created"}
    for key in ("files", "records"):
        portable[key] = [{k: v for k, v in row.items() if k != "path"} for row in manifest[key]]
    payload = json.dumps(portable, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    verify(hashlib.sha256(payload).hexdigest() == plan["data_sha256"], "Portable data fingerprint")
    print("frozen schedule line endings in training receipts", endings[0])


def check_schedule(plan):
    """Does the entire proposed matrix fit the margin, with no room for an extra update?"""
    cfg = plan["config"]
    verify(cfg == json.loads((PROJECT / "configs/study.json").read_text()), "Study configuration")
    profiles = {r["mode"]: r for r in plan["measurements"]}
    rng = np.random.default_rng(20261025)
    order = [(mode, seed)
             for group, variants in (("seeds", ("standard", "block")),
                                     ("control_seeds", ("full", "uniform_block")))
             for seed in cfg[group] for mode in rng.permutation(variants)]
    verify(order == [(r["mode"], r["seed"]) for r in plan["order"]], "Paired execution order")
    verify(cfg["batch_size"] % plan["microbatch"] == 0, "Incomplete microbatch")

    def seconds(updates):
        """Expand the schedule run by run using the frozen timings, independent of validation loss."""
        total = 0.
        for mode, _ in order:
            row = profiles[mode]
            p90 = np.percentile(row["durations"], 90)
            np.testing.assert_allclose([p90, np.median(row["durations"])],
                                       [row["p90_seconds"], row["median_seconds"]], rtol=1e-12)
            total += 15 + updates * p90
            total += updates / cfg["validation_every"] * row["validation_seconds"]
            total += (1 + updates / cfg["checkpoint_every"]) * row["checkpoint_seconds"]
        return total

    budget = cfg["gpu_hours"]["train"] * 3600 * cfg["schedule_safety_factor"]
    n = plan["updates"]
    chosen, extended = seconds(n), seconds(n + 1)
    verify(chosen <= budget < extended, "Common training horizon")
    np.testing.assert_allclose(chosen, plan["predicted_training_seconds"], rtol=1e-12)
    print("updates", n, "projected seconds", chosen, "after one more update per run", extended)


def check_sample(hf, record, storage, resolution):
    """Compare the first and last frames of one trajectory with direct spatial bin means."""
    data = np.load(storage.joinpath(*PureWindowsPath(record["path"]).parts), mmap_mode="r")
    height, width = resolution  # Stored x followed by stored y, without transposition.
    for frame in (0, -1):
        digest = hashlib.sha256()
        for col, field in enumerate(("pressure", "density", "buoyancy", "velocity")):
            if not record["active"][col]:
                verify(not data[frame, ..., col].any(), record["path"])
                continue
            group = "t1_fields" if field == "velocity" else "t0_fields"
            original = hf[f"{group}/{field}"][record["trajectory"], frame]
            digest.update(original.tobytes())
            x, y = original.shape[:2]
            bins = original.reshape(height, x // height, width, y // width, -1)
            expected = bins.mean(axis=(1, 3), dtype=np.float64)
            # Averaging float32 samples in a different order can affect low-order digits.
            actual = data[frame, ..., col:col + expected.shape[-1]]
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
        if frame == 0:
            verify(digest.hexdigest() == record["initial_sha256"], record["path"])
    print("sample checked", record["dataset"], record["split"], record["parameter"], record["trajectory"])


def check_raw(manifest, storage, hashes, samples):
    """Check The Well's B.3 HDF5 schema, source metadata and optional file digests."""
    records = defaultdict(list)
    for r in manifest["records"]:
        records[r["source_url"]].append(r)
    times = defaultdict(list)
    for row in manifest["files"]:
        dataset = row["dataset"]
        path = storage / "raw" / dataset / row["split"] / row["filename"]
        verify(path.stat().st_size == row["bytes"], path)
        with h5py.File(path) as hf:
            fields = hf["t1_fields/velocity"]
            rows = records[row["url"]]
            verify(fields.ndim == 5 and fields.shape[-1] == 2, path)
            verify(len(rows) == fields.shape[0] == hf.attrs["n_trajectories"], path)
            verify([r["trajectory"] for r in rows] == list(range(len(rows))), path)
            convection = dataset.startswith("rayleigh")
            if convection:
                rayleigh = float(path.stem.split("Rayleigh_")[1].split("_")[0])
                verify(hf.attrs["Prandtl"] == 1 and hf.attrs["Rayleigh"] == rayleigh, path)
            else:
                verify(hf.attrs["tcool"] == float(path.stem.rsplit("_", 1)[1]), path)
            mask = [True, not convection, convection, True, True]
            verify(set(hf["t0_fields"]) == {"pressure", "buoyancy" if convection else "density"}, path)
            verify(all(r["length"] == fields.shape[1] and r["active"] == mask for r in rows), path)
            for axis, n in zip(("x", "y"), fields.shape[2:4], strict=True):
                points = hf[f"dimensions/{axis}"][:]
                verify(len(points) == n and all(np.array_equal(r["coordinates"][axis], points) for r in rows), path)
                spacing = np.diff(points)
                np.testing.assert_allclose(spacing, spacing.mean(), atol=1e-7, rtol=1e-3)
            times[dataset].extend(np.diff(hf["dimensions/time"][:]).ravel())
            if samples and row in (manifest["files"][0], manifest["files"][-1]):
                check_sample(hf, rows[0], storage, manifest["resolution"])
        if hashes:
            with path.open("rb") as stream:
                verify(hashlib.file_digest(stream, "sha256").hexdigest() == row["sha256"], path)
            print("hash verified", dataset, row["split"], path.name, flush=True)
    for dataset, values in times.items():
        print(dataset, "min/max intervals between stored frames", min(values), max(values))


def check_contexts(manifest, storage):
    """Compare every eligible training input to each fixed test input, per dataset.

    Frame hashes preserve order in each four-frame tuple. Disregard the sign of
    floating-point zero, since models consume numerical values, not file headers.
    """
    windows, counts = defaultdict(set), Counter()
    for r in manifest["records"]:
        key = dataset, split = r["dataset"], r["split"]
        if split == "valid":
            continue
        stats = manifest["normalization"][dataset]
        data = np.load(storage.joinpath(*PureWindowsPath(r["path"]).parts), allow_pickle=False)
        verify(data.shape == (r["length"], *manifest["resolution"], 5), r["path"])
        verify(np.isfinite(data).all() and not data[..., ~np.array(r["active"])].any(), r["path"])
        frames = (data - np.float32(stats["mean"])) / np.float32(stats["std"])
        frames[frames == 0] = 0
        ids = [hashlib.sha256(frame).digest() for frame in frames]
        last = len(ids) - 28
        for stride in (range(1, 9) if split == "train" else [1]):
            starts = range(len(ids) - 4 * stride) if split == "train" else (0, last // 2, last)
            windows[key].update(tuple(ids[start:start + 4 * stride:stride]) for start in starts)
            counts[key] += len(starts)
    # Emit the complete review table so the counts can be refreshed without manual tallying.
    print("| System | Eligible training inputs | Fixed test inputs | Distinct matching inputs |")
    print("|---|---:|---:|---:|")
    labels = {"rayleigh_benard_uniform": "Convection", "turbulent_radiative_layer_2D": "Radiative layer"}
    for name, label in labels.items():
        overlap = windows[name, "train"] & windows[name, "test"]
        train, test = counts[name, "train"], counts[name, "test"]
        verify(train and test, name)
        print(f"| {label} | {train:,} | {test:,} | {len(overlap):,} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", action="store_true", help="Compare GitHub vendors and registry")
    parser.add_argument("--storage", type=Path, help="Local study folder containing raw/ and processed/")
    parser.add_argument("--metadata", action="store_true", help="Inspect HDF5 headers and coordinate arrays")
    parser.add_argument("--samples", action="store_true", help="Also compare frames from the first and last files")
    parser.add_argument("--raw", action="store_true", help="Also stream every HDF5 file through SHA-256")
    parser.add_argument("--contexts", action="store_true", help="Read prepared arrays for cross-split matches")
    args = parser.parse_args()
    if (args.metadata or args.samples or args.raw or args.contexts) and not args.storage:
        parser.error("--storage is required for local data checks")
    manifest = json.loads((PROJECT / "reports/data_manifest.json").read_text())
    plan = json.loads((PROJECT / "reports/frozen_protocol.json").read_text())
    check_freeze(plan, manifest)
    check_counts(plan)
    check_schedule(plan)
    check_sources(manifest, args.online)
    if args.metadata or args.samples or args.raw:
        check_raw(manifest, args.storage, args.raw, args.samples)
    if args.contexts:
        check_contexts(manifest, args.storage)
