"""Rebuild The Well data checks from the public manifests and local simulation files.

Run with uv run --no-sync python scripts/verify_archive_data.py. Reads no weights
and imports no study or model code. See docs/protocol.md and the field schema at
https://polymathic-ai.org/the_well/data_format/ for the two input layouts.
"""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import tempfile

from dotenv import load_dotenv
import h5py
import numpy as np
import requests
import yaml


PROJECT = Path(__file__).resolve().parents[1]
RBC, TRL = "rayleigh_benard_uniform", "turbulent_radiative_layer_2D"
SPLITS = ("train", "valid", "test")
SHAPE = (128, 64)


def require(ok, label):
    """Keep validation active even when Python runs with optimizations."""
    if not ok:
        raise ValueError(f"Data mismatch: {label}")


def block_mean(frames, shape=SHAPE):
    """Sum rectangular tiles in row-major order, including both velocity components."""
    n, x, y, *rest = frames.shape
    a, b = shape
    if x % a or y % b:
        raise ValueError("Non-integral pooling factor")
    # Each output cell receives equally weighted values in the source precision.
    tile = frames.reshape(n, a, x // a, b, y // b, *rest)
    total = sum(tile[:, :, i, :, j] for i in range(x // a) for j in range(y // b))
    return total / ((x // a) * (y // b))


def moments(array):
    """Reduce a single trajectory to FP64 moments before releasing it."""
    fields = array.reshape(-1, array.shape[-1]).T.astype(np.float64, order="C")
    return fields.shape[1], fields.mean(1), fields.var(1)


def train_stats(samples, active):
    """Combine centered population variances, independently of the original E[x²] formula."""
    count = sum(n for n, _, _ in samples)
    mean = sum(n * m for n, m, _ in samples) / count
    variance = sum(n * (v + (m - mean)**2) for n, m, v in samples) / count
    return {"count": np.where(active, count, 0).tolist(),
            "mean": np.where(active, mean, 0).tolist(),
            "std": np.where(active, np.maximum(variance**0.5, 1e-6), 1).tolist()}


def initial_distances(train, test, std, active):
    """Describe near matches at the first origin, without imposing a similarity cutoff."""
    # Subtracting two standardized fields cancels their common training mean.
    scale = np.asarray(std)[active]
    errors = []
    for digest, prefix in test:
        if digest in train:
            differences = [(prefix[..., active].astype(float) - t[..., active]) / scale for t in train[digest]]
            errors.append(min(float(np.mean(d**2)**0.5) for d in differences))
    require(errors, "no initial-state pairs available")
    return {"minimum": min(errors), "median": float(np.median(errors)), "maximum": max(errors),
            "matched_test_trajectories": len(errors)}


def check_contexts(train, test):
    """Check all legal training contexts against fixed test origins by frame identity."""
    # Match ordered tuples of whole-frame hashes, never hashes of individual pixels.
    contexts = []
    targets = []
    for row in test:
        for start in sorted({0, (len(row) - 28) // 2, len(row) - 28}):
            contexts.append(tuple(row[start:start + 4]))
            targets.extend(row[start + 4:start + 28])
    seen = {frame for row in train for frame in row}
    wanted, matches = set(contexts), set()
    total = 0
    for row in train:
        for stride in range(1, 9):
            for start in range(len(row) - 4 * stride):
                total += 1
                context = tuple(row[start:start + 4 * stride:stride])
                if context in wanted:
                    matches.add(context)
    return {"training_windows": total, "test_windows": len(contexts),
            "matching_contexts": sum(c in matches for c in contexts),
            "test_target_slots": len(targets),
            "target_slots_seen_in_training": sum(t in seen for t in targets)}


def check_registry(files):
    """Recover the source selection from The Well's immutable registry revision."""
    source = json.loads((PROJECT / "reports/source_manifest.json").read_text())
    url = f"https://raw.githubusercontent.com/PolymathicAI/the_well/{source['registry_commit']}/the_well/utils/registry.yaml"
    require(source["registry_url"] == url, "registry URL")
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    registry = yaml.safe_load(response.content)
    urls = []
    for dataset in (RBC, TRL):
        for split in SPLITS:
            for address in registry[dataset][split]:
                if dataset == TRL or any(address.endswith(f"_Rayleigh_1e{e}_Prandtl_1.hdf5") for e in (6, 8, 10)):
                    urls.append((dataset, split, address, address.rsplit("/", 1)[1]))
    for rows in (files, source["sources"]):
        require(urls == [(r["dataset"], r["split"], r["url"], r["filename"]) for r in rows], "selection")
    return {"url": url, "sha256": hashlib.sha256(response.content).hexdigest()}


def frame_ids(saved, stats=None, active=None):
    """Hash either prepared frames or their actual single-precision input representation."""
    if stats is not None:
        saved = (saved - np.asarray(stats["mean"], np.float32)) / np.asarray(stats["std"], np.float32)
        saved[..., np.logical_not(active)] = 0
    # Canonicalize signed zero so a difference only in the zero sign cannot hide a match.
    return [hashlib.sha256(frame + np.float32(0)).digest() for frame in saved]


def check_fields(file, row, saved):
    """Read each source field in the published digest order, then compare every pooled value."""
    index = row["trajectory"]
    is_rbc = row["dataset"] == RBC
    active = [True, not is_rbc, is_rbc, True, True]
    require(row["active"] == active and not np.any(saved[..., active.index(False)]), row["path"])
    require(saved.dtype == np.float32 and saved.shape == (row["length"], *SHAPE, 5), row["path"])
    require(np.isfinite(saved).all(), row["path"])
    fields = [("t0_fields/pressure", 0), ("t0_fields/buoyancy", 2) if is_rbc else
              ("t0_fields/density", 1), ("t1_fields/velocity", slice(3, 5))]
    full, first = hashlib.sha256(), hashlib.sha256()
    for start in range(0, len(saved), 8):
        for name, channel in fields:
            block = file[name][index, start:start+8]
            full.update(block)
            if not start:
                first.update(block[0])
            require(np.array_equal(saved[start:start+8, ..., channel], block_mean(block)),
                    (row["path"], name, start))
    require(full.hexdigest() == row["sha256"] and first.hexdigest() == row["initial_sha256"], row["path"])


@contextmanager
def checked_file(path, info):
    """Read slow archive storage sequentially and inspect one temporary HDF5 at a time."""
    cache = PROJECT / ".cache"
    cache.mkdir(exist_ok=True)
    digest = hashlib.sha256()
    # https://docs.h5py.org/en/stable/high/file.html#python-file-like-objects
    with tempfile.TemporaryFile(dir=cache) as copy:
        with path.open("rb", buffering=0) as source:
            while block := source.read(8 * 1024**2):
                digest.update(block)
                copy.write(block)
        require(copy.tell() == info["bytes"] and digest.hexdigest() == info["sha256"], path)
        copy.seek(0)
        with h5py.File(copy, "r") as file:
            yield file


def cached_result(marker, identity):
    """Accept only a complete local progress marker from the same verifier and inputs."""
    try:
        record = json.loads(marker.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    return record if record["identity"] == identity else None


def check_source(root, info, rows, samples, initial_train, initial_test, stats, resume):
    """Check a full local HDF5 against the frozen file and its scientific metadata."""
    dataset, split = info["dataset"], info["split"]
    path = root / "raw" / dataset / split / info["filename"]
    print(datetime.now(timezone.utc).isoformat(), split, path.name, flush=True)
    # Resume trusts local file metadata for completed raw files only. A fresh run
    # always reads every raw byte. Processed data are rehashed in either case.
    identity = [hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), info["sha256"],
                path.stat().st_size, path.stat().st_mtime_ns,
                hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()]
    marker = PROJECT / ".cache" / "data-verification" / (info["sha256"] + ".json")
    previous = cached_result(marker, identity) if resume else None
    if previous:
        print("Reusing verified raw source from", previous["verified_at"], flush=True)
    with nullcontext(None) if previous else checked_file(path, info) as file:
        if previous:
            name, dt = previous["name"], previous["dt"]
        else:
            name, dt = check_metadata(file, dataset, split, path, rows)
        frames, normalized, digest = [], [], hashlib.sha256()
        for index, row in enumerate(rows):
            relative = Path("processed", dataset, split, path.stem, f"trajectory_{index:03}.npy")
            require(PureWindowsPath(row["path"]) == PureWindowsPath(relative), relative)
            saved = np.load(root / relative)
            digest.update(saved)
            if not previous:
                check_fields(file, row, saved)
            frames.append(frame_ids(saved))
            normalized.append(frame_ids(saved, stats, row["active"]))
            if split == "train":
                samples.append(moments(saved))
                initial_train[row["initial_sha256"]].append(saved[:4].copy())
            elif split == "test":
                initial_test.append((row["initial_sha256"], saved[:4].copy()))
        if previous:
            require(previous["processed"] == digest.hexdigest(), "processed file changed, rerun without --resume")
        else:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps({"identity": identity, "name": name, "dt": dt,
                "processed": digest.hexdigest(), "verified_at": datetime.now(timezone.utc).isoformat()}))
        return frames, normalized, name, dt


def check_metadata(file, dataset, split, path, rows):
    """Check grid, channels, parameters and trajectory ordering against archived records."""
    attrs = file.attrs
    count, length, x, y, components = file["t1_fields/velocity"].shape
    require(count == attrs["n_trajectories"] == len(rows) and components == 2, path)
    require(list(file["dimensions"].attrs["spatial_dims"]) == ["x", "y"], path)
    require(attrs["grid_type"] == "cartesian" and attrs["n_spatial_dims"] == 2, path)
    require(set(file["t0_fields"]) == {"pressure", "buoyancy" if dataset == RBC else "density"}, path)
    require(set(file["t1_fields"]) == {"velocity"}, path)
    require((length, x, y) == ((200, 512, 128) if dataset == RBC else (101, 128, 384)), path)
    coords = {}
    for axis, size in (("x", x), ("y", y)):
        values = file["dimensions/" + axis][:]
        delta = np.diff(values.astype(float))
        require(len(values) == size and delta.min() > 0 and np.allclose(delta, delta.mean(), rtol=1e-4), path)
        coords[axis] = values.tolist()
    dt = np.diff(file["dimensions/time"][:].astype(float))
    require(dt.shape == (length - 1,) and dt.min() > 0 and np.isfinite(dt).all(), path)
    if dataset == RBC:
        parameter = path.stem[path.stem.index("Rayleigh_"):]
        expected = {"Rayleigh": float(parameter.split("_")[1]), "Prandtl": 1.}
    else:
        parameter = path.stem
        expected = {"tcool": float(parameter.rsplit("_", 1)[1])}
    for name, value in expected.items():
        require(np.isclose(attrs[name], value) and np.isclose(file[f"scalars/{name}"][()], value), path)
    for index, row in enumerate(rows):
        require((row["dataset"], row["split"], row["parameter"], row["trajectory"], row["length"]) ==
                (dataset, split, parameter, index, length) and row["coordinates"] == coords, path)
    return attrs["dataset_name"], (float(dt.min()), float(dt.max()))


def verify(root, resume=False):
    """Validate published lineage, raw bytes, processed arrays and normalization in order."""
    public = json.loads((PROJECT / "reports/data_manifest.json").read_text())
    local = json.loads((root / "prepared.json").read_text())
    freeze = json.loads((PROJECT / "reports/frozen_protocol.json").read_text())
    for manifest in (public, local):
        # Match the path-independent data contract described in provenance.py.
        portable = {k: v for k, v in manifest.items() if k != "created"}
        for key in ("files", "records"):
            portable[key] = [{k: v for k, v in r.items() if k != "path"} for r in manifest[key]]
        digest = hashlib.sha256(json.dumps(portable, sort_keys=True, separators=(",", ":")).encode())
        require(digest.hexdigest() == freeze["data_sha256"], "frozen data fingerprint")
    records, files = public["records"], public["files"]
    require(tuple(public["resolution"]) == SHAPE, "resolution")
    for record, actual in zip(records, local["records"], strict=True):
        require(Path(actual["path"]).resolve() == (root / Path(*PureWindowsPath(record["path"]).parts)).resolve(),
                record["path"])
    result = {"registry": check_registry(files), "data_sha256": freeze["data_sha256"],
              "files": len(files), "bytes": sum(f["bytes"] for f in files), "trajectories": len(records)}
    for dataset in (RBC, TRL):
        by_split, raw, names, times = defaultdict(list), defaultdict(list), Counter(), []
        normalized = defaultdict(list)
        ref = public["normalization"][dataset]
        samples, initial_train, initial_test = [], defaultdict(list), []
        rows = [r for r in records if r["dataset"] == dataset]
        for info in (f for f in files if f["dataset"] == dataset):
            group = [r for r in rows if r["source_url"] == info["url"]]
            frames, inputs, name, dt = check_source(
                root, info, group, samples, initial_train, initial_test, ref, resume)
            by_split[info["split"]].extend(frames)
            normalized[info["split"]].extend(inputs)
            names[f"{info['split']}/{name}"] += 1
            times.extend(dt)
        require(sum(map(len, by_split.values())) == len(rows), "record coverage")
        for row in rows:
            raw[row["initial_sha256"]].append(row)
        shared = [g for g in raw.values() if len({r["split"] for r in g}) > 1]
        train = [r for r in rows if r["split"] == "train"]
        stats = train_stats(samples, train[0]["active"])
        require(stats["count"] == ref["count"], "active cell counts")
        for key in ("mean", "std"):
            np.testing.assert_allclose(stats[key], ref[key], rtol=1e-10, atol=1e-12)
        matched = {r["initial_sha256"] for r in train}
        duplicates = {r["sha256"] for r in rows if any(q["split"] != r["split"] and
                      q["sha256"] == r["sha256"] for q in rows)}
        require(not duplicates, "complete trajectory shared across splits")
        result[dataset] = {
            "files_by_split_and_hdf5_name": dict(names), "frame_interval_range": [min(times), max(times)],
            "trajectories": {s: len(by_split[s]) for s in SPLITS}, "train_stats": stats,
            "cross_split_trajectories": len(duplicates), "cross_split_initial_states": len(shared),
            "nearest_same_initial_state_context_rmse": initial_distances(
                initial_train, initial_test, stats["std"], train[0]["active"]),
            "initially_seen_in_train": {s: sum(r["initial_sha256"] in matched for r in rows if r["split"] == s)
                                        for s in ("valid", "test")},
            "same_parameter_cross_split_initial_states": sum(any(a["parameter"] == b["parameter"] and
                a["split"] != b["split"] for a in g for b in g) for g in shared),
            "prepared": check_contexts(by_split["train"], by_split["test"]),
            "normalized": check_contexts(normalized["train"], normalized["test"]),
        }
    return result


def review_numbers(report):
    """Render the review's data-dependent claims directly from the verification output."""
    split = [f"Checked {report['files']:,} HDF5 files ({report['bytes']:,} bytes) "
             f"and {report['trajectories']:,} corresponding processed trajectories.", "",
             "| Dataset | Train | Validation | Test | Complete trajectories shared across splits | "
             "Shared initial states | Shared at same parameter | Validation starts in train | Test starts in train |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    exact = ["| Dataset | Values | Eligible training windows | Test windows | Matching test contexts | "
             "Test target frames | Target frames seen in training |", "|---|---|---:|---:|---:|---:|---:|"]
    near = ["| Dataset | Min. context RMSE | Median | Max. | Min. frame interval | Max. |",
            "|---|---:|---:|---:|---:|---:|"]
    for key, name in ((RBC, "Convection"), (TRL, "Radiative")):
        row = report[key]
        n, seen = row["trajectories"], row["initially_seen_in_train"]
        split.append(f"| {name} | {n['train']} | {n['valid']} | {n['test']} | {row['cross_split_trajectories']} "
                     f"| {row['cross_split_initial_states']} | {row['same_parameter_cross_split_initial_states']} "
                     f"| {seen['valid']} | {seen['test']} |")
        for field in ("prepared", "normalized"):
            part = row[field]
            exact.append(f"| {name} | {field.title()} | {part['training_windows']:,} | {part['test_windows']} "
                         f"| {part['matching_contexts']} | {part['test_target_slots']:,} "
                         f"| {part['target_slots_seen_in_training']} |")
        distances = row["nearest_same_initial_state_context_rmse"]
        lo, hi = row["frame_interval_range"]
        near.append(f"| {name} | {distances['minimum']:.5g} | {distances['median']:.5g} "
                    f"| {distances['maximum']:.5g} | {lo:.7g} | {hi:.7g} |")
    return "\n".join(split + [""] + exact + [""] + near)


def refresh_review(report):
    """Preserve the interpretation while refreshing only the marked evidence tables."""
    path = PROJECT / "reports/reviews/2026-12-29-data.md"
    begin, end = "<!-- archive-data -->", "<!-- /archive-data -->"
    before, remainder = path.read_text(encoding="utf-8").split(begin)
    _, after = remainder.split(end)
    path.write_text(f"{before}{begin}\n\n{review_numbers(report)}\n\n{end}{after}", encoding="utf-8")


if __name__ == "__main__":
    load_dotenv(PROJECT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="Trust local raw-file size and mtime for completed files")
    mode.add_argument("--render-only", action="store_true", help="Refresh review tables from the saved evidence")
    args = parser.parse_args()
    destination = PROJECT / "results/archive-data.json"
    if not args.render_only:
        evidence = verify(Path(os.environ["STUDY_ROOT"]), args.resume)
        destination.parent.mkdir(exist_ok=True)
        destination.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(datetime.now(timezone.utc).isoformat(), "Verified", destination)
    refresh_review(json.loads(destination.read_text()))
