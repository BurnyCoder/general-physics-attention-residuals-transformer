"""Reconcile the frozen schedule, routing summaries and optional local records.

The verifier has no project or PyTorch imports. It reads stored arrays as data
and disassembles only sampler metadata, without instantiating any model.
See reports/reviews/2026-12-29-methods.md for the evidential limits.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import pickletools
from urllib.request import urlopen
import zipfile

import numpy as np
from safetensors.numpy import load

PROJECT = Path(__file__).resolve().parents[1]
REPORTS = PROJECT / "reports"


def read(path):
    """Keep archival inputs read-only and preserve their original encodings."""
    return json.loads(path.read_bytes())


def require(condition, detail):
    """Fail on missing or contradictory evidence even with optimized Python."""
    if not condition:
        raise ValueError(f"Inconsistent study record: {detail}")


def source_count(index, mode, size):
    """Equations 3 and 6 in https://arxiv.org/pdf/2603.15031v1, index counts prior writes."""
    return 1 + (index if mode == "full" else math.ceil(index / size))


def check_site(row, index, sources, uniform):
    """Check summaries, allowing rounding from means recorded in single precision."""
    weights = row["weights"]
    require((row["site"], row["sources"], len(weights)) == (index, sources, sources), index)
    require(all(0 <= w <= 1 for w in weights) and abs(sum(weights) - 1) <= 1e-5, weights)
    require(0 < row["rms"] < math.inf, index)
    # Concavity gives mean token entropy <= entropy of the token-mean weights.
    bound = -sum(w * math.log(w) for w in weights if w)
    require(-1e-6 <= row["entropy"] <= bound + 1e-5, row)
    if uniform:
        require(all(abs(w - 1 / sources) <= 1e-6 for w in weights), weights)
        require(abs(row["entropy"] - math.log(sources)) <= 1e-6, row)


def check_traces(cfg, test, mode, run, initialized, intervention):
    """Match the held-out trace order and every depth read, including the last."""
    folder = REPORTS / "untrained" if initialized else REPORTS
    suffix = "_" + intervention if intervention else ""
    record = read(folder / "evaluation" / f"{run}{suffix}.json")
    require(record["run"] == ("untrained_" if initialized else "") + run, run)
    require(record["intervention"] == intervention, run)
    if initialized:
        require(record["training_updates"] == 0 and record["status"] == "complete", run)
        require(record["initial_state_sha256"] == record["final_state_sha256"], run)
    # The intervention reindexes the subset. Ordinary traces use full-test indices.
    subset = [r for d in sorted(cfg["data"]) for r in [x for x in test if x["dataset"] == d][:4]]
    population = subset if intervention else test
    horizon = max(cfg["evaluation_horizons"])
    expected = []
    if mode != "standard":
        for r in subset:
            last = r["length"] - cfg["input_steps"] - horizon
            expected.extend((r["dataset"], population.index(r), math.floor(last * f))
                            for f in cfg["window_fractions"])
    uniform = initialized or mode == "uniform_block" or intervention == "uniform"
    for route, key in zip(record["routing"], expected, strict=True):
        require((route["dataset"], route["trajectory"], route["start"]) == key, (run, key))
        require(route["final_forecast_step"] == route["finite_forecast_steps"] == horizon, key)
        require(len(route["trace"]) == 2 * cfg["layers"] + 1, key)
        for index, row in enumerate(route["trace"]):
            check_site(row, index, source_count(index, mode, cfg["block_size_sublayers"]), uniform)
    return len(expected)


def check_schedule(frozen):
    """Recover the horizon from measured durations without using any accuracy."""
    cfg = frozen["config"]
    # The original protocol fixes the order generator and pairs before controls.
    rng = np.random.default_rng(20261025)
    phases = [(cfg["seeds"], ["standard", "block"]),
              (cfg["control_seeds"], ["full", "uniform_block"])]
    expected = [dict(mode=m, seed=s) for seeds, modes in phases
                for s in seeds for m in rng.permutation(modes)]
    require(frozen["order"] == expected, "training order")
    counts = Counter(s["mode"] for s in frozen["order"])
    fixed = variable = 0
    for row in frozen["measurements"]:
        n = counts.pop(row["mode"])
        p90 = np.percentile(row["durations"], 90)
        require(math.isclose(p90, row["p90_seconds"]), row["mode"])
        fixed += n * (row["checkpoint_seconds"] + 15)
        variable += n * (p90 + row["validation_seconds"] / cfg["validation_every"]
                         + row["checkpoint_seconds"] / cfg["checkpoint_every"])
    limit = cfg["gpu_hours"]["train"] * 3600 * cfg["schedule_safety_factor"]
    require(not counts and math.floor((limit - fixed) / variable) == frozen["updates"], "horizon")
    require(math.isclose(fixed + frozen["updates"] * variable, frozen["predicted_training_seconds"]),
            "projected time")


def check_parameters(frozen):
    """Derive counts from the pinned projections, patch maps and absolute positions."""
    cfg = frozen["config"]
    d, m, n = cfg["hidden_dim"], cfg["mlp_dim"], cfg["layers"]
    patch = math.prod(cfg["patch_size"])
    tokens = cfg["input_steps"] * math.prod(cfg["resolution"]) // patch
    # Explicit QKV plus MHA's QKV and output, then two LayerNorms and a GELU MLP.
    layer = 7 * d**2 + 4 * d + 4 * d + 2 * d * m + m + d
    channels = 5
    maps = (4 * channels * patch + 1) * d + (patch * d + 1) * channels
    backbone = n * layer + maps + tokens * d
    reads = (2 * n + 1) * 2 * d
    result = {}
    for row in frozen["measurements"]:
        mode = row["mode"]
        result[mode] = backbone if mode == "standard" else backbone + reads
        trainable = backbone if mode == "uniform_block" else result[mode]
        require((row["parameters"], row["trainable_parameters"]) == (result[mode], trainable), mode)
    return result


def check_steps(rows, updates, cfg):
    """Reconstruct warmup, cosine decay and validation cadence across all updates."""
    require(len(rows) == updates, "number of logged updates")
    warm = math.ceil(updates * cfg["warmup_fraction"])
    low, high = cfg["minimum_lr"], cfg["learning_rate"]
    validations = 0
    for step, row in enumerate(rows, 1):
        lr = high * step / warm if step <= warm else (
            low + (high - low) * math.cos(.5 * math.pi * (step - warm) / (updates - warm)) ** 2)
        require(row["step"] == step and math.isclose(lr, row["lr"], rel_tol=1e-12), step)
        due = step % cfg["validation_every"] == 0
        require(("validation_loss" in row) == due, step)
        validations += due
        keys = ["loss", "gradient_norm", "seconds"] + (["validation_loss"] if due else [])
        require(all(0 <= row[k] < math.inf for k in keys), step)
    return validations


def replay_sampler(seed, groups, samples):
    """Advance only the NumPy data sampler using the metadata in the public manifest."""
    rng = np.random.default_rng(seed + 1717)
    for _ in range(samples):
        settings = groups[sorted(groups)[rng.integers(len(groups))]]
        lengths = settings[sorted(settings)[rng.integers(len(settings))]]
        length = lengths[rng.integers(len(lengths))]
        stride = rng.integers(1, 9)
        rng.integers(length - 4 * stride)
    return rng.bit_generator.state


def check_sample_state(path, state):
    """Disassemble the archived PCG64 fields with https://docs.python.org/3/library/pickletools.html."""
    with zipfile.ZipFile(path) as archive:
        name, = [name for name in archive.namelist() if name.endswith("/data.pkl")]
        # Inspect literals in the original protocol-2 encoding. Do not execute pickle.
        ops = list(pickletools.genops(archive.read(name)))
    keys = [v for _, v, _ in ops]
    literals = [v for op, v, _ in ops[keys.index("sample_rng"):keys.index("torch_rng")]
                if op.name in {"LONG1", "BININT", "BININT1", "BININT2", "BINUNICODE"}]
    require(literals == ["sample_rng", "bit_generator", "PCG64", state["state"]["state"],
                         "inc", state["state"]["inc"], "has_uint32", state["has_uint32"],
                         "uinteger", state["uinteger"]], path.name)


def verified_bytes(path, expected):
    """Check the precise object against the corresponding published receipt."""
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, path.name)
    return data


def check_weights(root, run, entry, shared, params):
    """Use https://huggingface.co/docs/safetensors/api/numpy to inspect archived tensors."""
    status = entry["status"]
    init = read(REPORTS / "untrained/evaluation" / (run + ".json"))
    name = Path("runs") / run / "model.safetensors"
    original = load(verified_bytes(root / "untrained" / name, init["checkpoint_sha256"]))
    final = load(verified_bytes(root / name, entry["checkpoint_sha256"]))
    require(original.keys() == final.keys(), run)
    count = 0
    for key, value in original.items():
        other = final[key]
        require(value.shape == other.shape and value.dtype == other.dtype, key)
        require(np.isfinite(value).all() and np.isfinite(other).all(), key)
        # The stencil filters and the patch dimensions are registered buffers.
        if not key.startswith("derivatives.") and key != "tokenizer.patch_size":
            count += value.size
        if key.startswith("attention_blocks.reads."):
            query = key.endswith(".query")
            require(np.all(value == (0 if query else 1)), key)
            if status["mode"] == "uniform_block" or key.endswith("reads.0.query"):
                require(np.array_equal(value, other), key)
            elif query:
                require(np.any(other != 0), key)
        else:
            digest = (value.shape, value.dtype, hashlib.sha256(value.tobytes()).digest())
            require(shared.setdefault((status["seed"], key), digest) == digest, key)
    require(count == params[status["mode"]], run)


def verify(root=None, upstream=False):
    """Audit the fixed release. Missing local artifacts count as unchecked unless supplied."""
    frozen = read(REPORTS / "frozen_protocol.json")
    cfg, updates = frozen["config"], frozen["updates"]
    require(cfg == read(PROJECT / "configs/study.json"), "configuration")
    check_schedule(frozen)
    sources = read(PROJECT / "vendor/provenance.json")
    for row in sources:
        local = verified_bytes(PROJECT / row["path"], row["sha256"])
        if upstream:
            require(row["url"].startswith("https://raw.githubusercontent.com/"), row["path"])
            with urlopen(row["url"], timeout=30) as response:
                require(response.read() == local, row["path"])
    records = read(REPORTS / "data_manifest.json")["records"]
    test = [r for r in records if r["split"] == "test"]
    groups = {}
    for r in records:
        if r["split"] == "train":
            groups.setdefault(r["dataset"], {}).setdefault(r["parameter"], []).append(r["length"])
    runs = read(REPORTS / "training_completion.json")["runs"]
    samples = cfg["batch_size"] * updates
    params = check_parameters(frozen)
    if root:
        require(read(root / "frozen.json") == frozen, "local freeze")
        states = {s: replay_sampler(s, groups, samples) for s in cfg["seeds"]}
    shared, revisions = {}, Counter()
    traces = validations = 0
    for spec, entry in zip(frozen["order"], runs, strict=True):
        mode, seed, status = spec["mode"], spec["seed"], entry["status"]
        run = f"{mode}_seed{seed}"
        require(entry["run"] == run and all(status[k] == v for k, v in spec.items()), run)
        require(status["step"] == status["updates"] == updates and status["status"] == "complete", run)
        require(status["microbatch"] == frozen["microbatch"], run)
        revisions[status["commit"]] += 1
        for init in (False, True):
            traces += check_traces(cfg, test, mode, run, init, None)
        if mode == "block":
            for kind in ("uniform", "shuffle"):
                traces += check_traces(cfg, test, mode, run, False, kind)
        if root:
            folder = root / "runs" / run
            require(read(folder / "status.json") == status, run)
            verified_bytes(root / "frozen.json", status["freeze_sha256"])
            log = verified_bytes(folder / "metrics.jsonl", entry["metrics_sha256"])
            validations += check_steps([json.loads(line) for line in log.splitlines()], updates, cfg)
            check_sample_state(folder / "resume.pt", states[seed])
            check_weights(root, run, entry, shared, params)
    writers = cfg["layers"] * 2
    return dict(local_vendor_files=len(sources), upstream_compared=upstream,
                runs=len(runs), recorded_revisions=dict(revisions), updates_per_run=updates,
                examples_per_run=samples, parameters=params, single_source_parameters=2 * cfg["hidden_dim"],
                routing_traces=traces, site_records=traces * (writers + 1),
                final_sources={m: source_count(writers, m, cfg["block_size_sublayers"])
                               for m in ("block", "full")},
                private_records=dict(training_rows=len(runs) * updates, validation_rows=validations,
                                     checkpoints=2 * len(runs), matched_sampler_states=len(runs))
                if root else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Local archive with logs, weights and resume files")
    parser.add_argument("--upstream", action="store_true", help="Compare vendor files with pinned URLs")
    parser.add_argument("--output", type=Path, help="Also write the successful checks as JSON")
    args = parser.parse_args()
    result = json.dumps(verify(args.root, args.upstream), indent=2)
    print(result)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(result + "\n", encoding="utf-8", newline="\n")
