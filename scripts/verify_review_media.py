"""Verify published media against the pre-review Git tree and public fields, with no model imports.

Run from the project root. Requires FFmpeg/ffprobe and Poppler pdfimages/pdftotext on PATH.
See reports/reviews/2026-12-29-media.md for the sampling grid and limitations.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import posixpath
import re
import subprocess
from xml.etree import ElementTree

import matplotlib
import numpy as np
from PIL import Image, ImageSequence

BASE = "64c049b5d388803328596eac21ac33eef05c2d7b"
SITE = Path("site")
GIFS = Path("reports/animations")
EVIDENCE = Path("results/review-media.json")


def require(ok, label):
    if not ok:
        raise ValueError(f"Media check failed: {label}")


def run(*args):
    return subprocess.check_output(args)


def original(path):
    return run("git", "show", f"{BASE}:{path}").decode("utf-8")


def current(path):
    return Path(path).read_text(encoding="utf-8")


def missing(before, after):
    return sorted((Counter(before) - Counter(after)).elements())


def visible(text):
    """Match the inline Markdown used by this README, excluding collapsed or commented media."""
    text = re.sub(r"<!--.*?-->|<details\b.*?</details>", "", text, flags=re.I | re.S)
    return re.findall(r"!\[[^\]]+\]\(([^)]+)\)", text)


def tex_figures(read):
    """Follow input commands from the actual manuscript in paper/, ignoring commented lines."""
    figures = []

    def visit(path):
        source = re.sub(r"(?<!\\)%[^\n]*", "", read(path))
        for command, name in re.findall(r"\\(input|includegraphics)(?:\[[^\]]*\])?\{([^}]+)\}", source):
            target = posixpath.normpath(f"paper/{name}")
            if command == "input":
                visit(target if target.endswith(".tex") else target + ".tex")
            else:
                figures.append(target)

    visit("paper/main.tex")
    return figures


def references(read):
    """Keep separate inventories so moving a README figure to another surface cannot hide a loss."""
    md, html = read("README.md"), read("site/index.html")
    study = json.loads(read("site/data/study.json"))
    site = ["site/data/study.json"]
    for href in re.findall(r'(?:src|href)="([^"]+)"', html):
        if href.startswith("#"):
            require(f'id="{href[1:]}"' in html, href)
        elif "://" not in href:
            site.append("site/" + href)
    for name in ("rollouts", "initialization_images", "animations"):
        for record in study[name]:
            site.extend("site/" + record[k] for k in ("file", "poster") if k in record)
    site.extend("site/" + study[k] for k in ("comparison_image", "control_image"))
    links = re.findall(r"(?<!!)\[[^\]]+\]\(([^)]+)\)", md)
    media = {link for link in links if "://" not in link and
             (link.endswith((".pdf", ".gif", ".mp4", ".png", ".svg")) or link == "reports/videos")}
    return dict(readme_images=visible(md), readme_media_links=sorted(media), paper=tex_figures(read),
                site=sorted(site))


def git_inventory():
    """Compare Git blob IDs after normalizing checkout line endings in text assets only."""
    lines = run("git", "ls-tree", "-r", BASE).decode().splitlines()
    inventory, changed = [], []
    for line in lines:
        meta, name = line.split("\t")
        path = Path(name)
        if path.suffix not in {".pdf", ".gif", ".mp4", ".png", ".svg"} and not name.startswith("site/"):
            continue
        data = path.read_bytes()
        if path.suffix in {".svg", ".js", ".css", ".json", ".html"}:
            data = data.replace(b"\r\n", b"\n")
        # https://git-scm.com/book/en/v2/Git-Internals-Git-Objects
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != meta.split()[-1]:
            changed.append(name)
        inventory.append(name)
        if path.suffix == ".png":
            with Image.open(path) as image:
                image.load()
                require(any(lo != hi for lo, hi in image.convert("RGB").getextrema()), name)
        if path.suffix == ".svg":
            require(ElementTree.fromstring(data).tag.endswith("}svg"), name)
    return dict(retained=len(inventory), extensions=dict(Counter(Path(f).suffix for f in inventory)),
                changed=changed, videos=[f for f in inventory if f.endswith(".mp4")])


def pdf_rasters(path):
    """Poppler lists raster dimensions separately from optional transparency masks."""
    listing = run("pdfimages", "-list", path).decode()
    return [(int(w), int(h)) for w, h in re.findall(r"\bimage\s+(\d+)\s+(\d+)", listing)]


def paper_check(paths):
    """Cross-check compiled caption numbers and raster sizes including the architecture PNG."""
    captions = re.findall(rb"Figure\s+(\d+):", run("pdftotext", "-layout", "paper/main.pdf", "-"))
    require(sorted(map(int, captions)) == list(range(1, len(paths)+1)), "compiled caption numbers")
    rasters = []
    for path in paths:
        if path.endswith(".pdf"):
            rasters.extend(pdf_rasters(path))
        else:
            with Image.open(path) as image:
                rasters.append(image.size)
    require(Counter(rasters) == Counter(pdf_rasters("paper/main.pdf")), "paper image dimensions")
    return dict(numbered_figures=len(captions), matching_raster_dimensions=len(rasters))


def copies(paths):
    """Require each site's static visual to match its source exactly."""
    count = 0
    for name in paths:
        path = Path(name)
        if path.suffix not in {".png", ".pdf", ".svg", ".gif"}:
            continue
        source = {"paper.pdf": Path("paper/main.pdf"), "architecture.svg": Path("assets/architecture.svg")}
        folder = GIFS if "animations" in path.parts else Path("reports/figures")
        require(path.read_bytes() == source.get(path.name, folder/path.name).read_bytes(), name)
        count += 1
    return count


def outside(truth, prediction):
    """Legacy MP4s use a single target-derived scale over all forecast steps."""
    require(truth.shape == prediction.shape and np.isfinite([truth, prediction]).all(), "field values")
    return int(np.count_nonzero((prediction < truth.min()) | (prediction > truth.max())))


def colors(values, lo, hi):
    return matplotlib.colormaps["viridis"]((values-lo)/(hi-lo), bytes=True)[..., :3].astype(np.int16)


def worst_frame(actual, expected):
    """Maximum over frames of mean absolute 8-bit RGB channel error."""
    return round(float(np.abs(actual.astype(np.int16)-expected).mean(axis=(1, 2, 3)).max()), 5)


def video(path, truth, prediction):
    # Explicit software decode. https://ffmpeg.org/ffmpeg.html#Advanced-Video-options
    info = json.loads(run("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams",
                          "-of", "json", path))["streams"][0]
    require((info["width"], info["height"], info["avg_frame_rate"]) == (384, 384, "6/1"), path)
    raw = run("ffmpeg", "-v", "error", "-xerror", "-hwaccel", "none", "-i", path,
              "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-")
    frames = np.frombuffer(raw, dtype=np.uint8).reshape((24, 384, 384, 3))
    # Sample the center of each replicated 3x3 cell, with array x down and y right.
    target = colors(np.concatenate((truth, prediction), axis=2), truth.min(), truth.max())
    delta = worst_frame(frames[:, 1::3, 1::3], target)
    require(delta < 8, f"{path} frame mismatch {delta}")
    return dict(frames=len(frames), fps=6, max_frame_rgb_mae=delta, prediction_cells=prediction.size,
                outside_truth_range=outside(truth, prediction))


def gif(entry, fields):
    """Sample all public panels in each fixed 1200x650 layout, after GIF compositing."""
    path = GIFS / entry["file"]
    require(hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], path)
    with Image.open(path) as im:
        require(im.size == (1200, 650) and im.info["loop"] == entry["loop"] == 0, path)
        frames = []
        for f in ImageSequence.Iterator(im):
            require(f.info["duration"] == entry["duration_ms"] == 200, path)
            frames.append(np.asarray(f.convert("RGB")))
    require(len({hashlib.sha256(f).digest() for f in frames}) == len(frames) == entry["frames"] == 24, path)
    with Image.open(path.with_suffix(".png")) as poster:
        diff = worst_frame(np.array(frames[:1]), np.asarray(poster.convert("RGB"))[None])
        require(diff < 1, f"{path} first-frame poster")
    frames = np.array(frames)
    errors = {}
    dataset = entry["dataset"]
    runs = [f"block_seed0_{dataset}", *(Path(k).stem for k in entry["sources"])]
    require(len(runs) == len(entry["panels"]) == 6, path)
    for panel, name in enumerate(runs):
        if name not in fields:
            continue  # Some forecasts are available only in the private archive.
        values = fields[name][int(panel > 0)]
        lo, hi = entry["vmin"], entry["vmax"]
        require(lo-1e-5 <= values.min() and values.max() <= hi+1e-5, f"{path} range")
        # Measure panel bounds from the original stills. Avoid overlaid axes at panel edges.
        x = 52 + 400*(panel % 3) + ((np.arange(2, 126)+.5)*332/128).astype(int)
        y = 91 + 250*(panel // 3) + ((63.5-np.arange(2, 62))*166/64).astype(int)
        target = colors(values.transpose(0, 2, 1)[:, 2:-2, 2:-2], lo, hi)
        key = name if panel else "truth"
        errors[key] = worst_frame(frames[:, y[:, None], x], target)
        require(errors[key] < 2, f"{path} panel {key}")
    require(len(errors) == {"trained": 5, "initialized": 1, "interventions": 3}[entry["group"]], path)
    return dict(distinct_frames=len(frames), duration_ms=200, poster_rgb_mae=diff,
                range=[lo, hi], max_frame_rgb_mae=errors)


def chart_check(study):
    """Use tick positions measured in the two revised PNGs as independent calibrations."""
    data = json.loads(current("reports/primary_analysis.json"))
    require(data == study["primary"], "site primary")
    with Image.open("reports/figures/paired_effects.png") as im:
        effect = np.array(im.convert("RGB"), dtype=int)
    for seed, value in enumerate(data["effects"]):
        x, y = round(164+145.5*seed), round(553-1380*(1-np.exp(value)))
        require(tuple(effect[y, x]) == (31, 119, 180), f"paired effect {seed}")
    for value in [data["improvement"], *data["improvement_ci95"]]:
        y = round(553-1380*value)
        # Test away from the stem so only a cap or the diamond can pass.
        require(effect[y-2:y+3, 1173:1176].min() == 0, "pooled effect")

    with Image.open("reports/figures/learning_curves.png") as im:
        loss = np.array(im.convert("RGB"), dtype=int)
    palette = [list(bytes.fromhex(c)) for c in ("135B99","C34B18","00796C","813BB5","9E285F","897325")]
    hits = {}
    for name, rows in study["curves"].items():
        mode, seed = name.rsplit("_seed", 1)
        row, col = divmod(["standard", "block", "full", "uniform_block"].index(mode), 2)
        require([v["step"] for v in rows] == [*range(50, 3175, 50), 3175], name)
        hits[name] = 0
        for update in rows:
            x = round(225+802*col+.224*update["step"])
            y = round(448+450*row-196*np.log(update["loss"]/.2)/np.log(1.5))
            delta = np.abs(loss[y-4:y+5, x-4:x+5]-palette[int(seed)])
            hits[name] += int(delta.max(axis=-1).min() < 25)
        # A marker can be hidden behind another line. Report the actual coverage per run.
        require(hits[name] >= .9*len(rows), f"loss plot {name}")
    require(len(hits) == 18, "loss plot coverage")
    return dict(paired_seeds=len(data["effects"]), bins_per_run=len(rows), nearby_seed_color=hits)


def audit():
    before, after = references(original), references(current)
    for key in before:
        lost = missing(before[key], after[key])
        require(not lost, f"{key} lost {lost}")
        for path in after[key]:
            require(Path(path).exists(), path)
    diagrams = [read("README.md").count(chr(96)*3 + "mermaid") for read in (original, current)]
    require(diagrams[0] <= diagrams[1], "Mermaid diagrams")
    inventory = git_inventory()
    study = json.loads((SITE/"data/study.json").read_bytes())
    fields = {}
    for item in study["rollouts"]:
        record = json.loads((SITE/item["file"]).read_bytes())
        arrays = [np.array(record[k]) for k in ("truth", "prediction")]
        require(record["field"] == item["field"] and record["visual_decimal_places"] == 5, item["name"])
        require(all(a.shape == (24, 128, 64) and np.isfinite(a).all() for a in arrays), item["name"])
        fields[item["name"]] = arrays
    require(len(fields) == 8, "public rollouts")
    for dataset in study["datasets"]:
        truths = [pair[0] for k, pair in fields.items() if k.endswith("_"+dataset)]
        require(len(truths) == 4 and all(np.array_equal(t, truths[0]) for t in truths), dataset)
    entries = json.loads((GIFS/"manifest.json").read_bytes())["entries"]
    for e in entries:
        require(dict(e, file="animations/"+e["file"], poster="animations/"+e["file"].replace(".gif", ".png"))
                in study["animations"], e["file"])
    require(len(entries) == len(study["animations"]) == 6, "GIF inventory")
    return dict(base=BASE, inventory=inventory, references=after, revised_charts=chart_check(study),
                original_counts={k: len(v) for k, v in before.items()}, mermaid_before_after=diagrams,
                identical_site_copies=copies(after["site"]), compiled_pdf=paper_check(after["paper"]),
                gifs={e["file"]: gif(e, fields) for e in entries},
                mp4={n: video(n, *fields[Path(n).stem]) for n in inventory["videos"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help=f"Replace {EVIDENCE} with the current check")
    args = parser.parse_args()
    result = audit()
    if args.write:
        EVIDENCE.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({key: result[key] for key in ("inventory", "compiled_pdf", "identical_site_copies")}))
