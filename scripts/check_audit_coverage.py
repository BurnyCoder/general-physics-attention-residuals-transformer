"""List the original study files and verify preservation against the pre-audit commit.

Run from the root of a checkout with the original history. This checks inventory and links.
Scientific coverage is recorded separately in reports/reviews/independent-study.md.
Git tree format: https://git-scm.com/docs/git-ls-tree
"""
import csv
import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from urllib.parse import unquote

BASE = "a4f6701c495aba5f7e592ce91c15c689f26290ba"
OUTPUT = Path("reports/reviews/coverage.csv")


def git(*args):
    """Use Git object identities so Windows newline conversion does not affect the baseline."""
    return subprocess.check_output(["git", *args]).decode("utf-8")


def coverage(path):
    """Name the type of check, without inferring validity from the presence of a file."""
    name = path.as_posix()
    if name.startswith(("reports/reviews/2026-12-09-", "scripts/audit_", "docs/review.md", "reports/architecture-audit", "reports/final_metric_audit")) or path.name in {
        "final-verification.md", "plan_completion_recheck.json", "release_artifacts.json", "public_deployment.json"
    } or path.name.endswith("_verification.json"):
        return "prior review or historical receipt retained separately"
    if name.startswith("vendor/"):
        return "upstream provenance"
    if name.startswith(("reports/evaluation/", "reports/untrained/evaluation/")) or path.suffix == ".csv":
        return "numerical reconstruction"
    if name.startswith(("reports/experiments/", "reports/untrained/runs/")):
        return "run metadata and measured scores"
    if name.startswith("assets/") or path.suffix in {".gif", ".mp4", ".png", ".svg"}:
        return "visual comparison or historical screenshot"
    if name in {"uv.lock", "site/plotly.min.js"}:
        return "dependency identity only"
    if name.startswith("site/"):
        return "viewer, exported data and paper"
    if name.startswith(("src/", "tests/", "scripts/")):
        return "implementation or test scope, see execution exclusions"
    if path.suffix in {".md", ".tex", ".pdf"}:
        return "documentation, methods or rendered publication"
    return "configuration, manifest or recorded artifact"


def check_links(files):
    """Check repository-relative Markdown paths, leaving historical review text untouched."""
    count = 0
    for path in files:
        if path.suffix != ".md" or coverage(path).startswith("prior review"):
            continue
        for href in re.findall(r"\]\(([^)\s]+)\)", path.read_text(encoding="utf-8")):
            target, _, anchor = unquote(href).partition("#")
            if not target.startswith(("https:", "http:", "mailto:")):
                page = path.parent / target if target else path
                if not page.exists():
                    raise ValueError(f"{path} has a missing destination: {target}")
                if anchor and page.suffix == ".md":
                    # The local fragments in this study use plain ASCII headings.
                    headings = re.findall(r"^#+ (.+)$", page.read_text(encoding="utf-8"), re.MULTILINE)
                    if anchor not in {re.sub(r"[^a-z0-9 -]", "", h.lower()).replace(" ", "-") for h in headings}:
                        raise ValueError(f"{path} has a missing section: {href}")
                count += 1
    return count


def inventory():
    """Keep the original file list, every README visual, and the original measurements."""
    records = []
    changed = set(git("diff", "--name-only", BASE).splitlines())
    for entry in git("ls-tree", "-r", BASE).splitlines():
        metadata, name = entry.split("\t", 1)
        path = Path(name)
        if not path.is_file():
            raise FileNotFoundError(name)
        scope = coverage(path)
        if scope.startswith("prior review"):
            status = "excluded as evidence"
        elif name in changed:
            status = "revised"
        elif scope == "dependency identity only" or path.name == "verify_cuda_interventions.py":
            status = "partial"
        else:
            status = "retained"
        records.append((name, metadata.split()[-1], scope, status))
    images = r"!\[[^\]]*\]\(([^)]+)\)"
    original = git("show", BASE + ":README.md")
    current = Path("README.md").read_text(encoding="utf-8")
    lost = Counter(re.findall(images, original)) - Counter(re.findall(images, current))
    if lost or current.count("```mermaid") < original.count("```mermaid"):
        raise ValueError(f"README visuals lost: {lost}")
    # Check manuscript figure references separately from file retention.
    figures = r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}"
    sources = git("ls-tree", "-r", "--name-only", BASE, "--", "paper").splitlines()
    before, after = Counter(), Counter()
    for source in (s for s in sources if s.endswith(".tex")):
        before.update(re.findall(figures, git("show", BASE + ":" + source)))
        after.update(re.findall(figures, Path(source).read_text(encoding="utf-8")))
    if before - after or any(not (Path("paper") / f).is_file() for f in after):
        raise ValueError(f"Missing manuscript graphics: {before - after}")
    protected = ("reports/evaluation", "reports/untrained/evaluation", "reports/gpu_budget.json",
                 "reports/data_manifest.json", "reports/frozen_protocol.json", "reports/primary_analysis.json",
                 "reports/animations/*.gif", "site/animations/*.gif", "reports/videos/*.mp4", "vendor")
    if changed := git("diff", "--name-only", BASE, "--", *protected):
        raise ValueError(f"Original evidence or media changed: {changed}")
    if Path("site/paper.pdf").read_bytes() != Path("paper/main.pdf").read_bytes():
        raise ValueError("The paper differs from the static viewer copy")
    primary = json.loads(Path("reports/primary_analysis.json").read_text(encoding="utf-8"))
    exported = json.loads(Path("site/data/study.json").read_text(encoding="utf-8"))
    summary = Path("reports/summary.md").read_text(encoding="utf-8")
    if exported["primary"] != primary or json.loads(summary.split("```json")[1].split("```")[0]) != primary:
        raise ValueError("The embedded primary record differs from its archived source")
    files = [Path(name) for name in git("ls-files", "*.md").splitlines()]
    print(len(records), "original files,", len(re.findall(images, current)), "README images,",
          sum(after.values()), "manuscript graphics,", check_links(files), "relative Markdown links")
    with OUTPUT.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["path", "original_git_blob", "review_scope", "status"])
        writer.writerows(records)
    print(dict(Counter(row[-1] for row in records)))


if __name__ == "__main__":
    inventory()
