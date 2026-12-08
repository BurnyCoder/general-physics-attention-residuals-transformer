"""Global: torch-free Markdown helpers shared by every generated report surface.

Local: one table renderer and one bounded-block replacer, so README, run reports, and summaries cannot drift.
Sources: https://spec.commonmark.org/0.31.2/#tables-extension- (GFM tables) and https://spec.commonmark.org/0.31.2/#html-blocks.
"""
import pandas as pd  # Local: pandas missing-value semantics, unchanged from the original renderer; https://pandas.pydata.org/docs/reference/api/pandas.isna.html.


def markdown_table(frame):
    """Local: format small tables with standard strings; global: preserve the frozen environment and undefined outcomes."""
    rows = [frame.columns.tolist(), ["---"] * len(frame.columns), *frame.values.tolist()]  # Local: CommonMark header and separator precede measured rows.
    lines = []  # Local: one shared renderer serves compact and per-run reports without optional dependencies.
    for row in rows:
        cells = ["undefined" if pd.isna(value) else f"{value:.8g}" if isinstance(value, float) else str(value) for value in row]  # Global: absent measurements cannot become finite zeros.
        lines.append("| " + " | ".join(value.replace("|", "\\|").replace("\n", " ") for value in cells) + " |")  # Local: literal cell separators cannot corrupt the table's columns.
    return "\n".join(lines)  # Local: the caller controls document-level spacing.


def replace_block(text, name, markdown):
    """Local: rewrite the text between `<!-- name:start -->` and `<!-- name:end -->`; global: prose outside stays byte-identical."""
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"  # Local: HTML comments are invisible on GitHub yet survive Markdown rendering.
    if start not in text:
        raise ValueError(f"Missing generated-block marker {start}")  # Global: a deleted marker cannot silently drop generated results.
    before, remainder = text.split(start, 1)  # Local: retain everything preceding the managed block verbatim.
    if end not in remainder:
        raise ValueError(f"Missing generated-block marker {end}")  # Global: refuse to truncate an unterminated block.
    _, after = remainder.split(end, 1)  # Local: discard only the previous generated content.
    return before + start + "\n\n" + markdown + "\n" + end + after  # Local: same spacing convention as the original initialization block.
