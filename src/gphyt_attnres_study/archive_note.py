"""Publish the December sensitivity check only with its matching archived study."""
import math

from .runtime import PROJECT, read_json


def archive_note(primary):
    """Reconcile the independent calculation before describing the fixed release."""
    audit = read_json(PROJECT / "results/seed-statistics.json")
    fields = read_json(PROJECT / "results/saved-fields.json")
    if not audit or not fields or primary.get("status") != "complete":
        return None
    for key, value in audit["primary"].items():
        expected = value if isinstance(value, list) else [value]
        observed = primary.get(key)
        actual = observed if isinstance(observed, list) else [observed]
        if len(actual) != len(expected) or not all(
            a is not None and math.isclose(a, b, rel_tol=1e-12) for a, b in zip(actual, expected)
        ):
            return None
    counts = fields["coverage"]
    cases, total = counts["all_captures"], counts["all_windows"]
    if total != audit["windows"] or cases != len(fields["cases"]):
        raise ValueError("Field and statistical reviews have incompatible coverage")
    targets = fields["targets"]
    fractions = [f"{targets[f'origin_{i}_velocity_fields_below_epsilon']}/"
                 f"{targets[f'origin_{i}_velocity_field_frames']}" for i in range(3)]
    later = audit["descriptive_only"]["origin_improvements"]["omit_first"]["combined"]
    return (
        f"Post hoc, the standardized velocity target had a spatial mean square below the NMSE "
        f"stabilizer in {fractions[0]} convection cases at the first start, {fractions[1]} at the "
        f"middle start and {fractions[2]} at the last. Each case is one velocity component at one "
        f"forecast step in one test trajectory. This makes the first start especially sensitive "
        f"to small absolute errors. Using just the two later starts on both datasets gives a "
        f"descriptive paired error reduction of {later:.2%}. The primary result retains all starts. "
        f"The review checked the aggregation of all {total:,} window records. Arrays allowed direct "
        f"rescoring for {cases} examples, including {counts['persistence_captures']} reconstructed "
        f"persistence examples and {counts['primary_captures']} of {counts['primary_windows']} primary windows."
    )
