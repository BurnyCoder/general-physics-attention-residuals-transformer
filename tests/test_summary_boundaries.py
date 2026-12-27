"""Use small synthetic estimates to catch cropped uncertainty and incorrect direction labels."""
import matplotlib.pyplot as plt
from gphyt_attnres_study import summary_figures


def test_paired_band_and_direction():
    """A wide interval or an error increase must stay readable and correctly labeled."""
    facts = {"primary": dict(effects=[.1, .2], improvement=-.16, improvement_ci95=[-.8, .45],
                             minimum_meaningful_improvement=.05, permutation_p=.5)}
    fig, axis = plt.subplots()
    try:
        summary_figures.paired_panel(axis, facts, 10)
        low, high = axis.get_ylim()
        assert low <= -80 and high >= 45
        headings = summary_figures.titles(facts)
        assert "higher" in headings["paired"]
        assert "descriptive" in headings["radiative"].lower()
    finally:
        plt.close(fig)
