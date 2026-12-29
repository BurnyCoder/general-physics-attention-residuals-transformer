"""Use small in-memory counterexamples so these tests never touch experimental data."""

import numpy as np
import pytest

from scripts.verify_review_media import missing, outside, visible, tex_figures


def test_hidden_images_do_not_count_towards_preservation():
    original = "![A](a.gif)\n![B](b.png)\n[paper](main.pdf)"
    hidden = "![A](a.gif)\n<details>\n![B](b.png)\n</details>\n<!-- ![B](b.png) -->"
    assert missing(visible(original), visible(hidden)) == ["b.png"]
    assert missing(visible(original), visible(original + "\n![Extra](c.png)")) == []


def test_tex_follows_only_reachable_includes():
    files = {"paper/main.tex": "% \\input{old}\n\\input{fig.tex}",
             "paper/fig.tex": r"\includegraphics[width=\linewidth]{../reports/f.pdf}"}
    assert tex_figures(files.__getitem__) == ["reports/f.pdf"]


def test_target_limits_are_global_and_endpoints_are_inclusive():
    truth = np.array([[-1, 0], [1, 2]])
    assert outside(truth, np.array([[-2, 2], [-1, 3]])) == 2
    with pytest.raises(ValueError):
        outside(truth, np.array([[0, np.nan], [1, 1]]))
