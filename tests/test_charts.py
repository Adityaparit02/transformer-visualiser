"""Chart tests: every grid must be labelled with real tokens and captioned."""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from transformer_viz import charts
from transformer_viz.attention import causal_mask
from transformer_viz.theme import CATEGORICAL, DIVERGING_STEPS, SEQUENTIAL_STEPS

TOKENS = ["0:i", "1:love", "2:ai"]


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _texts(fig) -> list[str]:
    return [t.get_text() for t in fig.findobj(match=plt.Text)]


def test_heatmap_labels_both_axes_with_the_tokens() -> None:
    fig = charts.heatmap(
        np.arange(9, dtype=float).reshape(3, 3),
        TOKENS,
        TOKENS,
        "Attention weights",
        "Row = the token doing the looking.",
        xlabel="key",
        ylabel="query",
    )
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.get_xticklabels()] == TOKENS
    assert [t.get_text() for t in ax.get_yticklabels()] == TOKENS


def test_every_heatmap_carries_a_one_line_caption() -> None:
    caption = "Row = the token doing the looking, column = the token being looked at."
    fig = charts.heatmap(np.zeros((3, 3)), TOKENS, TOKENS, "t", caption)
    assert caption in _texts(fig)


def test_heatmap_renders_rectangular_and_non_square_grids() -> None:
    fig = charts.heatmap(np.zeros((2, 5)), TOKENS[:2], [f"s{i}" for i in range(5)], "t", "c")
    ax = fig.axes[0]
    assert len(ax.get_xticklabels()) == 5
    assert len(ax.get_yticklabels()) == 2


def test_masked_cells_are_drawn_as_blocked_not_as_small_weights() -> None:
    allow = causal_mask(3)
    fig = charts.heatmap(np.ones((3, 3)) * 0.5, TOKENS, TOKENS, "t", "c", allow=allow)
    image = fig.axes[0].images[0]
    assert np.ma.is_masked(image.get_array())
    # Masked (blocked) cells use the out-of-ramp grey, not the ramp's light end.
    cmap = image.get_cmap()
    assert tuple(cmap.get_bad())[:3] != tuple(cmap(0.0))[:3]


def test_mask_grid_is_two_state_and_legended() -> None:
    fig = charts.mask_grid(causal_mask(3), TOKENS, "The future is switched off.")
    texts = _texts(fig)
    assert "allowed" in texts and "blocked (future token)" in texts
    # One "1" or "0" in every cell.
    assert sum(t in {"0", "1"} for t in texts) == 9


def test_ranked_bars_labels_each_value_and_highlights_the_leader() -> None:
    fig = charts.ranked_bars(["a", "b", "c"], [0.5, 0.3, 0.2], "Next token", "caption")
    texts = _texts(fig)
    assert "0.500" in texts and "0.200" in texts
    bars = fig.axes[0].patches
    assert len(bars) == 3
    assert bars[0].get_facecolor() != bars[1].get_facecolor()


def test_positional_curves_plot_one_line_per_dimension() -> None:
    pe = np.random.default_rng(0).uniform(-1, 1, size=(5, 8))
    fig = charts.positional_curves(pe, [0, 1, 2], ["a", "b", "c", "d", "e"], "caption")
    assert len(fig.axes[0].lines) == 3
    assert all(line.get_linewidth() == 2 for line in fig.axes[0].lines)


def test_sentiment_meter_shows_the_score_and_the_threshold() -> None:
    fig = charts.sentiment_meter(0.731, "caption")
    texts = _texts(fig)
    assert "0.731" in texts
    assert any("threshold" in t for t in texts)


def test_sequential_ramp_is_monotonically_darker() -> None:
    def luminance(hex_colour: str) -> float:
        r, g, b = (int(hex_colour[i : i + 2], 16) for i in (1, 3, 5))
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    values = [luminance(c) for c in SEQUENTIAL_STEPS]
    assert all(a > b for a, b in zip(values, values[1:]))


def test_diverging_ramp_has_a_neutral_midpoint() -> None:
    middle = DIVERGING_STEPS[len(DIVERGING_STEPS) // 2]
    r, g, b = (int(middle[i : i + 2], 16) for i in (1, 3, 5))
    assert max(r, g, b) - min(r, g, b) < 10  # grey: no hue at the midpoint


def test_categorical_slots_are_fixed_and_never_cycled() -> None:
    assert charts.series_colour(0) == CATEGORICAL[0]
    with pytest.raises(IndexError):
        charts.series_colour(len(CATEGORICAL))
