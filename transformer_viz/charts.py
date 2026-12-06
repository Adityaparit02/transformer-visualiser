"""Matplotlib figures for every step of the forward pass.

Every chart here follows one set of rules so the app reads as a single system:

* **Magnitude** (attention weights, probabilities, |values|) uses the single-hue
  blue ramp, light -> dark.  **Signed** values (embeddings, Q/K/V, raw scores)
  use the blue <-> red diverging ramp with a neutral grey midpoint, centred on
  zero so "no signal" reads as nothing.
* Every attention/score grid is labelled with the **actual tokens on both axes**
  -- rows are the query (the token doing the looking), columns the key (the
  token being looked at).
* Every figure carries a **one-line plain-English caption** saying what the
  viewer is looking at.
* Cells the mask switched off are drawn in a flat grey that is deliberately
  outside the ramp, so "blocked" never looks like "a small weight".
* Gridlines and axes are hairline and recessive; the data is the only loud thing.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from .theme import (
    BASELINE,
    BLOCKED,
    GRIDLINE,
    INK_PRIMARY,
    INK_SECONDARY,
    SURFACE,
    diverging_cmap,
    sequential_cmap,
    series_colour,
)

FONT_STACK: List[str] = ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"]


def apply_rc() -> None:
    """Set the matplotlib defaults every figure in the app inherits."""
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "sans-serif",
            "font.sans-serif": FONT_STACK,
            "text.color": INK_PRIMARY,
            "axes.labelcolor": INK_SECONDARY,
            "axes.edgecolor": BASELINE,
            "axes.linewidth": 0.8,
            "axes.titlecolor": INK_PRIMARY,
            "axes.grid": False,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "grid.color": GRIDLINE,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "legend.frameon": False,
        }
    )


apply_rc()


def _caption(fig: Figure, text: str) -> None:
    """Write the one-line plain-English caption under a figure."""
    fig.text(
        0.0,
        -0.02,
        text,
        ha="left",
        va="top",
        fontsize=9,
        color=INK_SECONDARY,
        wrap=True,
    )


def _dim_labels(n: int, prefix: str = "d") -> List[str]:
    """Short labels for embedding dimensions, e.g. ``d0 d1 d2``."""
    return [f"{prefix}{i}" for i in range(n)]


def _annotate(ax, matrix: np.ndarray, fmt: str, threshold: float) -> None:
    """Write each cell's value in the cell, in ink that stays legible."""
    rows, cols = matrix.shape
    for i in range(rows):
        for j in range(cols):
            value = matrix[i, j]
            if np.ma.is_masked(value):
                ax.text(
                    j,
                    i,
                    "x",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=INK_SECONDARY,
                )
                continue
            dark = abs(float(value)) > threshold
            ax.text(
                j,
                i,
                format(float(value), fmt),
                ha="center",
                va="center",
                fontsize=8,
                color=SURFACE if dark else INK_PRIMARY,
            )


def heatmap(
    matrix: np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    title: str,
    caption: str,
    *,
    diverging: bool = False,
    allow: Optional[np.ndarray] = None,
    xlabel: str = "",
    ylabel: str = "",
    colorbar_label: str = "",
    annotate: Optional[bool] = None,
    fmt: str = "0.2f",
    cell: float = 0.52,
) -> Figure:
    """Draw a labelled grid: rows and columns both carry their real names.

    Args:
        matrix: the ``(rows, cols)`` values to draw.
        row_labels: one label per row (tokens, or dimension names).
        col_labels: one label per column.
        title: the chart title.
        caption: one plain-English line saying what the viewer is looking at.
        diverging: ``True`` for signed values (centres the ramp on zero),
            ``False`` for magnitudes in ``[0, max]``.
        allow: boolean grid; ``False`` cells are drawn in the flat "blocked"
            grey instead of a ramp colour.
        xlabel: label under the columns.
        ylabel: label beside the rows.
        colorbar_label: label on the scale legend.
        annotate: write values in cells; ``None`` means "only if it fits".
        fmt: format string for the in-cell values.
        cell: inches per cell, used to size the figure.

    Returns:
        The figure, ready for ``st.pyplot``.
    """
    data = np.asarray(matrix, dtype=float)
    if allow is not None:
        data = np.ma.masked_array(data, mask=~np.asarray(allow, dtype=bool))

    rows, cols = data.shape
    if annotate is None:
        annotate = rows <= 12 and cols <= 12

    width = max(3.2, 1.9 + cell * cols)
    height = max(2.4, 1.5 + cell * rows)
    fig, ax = plt.subplots(figsize=(width, height))

    if diverging:
        limit = float(np.max(np.abs(data))) or 1.0
        image = ax.imshow(
            data, cmap=diverging_cmap(), vmin=-limit, vmax=limit, aspect="auto"
        )
        threshold = 0.65 * limit
    else:
        top = float(np.max(data)) or 1.0
        image = ax.imshow(data, cmap=sequential_cmap(), vmin=0.0, vmax=top, aspect="auto")
        threshold = 0.55 * top

    ax.set_xticks(range(cols), labels=list(col_labels), rotation=45, ha="right")
    ax.set_yticks(range(rows), labels=list(row_labels))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", pad=10)

    # 2px of surface between cells: the gap separates them, not a border.
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    bar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.03)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8, length=0, colors=INK_SECONDARY)
    if colorbar_label:
        bar.set_label(colorbar_label, fontsize=8, color=INK_SECONDARY)

    if annotate:
        _annotate(ax, data, fmt, threshold)

    fig.tight_layout()
    _caption(fig, caption)
    return fig


def mask_grid(allow: np.ndarray, tokens: Sequence[str], caption: str) -> Figure:
    """Draw the causal mask itself: which positions each position may read.

    Allowed cells are the one accent colour, blocked cells the flat grey -- a
    two-state picture, so it is never mistaken for a magnitude.
    """
    allow = np.asarray(allow, dtype=bool)
    rows, cols = allow.shape
    width = max(3.2, 1.9 + 0.52 * cols)
    height = max(2.4, 1.5 + 0.52 * rows)
    fig, ax = plt.subplots(figsize=(width, height))

    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    ax.imshow(
        allow.astype(int),
        cmap=ListedColormap([BLOCKED, series_colour(0)]),
        vmin=0,
        vmax=1,
        aspect="auto",
    )
    for i in range(rows):
        for j in range(cols):
            ax.text(
                j,
                i,
                "1" if allow[i, j] else "0",
                ha="center",
                va="center",
                fontsize=8,
                color=SURFACE if allow[i, j] else INK_SECONDARY,
            )

    ax.set_xticks(range(cols), labels=list(tokens), rotation=45, ha="right")
    ax.set_yticks(range(rows), labels=list(tokens))
    ax.set_xlabel("key position (token being looked at)")
    ax.set_ylabel("query position (token doing the looking)")
    ax.set_title("Causal mask: 1 = allowed, 0 = blocked", loc="left", pad=30)
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    # The legend sits above the grid: below it, it collides with the x-axis label.
    ax.legend(
        handles=[
            Patch(facecolor=series_colour(0), label="allowed"),
            Patch(facecolor=BLOCKED, label="blocked (future token)"),
        ],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=2,
        fontsize=8,
    )
    fig.tight_layout()
    _caption(fig, caption)
    return fig


def ranked_bars(
    labels: Sequence[str],
    values: Sequence[float],
    title: str,
    caption: str,
    *,
    xlabel: str = "probability",
    highlight: int = 0,
    value_fmt: str = "0.3f",
) -> Figure:
    """Horizontal ranked bars for a probability distribution.

    One series, so one colour; the leader is the accent and the rest recede,
    because the story is "which token wins", not eight identities.
    """
    values = np.asarray(list(values), dtype=float)
    labels = list(labels)
    n = len(labels)
    fig, ax = plt.subplots(figsize=(6.2, max(2.2, 0.42 * n + 1.1)))

    y = np.arange(n)[::-1]
    colours = [
        series_colour(0) if i == highlight else GRIDLINE for i in range(n)
    ]
    ax.barh(y, values, height=0.6, color=colours)
    for i, (pos, value) in enumerate(zip(y, values)):
        ax.text(
            value + max(values) * 0.02,
            pos,
            format(float(value), value_fmt),
            va="center",
            fontsize=9,
            color=INK_PRIMARY if i == highlight else INK_SECONDARY,
        )

    ax.set_yticks(y, labels=labels)
    ax.set_xlabel(xlabel)
    ax.set_xlim(0, float(max(values)) * 1.22 if max(values) else 1.0)
    ax.set_title(title, loc="left", pad=10)
    ax.xaxis.grid(True, color=GRIDLINE, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(length=0)
    fig.tight_layout()
    _caption(fig, caption)
    return fig


def positional_curves(
    pe: np.ndarray,
    dims: Sequence[int],
    tokens: Sequence[str],
    caption: str,
) -> Figure:
    """Plot a few positional-encoding dimensions against position.

    Each dimension is its own sine or cosine of a different wavelength; the
    slow ones separate far-apart positions, the fast ones adjacent ones.
    """
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    positions = np.arange(pe.shape[0])
    for slot, dim in enumerate(dims):
        ax.plot(
            positions,
            pe[:, dim],
            linewidth=2,
            solid_capstyle="round",
            solid_joinstyle="round",
            color=series_colour(slot),
            marker="o",
            markersize=5,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
            label=f"dim {dim} ({'sin' if dim % 2 == 0 else 'cos'})",
        )
    ax.set_xticks(positions, labels=[f"{i}\n{t}" for i, t in enumerate(tokens)])
    ax.set_ylabel("encoding value")
    ax.set_xlabel("position in the sentence")
    ax.set_ylim(-1.25, 1.25)
    ax.set_title("Positional encoding, one line per dimension", loc="left", pad=10)
    ax.yaxis.grid(True, color=GRIDLINE, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(BASELINE)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(length=0)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.28), ncol=4, fontsize=8)
    fig.tight_layout()
    _caption(fig, caption)
    return fig


def sentiment_meter(score: float, caption: str) -> Figure:
    """A single-value meter for the encoder-only classifier's sigmoid output."""
    fig, ax = plt.subplots(figsize=(6.2, 1.5))
    ax.barh([0], [1.0], height=0.42, color=GRIDLINE)
    ax.barh([0], [score], height=0.42, color=series_colour(0))
    ax.axvline(0.5, color=BASELINE, linewidth=0.8)
    ax.text(
        0.5,
        0.42,
        "decision threshold 0.50",
        ha="center",
        va="bottom",
        fontsize=8,
        color=INK_SECONDARY,
    )
    ax.text(
        min(score + 0.015, 0.93),
        0,
        f"{score:0.3f}",
        va="center",
        fontsize=11,
        color=INK_PRIMARY,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, 0.9)
    ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("sigmoid(logit) -- 0 = Negative, 1 = Positive")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(length=0)
    fig.tight_layout()
    _caption(fig, caption)
    return fig
