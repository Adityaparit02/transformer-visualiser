"""Colour and typography tokens for every chart in the app.

The values come from a validated design-system palette: the categorical slots
pass the adjacent-pair colour-vision-deficiency and normal-vision separation
gates, and the sequential ramp is a single hue stepped light -> dark.  Nothing
here is decorative -- each constant is bound to one *job* (identity, magnitude,
state, chrome) and is used only for that job.
"""

from __future__ import annotations

from typing import Final, List

from matplotlib.colors import LinearSegmentedColormap

# --- chart surfaces and ink -------------------------------------------------
SURFACE: Final[str] = "#ffffff"
PAGE: Final[str] = "#f9f9f9"
INK_PRIMARY: Final[str] = "#191919"
INK_SECONDARY: Final[str] = "#666666"
GRIDLINE: Final[str] = "#e7e7e7"
BASELINE: Final[str] = "#c2c2c2"

# --- categorical slots, in fixed order (identity, never magnitude) ----------
CATEGORICAL: Final[List[str]] = [
    "#257de0",  # 1 blue
    "#f47230",  # 2 orange
    "#00b894",  # 3 aqua
    "#f2a600",  # 4 yellow
    "#ee7fac",  # 5 magenta
    "#008a17",  # 6 green
    "#6a4ce2",  # 7 violet
    "#ec4647",  # 8 red
]

# --- sequential ramp: one hue, light -> dark (magnitude) --------------------
SEQUENTIAL_STEPS: Final[List[str]] = [
    "#cce3fd",
    "#b6d5f8",
    "#9dc8f7",
    "#84b9f3",
    "#6aabf1",
    "#519ced",
    "#338ced",
    "#257de0",
    "#2370cd",
    "#1b64be",
    "#1757ac",
    "#0f4a96",
    "#0e3d7e",
]

# --- diverging pair: warm/cool poles with a neutral grey midpoint -----------
DIVERGING_STEPS: Final[List[str]] = [
    "#0e3d7e",
    "#1b64be",
    "#338ced",
    "#9dc8f7",
    "#efefef",  # neutral midpoint: reads as "nothing"
    "#f6a3a3",
    "#ec4647",
    "#c42a2b",
    "#8f1d1e",
]

#: Colour of a cell the attention mask switched off.  Deliberately outside the
#: sequential ramp so "blocked" never looks like "a small weight".
BLOCKED: Final[str] = "#e7e7e7"


def sequential_cmap() -> LinearSegmentedColormap:
    """Return the single-hue light -> dark ramp used for every magnitude grid."""
    cmap = LinearSegmentedColormap.from_list("tv_sequential", SEQUENTIAL_STEPS)
    return cmap.with_extremes(bad=BLOCKED)


def diverging_cmap() -> LinearSegmentedColormap:
    """Return the blue <-> red ramp used for signed values (raw scores, weights)."""
    cmap = LinearSegmentedColormap.from_list("tv_diverging", DIVERGING_STEPS)
    return cmap.with_extremes(bad=BLOCKED)


def series_colour(index: int) -> str:
    """Return the categorical slot for ``index``, in fixed order, never cycled.

    Args:
        index: zero-based series index.

    Returns:
        A hex colour string.

    Raises:
        IndexError: if more than eight series are requested -- past eight, the
            caller must fold the tail into "other" or use small multiples.
    """
    if index >= len(CATEGORICAL):
        raise IndexError(
            "no ninth categorical slot: fold the tail into 'other' or facet "
            "into small multiples"
        )
    return CATEGORICAL[index]
