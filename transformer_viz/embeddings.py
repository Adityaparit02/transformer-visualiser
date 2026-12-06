"""Token embeddings and sinusoidal positional encoding.

Both are the plain textbook definitions, computed with numpy.  The embedding
matrix holds seeded random numbers: it has never been trained, so the vectors
carry *no* meaning.  Everything the app shows downstream is therefore
structural -- it is the shape of the computation, not the semantics of English.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def embedding_matrix(vocab_size: int, d_model: int, seed: int) -> np.ndarray:
    """Return a ``(vocab_size, d_model)`` matrix of seeded random embeddings.

    Args:
        vocab_size: number of rows, one per token id.
        d_model: embedding width.
        seed: numpy seed, so the same sentence always draws the same picture.

    Returns:
        The embedding table, scaled to unit-ish variance per row.
    """
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 1.0 / np.sqrt(d_model), size=(vocab_size, d_model))


def embed(table: np.ndarray, ids: Sequence[int]) -> np.ndarray:
    """Look up ``ids`` in ``table`` and return a ``(len(ids), d_model)`` array."""
    return table[np.asarray(list(ids), dtype=int)]


def positional_encoding_at(positions: np.ndarray, d_model: int) -> np.ndarray:
    """Sinusoidal positional encoding evaluated at arbitrary (float) positions.

    ``PE[p, 2i] = sin(p / 10000 ** (2i / d_model))`` and
    ``PE[p, 2i+1] = cos(p / 10000 ** (2i / d_model))``.

    Taking float positions (rather than ``range(n)``) is what lets the test
    suite check the *periodicity* of each dimension directly.

    Args:
        positions: 1-D array of positions.
        d_model: encoding width; may be odd, in which case the last column is
            a sine term.

    Returns:
        A ``(len(positions), d_model)`` array.
    """
    positions = np.asarray(positions, dtype=float).reshape(-1, 1)
    pair_index = np.arange(d_model, dtype=float) // 2  # 0,0,1,1,2,2,...
    inv_freq = np.power(10000.0, -2.0 * pair_index / d_model)
    angles = positions * inv_freq
    out = np.empty_like(angles)
    out[:, 0::2] = np.sin(angles[:, 0::2])
    out[:, 1::2] = np.cos(angles[:, 1::2])
    return out


def positional_encoding(n_positions: int, d_model: int) -> np.ndarray:
    """Sinusoidal positional encoding for positions ``0 .. n_positions - 1``."""
    return positional_encoding_at(np.arange(n_positions), d_model)


def wavelength(dim: int, d_model: int) -> float:
    """Return the period, in positions, of encoding dimension ``dim``.

    Dimension ``2i`` and ``2i + 1`` share the frequency
    ``10000 ** (-2i / d_model)``, so their period is
    ``2 * pi * 10000 ** (2i / d_model)``.
    """
    pair_index = dim // 2
    return 2.0 * np.pi * float(np.power(10000.0, 2.0 * pair_index / d_model))
