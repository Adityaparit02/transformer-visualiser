"""Tests for the embedding table and the sinusoidal positional encoding."""

from __future__ import annotations

import numpy as np
import pytest

from transformer_viz.embeddings import (
    embed,
    embedding_matrix,
    positional_encoding,
    positional_encoding_at,
    wavelength,
)


# --------------------------------------------------------------------------
# token embeddings
# --------------------------------------------------------------------------
def test_embedding_matrix_shape_and_determinism() -> None:
    a = embedding_matrix(30, 8, seed=7)
    b = embedding_matrix(30, 8, seed=7)
    assert a.shape == (30, 8)
    np.testing.assert_array_equal(a, b)


def test_a_different_seed_gives_different_weights() -> None:
    assert not np.allclose(embedding_matrix(10, 4, 1), embedding_matrix(10, 4, 2))


def test_embed_looks_up_rows_in_order() -> None:
    table = embedding_matrix(12, 5, seed=0)
    out = embed(table, [3, 0, 3])
    assert out.shape == (3, 5)
    np.testing.assert_array_equal(out[0], table[3])
    np.testing.assert_array_equal(out[1], table[0])
    np.testing.assert_array_equal(out[0], out[2])


# --------------------------------------------------------------------------
# positional encoding: shape
# --------------------------------------------------------------------------
@pytest.mark.parametrize("n_positions,d_model", [(1, 2), (5, 8), (12, 16), (3, 7)])
def test_positional_encoding_shape(n_positions: int, d_model: int) -> None:
    pe = positional_encoding(n_positions, d_model)
    assert pe.shape == (n_positions, d_model)


def test_positional_encoding_is_bounded_and_finite() -> None:
    pe = positional_encoding(40, 16)
    assert np.isfinite(pe).all()
    assert pe.min() >= -1.0 and pe.max() <= 1.0


def test_position_zero_is_alternating_zeros_and_ones() -> None:
    pe = positional_encoding(1, 8)
    np.testing.assert_allclose(pe[0, 0::2], np.zeros(4), atol=1e-12)
    np.testing.assert_allclose(pe[0, 1::2], np.ones(4), atol=1e-12)


def test_even_columns_are_sine_and_odd_columns_are_cosine() -> None:
    d_model = 8
    pe = positional_encoding(6, d_model)
    positions = np.arange(6, dtype=float)
    for dim in range(d_model):
        inv_freq = 10000.0 ** (-2.0 * (dim // 2) / d_model)
        expected = (np.sin if dim % 2 == 0 else np.cos)(positions * inv_freq)
        np.testing.assert_allclose(pe[:, dim], expected, atol=1e-12)


def test_every_position_gets_a_distinct_encoding() -> None:
    pe = positional_encoding(20, 16)
    for i in range(20):
        for j in range(i + 1, 20):
            assert not np.allclose(pe[i], pe[j])


def test_odd_d_model_ends_on_a_sine_column() -> None:
    pe = positional_encoding(4, 5)
    assert pe.shape == (4, 5)
    np.testing.assert_allclose(pe[0, 4], 0.0, atol=1e-12)  # sin(0)


# --------------------------------------------------------------------------
# positional encoding: periodicity
# --------------------------------------------------------------------------
@pytest.mark.parametrize("d_model", [4, 8, 16])
def test_each_dimension_repeats_after_exactly_one_wavelength(d_model: int) -> None:
    base = np.array([0.0, 0.7, 3.3, 11.25])
    for dim in range(d_model):
        period = wavelength(dim, d_model)
        here = positional_encoding_at(base, d_model)[:, dim]
        later = positional_encoding_at(base + period, d_model)[:, dim]
        much_later = positional_encoding_at(base + 3.0 * period, d_model)[:, dim]
        np.testing.assert_allclose(here, later, atol=1e-8)
        np.testing.assert_allclose(here, much_later, atol=1e-7)


def test_half_a_wavelength_flips_the_sign() -> None:
    d_model = 8
    base = np.array([0.3, 2.0])
    for dim in range(d_model):
        half = wavelength(dim, d_model) / 2.0
        here = positional_encoding_at(base, d_model)[:, dim]
        opposite = positional_encoding_at(base + half, d_model)[:, dim]
        np.testing.assert_allclose(here, -opposite, atol=1e-8)


def test_wavelength_grows_with_the_dimension_index() -> None:
    d_model = 16
    periods = [wavelength(dim, d_model) for dim in range(d_model)]
    # A sine/cosine pair shares a frequency ...
    for pair in range(0, d_model, 2):
        assert periods[pair] == pytest.approx(periods[pair + 1])
    # ... and each pair is slower than the one before it.
    pair_periods = periods[0::2]
    assert all(a < b for a, b in zip(pair_periods, pair_periods[1:]))


def test_shortest_wavelength_is_two_pi_positions() -> None:
    assert wavelength(0, 8) == pytest.approx(2.0 * np.pi)


def test_positional_encoding_at_matches_positional_encoding_on_integers() -> None:
    np.testing.assert_allclose(
        positional_encoding_at(np.arange(9), 12), positional_encoding(9, 12), atol=0.0
    )
