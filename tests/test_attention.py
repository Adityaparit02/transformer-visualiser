"""Tests for softmax, masking, scaled dot-product attention and head splitting."""

from __future__ import annotations

import numpy as np
import pytest

from transformer_viz.attention import (
    NEG_INF,
    AttentionTrace,
    apply_mask,
    attention_entropy,
    causal_mask,
    combine_heads,
    layer_norm,
    padding_mask,
    relu,
    scaled_dot_product_attention,
    softmax,
    split_heads,
)


# --------------------------------------------------------------------------
# softmax
# --------------------------------------------------------------------------
@pytest.mark.parametrize("shape", [(1, 1), (3, 5), (4, 4), (7, 2)])
def test_softmax_rows_sum_to_one(shape: tuple[int, int]) -> None:
    rng = np.random.default_rng(0)
    out = softmax(rng.normal(0, 3, size=shape), axis=-1)
    np.testing.assert_allclose(out.sum(axis=-1), np.ones(shape[0]), rtol=0, atol=1e-12)


def test_softmax_output_is_a_probability_distribution() -> None:
    out = softmax(np.array([[-5.0, 0.0, 5.0]]))
    assert np.all(out > 0.0)
    assert np.all(out <= 1.0)
    # monotone: a bigger score always gets a bigger share.
    assert out[0, 0] < out[0, 1] < out[0, 2]


def test_softmax_is_shift_invariant() -> None:
    row = np.array([[1.0, 2.0, 3.0]])
    np.testing.assert_allclose(softmax(row), softmax(row + 1000.0), atol=1e-12)


def test_softmax_survives_large_values_without_overflow() -> None:
    out = softmax(np.array([[1e5, 1e5 - 1.0, NEG_INF]]))
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out.sum(), 1.0, atol=1e-12)
    assert out[0, 2] == pytest.approx(0.0, abs=1e-12)


def test_softmax_along_axis_zero() -> None:
    x = np.arange(6, dtype=float).reshape(3, 2)
    np.testing.assert_allclose(softmax(x, axis=0).sum(axis=0), np.ones(2), atol=1e-12)


# --------------------------------------------------------------------------
# causal mask
# --------------------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 3, 5, 9])
def test_causal_mask_is_lower_triangular_including_diagonal(n: int) -> None:
    mask = causal_mask(n)
    assert mask.shape == (n, n)
    assert mask.dtype == bool
    np.testing.assert_array_equal(mask, np.tril(np.ones((n, n), dtype=bool)))


@pytest.mark.parametrize("n", [1, 4, 6])
def test_causal_mask_blocks_strictly_the_upper_triangle(n: int) -> None:
    mask = causal_mask(n)
    blocked = ~mask
    # Everything strictly above the diagonal is blocked ...
    assert blocked[np.triu_indices(n, k=1)].all()
    # ... and nothing on or below it is.
    assert not blocked[np.tril_indices(n, k=0)].any()
    # Row i may read exactly i + 1 positions.
    np.testing.assert_array_equal(mask.sum(axis=1), np.arange(1, n + 1))


def test_causal_mask_always_lets_a_position_see_itself() -> None:
    assert np.diag(causal_mask(6)).all()


def test_padding_mask_blocks_only_the_pad_id() -> None:
    allow = padding_mask(np.array([4, 7, 0, 0]), pad_id=0)
    np.testing.assert_array_equal(allow, np.array([True, True, False, False]))


def test_apply_mask_does_not_mutate_its_input() -> None:
    scores = np.ones((3, 3))
    masked = apply_mask(scores, causal_mask(3))
    assert masked[0, 1] == NEG_INF
    np.testing.assert_array_equal(scores, np.ones((3, 3)))


def test_apply_mask_with_none_is_a_no_op_copy() -> None:
    scores = np.arange(4.0).reshape(2, 2)
    out = apply_mask(scores, None)
    np.testing.assert_array_equal(out, scores)
    assert out is not scores


# --------------------------------------------------------------------------
# scaled dot-product attention
# --------------------------------------------------------------------------
def _qkv(q_len: int = 5, k_len: int = 5, d_k: int = 4, seed: int = 3):
    rng = np.random.default_rng(seed)
    return (
        rng.normal(size=(q_len, d_k)),
        rng.normal(size=(k_len, d_k)),
        rng.normal(size=(k_len, d_k)),
    )


@pytest.mark.parametrize("masked", [False, True])
def test_attention_weight_rows_sum_to_one(masked: bool) -> None:
    q, k, v = _qkv()
    allow = causal_mask(q.shape[0]) if masked else None
    trace = scaled_dot_product_attention(q, k, v, allow)
    np.testing.assert_allclose(
        trace.weights.sum(axis=-1), np.ones(q.shape[0]), rtol=0, atol=1e-12
    )


def test_attention_weights_are_non_negative() -> None:
    q, k, v = _qkv()
    trace = scaled_dot_product_attention(q, k, v)
    assert np.all(trace.weights >= 0.0)


def test_masked_attention_puts_exactly_zero_on_the_future() -> None:
    q, k, v = _qkv(6, 6)
    trace = scaled_dot_product_attention(q, k, v, causal_mask(6))
    future = np.triu_indices(6, k=1)
    np.testing.assert_allclose(trace.weights[future], 0.0, atol=1e-30)
    # The first query has nowhere else to look, so it is all on itself.
    assert trace.weights[0, 0] == pytest.approx(1.0)


def test_scaling_divides_the_raw_scores_by_sqrt_dk() -> None:
    q, k, v = _qkv(d_k=9)
    trace = scaled_dot_product_attention(q, k, v)
    np.testing.assert_allclose(trace.scaled_scores * 3.0, trace.raw_scores, atol=1e-12)


def test_trace_shapes_are_consistent() -> None:
    q, k, v = _qkv(q_len=3, k_len=5, d_k=4)
    trace = scaled_dot_product_attention(q, k, v)
    assert isinstance(trace, AttentionTrace)
    assert trace.raw_scores.shape == (3, 5)
    assert trace.weights.shape == (3, 5)
    assert trace.output.shape == (3, 4)


def test_output_is_a_convex_combination_of_the_values() -> None:
    q, k, v = _qkv(q_len=4, k_len=4, d_k=4)
    trace = scaled_dot_product_attention(q, k, v)
    # A weighted average with weights summing to 1 can never leave the range
    # spanned by the value rows.
    assert np.all(trace.output <= v.max(axis=0) + 1e-12)
    assert np.all(trace.output >= v.min(axis=0) - 1e-12)


def test_cross_attention_shape_differs_between_query_and_key_lengths() -> None:
    q, k, v = _qkv(q_len=2, k_len=7, d_k=4)
    trace = scaled_dot_product_attention(q, k, v)
    assert trace.weights.shape == (2, 7)
    np.testing.assert_allclose(trace.weights.sum(axis=-1), np.ones(2), atol=1e-12)


def test_unmasked_attention_is_bidirectional() -> None:
    q, k, v = _qkv(5, 5)
    trace = scaled_dot_product_attention(q, k, v)
    assert trace.allow is None
    # Every cell carries some weight: nothing is switched off.
    assert np.all(trace.weights > 0.0)


# --------------------------------------------------------------------------
# multi-head split / concat
# --------------------------------------------------------------------------
@pytest.mark.parametrize("n_heads", [1, 2, 4, 8])
def test_split_then_combine_round_trips(n_heads: int) -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(size=(6, 8))
    heads = split_heads(x, n_heads)
    assert heads.shape == (n_heads, 6, 8 // n_heads)
    np.testing.assert_array_equal(combine_heads(heads), x)


def test_split_heads_slices_contiguous_dimensions() -> None:
    x = np.arange(12, dtype=float).reshape(2, 6)
    heads = split_heads(x, 3)
    # Token 0's first head is the first two columns, and so on.
    np.testing.assert_array_equal(heads[0, 0], np.array([0.0, 1.0]))
    np.testing.assert_array_equal(heads[1, 0], np.array([2.0, 3.0]))
    np.testing.assert_array_equal(heads[2, 1], np.array([10.0, 11.0]))


def test_split_heads_rejects_an_indivisible_head_count() -> None:
    with pytest.raises(ValueError, match="does not divide"):
        split_heads(np.zeros((4, 10)), 3)


def test_one_head_is_the_identity_split() -> None:
    x = np.arange(20, dtype=float).reshape(4, 5)
    np.testing.assert_array_equal(split_heads(x, 1)[0], x)


# --------------------------------------------------------------------------
# small numerics
# --------------------------------------------------------------------------
def test_layer_norm_gives_zero_mean_unit_variance_rows() -> None:
    rng = np.random.default_rng(5)
    out = layer_norm(rng.normal(3.0, 7.0, size=(4, 16)))
    np.testing.assert_allclose(out.mean(axis=-1), 0.0, atol=1e-10)
    np.testing.assert_allclose(out.std(axis=-1), 1.0, atol=1e-5)


def test_relu_clips_negatives_only() -> None:
    np.testing.assert_array_equal(
        relu(np.array([-2.0, -0.0, 0.5, 3.0])), np.array([0.0, 0.0, 0.5, 3.0])
    )


def test_entropy_is_zero_for_a_one_hot_row_and_maximal_for_a_flat_one() -> None:
    assert attention_entropy(np.array([[1.0, 0.0, 0.0, 0.0]]))[0] == pytest.approx(0.0, abs=1e-9)
    assert attention_entropy(np.full((1, 4), 0.25))[0] == pytest.approx(2.0)
