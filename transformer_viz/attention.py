"""Scaled dot-product attention, masks, and multi-head split/concat.

Every function here is pure numpy and matches the equations in the course
notes:  ``Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k) + mask) V``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

NEG_INF = -1.0e9


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax along ``axis``.

    Subtracting the row maximum before exponentiating keeps ``exp`` in range,
    which matters here because masked scores are set to a large negative
    number rather than to ``-inf``.

    Args:
        x: input array.
        axis: axis to normalise over.

    Returns:
        An array of the same shape whose slices along ``axis`` sum to 1.
    """
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=axis, keepdims=True)


def causal_mask(n_tokens: int) -> np.ndarray:
    """Return the decoder's causal (look-ahead) mask as a boolean *allow* grid.

    ``mask[i, j]`` is ``True`` when query position ``i`` is permitted to attend
    to key position ``j``.  Position ``i`` sees itself and everything before
    it, so the allowed region is the lower triangle *including* the diagonal
    and the blocked region is strictly upper-triangular -- exactly the
    ``1 0 0 / 1 1 0 / 1 1 1`` matrix drawn in the notes.

    Args:
        n_tokens: sequence length.

    Returns:
        A ``(n_tokens, n_tokens)`` boolean array.
    """
    return np.tril(np.ones((n_tokens, n_tokens), dtype=bool))


def padding_mask(token_ids: np.ndarray, pad_id: int = 0) -> np.ndarray:
    """Return a 1-D boolean *allow* vector that is ``False`` on padding."""
    return np.asarray(token_ids) != pad_id


def apply_mask(scores: np.ndarray, allow: Optional[np.ndarray]) -> np.ndarray:
    """Set every disallowed score to a large negative number.

    Args:
        scores: ``(..., q, k)`` score array.
        allow: boolean array broadcastable to ``scores``; ``None`` is a no-op.

    Returns:
        A new array; ``scores`` is not modified.
    """
    if allow is None:
        return scores.copy()
    return np.where(allow, scores, NEG_INF)


@dataclass(frozen=True)
class AttentionTrace:
    """Every intermediate of one attention head, kept so the UI can show them.

    Attributes:
        q: queries, ``(q_len, d_k)``.
        k: keys, ``(k_len, d_k)``.
        v: values, ``(k_len, d_v)``.
        raw_scores: ``Q K^T`` before scaling.
        scaled_scores: ``Q K^T / sqrt(d_k)``.
        masked_scores: scaled scores after the mask (unchanged if no mask).
        weights: ``softmax(masked_scores)`` -- each row sums to 1.
        output: ``weights @ V``, ``(q_len, d_v)``.
        allow: the boolean allow-grid actually used, or ``None``.
    """

    q: np.ndarray
    k: np.ndarray
    v: np.ndarray
    raw_scores: np.ndarray
    scaled_scores: np.ndarray
    masked_scores: np.ndarray
    weights: np.ndarray
    output: np.ndarray
    allow: Optional[np.ndarray]


def scaled_dot_product_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    allow: Optional[np.ndarray] = None,
) -> AttentionTrace:
    """Compute one head of attention and return every intermediate.

    Args:
        q: ``(q_len, d_k)`` queries.
        k: ``(k_len, d_k)`` keys.
        v: ``(k_len, d_v)`` values.
        allow: boolean allow-grid of shape ``(q_len, k_len)``, or ``None`` for
            fully bidirectional attention.

    Returns:
        An :class:`AttentionTrace`.
    """
    d_k = q.shape[-1]
    raw = q @ k.T
    scaled = raw / np.sqrt(d_k)
    masked = apply_mask(scaled, allow)
    weights = softmax(masked, axis=-1)
    return AttentionTrace(
        q=q,
        k=k,
        v=v,
        raw_scores=raw,
        scaled_scores=scaled,
        masked_scores=masked,
        weights=weights,
        output=weights @ v,
        allow=allow,
    )


def split_heads(x: np.ndarray, n_heads: int) -> np.ndarray:
    """Split ``(tokens, d_model)`` into ``(n_heads, tokens, d_model // n_heads)``.

    Args:
        x: the projected matrix.
        n_heads: number of heads; must divide ``d_model`` exactly.

    Returns:
        The per-head view.

    Raises:
        ValueError: if ``n_heads`` does not divide ``d_model``.
    """
    tokens, d_model = x.shape
    if d_model % n_heads:
        raise ValueError(f"n_heads={n_heads} does not divide d_model={d_model}")
    d_head = d_model // n_heads
    return x.reshape(tokens, n_heads, d_head).transpose(1, 0, 2)


def combine_heads(x: np.ndarray) -> np.ndarray:
    """Inverse of :func:`split_heads`: ``(h, tokens, d_head) -> (tokens, h*d_head)``."""
    n_heads, tokens, d_head = x.shape
    return x.transpose(1, 0, 2).reshape(tokens, n_heads * d_head)


def layer_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Normalise each row to zero mean and unit variance (no learned affine)."""
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)


def relu(x: np.ndarray) -> np.ndarray:
    """Elementwise ReLU, the activation the notes use in the feed-forward block."""
    return np.maximum(x, 0.0)


def attention_entropy(weights: np.ndarray) -> np.ndarray:
    """Return the entropy (in bits) of each attention row.

    A low value means the row is focused on one or two tokens; a high value
    means it is spread evenly.  With untrained weights, rows tend to be fairly
    flat -- which is itself worth showing.
    """
    safe = np.clip(weights, 1e-12, 1.0)
    return -np.sum(safe * np.log2(safe), axis=-1)
