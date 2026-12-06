"""Seeded weights and the two transformer sub-layers, with full traces.

A "trace" is simply every intermediate array the forward pass produced, kept
rather than thrown away, so the UI can draw each step instead of describing it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .attention import (
    AttentionTrace,
    combine_heads,
    layer_norm,
    relu,
    scaled_dot_product_attention,
    split_heads,
)


@dataclass(frozen=True)
class ModelConfig:
    """Sizes and the seed that fix every random weight in the model.

    Attributes:
        d_model: width of the residual stream.
        n_heads: number of attention heads; must divide ``d_model``.
        d_ff: hidden width of the feed-forward network.
        seed: master seed -- the same seed always gives the same picture.
    """

    d_model: int = 8
    n_heads: int = 2
    d_ff: int = 16
    seed: int = 7

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")

    @property
    def d_head(self) -> int:
        """Width of one attention head."""
        return self.d_model // self.n_heads


def _rng(seed: int, *salt: int) -> np.random.Generator:
    """Derive a child generator so each weight matrix is independent but fixed."""
    return np.random.default_rng([seed, *salt])


def _glorot(rng: np.random.Generator, fan_in: int, fan_out: int) -> np.ndarray:
    """Draw a Glorot-uniform weight matrix of shape ``(fan_in, fan_out)``."""
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=(fan_in, fan_out))


@dataclass(frozen=True)
class AttentionWeights:
    """The four projection matrices of one multi-head attention sub-layer."""

    w_q: np.ndarray
    w_k: np.ndarray
    w_v: np.ndarray
    w_o: np.ndarray

    @classmethod
    def build(cls, cfg: ModelConfig, salt: int) -> "AttentionWeights":
        """Create seeded projections; ``salt`` separates sub-layers."""
        d = cfg.d_model
        return cls(
            w_q=_glorot(_rng(cfg.seed, salt, 0), d, d),
            w_k=_glorot(_rng(cfg.seed, salt, 1), d, d),
            w_v=_glorot(_rng(cfg.seed, salt, 2), d, d),
            w_o=_glorot(_rng(cfg.seed, salt, 3), d, d),
        )


@dataclass(frozen=True)
class FeedForwardWeights:
    """The two dense layers of the position-wise feed-forward network."""

    w_1: np.ndarray
    b_1: np.ndarray
    w_2: np.ndarray
    b_2: np.ndarray

    @classmethod
    def build(cls, cfg: ModelConfig, salt: int) -> "FeedForwardWeights":
        """Create seeded dense layers; ``salt`` separates sub-layers."""
        return cls(
            w_1=_glorot(_rng(cfg.seed, salt, 4), cfg.d_model, cfg.d_ff),
            b_1=np.zeros(cfg.d_ff),
            w_2=_glorot(_rng(cfg.seed, salt, 5), cfg.d_ff, cfg.d_model),
            b_2=np.zeros(cfg.d_model),
        )


@dataclass(frozen=True)
class MultiHeadTrace:
    """Intermediates of a whole multi-head attention sub-layer.

    Attributes:
        q_full: ``X W_q`` before the heads are split out.
        k_full: ``X W_k``.
        v_full: ``X W_v``.
        heads: one :class:`AttentionTrace` per head.
        concat: the heads' outputs concatenated back to ``d_model``.
        projected: ``concat @ W_o`` -- what the residual stream receives.
        label: human-readable name, e.g. ``"masked self-attention"``.
    """

    q_full: np.ndarray
    k_full: np.ndarray
    v_full: np.ndarray
    heads: List[AttentionTrace]
    concat: np.ndarray
    projected: np.ndarray
    label: str

    @property
    def n_heads(self) -> int:
        """Number of heads in this sub-layer."""
        return len(self.heads)

    def stacked_weights(self) -> np.ndarray:
        """Attention weights of every head as ``(n_heads, q_len, k_len)``."""
        return np.stack([h.weights for h in self.heads])

    def mean_weights(self) -> np.ndarray:
        """Attention weights averaged over heads; rows still sum to 1."""
        return self.stacked_weights().mean(axis=0)


def multi_head_attention(
    query_input: np.ndarray,
    kv_input: np.ndarray,
    weights: AttentionWeights,
    n_heads: int,
    allow: Optional[np.ndarray] = None,
    label: str = "self-attention",
) -> MultiHeadTrace:
    """Run multi-head attention and keep every intermediate.

    Self-attention passes the same array as ``query_input`` and ``kv_input``;
    cross-attention passes the decoder stream as the query and the encoder
    output as the keys and values.

    Args:
        query_input: ``(q_len, d_model)`` source of the queries.
        kv_input: ``(k_len, d_model)`` source of the keys and values.
        weights: the projection matrices.
        n_heads: how many heads to split into.
        allow: boolean allow-grid of shape ``(q_len, k_len)``, or ``None``.
        label: name shown in the UI.

    Returns:
        A :class:`MultiHeadTrace`.
    """
    q_full = query_input @ weights.w_q
    k_full = kv_input @ weights.w_k
    v_full = kv_input @ weights.w_v

    q_heads = split_heads(q_full, n_heads)
    k_heads = split_heads(k_full, n_heads)
    v_heads = split_heads(v_full, n_heads)

    traces = [
        scaled_dot_product_attention(q_heads[h], k_heads[h], v_heads[h], allow)
        for h in range(n_heads)
    ]
    concat = combine_heads(np.stack([t.output for t in traces]))
    return MultiHeadTrace(
        q_full=q_full,
        k_full=k_full,
        v_full=v_full,
        heads=traces,
        concat=concat,
        projected=concat @ weights.w_o,
        label=label,
    )


@dataclass(frozen=True)
class FeedForwardTrace:
    """Intermediates of the position-wise feed-forward network."""

    hidden_pre: np.ndarray
    hidden: np.ndarray
    output: np.ndarray


def feed_forward(x: np.ndarray, weights: FeedForwardWeights) -> FeedForwardTrace:
    """Apply ``ReLU(x W1 + b1) W2 + b2`` row by row, keeping the hidden layer."""
    hidden_pre = x @ weights.w_1 + weights.b_1
    hidden = relu(hidden_pre)
    return FeedForwardTrace(
        hidden_pre=hidden_pre,
        hidden=hidden,
        output=hidden @ weights.w_2 + weights.b_2,
    )


@dataclass(frozen=True)
class SubLayerTrace:
    """One ``add & normalize`` step: ``LayerNorm(input + sublayer_output)``."""

    residual: np.ndarray
    normalized: np.ndarray


def add_and_norm(x: np.ndarray, sublayer_output: np.ndarray) -> SubLayerTrace:
    """Residual connection followed by layer normalisation."""
    residual = x + sublayer_output
    return SubLayerTrace(residual=residual, normalized=layer_norm(residual))
