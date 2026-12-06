"""The three architectures from the course notes, each returning a full trace.

* **Encoder-only** -- note 71, sentiment classification.  Bidirectional
  self-attention, global average pooling, one sigmoid unit.
* **Decoder-only** -- note 69, language modelling.  Causal (masked)
  self-attention and a softmax over the vocabulary for the next word.
* **Encoder-decoder** -- note 70, English->Marathi translation.  An encoder
  with bidirectional self-attention, a decoder with masked self-attention
  *and* cross-attention onto the encoder output.

Every weight is seeded random: the numbers are real, the model is untrained.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .attention import causal_mask, softmax
from .blocks import (
    AttentionWeights,
    FeedForwardTrace,
    FeedForwardWeights,
    ModelConfig,
    MultiHeadTrace,
    SubLayerTrace,
    add_and_norm,
    feed_forward,
    multi_head_attention,
)
from .embeddings import embed, embedding_matrix, positional_encoding
from .tokenizer import Tokenizer

ENCODER_ONLY = "Encoder-only (sentiment classification)"
DECODER_ONLY = "Decoder-only (language modelling)"
ENCODER_DECODER = "Encoder-decoder (translation)"
ARCHITECTURES = (ENCODER_ONLY, DECODER_ONLY, ENCODER_DECODER)


@dataclass(frozen=True)
class InputTrace:
    """Tokenisation and the input representation fed to the first block.

    Attributes:
        tokens: the word tokens, in order.
        ids: their vocabulary ids.
        token_embeddings: ``(T, d_model)`` rows looked up in the table.
        positional: ``(T, d_model)`` sinusoidal encoding.
        combined: ``token_embeddings + positional``.
        known: per-token flag -- ``False`` means the word fell into a hashed slot.
    """

    tokens: List[str]
    ids: List[int]
    token_embeddings: np.ndarray
    positional: np.ndarray
    combined: np.ndarray
    known: List[bool]


@dataclass(frozen=True)
class BlockTrace:
    """One transformer block: attention, add&norm, feed-forward, add&norm.

    ``cross`` is populated only in the decoder of the encoder-decoder model.
    """

    name: str
    x_in: np.ndarray
    attention: MultiHeadTrace
    post_attention: SubLayerTrace
    cross: Optional[MultiHeadTrace] = None
    post_cross: Optional[SubLayerTrace] = None
    ffn: FeedForwardTrace = None  # type: ignore[assignment]
    post_ffn: SubLayerTrace = None  # type: ignore[assignment]

    @property
    def output(self) -> np.ndarray:
        """The block's output -- what the next block (or the head) receives."""
        return self.post_ffn.normalized

    def attentions(self) -> Dict[str, MultiHeadTrace]:
        """Every attention sub-layer in this block, keyed by label."""
        out = {self.attention.label: self.attention}
        if self.cross is not None:
            out[self.cross.label] = self.cross
        return out


@dataclass
class RunTrace:
    """Everything one forward pass produced, ready to be drawn.

    Attributes:
        architecture: which of the three models was run.
        config: the sizes and seed used.
        source: the input trace of the encoder (or the only stream).
        target: the decoder's input trace, for the encoder-decoder model.
        blocks: every block that ran, in order.
        head: architecture-specific outputs (scores, probabilities, labels).
    """

    architecture: str
    config: ModelConfig
    source: InputTrace
    blocks: List[BlockTrace]
    target: Optional[InputTrace] = None
    head: Dict[str, object] = field(default_factory=dict)

    def block(self, name: str) -> BlockTrace:
        """Return the block with the given name.

        Raises:
            KeyError: if no block has that name.
        """
        for blk in self.blocks:
            if blk.name == name:
                return blk
        raise KeyError(name)

    @property
    def block_names(self) -> List[str]:
        """Names of every block that ran, in execution order."""
        return [b.name for b in self.blocks]


class TransformerVisualiser:
    """Builds the seeded weights once and runs any of the three architectures."""

    def __init__(self, config: ModelConfig, tokenizer: Optional[Tokenizer] = None) -> None:
        """Create the model.

        Args:
            config: sizes and master seed.
            tokenizer: an existing tokenizer, or ``None`` to build the default.
        """
        self.config = config
        self.tokenizer = tokenizer or Tokenizer.build()
        self.embeddings = embedding_matrix(
            self.tokenizer.vocab_size, config.d_model, config.seed
        )
        # salt 1 encoder self-attn, 2 decoder self-attn, 3 cross-attn
        self.enc_attn = AttentionWeights.build(config, 1)
        self.enc_ffn = FeedForwardWeights.build(config, 1)
        self.dec_attn = AttentionWeights.build(config, 2)
        self.dec_ffn = FeedForwardWeights.build(config, 2)
        self.cross_attn = AttentionWeights.build(config, 3)
        self.cross_ffn = FeedForwardWeights.build(config, 3)
        rng = np.random.default_rng([config.seed, 99])
        self.classifier_w = rng.normal(0, 1 / np.sqrt(config.d_model), config.d_model)
        self.classifier_b = 0.0
        self.unembed = rng.normal(
            0, 1 / np.sqrt(config.d_model), (config.d_model, self.tokenizer.vocab_size)
        )

    # -- input ------------------------------------------------------------
    def prepare(self, text: str, max_len: int = 10) -> InputTrace:
        """Tokenise ``text`` and build ``token embedding + positional encoding``."""
        tokens, ids = self.tokenizer.encode(text, max_len=max_len)
        if not tokens:
            tokens, ids = ["<pad>"], [0]
        tok_emb = embed(self.embeddings, ids)
        pos = positional_encoding(len(ids), self.config.d_model)
        return InputTrace(
            tokens=tokens,
            ids=ids,
            token_embeddings=tok_emb,
            positional=pos,
            combined=tok_emb + pos,
            known=[self.tokenizer.is_known(t) for t in tokens],
        )

    # -- shared block runner ----------------------------------------------
    def _run_block(
        self,
        name: str,
        x: np.ndarray,
        attn_weights: AttentionWeights,
        ffn_weights: FeedForwardWeights,
        allow: Optional[np.ndarray],
        label: str,
        memory: Optional[np.ndarray] = None,
        cross_weights: Optional[AttentionWeights] = None,
    ) -> BlockTrace:
        """Run one block; with ``memory`` it also runs a cross-attention sub-layer."""
        attn = multi_head_attention(
            x, x, attn_weights, self.config.n_heads, allow=allow, label=label
        )
        post_attn = add_and_norm(x, attn.projected)

        cross = post_cross = None
        stream = post_attn.normalized
        if memory is not None and cross_weights is not None:
            cross = multi_head_attention(
                stream,
                memory,
                cross_weights,
                self.config.n_heads,
                allow=None,
                label="cross-attention (decoder -> encoder)",
            )
            post_cross = add_and_norm(stream, cross.projected)
            stream = post_cross.normalized

        ffn = feed_forward(stream, ffn_weights)
        return BlockTrace(
            name=name,
            x_in=x,
            attention=attn,
            post_attention=post_attn,
            cross=cross,
            post_cross=post_cross,
            ffn=ffn,
            post_ffn=add_and_norm(stream, ffn.output),
        )

    # -- the three architectures ------------------------------------------
    def run_encoder_only(self, text: str, max_len: int = 10) -> RunTrace:
        """Note 71: bidirectional encoder + pooling + a sigmoid sentiment unit."""
        src = self.prepare(text, max_len)
        block = self._run_block(
            "Encoder block",
            src.combined,
            self.enc_attn,
            self.enc_ffn,
            allow=None,
            label="self-attention (bidirectional)",
        )
        pooled = block.output.mean(axis=0)
        logit = float(pooled @ self.classifier_w + self.classifier_b)
        score = float(1.0 / (1.0 + np.exp(-logit)))
        return RunTrace(
            architecture=ENCODER_ONLY,
            config=self.config,
            source=src,
            blocks=[block],
            head={
                "pooled": pooled,
                "logit": logit,
                "score": score,
                "label": "Positive" if score >= 0.5 else "Negative",
            },
        )

    def run_decoder_only(self, text: str, max_len: int = 10, top_k: int = 8) -> RunTrace:
        """Note 69: causal decoder + a softmax over the vocabulary."""
        src = self.prepare(text, max_len)
        allow = causal_mask(len(src.tokens))
        block = self._run_block(
            "Decoder block",
            src.combined,
            self.dec_attn,
            self.dec_ffn,
            allow=allow,
            label="masked self-attention (causal)",
        )
        logits = block.output[-1] @ self.unembed
        probs = softmax(logits)
        order = np.argsort(probs)[::-1][:top_k]
        return RunTrace(
            architecture=DECODER_ONLY,
            config=self.config,
            source=src,
            blocks=[block],
            head={
                "allow": allow,
                "logits": logits,
                "probs": probs,
                "top_ids": order,
                "top_tokens": self.tokenizer.decode(order),
                "top_probs": probs[order],
            },
        )

    def run_encoder_decoder(
        self,
        source_text: str,
        target_text: str,
        max_len: int = 10,
        top_k: int = 8,
    ) -> RunTrace:
        """Note 70: encoder on the source, causal + cross-attending decoder."""
        src = self.prepare(source_text, max_len)
        tgt = self.prepare(target_text, max_len)

        enc = self._run_block(
            "Encoder block",
            src.combined,
            self.enc_attn,
            self.enc_ffn,
            allow=None,
            label="encoder self-attention (bidirectional)",
        )
        dec = self._run_block(
            "Decoder block",
            tgt.combined,
            self.dec_attn,
            self.cross_ffn,
            allow=causal_mask(len(tgt.tokens)),
            label="masked self-attention (causal)",
            memory=enc.output,
            cross_weights=self.cross_attn,
        )
        logits = dec.output[-1] @ self.unembed
        probs = softmax(logits)
        order = np.argsort(probs)[::-1][:top_k]
        return RunTrace(
            architecture=ENCODER_DECODER,
            config=self.config,
            source=src,
            target=tgt,
            blocks=[enc, dec],
            head={
                "memory": enc.output,
                "logits": logits,
                "probs": probs,
                "top_ids": order,
                "top_tokens": self.tokenizer.decode(order),
                "top_probs": probs[order],
            },
        )

    def run(self, architecture: str, **kwargs: object) -> RunTrace:
        """Dispatch to the named architecture.

        Raises:
            ValueError: if ``architecture`` is not one of :data:`ARCHITECTURES`.
        """
        if architecture == ENCODER_ONLY:
            return self.run_encoder_only(**kwargs)  # type: ignore[arg-type]
        if architecture == DECODER_ONLY:
            return self.run_decoder_only(**kwargs)  # type: ignore[arg-type]
        if architecture == ENCODER_DECODER:
            return self.run_encoder_decoder(**kwargs)  # type: ignore[arg-type]
        raise ValueError(f"unknown architecture: {architecture}")


def example_sentences(architecture: str) -> Sequence[str]:
    """Return the example sentences the course notes use for an architecture."""
    if architecture == ENCODER_ONLY:
        return ("teaching is not clear", "this course is very good", "i am confused")
    if architecture == DECODER_ONLY:
        return ("i love artificial", "machine learning is", "deep learning is")
    return ("i love ai", "machine learning is interesting")
