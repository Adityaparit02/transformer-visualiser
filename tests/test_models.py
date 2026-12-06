"""End-to-end tests of the three architectures and the block plumbing."""

from __future__ import annotations

import numpy as np
import pytest

from transformer_viz.attention import causal_mask
from transformer_viz.blocks import (
    AttentionWeights,
    FeedForwardWeights,
    ModelConfig,
    add_and_norm,
    feed_forward,
    multi_head_attention,
)
from transformer_viz.models import (
    ARCHITECTURES,
    DECODER_ONLY,
    ENCODER_DECODER,
    ENCODER_ONLY,
    TransformerVisualiser,
    example_sentences,
)


@pytest.fixture(scope="module")
def model() -> TransformerVisualiser:
    return TransformerVisualiser(ModelConfig(d_model=8, n_heads=2, d_ff=16, seed=7))


# --------------------------------------------------------------------------
# config and weights
# --------------------------------------------------------------------------
def test_config_rejects_heads_that_do_not_divide_d_model() -> None:
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(d_model=8, n_heads=3)


def test_d_head_is_d_model_over_n_heads() -> None:
    assert ModelConfig(d_model=12, n_heads=4).d_head == 3


def test_the_same_seed_rebuilds_the_same_model(model: TransformerVisualiser) -> None:
    twin = TransformerVisualiser(model.config)
    np.testing.assert_array_equal(model.embeddings, twin.embeddings)
    np.testing.assert_array_equal(model.enc_attn.w_q, twin.enc_attn.w_q)


def test_each_projection_matrix_is_independent(model: TransformerVisualiser) -> None:
    w = model.enc_attn
    assert not np.allclose(w.w_q, w.w_k)
    assert not np.allclose(w.w_v, w.w_o)


# --------------------------------------------------------------------------
# multi-head sub-layer
# --------------------------------------------------------------------------
def test_multi_head_keeps_one_trace_per_head() -> None:
    cfg = ModelConfig(d_model=8, n_heads=4, seed=1)
    x = np.random.default_rng(0).normal(size=(5, 8))
    trace = multi_head_attention(x, x, AttentionWeights.build(cfg, 1), cfg.n_heads)
    assert trace.n_heads == 4
    assert trace.stacked_weights().shape == (4, 5, 5)
    assert trace.concat.shape == (5, 8)
    assert trace.projected.shape == (5, 8)


def test_mean_over_heads_still_sums_to_one() -> None:
    cfg = ModelConfig(d_model=8, n_heads=2, seed=1)
    x = np.random.default_rng(1).normal(size=(4, 8))
    trace = multi_head_attention(x, x, AttentionWeights.build(cfg, 1), cfg.n_heads)
    np.testing.assert_allclose(trace.mean_weights().sum(axis=1), np.ones(4), atol=1e-12)


def test_heads_do_not_all_compute_the_same_thing() -> None:
    cfg = ModelConfig(d_model=8, n_heads=2, seed=1)
    x = np.random.default_rng(2).normal(size=(4, 8))
    trace = multi_head_attention(x, x, AttentionWeights.build(cfg, 1), cfg.n_heads)
    assert not np.allclose(trace.heads[0].weights, trace.heads[1].weights)


def test_cross_attention_queries_and_keys_can_differ_in_length() -> None:
    cfg = ModelConfig(d_model=8, n_heads=2, seed=1)
    rng = np.random.default_rng(3)
    dec, enc = rng.normal(size=(3, 8)), rng.normal(size=(6, 8))
    trace = multi_head_attention(dec, enc, AttentionWeights.build(cfg, 3), cfg.n_heads)
    assert trace.heads[0].weights.shape == (3, 6)
    assert trace.projected.shape == (3, 8)


def test_add_and_norm_normalises_the_residual_sum() -> None:
    rng = np.random.default_rng(4)
    x, sub = rng.normal(size=(3, 8)), rng.normal(size=(3, 8))
    trace = add_and_norm(x, sub)
    np.testing.assert_allclose(trace.residual, x + sub)
    np.testing.assert_allclose(trace.normalized.mean(axis=-1), 0.0, atol=1e-10)


def test_feed_forward_hidden_layer_is_non_negative() -> None:
    cfg = ModelConfig(d_model=8, n_heads=2, d_ff=16, seed=1)
    x = np.random.default_rng(5).normal(size=(4, 8))
    trace = feed_forward(x, FeedForwardWeights.build(cfg, 1))
    assert trace.hidden.shape == (4, 16)
    assert np.all(trace.hidden >= 0.0)
    assert trace.output.shape == (4, 8)


# --------------------------------------------------------------------------
# encoder-only
# --------------------------------------------------------------------------
def test_encoder_only_attention_is_unmasked(model: TransformerVisualiser) -> None:
    run = model.run_encoder_only("this course is very good")
    block = run.block("Encoder block")
    for head in block.attention.heads:
        assert head.allow is None
        assert np.all(head.weights > 0.0)
        np.testing.assert_allclose(head.weights.sum(axis=1), 1.0, atol=1e-12)


def test_encoder_only_head_produces_a_probability_in_zero_one(
    model: TransformerVisualiser,
) -> None:
    run = model.run_encoder_only("teaching is not clear")
    score = float(run.head["score"])
    assert 0.0 <= score <= 1.0
    assert run.head["label"] in {"Positive", "Negative"}
    assert np.asarray(run.head["pooled"]).shape == (model.config.d_model,)


def test_encoder_only_pooling_is_the_mean_of_the_token_rows(
    model: TransformerVisualiser,
) -> None:
    run = model.run_encoder_only("i am confused")
    np.testing.assert_allclose(
        run.head["pooled"], run.block("Encoder block").output.mean(axis=0), atol=1e-12
    )


# --------------------------------------------------------------------------
# decoder-only
# --------------------------------------------------------------------------
def test_decoder_only_uses_a_causal_mask(model: TransformerVisualiser) -> None:
    run = model.run_decoder_only("i love artificial intelligence")
    n = len(run.source.tokens)
    np.testing.assert_array_equal(run.head["allow"], causal_mask(n))
    for head in run.block("Decoder block").attention.heads:
        np.testing.assert_array_equal(head.allow, causal_mask(n))
        np.testing.assert_allclose(head.weights[np.triu_indices(n, k=1)], 0.0, atol=1e-30)


def test_decoder_only_next_token_distribution_sums_to_one(
    model: TransformerVisualiser,
) -> None:
    run = model.run_decoder_only("machine learning is")
    probs = np.asarray(run.head["probs"])
    assert probs.shape == (model.tokenizer.vocab_size,)
    assert probs.sum() == pytest.approx(1.0)
    assert np.all(probs > 0.0)


def test_decoder_only_top_k_is_sorted_and_the_right_length(
    model: TransformerVisualiser,
) -> None:
    run = model.run_decoder_only("deep learning is", top_k=5)
    top = np.asarray(run.head["top_probs"])
    assert len(top) == len(run.head["top_tokens"]) == 5
    assert np.all(np.diff(top) <= 0.0)
    assert top[0] == pytest.approx(np.max(run.head["probs"]))


# --------------------------------------------------------------------------
# encoder-decoder
# --------------------------------------------------------------------------
def test_encoder_decoder_runs_two_blocks(model: TransformerVisualiser) -> None:
    run = model.run_encoder_decoder("i love ai", "<start> mala ai")
    assert run.block_names == ["Encoder block", "Decoder block"]
    assert run.block("Encoder block").cross is None
    assert run.block("Decoder block").cross is not None


def test_cross_attention_bridges_target_rows_to_source_columns(
    model: TransformerVisualiser,
) -> None:
    run = model.run_encoder_decoder("machine learning is interesting", "<start> mala ai")
    cross = run.block("Decoder block").cross
    assert cross is not None
    n_src, n_tgt = len(run.source.tokens), len(run.target.tokens)
    for head in cross.heads:
        assert head.weights.shape == (n_tgt, n_src)
        assert head.allow is None
        np.testing.assert_allclose(head.weights.sum(axis=1), np.ones(n_tgt), atol=1e-12)


def test_decoder_self_attention_is_still_masked_in_the_translation_model(
    model: TransformerVisualiser,
) -> None:
    run = model.run_encoder_decoder("i love ai", "<start> mala ai avadte")
    n = len(run.target.tokens)
    for head in run.block("Decoder block").attention.heads:
        np.testing.assert_array_equal(head.allow, causal_mask(n))


def test_cross_attention_reads_the_encoder_output(model: TransformerVisualiser) -> None:
    run = model.run_encoder_decoder("i love ai", "<start> mala")
    np.testing.assert_allclose(
        np.asarray(run.head["memory"]), run.block("Encoder block").output, atol=0.0
    )


# --------------------------------------------------------------------------
# dispatch, determinism and edge cases
# --------------------------------------------------------------------------
def test_run_dispatches_to_each_architecture(model: TransformerVisualiser) -> None:
    assert model.run(ENCODER_ONLY, text="i am confused").architecture == ENCODER_ONLY
    assert model.run(DECODER_ONLY, text="i love ai").architecture == DECODER_ONLY
    assert (
        model.run(ENCODER_DECODER, source_text="i love ai", target_text="<start>").architecture
        == ENCODER_DECODER
    )


def test_run_rejects_an_unknown_architecture(model: TransformerVisualiser) -> None:
    with pytest.raises(ValueError, match="unknown architecture"):
        model.run("recurrent", text="i love ai")


def test_block_lookup_raises_for_a_missing_block(model: TransformerVisualiser) -> None:
    with pytest.raises(KeyError):
        model.run_encoder_only("i love ai").block("Decoder block")


def test_the_same_sentence_always_gives_the_same_numbers(
    model: TransformerVisualiser,
) -> None:
    a = model.run_decoder_only("i love artificial")
    b = model.run_decoder_only("i love artificial")
    np.testing.assert_array_equal(a.head["probs"], b.head["probs"])


@pytest.mark.parametrize("text", ["", "   ", "!!!"])
def test_an_empty_sentence_still_produces_a_valid_pass(
    model: TransformerVisualiser, text: str
) -> None:
    run = model.run_encoder_only(text)
    assert run.source.tokens == ["<pad>"]
    assert run.block("Encoder block").output.shape == (1, model.config.d_model)
    assert 0.0 <= float(run.head["score"]) <= 1.0


def test_a_one_word_sentence_attends_only_to_itself(model: TransformerVisualiser) -> None:
    run = model.run_decoder_only("love")
    for head in run.block("Decoder block").attention.heads:
        np.testing.assert_allclose(head.weights, np.ones((1, 1)), atol=1e-12)


def test_max_len_truncates_the_sequence(model: TransformerVisualiser) -> None:
    run = model.run_encoder_only("one two three four five six seven eight", max_len=4)
    assert len(run.source.tokens) == 4
    assert run.source.combined.shape == (4, model.config.d_model)


def test_input_representation_is_the_sum_of_its_two_parts(
    model: TransformerVisualiser,
) -> None:
    trace = model.prepare("i love ai")
    np.testing.assert_allclose(
        trace.combined, trace.token_embeddings + trace.positional, atol=0.0
    )


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_every_architecture_has_runnable_examples(
    model: TransformerVisualiser, architecture: str
) -> None:
    sentences = example_sentences(architecture)
    assert sentences
    for sentence in sentences:
        if architecture == ENCODER_DECODER:
            run = model.run_encoder_decoder(sentence, "<start> mala ai")
        elif architecture == DECODER_ONLY:
            run = model.run_decoder_only(sentence)
        else:
            run = model.run_encoder_only(sentence)
        assert run.blocks
        for block in run.blocks:
            assert np.isfinite(block.output).all()


@pytest.mark.parametrize("n_heads", [1, 2, 4])
def test_every_supported_head_count_runs(n_heads: int) -> None:
    viz = TransformerVisualiser(ModelConfig(d_model=8, n_heads=n_heads, d_ff=16, seed=3))
    run = viz.run_decoder_only("i love artificial intelligence")
    attn = run.block("Decoder block").attention
    assert attn.n_heads == n_heads
    np.testing.assert_allclose(attn.mean_weights().sum(axis=1), 1.0, atol=1e-12)
