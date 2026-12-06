"""Tokenizer tests, including the edge cases the Streamlit app can hit."""

from __future__ import annotations

import pytest

from transformer_viz.tokenizer import PAD, SPECIALS, UNK, Tokenizer


@pytest.fixture(scope="module")
def tok() -> Tokenizer:
    return Tokenizer.build()


# --------------------------------------------------------------------------
# edge cases
# --------------------------------------------------------------------------
@pytest.mark.parametrize("text", ["", "   ", "\n\t  \n"])
def test_empty_or_blank_text_gives_no_tokens(tok: Tokenizer, text: str) -> None:
    tokens, ids = tok.encode(text)
    assert tokens == []
    assert ids == []


@pytest.mark.parametrize("text", ["...", "!!!", "?,;:", "-- ---", "@#$%^&*()"])
def test_pure_punctuation_gives_no_tokens(tok: Tokenizer, text: str) -> None:
    tokens, _ = tok.encode(text)
    assert tokens == []


def test_punctuation_is_stripped_from_around_words(tok: Tokenizer) -> None:
    tokens, _ = tok.encode("Hello, world!  (Really?)")
    assert tokens == ["hello", "world", "really"]


def test_a_single_token_is_a_one_element_sequence(tok: Tokenizer) -> None:
    tokens, ids = tok.encode("love")
    assert tokens == ["love"]
    assert len(ids) == 1


def test_one_token_with_trailing_punctuation_is_still_one_token(tok: Tokenizer) -> None:
    tokens, _ = tok.encode("  Love!  ")
    assert tokens == ["love"]


def test_text_is_lowercased(tok: Tokenizer) -> None:
    assert tok.encode("LOVE Ai")[0] == ["love", "ai"]


def test_apostrophes_stay_inside_a_word(tok: Tokenizer) -> None:
    assert tok.split("don't") == ["don't"]


def test_digits_survive_tokenisation(tok: Tokenizer) -> None:
    assert tok.split("gpt 4 is here") == ["gpt", "4", "is", "here"]


# --------------------------------------------------------------------------
# ids
# --------------------------------------------------------------------------
def test_specials_occupy_the_first_ids(tok: Tokenizer) -> None:
    for index, special in enumerate(SPECIALS):
        assert tok.stoi[special] == index
    assert tok.stoi[PAD] == 0


def test_known_corpus_words_are_in_the_vocabulary(tok: Tokenizer) -> None:
    for word in ("i", "love", "ai", "course", "confused", "mala", "avadte"):
        assert tok.is_known(word), word
        assert tok.token_id(word) < tok.base_size


def test_unknown_words_hash_into_the_reserved_slots(tok: Tokenizer) -> None:
    unknown = "zzzqqxx"
    assert not tok.is_known(unknown)
    assert tok.base_size <= tok.token_id(unknown) < tok.vocab_size


def test_the_same_unknown_word_always_gets_the_same_id(tok: Tokenizer) -> None:
    assert tok.token_id("zzzqqxx") == tok.token_id("zzzqqxx")
    assert Tokenizer.build().token_id("zzzqqxx") == tok.token_id("zzzqqxx")


def test_every_id_is_inside_the_embedding_table(tok: Tokenizer) -> None:
    _, ids = tok.encode("quantum flubber ai love xyzzy")
    assert all(0 <= i < tok.vocab_size for i in ids)


def test_start_and_end_markers_survive_as_single_tokens(tok: Tokenizer) -> None:
    tokens, _ = tok.encode("<start> mala ai avadte <end>")
    assert tokens == ["<start>", "mala", "ai", "avadte", "<end>"]


# --------------------------------------------------------------------------
# truncation, padding, decoding
# --------------------------------------------------------------------------
def test_max_len_truncates_and_never_pads(tok: Tokenizer) -> None:
    tokens, ids = tok.encode("one two three four five six", max_len=3)
    assert len(tokens) == len(ids) == 3
    tokens, ids = tok.encode("one two", max_len=5)
    assert len(tokens) == len(ids) == 2


def test_pad_fills_to_exactly_the_requested_length(tok: Tokenizer) -> None:
    padded = tok.pad([5, 6], 5)
    assert padded == [5, 6, 0, 0, 0]
    assert tok.pad([1, 2, 3, 4], 2) == [1, 2]


def test_decode_round_trips_known_words(tok: Tokenizer) -> None:
    tokens, ids = tok.encode("i love ai")
    assert tok.decode(ids) == tokens


def test_decode_maps_hashed_ids_back_to_unk(tok: Tokenizer) -> None:
    _, ids = tok.encode("zzzqqxx")
    assert tok.decode(ids) == [UNK]


def test_vocab_size_is_the_base_plus_the_hashed_slots(tok: Tokenizer) -> None:
    assert tok.vocab_size == tok.base_size + tok.extra_slots
    assert tok.base_size == len(tok.itos)
