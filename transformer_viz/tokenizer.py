"""Whitespace/word tokeniser with a small fixed vocabulary.

The vocabulary is built from the example sentences in the course notes this
project visualises (a sentiment corpus, a language-modelling corpus and a
tiny English->Marathi parallel corpus).  Words outside that corpus are still
given a *stable* id -- derived from a CRC32 of the word -- so the visualiser
works on any sentence the user types and produces the same picture every time.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

PAD: str = "<pad>"
UNK: str = "<unk>"
START: str = "<start>"
END: str = "<end>"
SPECIALS: Tuple[str, ...] = (PAD, UNK, START, END)

#: Sentences used in note 71 (sentiment classification, encoder-only).
SENTIMENT_CORPUS: Tuple[str, ...] = (
    "this course is very good",
    "teaching is very clear",
    "teaching is excellent",
    "this class is helpful",
    "teacher explained very well",
    "this course is boring",
    "this course is confusing",
    "i did not understand",
    "teaching is not clear",
    "i am confused",
)

#: Sentences used in note 69 (language modelling, decoder-only).
LANGUAGE_MODEL_CORPUS: Tuple[str, ...] = (
    "i love artificial intelligence",
    "machine learning is powerful",
    "deep learning is amazing",
    "i love ai",
)

#: The parallel pair used in note 70 (machine translation, encoder-decoder).
TRANSLATION_CORPUS: Tuple[str, ...] = (
    "i love ai",
    "mala ai avadte",
    "machine learning is interesting",
)

#: Number of hashed slots reserved for words outside the fixed corpus.
EXTRA_SLOTS: int = 64

_WORD_RE = re.compile(r"[a-z0-9']+")


def _corpus_words() -> List[str]:
    """Return the sorted unique words of every corpus in the course notes."""
    words = set()
    for corpus in (SENTIMENT_CORPUS, LANGUAGE_MODEL_CORPUS, TRANSLATION_CORPUS):
        for sentence in corpus:
            words.update(_WORD_RE.findall(sentence.lower()))
    return sorted(words)


@dataclass(frozen=True)
class Tokenizer:
    """Maps text to token ids and back.

    Attributes:
        itos: id -> token for the fixed part of the vocabulary.
        stoi: token -> id for the fixed part of the vocabulary.
        extra_slots: how many hashed ids are reserved for unseen words.
    """

    itos: Tuple[str, ...]
    stoi: Dict[str, int]
    extra_slots: int = EXTRA_SLOTS

    @classmethod
    def build(cls) -> "Tokenizer":
        """Build the tokenizer from the specials plus every corpus word."""
        itos = tuple(SPECIALS) + tuple(_corpus_words())
        stoi = {tok: i for i, tok in enumerate(itos)}
        return cls(itos=itos, stoi=stoi)

    @property
    def base_size(self) -> int:
        """Number of ids backed by a real vocabulary entry."""
        return len(self.itos)

    @property
    def vocab_size(self) -> int:
        """Total id space, including the hashed slots for unseen words."""
        return self.base_size + self.extra_slots

    def split(self, text: str) -> List[str]:
        """Split raw text into lowercase word tokens.

        ``<start>`` and ``<end>`` written literally in the text are preserved,
        and so are the bare words ``start`` and ``end`` when they open or close
        a decoder sequence, matching the notation used in the course notes.
        """
        text = text.lower().replace("<start>", " <start> ").replace("<end>", " <end> ")
        out: List[str] = []
        for chunk in text.split():
            if chunk in SPECIALS:
                out.append(chunk)
                continue
            out.extend(_WORD_RE.findall(chunk))
        return out

    def token_id(self, token: str) -> int:
        """Return a stable id for ``token``.

        Known words use their vocabulary index.  Unknown words are hashed into
        the reserved slots so the same word always lands on the same embedding.
        """
        if token in self.stoi:
            return self.stoi[token]
        digest = zlib.crc32(token.encode("utf-8"))
        return self.base_size + digest % self.extra_slots

    def encode(self, text: str, max_len: int | None = None) -> Tuple[List[str], List[int]]:
        """Tokenise ``text`` and return ``(tokens, ids)``.

        Args:
            text: the raw sentence.
            max_len: if given, truncate (never pad) to this many tokens, so the
                visualiser's matrices stay small enough to read.
        """
        tokens = self.split(text)
        if max_len is not None:
            tokens = tokens[:max_len]
        return tokens, [self.token_id(t) for t in tokens]

    def pad(self, ids: Sequence[int], length: int) -> List[int]:
        """Right-pad ``ids`` with the pad id to exactly ``length`` entries."""
        ids = list(ids[:length])
        return ids + [self.stoi[PAD]] * (length - len(ids))

    def decode(self, ids: Sequence[int]) -> List[str]:
        """Map ids back to tokens; hashed ids come back as ``<unk>``."""
        return [self.itos[i] if i < self.base_size else UNK for i in ids]

    def is_known(self, token: str) -> bool:
        """Whether ``token`` has a real vocabulary entry (not a hashed slot)."""
        return token in self.stoi
