# Transformer architecture visualiser

An interactive, step-by-step picture of **how a Transformer actually computes** —
tokens in, attention weights out, with every intermediate matrix drawn on screen.

It covers the three architectures side by side:

| Architecture | Task | Attention | Family |
|---|---|---|---|
| **Encoder-only** | sentiment classification | bidirectional self-attention | BERT-shaped |
| **Decoder-only** | language modelling (next word) | causal / masked self-attention | GPT-shaped |
| **Encoder-decoder** | translation (English → Marathi) | bidirectional encoder + masked decoder + **cross-attention** | the original Transformer |

Type a sentence, pick an architecture, pick a head, and the app walks through the
forward pass one numbered step at a time.

![The decoder-only walkthrough: tokens, embeddings, positional encoding and the
input to the first block](docs/preview.png)

---

## Everything here is real arithmetic, and the weights are random

Two honest claims, both of which the app repeats in its own UI:

1. **The maths is real.** Every number on screen is computed in this process with
   **numpy** — the dot products, the `/ sqrt(d_k)` scaling, the mask, the softmax,
   the multi-head split and concatenation, layer normalisation, the feed-forward
   network, the output projections. There is **no PyTorch and no TensorFlow**
   anywhere in this repository, and none in `requirements.txt`.
2. **The model is untrained.** Every projection matrix is seeded random
   (Glorot-uniform), so the model knows nothing whatsoever about English. What
   the pictures show is therefore **structural** — the shapes, the masking, the
   fact that every attention row sums to exactly 1 — and never **semantic**. A
   predicted next word or a sentiment score here is arithmetic on noise. The same
   seed always produces the same picture, so a given sentence is reproducible.

That second point is the whole reason the app says it out loud in a banner: a
visualiser that quietly implied "the model understood your sentence" would be
teaching the wrong lesson.

---

## What you see, step by step

1. **Tokenisation** — the sentence is lower-cased and split into word tokens; each
   gets a vocabulary id. Words outside the small fixed vocabulary are hashed to a
   stable reserved slot, so any sentence works and the same word always lands on
   the same embedding row.
2. **Token embedding** — ids index a `(vocab × d_model)` table; one heatmap row
   per word.
3. **Positional encoding** — the fixed sine/cosine pattern,
   `PE[p, 2i] = sin(p / 10000^(2i/d))` and `PE[p, 2i+1] = cos(p / 10000^(2i/d))`,
   drawn both as a grid and as one line per dimension, with each dimension's
   wavelength printed underneath.
4. **Their sum** — the matrix the first block actually receives.
5. **Q, K and V** — the three projections, shown for the selected head, with the
   `d_model → n_heads × d_head` split spelled out.
6. **Scores** — `QKᵀ` and then `QKᵀ / sqrt(d_k)`, with the tokens labelled on
   **both** axes: rows are the query (the token doing the looking), columns the
   key (the token being looked at).
7. **The mask** — for a decoder, the causal mask grid (`1 = allowed, 0 = blocked`)
   and the scores with the future greyed out. For an encoder or for
   cross-attention, the app says plainly that there is no mask, and why.
8. **Softmax** — the attention weights, plus a table of per-row sums (all 1.0) and
   per-row entropy, so "untrained heads are nearly flat" is visible rather than
   asserted.
9. **Every head at once** — small multiples, one grid per head.
10. **Concatenate and mix** — the heads joined back to `d_model` and projected
    through `W_O`.
11. **Add & norm → feed-forward → add & norm** — the residual stream and the
    position-wise network.
12. **The output head** — a sigmoid sentiment meter (encoder-only), a ranked
    next-token distribution (decoder-only and encoder-decoder), and the
    head-averaged **cross-attention** grid where the two sentences meet.

Every heatmap carries the real token labels on both axes and a one-line
plain-English caption saying what the viewer is looking at, and every figure has
a "Show the numbers" table underneath, so no value is reachable only by eye.

---

## Install and run

Requires Python 3.10 or newer.

```bash
git clone https://github.com/Adityaparit02/transformer-visualiser.git
cd transformer-visualiser

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Then open <http://localhost:8501>.

### Controls

| Control | What it does |
|---|---|
| **Architecture** | switches between encoder-only, decoder-only and encoder-decoder |
| **Input sentence** | your own words; it carries over when you switch architecture, so you can watch the same sentence run through a different shape of model |
| **Start from an example** | the example sentences used by the course notes |
| **Decoder input** | encoder-decoder only: what the decoder has produced so far (the notes feed it `<start> mala ai avadte`) |
| **d_model / heads / seed** | model size and the master seed; small sizes keep the matrices readable |
| **Block / sub-layer / head** | which block, which attention sub-layer (self or cross) and which head to open up |

Sequences are truncated to 8 tokens so every matrix stays legible on screen.

---

## Tests

```bash
pytest            # 130 tests
```

The suite checks the properties that make the pictures trustworthy, not just that
the code runs:

- **softmax** rows sum to 1, stay positive, are shift-invariant, and survive
  values large enough to overflow a naive implementation;
- the **causal mask** is lower-triangular including the diagonal — the blocked
  region is *strictly* upper-triangular, row *i* can read exactly *i + 1*
  positions, and masked attention puts exactly zero (not merely a small number)
  on the future;
- **attention weight rows sum to 1**, masked or not, including the ragged
  query/key lengths of cross-attention, and the output never leaves the range
  spanned by the value rows;
- **positional encoding** has the right shape for even and odd `d_model`, matches
  sin/cos column by column, and each dimension **repeats after exactly one
  wavelength** and flips sign after half of one (checked at non-integer
  positions, which is what `positional_encoding_at` is for);
- **multi-head split/concat round-trips** exactly for every head count, slices
  contiguous dimensions, and rejects a head count that does not divide `d_model`;
- **tokenizer edge cases** — empty and whitespace-only strings, pure punctuation,
  punctuation around words, a single token, apostrophes, digits, truncation,
  padding, decoding, and the stability of hashed ids for unknown words;
- the **three architectures** end to end — the encoder is unmasked, the decoder is
  masked, cross-attention bridges target rows to source columns, the next-token
  distribution sums to 1 over the whole vocabulary, and a one-word sentence
  attends only to itself;
- the **charts** — both axes labelled with the tokens, a caption on every figure,
  blocked cells drawn in an out-of-ramp grey so "blocked" never looks like "a
  small weight", a monotone single-hue sequential ramp and a neutral diverging
  midpoint.

---

## Project structure

```
transformer-viz/
├── app.py                     # the Streamlit walkthrough
├── transformer_viz/
│   ├── tokenizer.py           # word tokenizer + fixed vocabulary, stable hashing for OOV
│   ├── embeddings.py          # embedding table, sinusoidal positional encoding, wavelengths
│   ├── attention.py           # softmax, masks, scaled dot-product attention, head split/concat
│   ├── blocks.py              # seeded weights, multi-head attention, FFN, add & norm
│   ├── models.py              # the three architectures, each returning a full trace
│   ├── charts.py              # every matplotlib figure, one visual system
│   └── theme.py               # colour and typography tokens
├── tests/                     # pytest suite
├── requirements.txt
└── README.md
```

The design is one idea: **keep the trace.** Each forward pass returns every
intermediate array it produced — `AttentionTrace`, `MultiHeadTrace`,
`BlockTrace`, `RunTrace` — instead of throwing them away, so the UI can *draw*
each step rather than describe it.

### Chart conventions

- **Magnitude** (attention weights, probabilities) uses a single blue hue,
  light → dark. **Signed values** (embeddings, Q/K/V, raw scores) use a
  blue ↔ red diverging ramp centred on zero, with a neutral grey midpoint so
  "no signal" reads as nothing. Never a rainbow.
- Masked cells are a flat grey from outside both ramps.
- Categorical colours are assigned in fixed order and never cycled; gridlines and
  axes are recessive hairlines; the data is the only loud thing.

---

## Limitations, stated plainly

- **One block per stack.** Real models stack dozens; the point here is to make one
  block completely legible, not to be a model.
- **No training, no gradients, no dropout** — this is the forward pass only.
- **Word-level tokenisation**, not byte-pair encoding, so "transformers" is one
  token rather than two or three.
- **No KV cache and no autoregressive loop** — the decoder is shown predicting
  *one* next token from the sequence you give it, not generating a continuation.
- **Post-norm** (`LayerNorm(x + sublayer(x))`), as in the original paper and the
  course notes; most modern models are pre-norm.
- Layer normalisation has **no learned gain or bias**, since there is nothing to
  learn here.

---

## Credit

The three architectures, the pipeline order and the example sentences follow
course notes 69–71 (decoder-only language modelling, encoder-decoder neural
machine translation, encoder-only sentiment classification with self-attention)
from the Marvellous Infosystems Python and Data Science course; the
implementation, visualisations and tests in this repository are my own.
