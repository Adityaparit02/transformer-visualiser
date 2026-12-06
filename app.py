"""Transformer architecture visualiser -- a Streamlit walk through one forward pass.

Type a sentence, pick one of the three architectures from the course notes, and
watch every step of the computation: tokens, embeddings, positional encoding,
Q/K/V, scaled dot-product scores, the causal mask, softmax, per-head attention
and the output head.  Every number on screen is computed with numpy here and
now -- there is no deep-learning framework anywhere in this project.

The weights are seeded random and have never been trained, which the UI says
out loud: the patterns you see are *structural* (the shape of the computation)
and not semantic (what English means).

Run with::

    streamlit run app.py
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from transformer_viz import charts
from transformer_viz.attention import attention_entropy
from transformer_viz.blocks import MultiHeadTrace
from transformer_viz.embeddings import wavelength
from transformer_viz.models import (
    ARCHITECTURES,
    DECODER_ONLY,
    ENCODER_DECODER,
    ENCODER_ONLY,
    BlockTrace,
    ModelConfig,
    RunTrace,
    TransformerVisualiser,
    example_sentences,
)

MAX_TOKENS = 8

ARCH_BLURB: Dict[str, str] = {
    ENCODER_ONLY: (
        "**Encoder-only.** Every token may look at every other token, left and "
        "right -- attention is *bidirectional*. The block's outputs are averaged "
        "into one vector and a single sigmoid unit turns that into a "
        "positive/negative score. This is the BERT-shaped family, and the "
        "sentiment classifier in the notes."
    ),
    DECODER_ONLY: (
        "**Decoder-only.** A causal mask blocks every future position, so token "
        "*i* may only read tokens *0..i*. The last position's output is projected "
        "over the vocabulary to predict the next word. This is the GPT-shaped "
        "family, and the language model in the notes."
    ),
    ENCODER_DECODER: (
        "**Encoder-decoder.** The encoder reads the whole source sentence "
        "bidirectionally. The decoder runs masked self-attention over what it has "
        "produced so far, then *cross-attention* where the queries come from the "
        "decoder and the keys and values come from the encoder output -- that is "
        "the bridge between the two languages. This is the original translation "
        "transformer, and the English to Marathi system in the notes."
    ),
}

QUERY_AXIS = "query position (token doing the looking)"
KEY_AXIS = "key position (token being looked at)"


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def build_model(d_model: int, n_heads: int, d_ff: int, seed: int) -> TransformerVisualiser:
    """Build (and cache) the visualiser for one configuration."""
    return TransformerVisualiser(ModelConfig(d_model=d_model, n_heads=n_heads, d_ff=d_ff, seed=seed))


def frame(matrix: np.ndarray, rows: Sequence[str], cols: Sequence[str]) -> pd.DataFrame:
    """Wrap a matrix in a labelled DataFrame for the 'show the numbers' view."""
    return pd.DataFrame(np.round(np.asarray(matrix, dtype=float), 4), index=list(rows), columns=list(cols))


def show(fig, table: Optional[pd.DataFrame] = None, label: str = "Show the numbers") -> None:
    """Render a figure, then offer the same values as a table, and free the figure."""
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)
    if table is not None:
        with st.expander(label):
            st.dataframe(table, use_container_width=True)


def uniq(tokens: Sequence[str]) -> List[str]:
    """Axis labels: the token plus its position, so repeated words stay distinct."""
    return [f"{i}:{t}" for i, t in enumerate(tokens)]


def dim_labels(n: int) -> List[str]:
    """Labels for the embedding dimensions."""
    return [f"d{i}" for i in range(n)]


def step(number: int, title: str) -> None:
    """Write a numbered step heading."""
    st.markdown(f"### {number}. {title}")


# --------------------------------------------------------------------------
# page
# --------------------------------------------------------------------------
st.set_page_config(page_title="Transformer visualiser", page_icon=":material/graphic_eq:", layout="wide")
charts.apply_rc()

st.title("How a Transformer actually computes")
st.markdown(
    "One sentence, one forward pass, every intermediate drawn. Real "
    "scaled dot-product attention in numpy -- no PyTorch, no TensorFlow."
)

st.warning(
    "**The weights are random, not trained.** Every projection matrix here is "
    "seeded random, so the model knows nothing about English. What you are "
    "looking at is the *structure* of the computation -- the shapes, the "
    "masking, the fact that every attention row sums to 1 -- and not the "
    "meaning of your sentence. A predicted next word or a sentiment score is "
    "arithmetic on noise; the same seed always gives the same picture.",
    icon=":material/warning:",
)

# --- sidebar ---------------------------------------------------------------
with st.sidebar:
    st.header("Architecture")
    architecture = st.radio("Architecture", ARCHITECTURES, label_visibility="collapsed")

    st.header("Your sentence")
    examples = list(example_sentences(architecture))
    preset_key = f"preset-{architecture}"

    def apply_preset(key: str = preset_key) -> None:
        """Copy a chosen example into the sentence box."""
        choice = st.session_state[key]
        if choice != "(type my own)":
            st.session_state["sentence"] = choice

    st.session_state.setdefault("sentence", examples[0])
    st.selectbox(
        "Start from an example",
        ["(type my own)"] + examples,
        key=preset_key,
        on_change=apply_preset,
    )
    # One sentence box for all three architectures, so switching architecture
    # shows the *same* words running through a different shape of model.
    sentence = st.text_input("Input sentence", key="sentence")

    target = ""
    if architecture == ENCODER_DECODER:
        target = st.text_input(
            "Decoder input (what has been produced so far)",
            value="<start> mala ai",
            help="The notes feed the decoder 'start mala ai avadte' and ask it "
            "to produce 'mala ai avadte end'.",
        )

    st.header("Model size")
    d_model = st.select_slider("d_model (width of the residual stream)", [4, 8, 12, 16], value=8)
    head_choices = [h for h in (1, 2, 4) if d_model % h == 0]
    n_heads = st.select_slider("number of attention heads", head_choices, value=min(2, max(head_choices)))
    seed = st.number_input("random seed", min_value=0, max_value=9999, value=7, step=1)
    st.caption(f"Each head is {d_model // n_heads} dimensions wide (d_model / n_heads).")

model = build_model(int(d_model), int(n_heads), int(d_model) * 2, int(seed))
cfg = model.config

# --- run -------------------------------------------------------------------
if architecture == ENCODER_DECODER:
    run: RunTrace = model.run_encoder_decoder(
        source_text=sentence or "i love ai",
        target_text=target or "<start>",
        max_len=MAX_TOKENS,
    )
elif architecture == DECODER_ONLY:
    run = model.run_decoder_only(text=sentence, max_len=MAX_TOKENS)
else:
    run = model.run_encoder_only(text=sentence, max_len=MAX_TOKENS)

st.info(ARCH_BLURB[architecture])

# --------------------------------------------------------------------------
# 1. tokens
# --------------------------------------------------------------------------
step(1, "Tokenisation -- words become ids")
st.markdown(
    "The sentence is lower-cased and split on whitespace and punctuation. Each "
    "word is looked up in a small fixed vocabulary built from the course notes' "
    "corpora; a word that is not in it still gets a *stable* id from a hash, so "
    "the same word always lands on the same embedding row."
)

src = run.source
token_table = pd.DataFrame(
    {
        "position": list(range(len(src.tokens))),
        "token": src.tokens,
        "id": src.ids,
        "in vocabulary": ["yes" if k else "no (hashed slot)" for k in src.known],
    }
)
if run.target is not None:
    st.caption("Encoder input (the source sentence)")
st.dataframe(token_table, hide_index=True, use_container_width=False)

if run.target is not None:
    st.caption("Decoder input (the target produced so far)")
    st.dataframe(
        pd.DataFrame(
            {
                "position": list(range(len(run.target.tokens))),
                "token": run.target.tokens,
                "id": run.target.ids,
                "in vocabulary": ["yes" if k else "no (hashed slot)" for k in run.target.known],
            }
        ),
        hide_index=True,
        use_container_width=False,
    )

if len(src.tokens) >= MAX_TOKENS:
    st.caption(f"Truncated to {MAX_TOKENS} tokens so the matrices stay readable.")

# --------------------------------------------------------------------------
# 2-4. embedding, positional encoding, their sum
# --------------------------------------------------------------------------
stream_choice = src
if run.target is not None:
    stream_choice = (
        src
        if st.radio(
            "Show the input representation for",
            ["Encoder (source)", "Decoder (target)"],
            horizontal=True,
        )
        == "Encoder (source)"
        else run.target
    )

rows = uniq(stream_choice.tokens)
dims = dim_labels(cfg.d_model)

step(2, "Token embedding -- ids become vectors")
st.markdown(
    f"Each id indexes one row of a `(vocab x {cfg.d_model})` table. In a trained "
    "model these rows carry meaning; here they are seeded random numbers."
)
show(
    charts.heatmap(
        stream_choice.token_embeddings,
        rows,
        dims,
        "Token embeddings",
        "Each row is one word's vector; red is positive, blue is negative, pale grey is near zero.",
        diverging=True,
        xlabel="embedding dimension",
        ylabel="token",
        colorbar_label="value",
    ),
    frame(stream_choice.token_embeddings, rows, dims),
)

step(3, "Positional encoding -- where each word sits")
st.markdown(
    "Attention sees a *set* of tokens, not a sequence, so position has to be "
    "added explicitly. The encoding is a fixed pattern of sines and cosines: "
    r"$PE_{p,2i} = \sin(p / 10000^{2i/d})$ and $PE_{p,2i+1} = \cos(p / 10000^{2i/d})$. "
    "Dimension pairs share a frequency, and the frequency falls as the dimension "
    "index rises, so early dimensions tick fast and late ones tick slowly."
)
show(
    charts.heatmap(
        stream_choice.positional,
        rows,
        dims,
        "Positional encoding",
        "Row = position in the sentence, column = encoding dimension; the banding is the sine/cosine pattern.",
        diverging=True,
        xlabel="encoding dimension",
        ylabel="position",
        colorbar_label="value",
    ),
    frame(stream_choice.positional, rows, dims),
)
curve_dims = [d for d in (0, 1, 2, cfg.d_model - 1) if d < cfg.d_model][:4]
show(
    charts.positional_curves(
        stream_choice.positional,
        curve_dims,
        stream_choice.tokens,
        "Fast dimensions separate neighbouring positions; slow ones separate far-apart ones.",
    )
)
st.caption(
    "Wavelengths of the plotted dimensions, in positions: "
    + ", ".join(f"dim {d} = {wavelength(d, cfg.d_model):,.1f}" for d in curve_dims)
)

step(4, "Add them -- the input to the first block")
show(
    charts.heatmap(
        stream_choice.combined,
        rows,
        dims,
        "Token embedding + positional encoding",
        "This matrix, one row per token, is what the first transformer block actually receives.",
        diverging=True,
        xlabel="dimension",
        ylabel="token",
        colorbar_label="value",
    ),
    frame(stream_choice.combined, rows, dims),
)

# --------------------------------------------------------------------------
# inside a block
# --------------------------------------------------------------------------
st.divider()
st.header("Inside the block")

block_name = (
    st.radio("Block", run.block_names, horizontal=True)
    if len(run.blocks) > 1
    else run.block_names[0]
)
block: BlockTrace = run.block(block_name)
sublayers = block.attentions()
sublayer_name = (
    st.radio("Attention sub-layer", list(sublayers), horizontal=True)
    if len(sublayers) > 1
    else next(iter(sublayers))
)
attn: MultiHeadTrace = sublayers[sublayer_name]

is_cross = attn is block.cross
q_tokens = (run.target.tokens if run.target is not None and block_name.startswith("Decoder") else src.tokens)
k_tokens = src.tokens if is_cross else q_tokens
q_rows, k_cols = uniq(q_tokens), uniq(k_tokens)

head_index = 0
if attn.n_heads > 1:
    head_index = int(
        st.radio(
            "Head",
            list(range(attn.n_heads)),
            format_func=lambda h: f"Head {h + 1}",
            horizontal=True,
        )
    )
head = attn.heads[head_index]
head_tag = f"head {head_index + 1} of {attn.n_heads}"

step(5, "Q, K and V -- three views of the same tokens")
st.markdown(
    "The input is multiplied by three learned matrices to make **queries** "
    "(what each token is looking for), **keys** (what each token offers) and "
    "**values** (what each token passes on). "
    + (
        "In cross-attention the queries come from the **decoder** and the keys "
        "and values from the **encoder output** -- which is exactly how the "
        "target language reaches back into the source language."
        if is_cross
        else "In self-attention all three come from the same matrix."
    )
)
st.caption(
    f"Shown for {head_tag}: the full `d_model`-wide projection is split into "
    f"{attn.n_heads} slices of {cfg.d_head} dimensions, and each slice is one head."
)
head_dims = dim_labels(cfg.d_head)
col_q, col_k, col_v = st.columns(3)
for column, matrix, name, labels, blurb in (
    (col_q, head.q, "Q (queries)", q_rows, "One row per querying token."),
    (col_k, head.k, "K (keys)", k_cols, "One row per key token."),
    (col_v, head.v, "V (values)", k_cols, "What each key token contributes."),
):
    with column:
        show(
            charts.heatmap(
                matrix,
                labels,
                head_dims,
                f"{name} -- {head_tag}",
                blurb,
                diverging=True,
                xlabel="head dimension",
                ylabel="token",
                cell=0.46,
            ),
            frame(matrix, labels, head_dims),
        )

step(6, "Scores -- every query dotted with every key")
st.markdown(
    rf"$QK^\top$ gives one number per (query, key) pair: how well token *i*'s "
    rf"question matches token *j*'s offer. Dividing by $\sqrt{{d_k}} = "
    rf"\sqrt{{{cfg.d_head}}} = {np.sqrt(cfg.d_head):.3f}$ keeps the numbers in a "
    "range where softmax still has a useful gradient -- without it, large "
    "dot products saturate the softmax into a one-hot spike."
)
col_raw, col_scaled = st.columns(2)
with col_raw:
    show(
        charts.heatmap(
            head.raw_scores,
            q_rows,
            k_cols,
            f"Raw scores $QK^\\top$ -- {head_tag}",
            "Row = the token asking, column = the token being asked about; red is a strong match, blue a strong mismatch.",
            diverging=True,
            xlabel=KEY_AXIS,
            ylabel=QUERY_AXIS,
            cell=0.48,
        ),
        frame(head.raw_scores, q_rows, k_cols),
    )
with col_scaled:
    show(
        charts.heatmap(
            head.scaled_scores,
            q_rows,
            k_cols,
            f"Scaled scores $QK^\\top/\\sqrt{{d_k}}$ -- {head_tag}",
            f"The same grid divided by sqrt({cfg.d_head}); the pattern is unchanged, the magnitudes are tamed.",
            diverging=True,
            xlabel=KEY_AXIS,
            ylabel=QUERY_AXIS,
            cell=0.48,
        ),
        frame(head.scaled_scores, q_rows, k_cols),
    )

step(7, "The mask")
if head.allow is None:
    st.success(
        "**No mask here.** "
        + (
            "Cross-attention lets every decoder position read the whole source "
            "sentence -- there is nothing to hide, the source is already complete."
            if is_cross
            else "This is bidirectional attention: every token may read every "
            "other token, in both directions. That is what makes an encoder "
            "good at understanding a sentence and useless at generating one."
        ),
        icon=":material/visibility:",
    )
else:
    st.markdown(
        "A decoder must not read the future, or predicting the next word would "
        "be trivial. The causal mask is strictly lower-triangular *including* "
        "the diagonal: position *i* sees positions 0 to *i* and nothing beyond. "
        "Blocked cells are set to a large negative number **before** the softmax, "
        "so after it they are exactly zero."
    )
    show(
        charts.mask_grid(
            head.allow,
            q_rows,
            "Everything above the diagonal is the future, and it is switched off.",
        ),
        frame(head.allow.astype(int), q_rows, k_cols),
    )
    show(
        charts.heatmap(
            head.scaled_scores,
            q_rows,
            k_cols,
            f"Scores after masking -- {head_tag}",
            "The same scaled scores, with the blocked future positions greyed out.",
            diverging=True,
            allow=head.allow,
            xlabel=KEY_AXIS,
            ylabel=QUERY_AXIS,
        ),
        frame(head.masked_scores, q_rows, k_cols),
    )

step(8, "Softmax -- scores become attention weights")
st.markdown(
    "Softmax turns each row of scores into a probability distribution over the "
    "key tokens: every weight is positive and **each row sums to exactly 1**. "
    "That is the whole trick -- each token's new representation is a weighted "
    "average of the value vectors, and these are the weights."
)
show(
    charts.heatmap(
        head.weights,
        q_rows,
        k_cols,
        f"Attention weights -- {head_tag}",
        "Read a row left to right: that is how one token spreads its attention over the others. Darker means more attention.",
        allow=head.allow,
        xlabel=KEY_AXIS,
        ylabel=QUERY_AXIS,
        colorbar_label="weight",
        fmt="0.3f",
    ),
    frame(head.weights, q_rows, k_cols),
)
row_sums = head.weights.sum(axis=1)
entropy = attention_entropy(head.weights)
st.dataframe(
    pd.DataFrame(
        {
            "query token": q_rows,
            "row sum": np.round(row_sums, 6),
            "entropy (bits)": np.round(entropy, 3),
            "max weight on": [k_cols[int(i)] for i in head.weights.argmax(axis=1)],
        }
    ),
    hide_index=True,
    use_container_width=False,
)
st.caption(
    "Entropy near log2(number of visible tokens) means the row is spread evenly -- "
    "which is what untrained weights usually give you. A trained head would be "
    "far more peaked."
)

if attn.n_heads > 1:
    step(9, "Every head at once")
    st.markdown(
        "Each head attends in its own subspace, so one head can track position "
        "while another tracks something else entirely. Their outputs are "
        "concatenated back to `d_model` and mixed by one more matrix, $W_O$."
    )
    head_cols = st.columns(min(attn.n_heads, 4))
    for h, trace in enumerate(attn.heads):
        with head_cols[h % len(head_cols)]:
            show(
                charts.heatmap(
                    trace.weights,
                    q_rows,
                    k_cols,
                    f"Head {h + 1}",
                    f"Attention weights of head {h + 1}.",
                    allow=trace.allow,
                    xlabel=KEY_AXIS,
                    ylabel=QUERY_AXIS,
                    cell=0.42,
                    fmt="0.2f",
                ),
                frame(trace.weights, q_rows, k_cols),
                label=f"Show the numbers (head {h + 1})",
            )
    next_step = 10
else:
    next_step = 9

step(next_step, "Concatenate the heads, then mix")
col_concat, col_proj = st.columns(2)
with col_concat:
    show(
        charts.heatmap(
            attn.concat,
            q_rows,
            dims,
            "Heads concatenated",
            f"The {attn.n_heads} head outputs laid side by side, back to {cfg.d_model} dimensions.",
            diverging=True,
            xlabel="dimension",
            ylabel="token",
            cell=0.46,
        ),
        frame(attn.concat, q_rows, dims),
    )
with col_proj:
    show(
        charts.heatmap(
            attn.projected,
            q_rows,
            dims,
            "After the output projection $W_O$",
            "What the residual stream receives from this attention sub-layer.",
            diverging=True,
            xlabel="dimension",
            ylabel="token",
            cell=0.46,
        ),
        frame(attn.projected, q_rows, dims),
    )

step(next_step + 1, "Add & normalise, feed-forward, add & normalise")
st.markdown(
    "The sub-layer's output is *added back* to its input (the residual "
    "connection, so nothing is lost) and the sum is layer-normalised to zero "
    "mean and unit variance per row. Then a small position-wise network -- "
    f"`{cfg.d_model} -> {cfg.d_ff} -> {cfg.d_model}` with a ReLU in the middle -- "
    "is applied to each token independently, and added and normalised again."
)
post_attn = block.post_attention.normalized
col_a, col_b, col_c = st.columns(3)
with col_a:
    show(
        charts.heatmap(
            post_attn,
            q_rows,
            dims,
            "After add & norm",
            "Attention output plus its input, normalised row by row.",
            diverging=True,
            xlabel="dimension",
            ylabel="token",
            cell=0.44,
        ),
        frame(post_attn, q_rows, dims),
    )
with col_b:
    show(
        charts.heatmap(
            block.ffn.hidden,
            q_rows,
            dim_labels(cfg.d_ff),
            "Feed-forward hidden layer (after ReLU)",
            "Each token goes through the same little network on its own; grey-blue zeros are the ReLU clipping negatives.",
            xlabel="hidden unit",
            ylabel="token",
            cell=0.38,
            annotate=False,
        ),
        frame(block.ffn.hidden, q_rows, dim_labels(cfg.d_ff)),
    )
with col_c:
    show(
        charts.heatmap(
            block.output,
            q_rows,
            dims,
            "Block output",
            "What the next block -- or the output head -- receives.",
            diverging=True,
            xlabel="dimension",
            ylabel="token",
            cell=0.44,
        ),
        frame(block.output, q_rows, dims),
    )

if block.cross is not None and not is_cross:
    st.caption(
        "This decoder block also ran a cross-attention sub-layer between the two "
        "add & norm steps -- switch the sub-layer selector above to see it."
    )

# --------------------------------------------------------------------------
# output head
# --------------------------------------------------------------------------
st.divider()
st.header("The output head")

if architecture == ENCODER_ONLY:
    pooled = np.asarray(run.head["pooled"])
    score = float(run.head["score"])
    st.markdown(
        "The encoder's token outputs are averaged into a single sentence vector "
        "(global average pooling), and one dense unit plus a sigmoid turns that "
        f"into a score. Logit = {float(run.head['logit']):+.4f}, "
        f"sigmoid = {score:.4f}, so this untrained model calls it "
        f"**{run.head['label']}**."
    )
    show(
        charts.heatmap(
            pooled.reshape(1, -1),
            ["sentence"],
            dims,
            "Pooled sentence vector",
            "The block's token rows averaged down to one vector per sentence.",
            diverging=True,
            xlabel="dimension",
            ylabel="",
            cell=0.5,
        ),
        frame(pooled.reshape(1, -1), ["sentence"], dims),
    )
    show(
        charts.sentiment_meter(
            score,
            "An untrained classifier: this number is arithmetic on random weights, not an opinion about your sentence.",
        )
    )

else:
    top_tokens = list(run.head["top_tokens"])
    top_probs = np.asarray(run.head["top_probs"], dtype=float)
    last_token = (run.target.tokens if run.target is not None else src.tokens)[-1]
    st.markdown(
        f"The last position's output vector (`{last_token}`) is multiplied by an "
        f"unembedding matrix to give one logit per vocabulary entry, and softmax "
        "turns those into probabilities over the next word. With a vocabulary of "
        f"{model.tokenizer.vocab_size} ids, a uniform guess would be "
        f"{1 / model.tokenizer.vocab_size:.4f}."
    )
    show(
        charts.ranked_bars(
            [f"{t}" for t in top_tokens],
            top_probs,
            "Most likely next token",
            "Untrained weights, so this ranking is noise -- what matters is that it is a proper distribution over the vocabulary.",
            xlabel="probability",
        ),
        pd.DataFrame(
            {
                "rank": range(1, len(top_tokens) + 1),
                "token": top_tokens,
                "id": list(run.head["top_ids"]),
                "probability": np.round(top_probs, 6),
            }
        ).set_index("rank"),
    )
    st.caption(
        f"Full distribution sums to {float(np.sum(np.asarray(run.head['probs']))):.6f}."
    )

    if architecture == ENCODER_DECODER:
        cross = run.block("Decoder block").cross
        assert cross is not None
        st.subheader("The bridge: cross-attention, averaged over heads")
        st.markdown(
            "This is the one grid where the two sentences meet: every decoder "
            "token (row) against every source token (column). In a trained "
            "model this is where word alignment shows up."
        )
        show(
            charts.heatmap(
                cross.mean_weights(),
                uniq(run.target.tokens),
                uniq(src.tokens),
                "Cross-attention, mean of all heads",
                "Row = a token the decoder is producing, column = a word of the source sentence it is reading.",
                xlabel="source token (encoder output)",
                ylabel="target token (decoder)",
                colorbar_label="weight",
                fmt="0.3f",
            ),
            frame(cross.mean_weights(), uniq(run.target.tokens), uniq(src.tokens)),
        )

st.divider()
st.caption(
    f"d_model {cfg.d_model} | heads {cfg.n_heads} | d_head {cfg.d_head} | "
    f"d_ff {cfg.d_ff} | seed {cfg.seed} | vocabulary {model.tokenizer.vocab_size} ids. "
    "Every figure above was computed with numpy in this process."
)
