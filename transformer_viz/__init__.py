"""An interactive, honest visualiser of the three transformer architectures.

The package computes real scaled dot-product attention with numpy and seeded
random weights, keeping every intermediate so a Streamlit UI can draw it.
"""

from .attention import (
    attention_entropy,
    causal_mask,
    combine_heads,
    layer_norm,
    scaled_dot_product_attention,
    softmax,
    split_heads,
)
from .blocks import ModelConfig
from .embeddings import positional_encoding, positional_encoding_at, wavelength
from .models import (
    ARCHITECTURES,
    DECODER_ONLY,
    ENCODER_DECODER,
    ENCODER_ONLY,
    TransformerVisualiser,
)
from .tokenizer import Tokenizer

__all__ = [
    "ARCHITECTURES",
    "DECODER_ONLY",
    "ENCODER_DECODER",
    "ENCODER_ONLY",
    "ModelConfig",
    "Tokenizer",
    "TransformerVisualiser",
    "attention_entropy",
    "causal_mask",
    "combine_heads",
    "layer_norm",
    "positional_encoding",
    "positional_encoding_at",
    "scaled_dot_product_attention",
    "softmax",
    "split_heads",
    "wavelength",
]

__version__ = "1.0.0"
