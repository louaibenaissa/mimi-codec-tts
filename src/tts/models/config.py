import math
from dataclasses import dataclass
from typing import Literal

import torch.nn as nn

from .attention import MultiHeadAttention, GroupedQueryAttention, MultiheadLatentAttention


@dataclass
class ModelConfig:
    """One transformer stack. TTSModel uses two instances: temporal and depth."""
    d_model: int = 128
    d_ff: int | None = None
    d_compressed: int = 32
    n_kv_heads: int = 2
    n_heads: int = 8
    bias: bool = False
    dropout: float = 0.0  # attention probabilities, residual branches and (temporal) input embeddings
    attn_type: Literal["mha", "gqa", "mla"] = "mha"
    vocab_size: int = 2048
    max_seq_len: int = 128
    n_layers: int = 2

    d_rope: int = 16
    rope_base: float = 10000.0

    def __post_init__(self):
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads!"
        assert self.attn_type in ["mha", "gqa", "mla"], "invalid attention type!"
        if self.attn_type == "gqa":
            assert self.n_heads % self.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads!"
        assert self.d_rope % 2 == 0, "d_rope needs to be even!"
        if self.d_ff is None:
            self.d_ff = 64 * math.ceil((8 / 3 * self.d_model) / 64)


@dataclass
class TTSConfig:
    """Settings of the TTS model as a whole (not of one transformer stack)."""
    n_codebooks: int = 8
    pad_id: int = 0                # text PAD id: those positions are masked out of attention
    semantic_weight: float = 2.0   # loss weight of codebook 1 vs 1.0 for the others
    prefix_lm: bool = True         # text tokens attend to each other in both directions
    # Input corruption (training only, temporal transformer input only; targets are never corrupted).
    # At generation the model is fed its own sampled codes, which for codebooks 2-8 are far from the real
    # ones; training on clean codes lets it lean on them (and memorize clips through them).
    acoustic_noise: float = 0.2    # prob. of replacing each codebook 2-8 input code by a random code
    acoustic_drop: float = 0.1     # prob. of removing codebooks 2-8 from a frame's input altogether
    semantic_noise: float = 0.0    # same as acoustic_noise, for codebook 1


def build_attention(cfg: ModelConfig) -> nn.Module:
    match cfg.attn_type:
        case "mha":
            return MultiHeadAttention(d_model=cfg.d_model, n_heads=cfg.n_heads,
                                      max_seq_len=cfg.max_seq_len, rope_base=cfg.rope_base,
                                      dropout=cfg.dropout, bias=cfg.bias)
        case "mla":
            return MultiheadLatentAttention(d_model=cfg.d_model, d_compressed=cfg.d_compressed, n_heads=cfg.n_heads,
                                            max_seq_len=cfg.max_seq_len, rope_base=cfg.rope_base,
                                            dropout=cfg.dropout, bias=cfg.bias)
        case "gqa":
            return GroupedQueryAttention(d_model=cfg.d_model, n_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads,
                                         max_seq_len=cfg.max_seq_len, rope_base=cfg.rope_base,
                                         dropout=cfg.dropout, bias=cfg.bias)
        case _:
            raise ValueError(f"Invalid attention type {cfg.attn_type}!")
