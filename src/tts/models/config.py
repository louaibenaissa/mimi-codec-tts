import math 
from typing import Literal
from dataclasses import dataclass

import torch
import torch as nn
import torch.nn.functional as F

from attention import MultiHeadAttention, GroupedQueryAttention, MultiheadLatentAttention


@dataclass 
class ModelConfig:
    d_model : int = 128
    d_ff : int | None = None
    d_compressed : int = 32
    n_kv_heads : int = 2
    n_heads : int = 8
    bias : bool = False 
    dropout : float = 0.0
    attn_type : Literal["mha","gqa","mla"] = "mha"
    vocab_size : int = 2048
    max_seq_len : int = 128
    n_layers : int = 2

    d_rope : int = 16
    rope_base : float = 10000.0

    def __post_init__(self) : 
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads!"
        assert self.attn_type in ["mha","gqa","mla"], "invalid attention type!"
        if self.attn_type == "gqa":
            assert (self.n_heads % self.n_kv_heads == 0),"n_heads must be divisible by n_kv_heads!"
        assert self.d_rope %2 == 0,"d_rope needs to be even!"
        if self.d_ff is None : 
            self.d_ff = 64* math.ceil((8/3 * self.d_model)/64)  
        
def build_attention(cfg: ModelConfig) -> nn.Module : 
    match cfg.attn_type : 
        case "mha":
            return MultiHeadAttention(d_model=cfg.d_model, n_heads=cfg.n_heads, 
                                       max_seq_len=cfg.max_seq_len, rope_base=cfg.rope_base,
                                       dropout=cfg.dropout, bias=cfg.bias)
        case "mla":
            return MultiheadLatentAttention(d_model=cfg.d_model, d_compressed=cfg.d_compressed, n_heads=cfg.n_heads,
                                            max_seq_len=cfg.max_seq_len, rope_base=cfg.rope_base,
                                            dropout=cfg.dropout, bias=cfg.bias)
        case "gqa":
            return  GroupedQueryAttention(d_model=cfg.d_model, n_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads,
                                         max_seq_len=cfg.max_seq_len,rope_base=cfg.rope_base,
                                         dropout=cfg.dropout, bias=cfg.bias)
        case _:
            raise ValueError(f"Invalid attention type {cfg.attn_type}!")