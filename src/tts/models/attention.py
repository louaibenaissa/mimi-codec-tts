"""Attention variants (MHA / GQA / MLA), all on top of PyTorch's fused scaled_dot_product_attention.

Every variant takes an optional boolean `attn_mask` broadcastable to (B, n_heads, N, N), where True means
"query i may attend to key j". Without a mask, `is_causal` selects plain causal attention (fastest path).
Callers that pass a mask must leave at least one True per row (e.g. the diagonal), or that row becomes NaN.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .positional import RotaryEmbedding


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_mask: torch.Tensor | None,
           is_causal: bool, dropout_p: float) -> torch.Tensor:
    """q, k, v: (B, n_heads, N, d_head) -> (B, n_heads, N, d_head)."""
    if attn_mask is not None:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p)
    return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, dropout_p=dropout_p)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, rope_base: float = 10000.0,
                 dropout: float = 0.0, bias: bool = False):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_model = d_model
        self.w_qkv = nn.Linear(d_model, 3 * d_model, bias)
        self.w_out = nn.Linear(d_model, d_model, bias)
        self.rope = RotaryEmbedding(d_head=self.d_head, max_seq_len=max_seq_len, base=rope_base)
        self.dropout = dropout  # on the attention probabilities

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None, is_causal: bool = True) -> torch.Tensor:
        B, N, _ = x.shape
        q, k, v = self.w_qkv(x).split(self.d_model, dim=-1)
        q = self.rope(q.view(B, N, self.n_heads, self.d_head).transpose(1, 2))  # (B, n_heads, N, d_head)
        k = self.rope(k.view(B, N, self.n_heads, self.d_head).transpose(1, 2))
        v = v.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        out = attend(q, k, v, attn_mask, is_causal, self.dropout if self.training else 0.0)
        return self.w_out(out.transpose(1, 2).reshape(B, N, self.d_model))


class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, max_seq_len: int, rope_base: float = 10000.0,
                 dropout: float = 0.0, bias: bool = False):
        super().__init__()
        assert d_model % n_heads == 0, "d_model needs to be divisible by n_heads"
        assert n_heads % n_kv_heads == 0, "n_heads needs to be divisible by n_kv_heads"
        self.n_heads = n_heads
        self.d_model = d_model
        self.d_head = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads
        self.n_kv_heads = n_kv_heads
        self.w_qkv = nn.Linear(d_model, self.d_head * (n_heads + 2 * n_kv_heads), bias)
        self.w_out = nn.Linear(d_model, d_model, bias)
        self.rope = RotaryEmbedding(d_head=self.d_head, max_seq_len=max_seq_len, base=rope_base)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None, is_causal: bool = True) -> torch.Tensor:
        B, N, _ = x.shape
        kv_dim = self.n_kv_heads * self.d_head
        q, k, v = self.w_qkv(x).split((self.d_model, kv_dim, kv_dim), dim=-1)
        q = self.rope(q.view(B, N, self.n_heads, self.d_head).transpose(1, 2))
        k = self.rope(k.view(B, N, self.n_kv_heads, self.d_head).transpose(1, 2))
        v = v.view(B, N, self.n_kv_heads, self.d_head).transpose(1, 2)
        k = torch.repeat_interleave(k, self.n_rep, dim=1)  # (B, n_heads, N, d_head)
        v = torch.repeat_interleave(v, self.n_rep, dim=1)
        out = attend(q, k, v, attn_mask, is_causal, self.dropout if self.training else 0.0)
        return self.w_out(out.transpose(1, 2).reshape(B, N, self.d_model))


class MultiheadLatentAttention(nn.Module):
    def __init__(self, d_model: int, d_compressed: int, n_heads: int, max_seq_len: int, rope_base: float = 10000.0,
                 dropout: float = 0.0, bias: bool = False):
        super().__init__()
        assert d_model % n_heads == 0, "d_model is not divisable by n_heads!"
        self.d_model = d_model
        self.d_compressed = d_compressed
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.w_ckv = nn.Linear(d_model, d_compressed, bias=bias)
        self.w_q = nn.Linear(d_model, d_model, bias=bias)
        self.w_upk = nn.Linear(d_compressed, d_model, bias=bias)
        self.w_upv = nn.Linear(d_compressed, d_model, bias=bias)
        self.w_out = nn.Linear(d_model, d_model, bias=bias)

        self.rms = nn.RMSNorm(d_compressed)
        self.rope = RotaryEmbedding(d_head=self.d_head, max_seq_len=max_seq_len, base=rope_base)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None, is_causal: bool = True) -> torch.Tensor:
        B, N, _ = x.shape
        q, ckv = self.w_q(x), self.rms(self.w_ckv(x))
        k, v = self.w_upk(ckv), self.w_upv(ckv)  # (B, N, d_model)
        q = self.rope(q.view(B, N, self.n_heads, self.d_head).transpose(1, 2))
        k = self.rope(k.view(B, N, self.n_heads, self.d_head).transpose(1, 2))
        v = v.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        out = attend(q, k, v, attn_mask, is_causal, self.dropout if self.training else 0.0)
        return self.w_out(out.transpose(1, 2).reshape(B, N, self.d_model))
