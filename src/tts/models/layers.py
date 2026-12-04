import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """SwiGLU feed-forward."""

    def __init__(self, d_model: int, d_ff: int, bias: bool = False):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.w_gate = nn.Linear(d_model, d_ff, bias)
        self.w_up = nn.Linear(d_model, d_ff, bias)
        self.w_down = nn.Linear(d_ff, d_model, bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    """Pre-norm block: x + drop(attn(norm(x))), then x + drop(mlp(norm(x)))."""

    def __init__(self, d_model: int, d_ff: int, attention: nn.Module, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.norm1 = nn.RMSNorm(d_model)
        self.norm2 = nn.RMSNorm(d_model)
        self.attn = attention
        self.mlp = MLP(d_model, d_ff)
        self.drop = nn.Dropout(dropout)  # residual dropout (the attention module has its own on the probabilities)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None, is_causal: bool = True) -> torch.Tensor:
        x = x + self.drop(self.attn(self.norm1(x), attn_mask=attn_mask, is_causal=is_causal))
        x = x + self.drop(self.mlp(self.norm2(x)))
        return x
