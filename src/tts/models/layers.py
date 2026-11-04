import math 

import torch 
import torch.nn as nn 
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int, bias: bool=False):
        super().__init__()
        self.d_model = d_model 
        self.d_ff = d_ff 
        self.w_gate = nn.Linear(d_model,d_ff,bias)
        self.w_up = nn.Linear(d_model,d_ff,bias)
        self.w_down = nn.Linear(d_ff,d_model,bias)

    def forward(self,x: torch.Tensor) -> torch.Tensor : 
        out = self.w_down(F.silu(self.w_gate(x))*self.w_up(x))
        return out 

class TransformerBlock(nn.Module): 
    def __init__(self,d_model: int, d_ff: int, attention: nn.Module):
        super().__init__()
        self.d_model = d_model
        self.norm1 = nn.RMSNorm(d_model)
        self.norm2 = nn.RMSNorm(d_model)
        self.attn = attention
        self.mlp = MLP(d_model,d_ff)
    def forward(self,x: torch.Tensor, is_causal=True) -> torch.Tensor: 
        h = self.norm1(x)
        a = self.attn(h,is_causal=is_causal)
        x = x + a
        h = self.norm2(x)
        m = self.mlp(h)
        x = x + m 
        return x 