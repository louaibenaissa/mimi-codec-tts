import math 

import torch 
import torch.nn as nn 
import torch.nn.functional as F

def rotate_half(x: torch.Tensor) -> torch.Tensor : 
    x1, x2 = x.split(x.shape[-1]//2, dim=-1)
    return torch.cat([-x2,x1],dim=-1)


class RotaryEmbedding(nn.Module) : 
    def __init__(self, d_head: int , max_seq_len: int, base: float = 10000.0) : 
        super().__init__()
        assert d_head % 2 == 0, "d_head needs to be even!"
        self.d_head = d_head 
        self.max_seq_len = max_seq_len
        freqs = base**(-2*torch.arange(0,d_head//2,dtype=torch.float32)/d_head)
        pos = torch.arange(0,max_seq_len,dtype=torch.float32)
        angles = torch.outer(pos, freqs)
        angles = torch.cat([angles, angles],dim=-1)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.shape[-2]
        assert N <= self.max_seq_len, "Sequence is longer than max_seq_len"
        cos, sin = self.cos[:N].to(x.dtype), self.sin[:N].to(x.dtype)
        xr = x * cos + rotate_half(x)*sin
        return xr