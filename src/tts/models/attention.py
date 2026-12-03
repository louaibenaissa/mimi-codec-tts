import math 

import torch 
import torch.nn as nn 
import torch.nn.functional as F

from .positional import RotaryEmbedding

class MultiHeadAttention(nn.Module) : 
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, rope_base: float= 10000.0, dropout: float= 0.0,bias : bool = False):
        super().__init__()
        assert d_model % n_heads ==0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_model = d_model
        self.w_qkv = nn.Linear(d_model, 3*d_model,bias)
        self.w_out = nn.Linear(d_model,d_model,bias)
        self.rope = RotaryEmbedding(d_head= self.d_head,max_seq_len=max_seq_len,base=rope_base)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, is_causal: bool = True)-> torch.Tensor :
        B,N,_ = x.shape 
        qkv = self.w_qkv(x)
        q,k,v = qkv.split(self.d_model,dim=-1) # dim (B,N,d_model)
        q = q.view(B,N,self.n_heads,self.d_head).transpose(1,2) # to make dim #(B,n_heads,N,d_head)
        q = self.rope(q)
        k = k.view(B,N,self.n_heads,self.d_head).transpose(1,2)
        k = self.rope(k)
        v = v.view(B,N,self.n_heads,self.d_head).transpose(1,2)
        scores = q @ k.transpose(-2,-1) / math.sqrt(self.d_head)
        if is_causal : 
            mask = torch.tril(torch.ones(N, N, dtype=torch.bool, device=x.device))
            scores = scores.masked_fill(~mask,float("-inf"))
        attn = F.softmax(scores,dim=-1)
        attn = self.dropout(attn)
        out = self.w_out((attn @ v).transpose(1,2).contiguous().view(B,N,self.d_model)) # attn @ v gives (B,n_heads,N,d_head) we should concatenate
        return out

class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int,n_kv_heads: int, max_seq_len : int, rope_base: float = 10000.0, dropout: float= 0.0, bias : bool = False):
        super().__init__()
        assert (d_model % n_heads==0), "d_model needs to be divisible by n_heads"
        assert (n_heads % n_kv_heads==0), "n_heads needs to be divisible by n_kv_heads"
        self.n_heads = n_heads
        self.d_model = d_model
        self.d_head = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads
        self.n_kv_heads = n_kv_heads
        self.dropout = nn.Dropout(dropout)
        self.w_qkv = nn.Linear(d_model,self.d_head*(n_heads + 2 * n_kv_heads),bias)
        self.w_out = nn.Linear(d_model,d_model,bias)
        self.rope = RotaryEmbedding(d_head= self.d_head, max_seq_len=max_seq_len,base=rope_base)

    def forward(self,x : torch.Tensor, is_causal: bool =True) -> torch.Tensor:
        B,N,_ = x.shape 
        qkv = self.w_qkv(x) # (B, N, (n_heads + 2·n_kv_heads)·d_head)
        q,k,v = qkv.split((self.d_model,self.n_kv_heads*self.d_head,self.n_kv_heads*self.d_head),dim=-1)
        q = q.view(B,N,self.n_heads,self.d_head).transpose(1,2)
        q = self.rope(q)
        k = k.view(B,N,self.n_kv_heads,self.d_head).transpose(1,2)
        k = self.rope(k)
        v = v.view(B,N,self.n_kv_heads,self.d_head).transpose(1,2)
        k = torch.repeat_interleave(k,self.n_rep,1)
        v = torch.repeat_interleave(v,self.n_rep,1)
        scores = q @ k.transpose(-2,-1) / math.sqrt(self.d_head)
        if is_causal : 
            mask = torch.tril(torch.ones(N, N, dtype=torch.bool, device=x.device))
            scores = scores.masked_fill(~mask,float("-inf"))
        attn = F.softmax(scores,dim=-1)
        attn = self.dropout(attn)
        out = self.w_out((attn @ v).transpose(1,2).contiguous().view(B,N,self.d_model)) # attn @ v gives (B,n_heads,N,d_head) we should concatenate
        return out


class MultiheadLatentAttention(nn.Module):
    def __init__(self, d_model: int, d_compressed: int, n_heads: int, max_seq_len : int, rope_base : float = 10000.0, dropout: float=0.0, bias: bool = False):
        super().__init__()
        assert d_model % n_heads == 0, "d_model is not divisable by n_heads!"
        self.d_model = d_model
        self.d_compressed = d_compressed
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.w_ckv = nn.Linear(d_model,d_compressed,bias=bias)
        self.w_q = nn.Linear(d_model,d_model,bias=bias)
        self.w_upk = nn.Linear(d_compressed,d_model,bias=bias)
        self.w_upv = nn.Linear(d_compressed,d_model,bias=bias)
        self.w_out = nn.Linear(d_model,d_model,bias=bias)

        self.rms = nn.RMSNorm(d_compressed)
        self.dropout=nn.Dropout(dropout)
        self.rope = RotaryEmbedding(d_head= self.d_head, max_seq_len=max_seq_len, base=rope_base)

    def forward(self, x: torch.Tensor, is_causal : bool = True) -> torch.Tensor : 
        B,N,_ = x.shape 
        q, ckv = self.w_q(x), self.w_ckv(x) # Q(B,N,d_model)
        ckv = self.rms(ckv)
        k,v = self.w_upk(ckv), self.w_upv(ckv) # (B,N,d_model)

        q = q.view(B,N,self.n_heads,self.d_head).transpose(1,2)
        q = self.rope(q)
        k = k.view(B,N,self.n_heads,self.d_head).transpose(1,2)
        k = self.rope(k)
        v = v.view(B,N,self.n_heads,self.d_head).transpose(1,2)

        score = q @ k.transpose(-2,-1) / math.sqrt(self.d_head)
        if is_causal : 
            mask = torch.tril(torch.ones(N,N,dtype=bool,device=x.device))
            score = score.masked_fill(~mask,float("-inf"))
        attn = self.dropout(F.softmax(score,dim=-1))
        out = self.w_out((attn @ v).transpose(1,2).contiguous().view(B,N,self.d_model)) 
        return out 




