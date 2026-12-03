import math

import torch 
import torch.nn as nn 
import torch.nn.functional as F

from .layers import TransformerBlock
from .config import ModelConfig, build_attention

    
class DepthTransformer(nn.Module):
    def __init__(self, cfg:ModelConfig, d_temporal, n_codebooks: int=8):
        super().__init__()
        self.d_temporal = d_temporal
        self.n_codebooks = n_codebooks
        self.cfg = cfg
        self.in_proj = nn.Linear(d_temporal, cfg.d_model)
        self.embeddings = nn.ModuleList([nn.Embedding(cfg.vocab_size, cfg.d_model) for _ in range(n_codebooks-1)])
        self.transformers = nn.ModuleList([TransformerBlock(d_model=cfg.d_model, d_ff=cfg.d_ff,
                                                            attention=build_attention(cfg=cfg)) for _ in range(cfg.n_layers)])
        self.norm = nn.RMSNorm(cfg.d_model)
        self.out = nn.ModuleList([nn.Linear(cfg.d_model, cfg.vocab_size, bias=False) for _ in range(n_codebooks)])

    def forward(self, h:torch.Tensor, codes):
        B, T, _ = h.shape
        h = h.reshape(B*T,-1)
        codes = codes.reshape(B*T,-1) # B*T, n_codebooks
        h_projected = self.in_proj(h) # B*T, d_model
        h_projected = h_projected.unsqueeze(1)
        codes_embedded= []
        for i, embed in enumerate(self.embeddings):
            codes_embedded.append(embed(codes[:,i]))

        codes_embedded = torch.stack(codes_embedded,dim=1)
        inp = torch.cat([h_projected,h_projected+codes_embedded],dim=1)

        for transformer in self.transformers:
            inp = transformer(inp)

        inp = self.norm(inp)
        outputs = []
        for i,out in enumerate(self.out): 
            outputs.append(out(inp[:,i,:]))

        outputs = torch.stack(outputs,dim=1)
        outputs = outputs.reshape(B,T,self.n_codebooks,-1)
        return outputs
