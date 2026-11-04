import math

import torch 
import torch.nn as nn 
import torch.nn.functional as F

from layers import TransformerBlock

class DepthTransformer(nn.Module):
    def __init__(self, d_temporal, embedding_dim: int=512, vocab_size: int=2048, n_layers: int=4, n_codebooks: int=8):
        super().__init__()
        self.in_proj = nn.Linear(d_temporal, embedding_dim)
        self.embeddings = nn.ModuleList([nn.Embedding(vocab_size, embedding_dim) for _ in range(n_codebooks-1)])
        self.transformers = nn.ModuleList([TransformerBlock(d_model=embedding_dim, d_ff=int(4*embedding_dim),) for _ in range(n_layers)])
        self.norm = nn.RMSNorm(embedding_dim)
