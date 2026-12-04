import torch
import torch.nn as nn

from .config import ModelConfig, build_attention
from .layers import TransformerBlock
from .sampling import sample_logits


class DepthTransformer(nn.Module):
    """Generates the codes of one frame, one codebook at a time.

    Step k (0-based) sees h_t (step 0) or h_t + emb(c_k) (steps 1..n-1) and predicts codebook k with head k.
    Frames are independent, so training folds them into the batch: (B, T, ...) -> (B*T, n_codebooks, ...).
    """

    def __init__(self, cfg: ModelConfig, d_temporal: int, n_codebooks: int = 8):
        super().__init__()
        self.d_temporal = d_temporal
        self.n_codebooks = n_codebooks
        self.cfg = cfg
        self.in_proj = nn.Linear(d_temporal, cfg.d_model)
        self.embeddings = nn.ModuleList([nn.Embedding(cfg.vocab_size, cfg.d_model) for _ in range(n_codebooks - 1)])
        self.transformers = nn.ModuleList([TransformerBlock(d_model=cfg.d_model, d_ff=cfg.d_ff,
                                                            attention=build_attention(cfg=cfg), dropout=cfg.dropout)
                                           for _ in range(cfg.n_layers)])
        self.norm = nn.RMSNorm(cfg.d_model)
        self.out = nn.ModuleList([nn.Linear(cfg.d_model, cfg.vocab_size, bias=False) for _ in range(n_codebooks)])

    def forward(self, h: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        """h (B, T, d_temporal), codes (B, T, n_codebooks) -> logits (B, T, n_codebooks, vocab)."""
        B, T, _ = h.shape
        h = h.reshape(B * T, -1)
        codes = codes.reshape(B * T, -1)
        hp = self.in_proj(h).unsqueeze(1)  # (B*T, 1, d)
        codes_embedded = torch.stack([embed(codes[:, i]) for i, embed in enumerate(self.embeddings)], dim=1)
        x = torch.cat([hp, hp + codes_embedded], dim=1)  # (B*T, n_codebooks, d)
        for block in self.transformers:
            x = block(x)
        x = self.norm(x)
        logits = torch.stack([out(x[:, i]) for i, out in enumerate(self.out)], dim=1)
        return logits.reshape(B, T, self.n_codebooks, -1)

    @torch.no_grad()
    def sample(self, h: torch.Tensor, eos_code: int, temperature: float = 0.8, top_k: int = 50,
               generator: torch.Generator | None = None) -> torch.Tensor:
        """Sample one frame per row: h (B, d_temporal) -> codes (B, n_codebooks).

        EOS may only be sampled on codebook 1; a frame whose codebook 1 is EOS is all EOS (as in training)."""
        hp = self.in_proj(h).unsqueeze(1)  # (B, 1, d)
        seq = hp
        codes = []
        is_eos = None
        for k in range(self.n_codebooks):
            y = seq
            for block in self.transformers:
                y = block(y)
            logits = self.out[k](self.norm(y[:, -1])).float()  # head k reads the last step
            if k > 0:
                logits[:, eos_code] = float("-inf")
            c = sample_logits(logits, temperature, top_k, generator)
            if k == 0:
                is_eos = c == eos_code
            else:
                c = torch.where(is_eos, torch.full_like(c, eos_code), c)
            codes.append(c)
            if k < self.n_codebooks - 1:
                seq = torch.cat([seq, hp + self.embeddings[k](c).unsqueeze(1)], dim=1)
        return torch.stack(codes, dim=1)
