import torch
import torch.nn as nn 
import torch.nn.functional as F 

from .config import ModelConfig, build_attention
from .depth import DepthTransformer
from .layers import TransformerBlock


class TTSModel(nn.Module):
    def __init__(self, t_cfg: ModelConfig, d_cfg: ModelConfig, n_codebooks: int = 8, semantic_weight: float = 5.0):
        super().__init__()
        self.t_cfg = t_cfg
        self.d_cfg = d_cfg
        self.n_codebooks = n_codebooks
        self.text_embeddings = nn.Embedding(t_cfg.vocab_size, t_cfg.d_model, padding_idx=0)
        self.code_embeddings = nn.ModuleList([nn.Embedding(d_cfg.vocab_size, t_cfg.d_model) for _ in range(n_codebooks)])
        self.temporal_blocks = nn.ModuleList([TransformerBlock(t_cfg.d_model, t_cfg.d_ff, build_attention(t_cfg)) for _ in range(t_cfg.n_layers)])
        self.depth_transformer = DepthTransformer(d_cfg, t_cfg.d_model, n_codebooks)
        self.final_norm = nn.RMSNorm(t_cfg.d_model)
        weights = torch.tensor([semantic_weight] + [1.0] * (n_codebooks - 1))
        self.register_buffer("codebook_weights", weights, persistent=False)
    
    def forward(self, text, codes, n_ref, frame_mask=None):
        B, T_audio, _ = codes.shape
        _, L = text.shape
        text_embedding = self.text_embeddings(text)
        code_embeddings = sum(embed(codes[:, :, i]) for i, embed in enumerate(self.code_embeddings))

        x = torch.cat([text_embedding, code_embeddings], dim=1)
        for block in self.temporal_blocks:
            x = block(x)
        H = self.final_norm(x)

        audio_frame_h = H[:, L + n_ref - 1 : L + T_audio - 1, :]
        target_codes = codes[:, n_ref:, :]
        logits = self.depth_transformer(audio_frame_h, target_codes)

        loss = F.cross_entropy(logits.flatten(0, 2), target_codes.flatten(), reduction="none")
        loss = loss.view(B, -1, self.n_codebooks)                     # (B, T_tgt, 8)
        if frame_mask is None:
            mask = torch.ones_like(loss[..., :1])
        else:
            mask = frame_mask[:, n_ref:].unsqueeze(-1).to(loss.dtype)  # (B, T_tgt, 1)

        per_codebook = (loss * mask).sum(dim=(0, 1)) / mask.sum()     # (8,) mean loss per codebook
        total = (per_codebook * self.codebook_weights).sum() / self.codebook_weights.sum()
        return logits, total, per_codebook.detach()


