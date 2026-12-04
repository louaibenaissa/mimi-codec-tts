import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig, TTSConfig, build_attention
from .depth import DepthTransformer
from .layers import TransformerBlock


class TTSModel(nn.Module):
    """Temporal transformer over [text][frames] + depth transformer over the codebooks of each frame.

    Sequence layout (one row of a batch):
        [PAD ... PAD][BOS t1 ... tn SEP][frame 1] ... [frame T]
    PAD positions are invisible to attention, so a row computes the same thing with or without left padding.
    The last code id of the depth vocabulary (d_cfg.vocab_size - 1) is EOS ("speech is over").
    """

    def __init__(self, t_cfg: ModelConfig, d_cfg: ModelConfig, tts_cfg: TTSConfig | None = None):
        super().__init__()
        tts_cfg = tts_cfg or TTSConfig()
        self.t_cfg = t_cfg
        self.d_cfg = d_cfg
        self.tts_cfg = tts_cfg
        self.n_codebooks = tts_cfg.n_codebooks
        self.eos_code = d_cfg.vocab_size - 1

        d = t_cfg.d_model
        self.text_embeddings = nn.Embedding(t_cfg.vocab_size, d, padding_idx=tts_cfg.pad_id)
        self.code_embeddings = nn.ModuleList([nn.Embedding(d_cfg.vocab_size, d) for _ in range(self.n_codebooks)])
        self.emb_drop = nn.Dropout(t_cfg.dropout)
        self.temporal_blocks = nn.ModuleList([TransformerBlock(d, t_cfg.d_ff, build_attention(t_cfg), t_cfg.dropout)
                                              for _ in range(t_cfg.n_layers)])
        self.final_norm = nn.RMSNorm(d)
        self.depth_transformer = DepthTransformer(d_cfg, d, self.n_codebooks)
        weights = torch.tensor([tts_cfg.semantic_weight] + [1.0] * (self.n_codebooks - 1))
        self.register_buffer("codebook_weights", weights, persistent=False)

    # ------------------------------------------------------------------ temporal transformer

    def attention_mask(self, text: torch.Tensor, n_frames: int) -> torch.Tensor | None:
        """(B, 1, N, N) bool, True = may attend; None when plain causal attention is exact.

        Keys at PAD positions are hidden. With prefix_lm, text positions see the whole text (both directions);
        frames always see all the text and the frames before them. Every position sees itself, so PAD rows
        (whose outputs are never used) stay finite."""
        B, L = text.shape
        N = L + n_frames
        text_ok = text != self.tts_cfg.pad_id
        if not self.tts_cfg.prefix_lm and bool(text_ok.all()):
            return None
        dev = text.device
        allowed = torch.ones(N, N, dtype=torch.bool, device=dev).tril()
        if self.tts_cfg.prefix_lm:
            allowed[:L, :L] = True
        key_ok = torch.cat([text_ok, torch.ones(B, n_frames, dtype=torch.bool, device=dev)], dim=1)  # (B, N)
        mask = allowed.unsqueeze(0) & key_ok.unsqueeze(1)  # (B, N, N)
        mask |= torch.eye(N, dtype=torch.bool, device=dev)
        return mask.unsqueeze(1)

    def embed_frames(self, codes: torch.Tensor, keep_acoustic: torch.Tensor | None = None) -> torch.Tensor:
        """codes (B, T, n_codebooks) -> (B, T, d): sum of the codebook embeddings.
        keep_acoustic (B, T) bool: where False, codebooks 2..n are left out of the sum."""
        x = self.code_embeddings[0](codes[..., 0])
        acoustic = torch.zeros_like(x)
        for i in range(1, self.n_codebooks):
            acoustic = acoustic + self.code_embeddings[i](codes[..., i])
        if keep_acoustic is not None:
            acoustic = acoustic * keep_acoustic.unsqueeze(-1).to(acoustic.dtype)
        return x + acoustic

    def temporal(self, text: torch.Tensor, codes: torch.Tensor,
                 keep_acoustic: torch.Tensor | None = None) -> torch.Tensor:
        """Temporal transformer on [text][frames]: text (B, L), codes (B, T, n_codebooks) -> (B, L + T, d)."""
        x = torch.cat([self.text_embeddings(text), self.embed_frames(codes, keep_acoustic)], dim=1)
        x = self.emb_drop(x)
        mask = self.attention_mask(text, codes.shape[1])
        for block in self.temporal_blocks:
            x = block(x, attn_mask=mask)
        return self.final_norm(x)

    def corrupt(self, codes: torch.Tensor, n_ref: int = 0) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Training-time corruption of the temporal input -> (input codes, keep_acoustic or None).

        Real codes are replaced by uniform random codes (prob. semantic_noise for codebook 1, acoustic_noise
        for 2..n), and whole frames lose codebooks 2..n (prob. acoustic_drop). EOS/padding codes and the
        first n_ref frames (a real reference prompt, also real at generation time) are left alone."""
        cfg = self.tts_cfg
        B, T, K = codes.shape
        dev = codes.device
        generated = (torch.arange(T, device=dev) >= n_ref).view(1, T, 1)
        p = torch.tensor([cfg.semantic_noise] + [cfg.acoustic_noise] * (K - 1), device=dev)
        replace = (torch.rand(B, T, K, device=dev) < p) & (codes != self.eos_code) & generated
        codes = torch.where(replace, torch.randint_like(codes, 0, self.eos_code), codes)
        keep_acoustic = None
        if cfg.acoustic_drop > 0:
            keep_acoustic = ~((torch.rand(B, T, device=dev) < cfg.acoustic_drop) & generated[..., 0])
        return codes, keep_acoustic

    # ------------------------------------------------------------------ training

    def forward(self, text: torch.Tensor, codes: torch.Tensor, n_ref: int = 0,
                frame_mask: torch.Tensor | None = None, input_codes: torch.Tensor | None = None):
        """text (B, L): left-padded, [BOS ... SEP]. codes (B, T, n_codebooks): frames, EOS frame, padding frames.
        frame_mask (B, T): True for frames that count in the loss (real frames + EOS).
        input_codes: what the temporal transformer is fed instead of `codes` (diagnostics). By default it is
        `codes`, corrupted when the model is in training mode. Targets are always `codes`.

        Returns (logits (B, T - n_ref, n_codebooks, V), weighted loss, per-codebook loss (n_codebooks,))."""
        B = codes.shape[0]
        L = text.shape[1]
        keep_acoustic = None
        if input_codes is None:
            input_codes = codes
            if self.training:
                input_codes, keep_acoustic = self.corrupt(codes, n_ref)
                keep_acoustic = keep_acoustic[:, :-1] if keep_acoustic is not None else None

        # The output at position p predicts position p + 1, so the last frame is never needed as an input.
        H = self.temporal(text, input_codes[:, :-1], keep_acoustic)
        h = H[:, L + n_ref - 1:]  # (B, T - n_ref, d): SEP (or the last reference frame) predicts frame n_ref
        target = codes[:, n_ref:]
        logits = self.depth_transformer(h, target)  # depth sees the true lower codebooks of its own frame

        loss = F.cross_entropy(logits.float().flatten(0, 2), target.flatten(), reduction="none")
        loss = loss.view(B, -1, self.n_codebooks)  # (B, T_tgt, n_codebooks)
        if frame_mask is None:
            mask = torch.ones_like(loss[..., :1])
        else:
            mask = frame_mask[:, n_ref:].unsqueeze(-1).to(loss.dtype)
        per_codebook = (loss * mask).sum(dim=(0, 1)) / mask.sum()
        total = (per_codebook * self.codebook_weights).sum() / self.codebook_weights.sum()
        return logits, total, per_codebook.detach()

    # ------------------------------------------------------------------ generation

    @torch.no_grad()
    def generate(self, text: torch.Tensor, max_frames: int, temperature: float = 0.8, top_k: int = 50,
                 generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batched sampling. text (B, L): left-padded like in training.

        Returns (codes (B, T, n_codebooks), lengths (B,), stopped (B,)): row b's speech is codes[b, :lengths[b]];
        stopped[b] is False if it hit max_frames without emitting EOS.
        No KV cache: the temporal transformer recomputes the whole (short) sequence at each frame."""
        was_training = self.training
        self.eval()
        B, L = text.shape
        max_frames = min(max_frames, self.t_cfg.max_seq_len - L + 1)
        dev = text.device
        frames = torch.empty(B, 0, self.n_codebooks, dtype=torch.long, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        lengths = torch.full((B,), max_frames, dtype=torch.long, device=dev)
        try:
            for t in range(max_frames):
                h = self.temporal(text, frames)[:, -1]
                frame = self.depth_transformer.sample(h, self.eos_code, temperature, top_k, generator)
                frame[done] = self.eos_code  # finished rows just keep emitting EOS
                new_eos = (frame[:, 0] == self.eos_code) & ~done
                lengths[new_eos] = t
                done |= new_eos
                frames = torch.cat([frames, frame.unsqueeze(1)], dim=1)
                if bool(done.all()):
                    break
        finally:
            self.train(was_training)
        return frames, lengths, done
