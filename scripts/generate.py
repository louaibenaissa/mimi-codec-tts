"""Synthesize speech from a trained checkpoint.

Usage:
    uv run python scripts/generate.py --text "The quick brown fox jumps over the lazy dog."
    uv run python scripts/generate.py --text "..." --temperature 0.7 --top-k 50 --out samples/fox.wav
"""

import argparse
from pathlib import Path

import soundfile as sf
import torch

from tts.data.dataset import EOS_CODE
from tts.data.text_tokenizer import CharTokenizer
from tts.data.tokenize_audio import MIMI_SR, decode, load_mimi
from tts.models.config import ModelConfig
from tts.models.tts_model import TTSModel


def load_model(path: Path, device: str) -> TTSModel:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    t_cfg = ModelConfig(**ckpt["t_cfg"])
    d_cfg = ModelConfig(**ckpt["d_cfg"])
    model = TTSModel(t_cfg, d_cfg)
    model.load_state_dict(ckpt["model"])
    print(f"Loaded {path} (step {ckpt['step']}, val loss {ckpt['val_loss']:.3f})")
    return model.to(device).eval()


def sample(logits: torch.Tensor, temperature: float, top_k: int) -> torch.Tensor:
    """logits (1, V) -> sampled index (1,). temperature 0 = greedy."""
    if temperature <= 0:
        return logits.argmax(dim=-1)
    logits = logits / temperature
    if top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.shape[-1])).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    return torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)[:, 0]


def temporal_last_h(model: TTSModel, text: torch.Tensor, frames: list[torch.Tensor]) -> torch.Tensor:
    """Run the temporal transformer on [text][frames so far]; return the last hidden state (1, d_temporal).
    No KV cache: the whole (short) sequence is recomputed at each frame."""
    x = model.text_embeddings(text)
    if frames:
        codes = torch.stack(frames, dim=1)  # (1, T, 8)
        audio = sum(embed(codes[:, :, i]) for i, embed in enumerate(model.code_embeddings))
        x = torch.cat([x, audio], dim=1)
    for block in model.temporal_blocks:
        x = block(x)
    return model.final_norm(x)[:, -1]


def depth_sample_frame(model: TTSModel, h: torch.Tensor, temperature: float, top_k: int) -> torch.Tensor:
    """Generate one frame's codes c1..c8 from h, one codebook at a time. Returns (1, 8)."""
    depth = model.depth_transformer
    blocks = depth.blocks if hasattr(depth, "blocks") else depth.transformers
    n_codebooks = model.n_codebooks

    hp = depth.in_proj(h).unsqueeze(1)  # (1, 1, D): step 1 is h alone
    seq = hp
    codes = []
    for k in range(n_codebooks):
        y = seq
        for block in blocks:
            y = block(y)
        logits = depth.out[k](depth.norm(y)[:, -1]).float()  # head k reads the last step
        if k > 0:  # EOS is only meaningful on codebook 1
            logits[:, EOS_CODE] = float("-inf")
        c = sample(logits, temperature, top_k)
        codes.append(c)
        if k == 0 and c.item() == EOS_CODE:
            break
        if k < n_codebooks - 1:
            seq = torch.cat([seq, hp + depth.embeddings[k](c).unsqueeze(1)], dim=1)
    if len(codes) < n_codebooks:  # EOS: fill the frame so the caller can detect it
        codes += [codes[0]] * (n_codebooks - len(codes))
    return torch.stack(codes, dim=1)


@torch.no_grad()
def generate_codes(model: TTSModel, text_ids: list[int], max_frames: int,
                   temperature: float = 0.8, top_k: int = 50) -> tuple[torch.Tensor, bool]:
    """Returns (frames, 8) codes and whether the model emitted EOS."""
    device = next(model.parameters()).device
    text = torch.tensor([text_ids], dtype=torch.long, device=device)
    frames: list[torch.Tensor] = []  # each (1, 8)
    for _ in range(max_frames):
        h = temporal_last_h(model, text, frames)
        frame = depth_sample_frame(model, h, temperature, top_k)
        if frame[0, 0].item() == EOS_CODE:
            return torch.cat(frames, dim=0) if frames else torch.zeros(0, model.n_codebooks, dtype=torch.long), True
        frames.append(frame)
    return torch.cat(frames, dim=0), False


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--text", required=True)
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    p.add_argument("--vocab", type=Path, default=Path("data/vocab.json"))
    p.add_argument("--out", type=Path, default=Path("samples/out.wav"))
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--max-seconds", type=float, default=15.0)
    p.add_argument("--pad-prefix", type=int, default=0,
                   help="put N PAD tokens before the text, like the left padding seen in training batches")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = CharTokenizer.load(args.vocab)
    model = load_model(args.checkpoint, device)
    text_ids = [tokenizer.pad_id] * args.pad_prefix + tokenizer.encode(args.text, add_sep=True)
    print(f"Text as the model sees it: {tokenizer.decode(text_ids)!r} (+{args.pad_prefix} PAD)")

    max_frames = min(int(args.max_seconds * 12.5), model.t_cfg.max_seq_len - len(text_ids))
    codes, stopped = generate_codes(model, text_ids, max_frames, args.temperature, args.top_k)
    seconds = codes.shape[0] / 12.5
    print(f"Generated {codes.shape[0]} frames ({seconds:.1f} s)"
          + ("" if stopped else "  -- WARNING: no EOS, hit the length limit"))
    if codes.shape[0] == 0:
        print("The model stopped immediately; nothing to decode.")
        return

    mimi = load_mimi(device)
    wav = decode(mimi, codes.cpu())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.out, wav.numpy(), MIMI_SR)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()