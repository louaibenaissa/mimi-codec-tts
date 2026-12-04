"""Synthesize speech from a trained checkpoint. Several --text values are generated together as one batch.

Usage:
    uv run python scripts/generate.py --checkpoint checkpoints_v3/best.pt --text "The quick brown fox jumps over the lazy dog."
    uv run python scripts/generate.py --text "First sentence." --text "Second one." --temperature 0.7 --out samples/demo.wav
      (writes samples/demo_0.wav, samples/demo_1.wav)
"""

import argparse
from pathlib import Path

import soundfile as sf
import torch

from tts.data.dataset import collate
from tts.data.tokenize_audio import FRAME_RATE, MIMI_SR, decode, load_mimi
from tts.training.checkpoint import load_checkpoint


@torch.no_grad()
def synthesize_codes(model, tokenizer, texts: list[str], max_seconds: float = 15.0, temperature: float = 0.8,
                     top_k: int = 50, seed: int = 0) -> list[tuple[torch.Tensor, bool]]:
    """-> one (codes (frames, 8) on CPU, stopped_with_eos) per text."""
    device = next(model.parameters()).device
    dummy = torch.zeros(1, model.n_codebooks, dtype=torch.long)  # collate wants codes; only the text is used
    text = collate([(torch.tensor(tokenizer.encode(t)), dummy) for t in texts], pad_id=tokenizer.pad_id)["text"]
    g = torch.Generator(device=device).manual_seed(seed)
    codes, lengths, stopped = model.generate(text.to(device), int(max_seconds * FRAME_RATE), temperature, top_k, g)
    return [(codes[b, : lengths[b]].cpu(), bool(stopped[b])) for b in range(len(texts))]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--text", action="append", required=True, help="repeat for several sentences (one batch)")
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints_v3/best.pt"))
    p.add_argument("--out", type=Path, default=Path("samples/out.wav"))
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--max-seconds", type=float, default=15.0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer, ckpt = load_checkpoint(args.checkpoint, device)
    print(f"Loaded {args.checkpoint} (step {ckpt['step']}, text front-end: {tokenizer.frontend})")
    results = synthesize_codes(model, tokenizer, args.text, args.max_seconds, args.temperature, args.top_k, args.seed)

    mimi = load_mimi(device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for i, (text, (codes, stopped)) in enumerate(zip(args.text, results)):
        out = args.out if len(args.text) == 1 else args.out.with_name(f"{args.out.stem}_{i}{args.out.suffix}")
        print(f"[{i}] {text!r} as the model sees it: {tokenizer.decode(tokenizer.encode(text))!r}")
        print(f"    {codes.shape[0]} frames ({codes.shape[0] / FRAME_RATE:.1f} s)"
              + ("" if stopped else "  -- WARNING: no EOS, hit the length limit"))
        if codes.shape[0] == 0:
            print("    The model stopped immediately; nothing to decode.")
            continue
        sf.write(out, decode(mimi, codes).numpy(), MIMI_SR)
        print(f"    Wrote {out}")


if __name__ == "__main__":
    main()
