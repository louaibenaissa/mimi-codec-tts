"""Tokenize LJSpeech with Mimi: each clip -> (frames, 8) int16 codes + normalized text.

Usage:
    # 1. Listen to one round trip first (writes two wavs next to --out)
    uv run python scripts/prepare_data.py --ljspeech-dir data/LJSpeech-1.1 --check

    # 2. Tokenize everything
    uv run python scripts/prepare_data.py --ljspeech-dir data/LJSpeech-1.1
"""

import argparse
from pathlib import Path

import soundfile as sf
import torch
from tqdm import tqdm
from transformers import MimiModel

from tts.data.tokenize_audio import (
    FRAME_RATE,
    MIMI_SR,
    N_CODEBOOKS,
    decode,
    encode,
    load_mimi,
    load_wav,
)


def load_metadata(ljspeech_dir: Path) -> list[tuple[str, str]]:
    """Return (clip_id, normalized_text) pairs from metadata.csv (id|raw|normalized)."""
    rows = []
    with open(ljspeech_dir / "metadata.csv", encoding="utf-8") as f:
        for line in f:
            clip_id, _raw, normalized = line.rstrip("\n").split("|")
            rows.append((clip_id, normalized))
    return rows


def check_roundtrip(model: MimiModel, ljspeech_dir: Path, clip_id: str, text: str, out_dir: Path) -> None:
    wav = load_wav(ljspeech_dir / "wavs" / f"{clip_id}.wav")
    codes = encode(model, wav)
    recon = decode(model, codes)

    out_dir.mkdir(parents=True, exist_ok=True)
    sf.write(out_dir / f"{clip_id}_original.wav", wav[0, 0].numpy(), MIMI_SR)
    sf.write(out_dir / f"{clip_id}_mimi.wav", recon.numpy(), MIMI_SR)

    seconds = wav.shape[-1] / MIMI_SR
    print(f"Text:   {text}")
    print(f"Audio:  {seconds:.2f} s -> codes {tuple(codes.shape)} "
          f"(expected ~{seconds * FRAME_RATE:.0f} frames), range {codes.min()}..{codes.max()}")
    print(f"Wrote {clip_id}_original.wav and {clip_id}_mimi.wav to {out_dir}. Listen to both.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ljspeech-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/ljspeech_mimi.pt"))
    parser.add_argument("--check", action="store_true", help="round-trip the first clip and exit")
    parser.add_argument("--limit", type=int, default=None, help="only process the first N clips")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading Mimi on {device}...")
    model = load_mimi(device)

    rows = load_metadata(args.ljspeech_dir)
    if args.limit:
        rows = rows[: args.limit]

    if args.check:
        clip_id, text = rows[0]
        check_roundtrip(model, args.ljspeech_dir, clip_id, text, args.out.parent)
        return

    ids, texts, all_codes = [], [], []
    for clip_id, text in tqdm(rows, desc="Tokenizing"):
        wav = load_wav(args.ljspeech_dir / "wavs" / f"{clip_id}.wav")
        all_codes.append(encode(model, wav))
        ids.append(clip_id)
        texts.append(text)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "ids": ids,
            "texts": texts,
            "codes": all_codes,  # list of (frames, 8) int16 tensors
            "sample_rate": MIMI_SR,
            "frame_rate": FRAME_RATE,
            "n_codebooks": N_CODEBOOKS,
        },
        args.out,
    )
    n_frames = sum(c.shape[0] for c in all_codes)
    print(f"Saved {len(ids)} clips, {n_frames} frames "
          f"({n_frames / FRAME_RATE / 3600:.1f} h) to {args.out}")


if __name__ == "__main__":
    main()