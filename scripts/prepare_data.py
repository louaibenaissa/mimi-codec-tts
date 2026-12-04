"""Tokenize a speech corpus with Mimi: each clip -> (frames, 8) int16 codes + normalized text.

Datasets:
  ljspeech: <root>/metadata.csv (id|raw|normalized) + <root>/wavs/<id>.wav            (22.05 kHz, resampled)
  libritts: LibriTTS / LibriTTS-R layout, e.g. <root>/train-clean-100/<spk>/<chapter>/<utt>.wav with
            <utt>.normalized.txt next to each wav (24 kHz). Pass one or more subset folders as --root.

Output (.pt): ids, texts, speakers, codes_flat (all frames, 8) int16, lengths (clips,) -- one tensor for the
whole corpus, which loads much faster than one tensor per clip. tts.data.dataset.load_corpus reads it.

Usage:
    # 1. Listen to one round trip first (writes two wavs next to --out)
    uv run python scripts/prepare_data.py --dataset ljspeech --root data/LJSpeech-1.1 --check

    # 2. Tokenize everything
    uv run python scripts/prepare_data.py --dataset ljspeech --root data/LJSpeech-1.1 --out data/ljspeech_mimi.pt
    uv run python scripts/prepare_data.py --dataset libritts --root data/LibriTTS_R/train-clean-100 \
        data/LibriTTS_R/train-clean-360 --out data/libritts_r_clean.pt
"""

import argparse
from pathlib import Path

import soundfile as sf
import torch
from tqdm import tqdm
from transformers import MimiModel

from tts.data.tokenize_audio import FRAME_RATE, MIMI_SR, N_CODEBOOKS, decode, encode, load_mimi, load_wav


def ljspeech_items(root: Path) -> list[tuple[str, str, str, Path]]:
    """-> (clip_id, speaker, normalized_text, wav_path)."""
    items = []
    with open(root / "metadata.csv", encoding="utf-8") as f:
        for line in f:
            clip_id, _raw, normalized = line.rstrip("\n").split("|")
            items.append((clip_id, "LJ", normalized, root / "wavs" / f"{clip_id}.wav"))
    return items


def libritts_items(root: Path) -> list[tuple[str, str, str, Path]]:
    """LibriTTS(-R): <utt>.wav + <utt>.normalized.txt; the speaker is the first field of the utterance id."""
    items = []
    for wav in sorted(root.rglob("*.wav")):
        txt = wav.with_suffix(".normalized.txt")
        if not txt.exists():
            continue
        clip_id = wav.stem
        items.append((clip_id, clip_id.split("_")[0], txt.read_text(encoding="utf-8").strip(), wav))
    return items


def check_roundtrip(model: MimiModel, wav_path: Path, text: str, out_dir: Path) -> None:
    wav = load_wav(wav_path)
    codes = encode(model, wav)
    recon = decode(model, codes)

    out_dir.mkdir(parents=True, exist_ok=True)
    sf.write(out_dir / f"{wav_path.stem}_original.wav", wav[0, 0].numpy(), MIMI_SR)
    sf.write(out_dir / f"{wav_path.stem}_mimi.wav", recon.numpy(), MIMI_SR)

    seconds = wav.shape[-1] / MIMI_SR
    print(f"Text:   {text}")
    print(f"Audio:  {seconds:.2f} s -> codes {tuple(codes.shape)} "
          f"(expected ~{seconds * FRAME_RATE:.0f} frames), range {codes.min()}..{codes.max()}")
    print(f"Wrote {wav_path.stem}_original.wav and {wav_path.stem}_mimi.wav to {out_dir}. Listen to both.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["ljspeech", "libritts"], default="ljspeech")
    parser.add_argument("--root", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=Path("data/ljspeech_mimi.pt"))
    parser.add_argument("--check", action="store_true", help="round-trip the first clip and exit")
    parser.add_argument("--limit", type=int, default=None, help="only process the first N clips")
    parser.add_argument("--max-seconds", type=float, default=20.0, help="skip longer clips")
    parser.add_argument("--min-seconds", type=float, default=0.5, help="skip shorter clips")
    args = parser.parse_args()

    collect = ljspeech_items if args.dataset == "ljspeech" else libritts_items
    items = [it for root in args.root for it in collect(root)]
    if args.limit:
        items = items[: args.limit]
    print(f"{len(items)} clips found")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading Mimi on {device}...")
    model = load_mimi(device)

    if args.check:
        clip_id, _spk, text, wav_path = items[0]
        check_roundtrip(model, wav_path, text, args.out.parent)
        return

    ids, speakers, texts, all_codes = [], [], [], []
    skipped = 0
    for clip_id, spk, text, wav_path in tqdm(items, desc="Tokenizing"):
        wav = load_wav(wav_path)
        seconds = wav.shape[-1] / MIMI_SR
        if not (args.min_seconds <= seconds <= args.max_seconds) or not text:
            skipped += 1
            continue
        all_codes.append(encode(model, wav))
        ids.append(clip_id)
        speakers.append(spk)
        texts.append(text)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "ids": ids,
            "texts": texts,
            "speakers": speakers,
            "codes_flat": torch.cat(all_codes),  # (all frames, 8) int16
            "lengths": torch.tensor([c.shape[0] for c in all_codes]),
            "sample_rate": MIMI_SR,
            "frame_rate": FRAME_RATE,
            "n_codebooks": N_CODEBOOKS,
        },
        args.out,
    )
    n_frames = sum(c.shape[0] for c in all_codes)
    print(f"Saved {len(ids)} clips ({skipped} skipped), {n_frames} frames "
          f"({n_frames / FRAME_RATE / 3600:.1f} h), {len(set(speakers))} speakers to {args.out}")


if __name__ == "__main__":
    main()
