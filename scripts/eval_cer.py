"""Intelligibility: generate held-out sentences, transcribe them with Whisper, report the character error rate.

Also transcribes the ground-truth codes decoded by Mimi: that CER is the floor set by the codec + the ASR
model, so read CER(generated) against it. Run with --split train as well: train CER << val CER = memorization.
The first run downloads the Whisper model from the Hugging Face hub (~290 MB for whisper-base.en).

Usage:
    uv run python scripts/eval_cer.py --checkpoint checkpoints_v3/best.pt
    uv run python scripts/eval_cer.py --checkpoint checkpoints_v3/best.pt --split train --save-wavs samples/cer
"""

import argparse
from pathlib import Path

import soundfile as sf
import torch
import torchaudio.functional as AF
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from tts.data.dataset import collate, load_corpus
from tts.data.tokenize_audio import FRAME_RATE, MIMI_SR, decode, load_mimi
from tts.training.checkpoint import load_checkpoint

ASR_SR = 16_000


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


class ASR:
    def __init__(self, name: str, device: str):
        self.processor = WhisperProcessor.from_pretrained(name)
        self.model = WhisperForConditionalGeneration.from_pretrained(name).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, wavs: list[torch.Tensor]) -> list[str]:
        """24 kHz waveforms -> transcripts."""
        audio = [AF.resample(w.float(), MIMI_SR, ASR_SR).numpy() if w.numel() else torch.zeros(ASR_SR).numpy()
                 for w in wavs]
        feats = self.processor(audio, sampling_rate=ASR_SR, return_tensors="pt").input_features.to(self.device)
        ids = self.model.generate(feats)
        return self.processor.batch_decode(ids, skip_special_tokens=True)

    def normalize(self, text: str) -> str:
        return self.processor.tokenizer.normalize(text)  # Whisper's English normalizer (numbers, spelling, case)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints_v3/best.pt"))
    p.add_argument("--data", type=Path, nargs="+", default=None, help="default: the corpora the model was trained on")
    p.add_argument("--split", choices=["val", "train"], default="val")
    p.add_argument("--n", type=int, default=100, help="number of sentences")
    p.add_argument("--batch-size", type=int, default=25)
    p.add_argument("--asr", default="openai/whisper-base.en")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-wavs", type=Path, default=None, help="also write the generated wavs here")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer, ckpt = load_checkpoint(args.checkpoint, device)
    data = args.data or [Path(d) for d in ckpt["args"]["data"]]
    corpus = load_corpus(data, tokenizer.frontend)
    val_ids = set(ckpt["val_ids"])
    pool = [i for i, cid in enumerate(corpus.ids) if (cid in val_ids) == (args.split == "val")]
    g = torch.Generator().manual_seed(args.seed)
    chosen = [pool[i] for i in torch.randperm(len(pool), generator=g)[: args.n].tolist()]
    print(f"Loaded {args.checkpoint} (step {ckpt['step']}); scoring {len(chosen)} {args.split} sentences")

    mimi = load_mimi(device)
    asr = ASR(args.asr, device)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    if args.save_wavs:
        args.save_wavs.mkdir(parents=True, exist_ok=True)

    rows = []  # (ref, hyp_generated, hyp_resynth, gen_frames, true_frames, stopped)
    for start in range(0, len(chosen), args.batch_size):
        idx = chosen[start: start + args.batch_size]
        true_codes = [corpus.codes[i].long() for i in idx]
        batch = collate([(torch.tensor(tokenizer.encode_symbols(corpus.symbols[i])), c) for i, c in zip(idx, true_codes)],
                        pad_id=tokenizer.pad_id)
        max_frames = int(2 * max(c.shape[0] for c in true_codes) + 2 * FRAME_RATE)  # room for slow speech, no runaways
        codes, lengths, stopped = model.generate(batch["text"].to(device), max_frames, args.temperature, args.top_k, gen)
        gen_wavs = [decode(mimi, codes[b, : lengths[b]].cpu()) if lengths[b] > 0 else torch.zeros(0)
                    for b in range(len(idx))]
        true_wavs = [decode(mimi, c) for c in true_codes]
        hyp_gen, hyp_true = asr(gen_wavs), asr(true_wavs)
        for b, i in enumerate(idx):
            rows.append((corpus.texts[i], hyp_gen[b], hyp_true[b], int(lengths[b]), true_codes[b].shape[0],
                         bool(stopped[b])))
            if args.save_wavs and gen_wavs[b].numel():
                sf.write(args.save_wavs / f"{corpus.ids[i]}.wav", gen_wavs[b].numpy(), MIMI_SR)
        print(f"  {len(rows)}/{len(chosen)}", flush=True)

    def cer(k: int) -> float:
        errs = chars = 0
        for r in rows:
            ref, hyp = asr.normalize(r[0]), asr.normalize(r[k])
            errs += edit_distance(ref, hyp)
            chars += max(1, len(ref))
        return errs / chars

    ratio = sum(r[3] for r in rows) / max(1, sum(r[4] for r in rows))
    print(f"\nCER generated           : {cer(1):.1%}")
    print(f"CER Mimi resynthesis    : {cer(2):.1%}   (floor: codec + ASR errors on real speech)")
    print(f"stopped with EOS        : {sum(r[5] for r in rows)}/{len(rows)}")
    print(f"duration generated/real: {ratio:.2f}")
    print("\nExamples (reference | generated transcript):")
    for r in rows[:5]:
        print(f"  {asr.normalize(r[0])}\n  {asr.normalize(r[1])}\n")


if __name__ == "__main__":
    main()
