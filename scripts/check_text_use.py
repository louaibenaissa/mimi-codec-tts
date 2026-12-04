"""Does the model actually use the text? Compare the val loss with the right text vs. the wrong text.

For each val batch, the audio is scored twice:
  - with its own transcript
  - with the transcript of another clip (texts rotated within the batch)
If the losses are about equal, the model ignores the text and just continues audio.

Usage:
    uv run python scripts/check_text_use.py --checkpoint checkpoints_v2/best.pt
"""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from tts.data.dataset import TTSDataset, collate
from tts.data.text_tokenizer import CharTokenizer
from tts.models.config import ModelConfig
from tts.models.tts_model import TTSModel


def load_model(path: Path, device: str) -> TTSModel:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = TTSModel(ModelConfig(**ckpt["t_cfg"]), ModelConfig(**ckpt["d_cfg"]))
    model.load_state_dict(ckpt["model"])
    print(f"Loaded {path} (step {ckpt['step']})")
    return model.to(device).eval()


@torch.no_grad()
def per_codebook_loss(model, text, codes, frame_mask, device) -> torch.Tensor:
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
        _, _, per_cb = model(text, codes, n_ref=0, frame_mask=frame_mask)
    return per_cb.float().cpu()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints_v2/best.pt"))
    p.add_argument("--data", type=Path, default=Path("data/ljspeech_mimi.pt"))
    p.add_argument("--vocab", type=Path, default=Path("data/vocab.json"))
    p.add_argument("--batch-size", type=int, default=20)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.checkpoint, device)
    tokenizer = CharTokenizer.load(args.vocab)
    loader = DataLoader(TTSDataset(args.data, tokenizer, split="val"),
                        batch_size=args.batch_size, collate_fn=collate)

    right, wrong = [], []
    for batch in loader:
        text, codes, mask = (batch[k].to(device) for k in ("text", "codes", "frame_mask"))
        if text.shape[0] < 2:
            continue
        right.append(per_codebook_loss(model, text, codes, mask, device))
        wrong.append(per_codebook_loss(model, torch.roll(text, 1, dims=0), codes, mask, device))

    right, wrong = torch.stack(right).mean(0), torch.stack(wrong).mean(0)
    fmt = lambda t: " ".join(f"{v:.2f}" for v in t.tolist())
    print(f"right text : [{fmt(right)}]")
    print(f"wrong text : [{fmt(wrong)}]")
    gap = (wrong[0] - right[0]).item()
    print(f"codebook 1 gap (wrong - right): {gap:.3f} nats")
    if gap < 0.1:
        print("-> The model basically IGNORES the text: it just continues audio.")
    elif gap < 0.5:
        print("-> The model uses the text a little.")
    else:
        print("-> The model clearly uses the text.")


if __name__ == "__main__":
    main()