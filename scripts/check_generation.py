"""Why does generation fail when the teacher-forced loss looks good? Two checks.

1. Padding: training batches left-pad the text with PAD, generation never does.
   Compare the codebook-1 loss on val clips (a) in padded batches, (b) one clip at a time with no
   padding (like generation), (c) one at a time with N PAD tokens in front.
2. Path consistency: greedy generation must pick exactly what the training forward predicts.

Usage:
    uv run python scripts/check_generation.py --checkpoint checkpoints_v2/best.pt
"""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import generate as G  # scripts/generate.py
from tts.data.dataset import EOS_CODE, TTSDataset, collate
from tts.data.text_tokenizer import CharTokenizer


@torch.no_grad()
def cb1_loss(model, text, codes, mask) -> float:
    _, _, per_cb = model(text, codes, n_ref=0, frame_mask=mask)
    return per_cb[0].item()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints_v2/best.pt"))
    p.add_argument("--data", type=Path, default=Path("data/ljspeech_mimi.pt"))
    p.add_argument("--vocab", type=Path, default=Path("data/vocab.json"))
    p.add_argument("--n-clips", type=int, default=40)
    p.add_argument("--pad-prefix", type=int, default=60)
    args = p.parse_args()

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = G.load_model(args.checkpoint, device)
    tokenizer = CharTokenizer.load(args.vocab)
    ds = TTSDataset(args.data, tokenizer, split="val")
    n = min(args.n_clips, len(ds))

    # --- 1. Padding test ---
    batched = []
    for b in DataLoader(torch.utils.data.Subset(ds, range(n)), batch_size=20, collate_fn=collate):
        batched.append(cb1_loss(model, b["text"].to(device), b["codes"].to(device), b["frame_mask"].to(device)))
    single, single_pad = [], []
    for i in range(n):
        b = collate([ds[i]])
        text, codes, mask = b["text"].to(device), b["codes"].to(device), b["frame_mask"].to(device)
        single.append(cb1_loss(model, text, codes, mask))
        padded = torch.cat([torch.full((1, args.pad_prefix), tokenizer.pad_id, device=device), text], dim=1)
        single_pad.append(cb1_loss(model, padded, codes, mask))
    mean = lambda xs: sum(xs) / len(xs)
    print("\n[1] Codebook-1 val loss (teacher forcing)")
    print(f"  padded batches (like training)       : {mean(batched):.3f}")
    print(f"  one clip, no padding (like generation): {mean(single):.3f}")
    print(f"  one clip, {args.pad_prefix} PAD in front           : {mean(single_pad):.3f}")
    if mean(single) - mean(batched) > 0.3:
        print("  -> Big jump without padding: the model relies on the PAD tokens. Generation is out of distribution.")
    else:
        print("  -> Padding is not the problem.")

    # --- 2. Path consistency ---
    text_ids = tokenizer.encode(ds.texts[0], add_sep=True)
    codes, _ = G.generate_codes(model, text_ids, max_frames=30, temperature=0)
    if codes.shape[0] == 0:
        print("\n[2] Greedy generation stopped immediately (EOS on frame 1); cannot compare.")
        return
    with torch.no_grad():
        logits, _, _ = model(torch.tensor([text_ids], device=device), codes.unsqueeze(0).to(device), n_ref=0)
    logits = logits[0].float()
    logits[:, 1:, EOS_CODE] = float("-inf")
    match = (logits.argmax(-1).cpu() == codes).float().mean().item()
    print(f"\n[2] Greedy generation vs. training forward: {match:.1%} of codes match ({codes.shape[0]} frames)")
    print("  -> OK, generation follows the model." if match > 0.99 else
          "  -> MISMATCH: generate.py does not compute the same thing as forward. Paste me this output.")


if __name__ == "__main__":
    main()