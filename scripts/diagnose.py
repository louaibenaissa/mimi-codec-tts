"""Diagnostics for a trained checkpoint (all teacher-forced, no audio decoding).

1. Probes on the val set and on training clips (see tts/training/probes.py):
     clean / gen / wrong_text / random_ac. Reading the codebook-1 column:
     - wrong_text >> clean            : the model reads the text
     - train clean << val clean       : memorization; if train gen ~ val gen, it goes through the acoustic codes
     - gen - clean (val)              : how much the codes generation feeds back hurt
2. Padding invariance: loss in left-padded batches == loss one clip at a time (PAD is masked out).
3. Path consistency: greedy generation picks exactly what the training forward predicts.

Usage:
    uv run python scripts/diagnose.py --checkpoint checkpoints_v3/best.pt
"""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from tts.data.dataset import TTSDataset, collate, load_corpus
from tts.training.checkpoint import load_checkpoint
from tts.training.probes import PROBES, probe_losses


def fmt(t: torch.Tensor) -> str:
    return " ".join(f"{v:.2f}" for v in t.tolist())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints_v3/best.pt"))
    p.add_argument("--data", type=Path, nargs="+", default=None, help="default: the corpora the model was trained on")
    p.add_argument("--n", type=int, default=300, help="clips per split for the probes")
    p.add_argument("--batch-size", type=int, default=25)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer, ckpt = load_checkpoint(args.checkpoint, device)
    print(f"Loaded {args.checkpoint} (step {ckpt['step']})")
    corpus = load_corpus(args.data or [Path(d) for d in ckpt["args"]["data"]], tokenizer.frontend)
    val_ids = set(ckpt["val_ids"])
    g = torch.Generator().manual_seed(0)

    def subset(is_val: bool) -> TTSDataset:
        pool = [i for i, cid in enumerate(corpus.ids) if (cid in val_ids) == is_val]
        idx = [pool[i] for i in torch.randperm(len(pool), generator=g)[: args.n].tolist()]
        return TTSDataset([tokenizer.encode_symbols(corpus.symbols[i]) for i in idx], [corpus.codes[i] for i in idx])

    val_ds, train_ds = subset(True), subset(False)
    loader = lambda ds: DataLoader(ds, batch_size=args.batch_size, collate_fn=collate)

    # --- 1. Probes ---
    print("\n[1] Teacher-forced loss by input condition: codebook 1 | all codebooks")
    for name, ds in [("val", val_ds), ("train", train_ds)]:
        res = probe_losses(model, loader(ds), device, PROBES)
        for probe in PROBES:
            print(f"  {name:5s} {probe:10s} cb1 {res[probe][0]:.3f} | [{fmt(res[probe])}]")

    # --- 2. Padding invariance: the same clip, inside a padded batch vs alone ---
    n = min(40, len(val_ds))
    items = [val_ds[i] for i in range(n)]

    def cb1_logits(batch_items):
        b = {k: v.to(device) for k, v in collate(batch_items).items()}
        with torch.no_grad():
            return model(b["text"], b["codes"], frame_mask=b["frame_mask"])[0][..., 0, :].float()  # (B, T, V)

    batched, single, max_diff = [], [], 0.0
    for start in range(0, n, 20):
        chunk = items[start:start + 20]
        lb = cb1_logits(chunk)
        for j, (_, codes) in enumerate(chunk):
            T = codes.shape[0] + 1  # real frames + EOS
            target = torch.cat([codes[:, 0], torch.tensor([model.eos_code])]).to(device)
            ls = cb1_logits([chunk[j]])[0, :T]
            batched.append(torch.nn.functional.cross_entropy(lb[j, :T], target).item())
            single.append(torch.nn.functional.cross_entropy(ls, target).item())
            max_diff = max(max_diff, (lb[j, :T] - ls).abs().max().item())
    mean = lambda xs: sum(xs) / len(xs)
    print(f"\n[2] Codebook-1 val loss per clip: in padded batches {mean(batched):.4f} | alone {mean(single):.4f} "
          f"| max |logit difference| {max_diff:.1e}")
    print("  -> OK, padding changes nothing." if max_diff < 1e-2 else "  -> Padding changes the result!")

    # --- 3. Path consistency ---
    text = collate([val_ds[0]])["text"].to(device)
    codes, lengths, _ = model.generate(text, max_frames=30, temperature=0)
    T = int(lengths[0])
    if T == 0:
        print("\n[3] Greedy generation stopped immediately (EOS on frame 1); cannot compare.")
        return
    with torch.no_grad():
        logits, _, _ = model(text, codes[:, :T])  # logits[:, t] predicts frame t
    pred = logits[0].float()
    pred[:, 1:, model.eos_code] = float("-inf")  # generation never samples EOS beyond codebook 1
    match = (pred.argmax(-1) == codes[0, :T]).float().mean().item()
    print(f"\n[3] Greedy generation vs. training forward: {match:.1%} of codes match ({T} frames)")
    print("  -> OK, generation follows the model." if match > 0.99 else
          "  -> MISMATCH: generation does not compute what forward computes.")


if __name__ == "__main__":
    main()
