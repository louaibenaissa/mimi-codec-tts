"""Train the TTS model on Mimi-tokenized LJSpeech.

Usage:
    # 1. Sanity check: overfit one batch, the loss should go close to 0
    uv run python scripts/train.py --overfit-one-batch --max-steps 300

    # 2. Real run
    uv run python scripts/train.py
"""

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from tts.data.dataset import CODE_VOCAB_SIZE, TTSDataset, collate, load_tokenizer
from tts.models.config import ModelConfig
from tts.models.tts_model import TTSModel

from tts.training.optim import build_optimizer, lr_lambda
from tts.training.checkpoint import save_checkpoint


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def to_device(batch: dict[str, torch.Tensor], device: str) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def compute_loss(model: TTSModel, batch: dict[str, torch.Tensor], device: str) -> torch.Tensor:
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
        _, loss = model(batch["text"], batch["codes"], n_ref=0, frame_mask=batch["frame_mask"])
    return loss


@torch.no_grad()
def evaluate(model: TTSModel, loader: DataLoader, device: str) -> float:
    model.eval()
    losses = [compute_loss(model, to_device(b, device), device).item() for b in loader]
    model.train()
    return sum(losses) / len(losses)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/ljspeech_mimi.pt"))
    p.add_argument("--vocab", type=Path, default=Path("data/vocab.json"))
    p.add_argument("--out-dir", type=Path, default=Path("checkpoints"))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--max-steps", type=int, default=50_000)
    p.add_argument("--warmup", type=int, default=1_000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=1_000)
    p.add_argument("--overfit-one-batch", action="store_true", help="train on a single batch (sanity check)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")

    # --- Data ---
    tokenizer = load_tokenizer(args.data, args.vocab)
    train_ds = TTSDataset(args.data, tokenizer, split="train")
    val_ds = TTSDataset(args.data, tokenizer, split="val")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
                              num_workers=2, drop_last=True, pin_memory=(device == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    print(f"Train clips: {len(train_ds)}, val clips: {len(val_ds)}, text vocab: {tokenizer.vocab_size}")

    # --- Model ---
    t_cfg = ModelConfig(d_model=512, n_layers=8, n_heads=8,
                        vocab_size=tokenizer.vocab_size,  # text vocabulary
                        max_seq_len=512)                  # text + frames must fit
    d_cfg = ModelConfig(d_model=256, n_layers=4, n_heads=4,
                        vocab_size=CODE_VOCAB_SIZE,       # 2048 codes + EOS
                        max_seq_len=8)
    model = TTSModel(t_cfg, d_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params / 1e6:.1f}M")

    optimizer = build_optimizer(model, args.lr, args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_lambda(s, args.warmup, args.max_steps))

    # --- Training loop ---
    def batches():
        if args.overfit_one_batch:
            fixed = next(iter(train_loader))
            while True:
                yield fixed
        while True:  # loop over epochs forever; max_steps decides when to stop
            yield from train_loader

    if args.overfit_one_batch:
        args.warmup = min(args.warmup, 20)

    model.train()
    t0 = time.time()
    for step, batch in enumerate(batches()):
        if step >= args.max_steps:
            break
        batch = to_device(batch, device)

        loss = compute_loss(model, batch, device)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % args.log_every == 0:
            dt = time.time() - t0
            t0 = time.time()
            print(f"step {step:6d} | loss {loss.item():.4f} | grad {grad_norm:.2f} "
                  f"| lr {scheduler.get_last_lr()[0]:.2e} | {dt:.1f}s")

        if not args.overfit_one_batch and step > 0 and step % args.eval_every == 0:
            val_loss = evaluate(model, val_loader, device)
            print(f"step {step:6d} | val loss {val_loss:.4f}")
            save_checkpoint(args.out_dir / "last.pt", model, optimizer, t_cfg, d_cfg, step, val_loss)

    if not args.overfit_one_batch:
        val_loss = evaluate(model, val_loader, device)
        print(f"final | val loss {val_loss:.4f}")
        save_checkpoint(args.out_dir / "last.pt", model, optimizer, t_cfg, d_cfg, args.max_steps, val_loss)


if __name__ == "__main__":
    main()