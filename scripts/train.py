"""Train the TTS model on Mimi-tokenized LJSpeech.

Usage:
    # 1. Sanity check: overfit one batch, the loss should go close to 0
    uv run python scripts/train.py --overfit-one-batch --max-steps 300 --batch-size 4 --lr 1e-3

    # 2. Real run (also logs to checkpoints/train.log)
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
from tts.training.checkpoint import save_checkpoint
from tts.training.optim import build_optimizer, lr_lambda


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def to_device(batch: dict[str, torch.Tensor], device: str) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def compute_loss(model: TTSModel, batch: dict[str, torch.Tensor], device: str):
    """Returns (weighted total loss, per-codebook losses (8,))."""
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
        _, loss, per_codebook = model(batch["text"], batch["codes"], n_ref=0, frame_mask=batch["frame_mask"])
    return loss, per_codebook.float()


@torch.no_grad()
def evaluate(model: TTSModel, loader: DataLoader, device: str):
    """Returns (mean total loss, mean per-codebook losses (8,))."""
    model.eval()
    totals, per_cbs = [], []
    for b in loader:
        loss, per_cb = compute_loss(model, to_device(b, device), device)
        totals.append(loss.item())
        per_cbs.append(per_cb.cpu())
    model.train()
    return sum(totals) / len(totals), torch.stack(per_cbs).mean(dim=0)


def fmt_codebooks(per_cb: torch.Tensor) -> str:
    return " ".join(f"{v:.2f}" for v in per_cb.tolist())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/ljspeech_mimi.pt"))
    p.add_argument("--vocab", type=Path, default=Path("data/vocab.json"))
    p.add_argument("--out-dir", type=Path, default=Path("checkpoints"))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--semantic-weight", type=float, default=5.0, help="loss weight of codebook 1 vs 1.0 for the others")
    p.add_argument("--max-steps", type=int, default=20_000)
    p.add_argument("--warmup", type=int, default=1_000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--overfit-one-batch", action="store_true", help="train on a single batch (sanity check)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(args.out_dir / "train.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    torch.manual_seed(args.seed)
    device = get_device()
    log(f"Device: {device} | args: {vars(args)}")

    # --- Data ---
    tokenizer = load_tokenizer(args.data, args.vocab)
    train_ds = TTSDataset(args.data, tokenizer, split="train")
    val_ds = TTSDataset(args.data, tokenizer, split="val")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
                              num_workers=2, drop_last=True, pin_memory=(device == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    log(f"Train clips: {len(train_ds)}, val clips: {len(val_ds)}, text vocab: {tokenizer.vocab_size}")

    # --- Model ---
    t_cfg = ModelConfig(d_model=512, n_layers=8, n_heads=8, dropout=args.dropout,
                        vocab_size=tokenizer.vocab_size,  # text vocabulary
                        max_seq_len=512)                  # text + frames must fit
    d_cfg = ModelConfig(d_model=256, n_layers=4, n_heads=4, dropout=args.dropout,
                        vocab_size=CODE_VOCAB_SIZE,       # 2048 codes + EOS
                        max_seq_len=8)
    model = TTSModel(t_cfg, d_cfg, semantic_weight=args.semantic_weight).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"Parameters: {n_params / 1e6:.1f}M")

    if args.overfit_one_batch:
        args.warmup = min(args.warmup, 20)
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

    def run_eval(step: int) -> None:
        nonlocal best_cb1
        val_loss, val_cb = evaluate(model, val_loader, device)
        save_checkpoint(args.out_dir / "last.pt", model, optimizer, t_cfg, d_cfg, step, val_loss)
        # Pick the best checkpoint on codebook 1 (the content), not on the average over all codebooks
        is_best = val_cb[0].item() < best_cb1
        if is_best:
            best_cb1 = val_cb[0].item()
            save_checkpoint(args.out_dir / "best.pt", model, optimizer, t_cfg, d_cfg, step, val_loss)
        log(f"step {step:6d} | VAL loss {val_loss:.4f} | cb1 {val_cb[0]:.3f} | per codebook [{fmt_codebooks(val_cb)}]"
            + ("  (best cb1)" if is_best else ""))

    best_cb1 = float("inf")
    model.train()
    t0 = time.time()
    for step, batch in enumerate(batches()):
        if step >= args.max_steps:
            break
        batch = to_device(batch, device)

        loss, per_cb = compute_loss(model, batch, device)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % args.log_every == 0:
            dt = time.time() - t0
            t0 = time.time()
            log(f"step {step:6d} | loss {loss.item():.4f} | cb1 {per_cb[0]:.3f} | cb2-8 {per_cb[1:].mean():.3f} "
                f"| grad {grad_norm:.2f} | lr {scheduler.get_last_lr()[0]:.2e} | {dt:.1f}s")

        if not args.overfit_one_batch and step > 0 and step % args.eval_every == 0:
            run_eval(step)

    if not args.overfit_one_batch:
        run_eval(args.max_steps)
        log(f"done | best cb1 val loss {best_cb1:.4f}")
    log_file.close()


if __name__ == "__main__":
    main()