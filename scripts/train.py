"""Train the TTS model on Mimi-tokenized speech.

Usage:
    # 1. Sanity check: overfit one batch (input noise and dropout off); the loss should go close to 0
    uv run python scripts/train.py --overfit-one-batch --max-steps 300 --batch-size 4 --lr 1e-3

    # 2. LJSpeech run (logs to <out-dir>/train.log)
    uv run python scripts/train.py --out-dir checkpoints_v3

    # 3. Several corpora (e.g. LibriTTS-R from scripts/prepare_data.py --dataset libritts)
    uv run python scripts/train.py --data data/libritts_r_clean.pt data/libritts_r_other.pt --max-steps 100000

    # Resume an interrupted run
    uv run python scripts/train.py --out-dir checkpoints_v3 --resume checkpoints_v3/last.pt

Every --eval-every steps it logs, for the val set and for a fixed subset of the training set:
    cb1 (clean): teacher-forced codebook-1 loss, as before
    cb1 (gen):   the same with codebooks 2-8 of the input replaced by the model's own samples, i.e. what
                 generation feeds back. best.pt is chosen on val cb1 (gen).
A train-vs-val gap in cb1 means memorization.
"""

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from tts.data.dataset import CODE_VOCAB_SIZE, BucketBatchSampler, TTSDataset, collate, load_corpus, split_indices
from tts.data.text_tokenizer import FRONTENDS, TextTokenizer
from tts.models.config import ModelConfig, TTSConfig
from tts.models.tts_model import TTSModel
from tts.training.checkpoint import load_checkpoint, save_checkpoint
from tts.training.optim import build_optimizer, lr_lambda
from tts.training.probes import probe_losses


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def fmt(t: torch.Tensor) -> str:
    return " ".join(f"{v:.2f}" for v in t.tolist())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = p.add_argument_group("data")
    g.add_argument("--data", type=Path, nargs="+", default=[Path("data/ljspeech_mimi.pt")])
    g.add_argument("--text-frontend", choices=FRONTENDS, default="char")
    g.add_argument("--val-size", type=int, default=300)
    g.add_argument("--val-split", choices=["random", "tail"], default="random",
                   help="'tail' = last clips (the old LJSpeech split, for comparisons with older runs)")
    g.add_argument("--max-text-len", type=int, default=256, help="longer transcripts (in tokens) are skipped")
    g.add_argument("--max-frames", type=int, default=250, help="longer clips are skipped (250 frames = 20 s)")
    g.add_argument("--num-workers", type=int, default=2)

    g = p.add_argument_group("model")
    g.add_argument("--d-model", type=int, default=512)
    g.add_argument("--n-layers", type=int, default=8)
    g.add_argument("--n-heads", type=int, default=8)
    g.add_argument("--depth-d-model", type=int, default=256)
    g.add_argument("--depth-layers", type=int, default=4)
    g.add_argument("--depth-heads", type=int, default=4)
    g.add_argument("--attn-type", choices=["mha", "gqa", "mla"], default="mha")
    g.add_argument("--dropout", type=float, default=0.1, help="attention, residual and input-embedding dropout")
    g.add_argument("--semantic-weight", type=float, default=2.0, help="loss weight of codebook 1 (others: 1)")
    g.add_argument("--prefix-lm", action=argparse.BooleanOptionalAction, default=True,
                   help="bidirectional attention inside the text")
    g.add_argument("--acoustic-noise", type=float, default=0.2,
                   help="training: prob. of replacing each codebook 2-8 input code by a random one")
    g.add_argument("--acoustic-drop", type=float, default=0.1,
                   help="training: prob. of dropping codebooks 2-8 from a frame's input")
    g.add_argument("--semantic-noise", type=float, default=0.0,
                   help="training: prob. of replacing each codebook 1 input code by a random one")

    g = p.add_argument_group("optimization")
    g.add_argument("--batch-size", type=int, default=32)
    g.add_argument("--lr", type=float, default=3e-4)
    g.add_argument("--weight-decay", type=float, default=0.1)
    g.add_argument("--max-steps", type=int, default=10_000)
    g.add_argument("--warmup", type=int, default=1_000)
    g.add_argument("--schedule", choices=["cosine", "wsd"], default="cosine")
    g.add_argument("--decay-frac", type=float, default=0.2, help="wsd: fraction of the steps spent decaying")
    g.add_argument("--min-lr-ratio", type=float, default=0.1)

    g = p.add_argument_group("run")
    g.add_argument("--out-dir", type=Path, default=Path("checkpoints_v3"))
    g.add_argument("--log-every", type=int, default=50)
    g.add_argument("--eval-every", type=int, default=500)
    g.add_argument("--train-eval-size", type=int, default=300, help="training clips scored at each eval")
    g.add_argument("--overfit-one-batch", action="store_true", help="train on a single batch (sanity check)")
    g.add_argument("--resume", type=Path, default=None, help="checkpoint to resume from (e.g. <out-dir>/last.pt)")
    g.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.overfit_one_batch:  # a wiring check: no regularization, short warmup
        args.dropout = args.acoustic_noise = args.acoustic_drop = args.semantic_noise = 0.0
        args.warmup = min(args.warmup, 20)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(args.out_dir / "train.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = get_device()
    log(f"Device: {device} | args: {vars(args)}")

    # --- Data ---
    corpus = load_corpus(args.data, args.text_frontend)
    resume = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    if resume is not None:
        tokenizer = TextTokenizer.from_dict(resume["tokenizer"])
    else:
        tokenizer = TextTokenizer.from_symbol_lists(corpus.symbols, args.text_frontend)
    text_ids = [tokenizer.encode_symbols(s) for s in corpus.symbols]

    if resume is not None and "val_ids" in resume:  # same split as the run being resumed
        val_set = set(resume["val_ids"])
        val_idx = [i for i, cid in enumerate(corpus.ids) if cid in val_set]
        train_idx = [i for i, cid in enumerate(corpus.ids) if cid not in val_set]
    else:
        train_idx, val_idx = split_indices(len(corpus.ids), args.val_size, args.val_split, args.seed)

    def fits(i: int) -> bool:
        return len(text_ids[i]) <= args.max_text_len and corpus.codes[i].shape[0] <= args.max_frames

    n_before = len(train_idx) + len(val_idx)
    train_idx, val_idx = [i for i in train_idx if fits(i)], [i for i in val_idx if fits(i)]
    make_ds = lambda idx: TTSDataset([text_ids[i] for i in idx], [corpus.codes[i] for i in idx])
    train_ds, val_ds = make_ds(train_idx), make_ds(val_idx)
    hours = sum(c.shape[0] for c in train_ds.codes) / 12.5 / 3600
    log(f"Train clips: {len(train_ds)} ({hours:.1f} h), val clips: {len(val_ds)}, "
        f"skipped (too long): {n_before - len(train_ds) - len(val_ds)}, "
        f"text front-end: {args.text_frontend}, vocab: {tokenizer.vocab_size}")

    sampler = BucketBatchSampler(train_ds.lengths(), args.batch_size, seed=args.seed)
    workers = dict(num_workers=args.num_workers, persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate,
                              pin_memory=(device == "cuda"), **workers)
    eval_loader = lambda ds: DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    val_loader = eval_loader(val_ds)
    g = torch.Generator().manual_seed(args.seed)
    train_eval_idx = torch.randperm(len(train_ds), generator=g)[: args.train_eval_size].tolist()
    train_eval_loader = eval_loader(Subset(train_ds, train_eval_idx))

    # --- Model ---
    if resume is not None:
        model, _, _ = load_checkpoint(args.resume, device)
        model.train()
        log(f"Resumed from {args.resume} (step {resume['step']}); model configs come from the checkpoint")
    else:
        t_cfg = ModelConfig(d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
                            attn_type=args.attn_type, dropout=args.dropout,
                            vocab_size=tokenizer.vocab_size,
                            max_seq_len=args.max_text_len + args.max_frames)  # text + frames must fit
        d_cfg = ModelConfig(d_model=args.depth_d_model, n_layers=args.depth_layers, n_heads=args.depth_heads,
                            attn_type=args.attn_type, dropout=args.dropout,
                            vocab_size=CODE_VOCAB_SIZE,  # 2048 codes + EOS
                            max_seq_len=8)
        tts_cfg = TTSConfig(pad_id=tokenizer.pad_id, semantic_weight=args.semantic_weight, prefix_lm=args.prefix_lm,
                            acoustic_noise=args.acoustic_noise, acoustic_drop=args.acoustic_drop,
                            semantic_noise=args.semantic_noise)
        model = TTSModel(t_cfg, d_cfg, tts_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"Parameters: {n_params / 1e6:.1f}M | {model.tts_cfg}")

    optimizer = build_optimizer(model, args.lr, args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_lambda(s, args.warmup, args.max_steps, args.min_lr_ratio, args.schedule,
                                       args.decay_frac))
    start_step, best_score = 0, float("inf")
    if resume is not None:
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        start_step = resume["step"] + 1
        best_score = resume.get("best_score", best_score)
        sampler.epoch = start_step // max(1, len(sampler))
    val_ids = [corpus.ids[i] for i in val_idx]

    # --- Training loop ---
    def batches():
        if args.overfit_one_batch:
            fixed = next(iter(train_loader))
            while True:
                yield fixed
        while True:  # loop over epochs forever; max_steps decides when to stop
            yield from train_loader

    def run_eval(step: int) -> None:
        nonlocal best_score
        val = probe_losses(model, val_loader, device, ("clean", "gen"))
        train = probe_losses(model, train_eval_loader, device, ("clean", "gen"))
        score = val["gen"][0].item()
        metrics = {"val": {k: v.tolist() for k, v in val.items()}, "train": {k: v.tolist() for k, v in train.items()}}
        extra = dict(metrics=metrics, val_ids=val_ids, args=vars(args), best_score=min(best_score, score))
        save_checkpoint(args.out_dir / "last.pt", model, tokenizer, step, optimizer, scheduler, **extra)
        is_best = score < best_score
        if is_best:
            best_score = score
            save_checkpoint(args.out_dir / "best.pt", model, tokenizer, step, optimizer, scheduler, **extra)
        log(f"step {step:6d} | VAL cb1 {val['clean'][0]:.3f} (gen {val['gen'][0]:.3f}) "
            f"| TRAIN cb1 {train['clean'][0]:.3f} (gen {train['gen'][0]:.3f}) "
            f"| val per codebook [{fmt(val['clean'])}]" + ("  (best)" if is_best else ""))

    model.train()
    t0 = time.time()
    step = start_step
    for step, batch in enumerate(batches(), start=start_step):
        if step >= args.max_steps:
            break
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            _, loss, per_cb = model(batch["text"], batch["codes"], n_ref=0, frame_mask=batch["frame_mask"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % args.log_every == 0:
            dt = time.time() - t0
            t0 = time.time()
            per_cb = per_cb.float()
            log(f"step {step:6d} | loss {loss.item():.4f} | cb1 {per_cb[0]:.3f} | cb2-8 {per_cb[1:].mean():.3f} "
                f"| grad {grad_norm:.2f} | lr {scheduler.get_last_lr()[0]:.2e} | {dt:.1f}s")

        if not args.overfit_one_batch and step > start_step and step % args.eval_every == 0:
            run_eval(step)

    if not args.overfit_one_batch and step >= args.max_steps:
        run_eval(args.max_steps)
        log(f"done | best val cb1 (gen) {best_score:.4f}")
    log_file.close()


if __name__ == "__main__":
    main()
