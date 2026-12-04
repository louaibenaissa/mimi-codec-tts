import math

import torch


def build_optimizer(model: torch.nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """Weight decay on matrices only, not on norms or biases."""
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))


def lr_lambda(step: int, warmup: int, max_steps: int, min_ratio: float = 0.1,
              schedule: str = "cosine", decay_frac: float = 0.2) -> float:
    """Multiplier of the peak lr. Linear warmup, then:
      cosine: cosine decay to min_ratio at max_steps
      wsd:    constant ("stable"), then a linear decay to min_ratio over the last decay_frac of the steps
              (warmup-stable-decay: the run length can be extended without redoing the stable part)"""
    if step < warmup:
        return (step + 1) / warmup
    if schedule == "cosine":
        progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    if schedule == "wsd":
        decay_start = max(warmup, max_steps - int(decay_frac * max_steps))
        if step < decay_start:
            return 1.0
        progress = min(1.0, (step - decay_start) / max(1, max_steps - decay_start))
        return min_ratio + (1 - min_ratio) * (1 - progress)
    raise ValueError(f"Unknown schedule {schedule!r}")
