from pathlib import Path
from dataclasses import asdict

import torch

def save_checkpoint(path: Path, model, optimizer, t_cfg, d_cfg, step: int, val_loss: float | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "t_cfg": asdict(t_cfg),
            "d_cfg": asdict(d_cfg),
            "step": step,
            "val_loss": val_loss,
        },
        path,
    )